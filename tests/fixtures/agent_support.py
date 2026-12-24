"""Agent-phase test doubles. Everything here is MOCKED (scripted LLM, in-memory backend, mock tools):
it proves our orchestration/security logic, not Gemini, Atlas, Redis or any real integration."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import httpx
import mongomock

from app.agentic.agent_pipeline import AgentPipeline
from app.agentic.memory.checkpoint_store import CheckpointStore
from app.agentic.tools.demo_tools import MockStack, demo_tools
from app.agentic.tools.secrets import StaticSecretResolver
from app.schemas.agent import AgentRequirements, AgentSpecification
from app.schemas.tenant import TenantContext
from app.services.agent_factory import build_agent_pipeline
from app.services.backend_client import BackendClient
from tests.conftest import make_settings
from tests.fixtures.support import CORPUS, TENANT, Env, MockBackend, ScriptedLLM, build_env, first_passage_answer, ingest_text

# ----------------------------------------------------------------------------- canned requirements
SUPPORT_REQ = {
    "businessObjective": "Answer customer questions using our published policies and hand unanswered questions to a human.",
    "agentName": "Customer Support Agent", "purpose": "First-line customer support",
    "intents": [
        {"name": "product_question", "description": "Questions about shipping, returns, pricing or policies", "kind": "knowledge", "examples": ["How long does shipping take?"]},
        {"name": "talk_to_human", "description": "Customer asks for a person", "kind": "escalate", "examples": ["I want to speak to a human"]},
    ],
    "knowledgeSources": ["Help centre"], "escalationConditions": ["The question cannot be answered from the knowledge base"],
    "successCriteria": ["Answers are grounded in the knowledge base with citations"],
}
ORDER_REQ_INCOMPLETE = {
    "businessObjective": "Let customers check the status of their orders.", "agentName": "Order Tracking Agent", "purpose": "Order status",
    "intents": [
        {"name": "order_status", "description": "Where is my order / order status", "kind": "action", "capability": "lookup_order", "examples": ["Where is my order?"]},
        {"name": "policy_question", "description": "Shipping or returns policy", "kind": "knowledge"},
    ],
    "knowledgeSources": ["Shipping and returns policies"], "requiredToolCapabilities": ["lookup_order"],
    "integrations": [{"name": "Order API", "purpose": "order status", "capability": "rest_api"}],
    "inputRequirements": [
        {"name": "order_id", "type": "order_id", "description": "order number", "question": "What is your order number?", "forIntents": ["order_status"]},
        {"name": "email", "type": "email", "description": "email on the order", "question": "What email address was used for the order?", "forIntents": ["order_status"]},
    ],
    "escalationConditions": ["Order cannot be found"],
}
ORDER_REQ = {**ORDER_REQ_INCOMPLETE, "verificationMethod": "The email provided must match the email on the order"}
LEAD_REQ = {
    "businessObjective": "Answer business questions and capture qualified leads with consent.", "agentName": "Lead Generation Agent", "purpose": "Lead capture",
    "intents": [
        {"name": "business_question", "description": "Questions about the business", "kind": "knowledge"},
        {"name": "become_lead", "description": "Wants a quote, demo or to be contacted", "kind": "action", "capability": "create_lead", "examples": ["I'd like a demo"]},
    ],
    "knowledgeSources": ["Website"], "requiredToolCapabilities": ["create_lead"], "integrations": [{"name": "CRM", "purpose": "store leads", "capability": "crm"}],
    "inputRequirements": [
        {"name": "name", "type": "string", "description": "full name", "question": "May I have your name?", "forIntents": ["become_lead"]},
        {"name": "email", "type": "email", "description": "email address", "question": "What is your email address?", "forIntents": ["become_lead"]},
        {"name": "consent", "type": "boolean", "consent": True, "description": "consent to store contact details", "forIntents": ["become_lead"]},
    ],
    "leadConsentText": "May we store your name and email so our team can contact you? Please reply yes to consent.",
    "sensitiveOperations": ["Create a CRM lead"], "approvalRequired": True, "approvalRules": ["A sales manager approves every new lead"],
    "escalationConditions": ["Visitor asks for a human"],
}
DESCRIPTIONS = {
    "support": "We run Acme. Build a customer support agent that answers from our help centre and escalates what it cannot answer.",
    "order": "Build an order tracking agent that checks order status for customers.",
    "lead": "Build a lead generation agent that answers questions and captures leads in our CRM, with sales manager approval.",
}


def agent_llm_handler(system: str, user: str) -> str:
    """Deterministic stand-in for Gemini across factory + runtime prompts."""
    s = system
    if s.startswith("You turn a business description"):
        if "order tracking" in user.lower():
            return json.dumps(ORDER_REQ_INCOMPLETE)
        if "lead generation" in user.lower():
            return json.dumps(LEAD_REQ)
        return json.dumps(SUPPORT_REQ)
    if s.startswith("You update an existing"):
        return json.dumps(ORDER_REQ)
    if s.startswith("Classify the user's"):
        allowed = re.findall(r"^- ([a-z_]+):", user, re.M)
        convo = user.split("<untrusted", 1)[-1].lower()
        last_user = [ln for ln in convo.splitlines() if ln.startswith("user:")]
        text = " ".join(last_user) if last_user else convo  # whole user side of the conversation: multi-turn flows keep their intent
        rules = [(r"human|real person|speak to someone", "talk_to_human"), (r"\border\b|tracking|where is my", "order_status"),
                 (r"quote|demo|contact me|sign me up|get in touch", "become_lead")]
        for pat, name in rules:
            if re.search(pat, text) and name in allowed:
                return json.dumps({"intent": name, "confidence": 0.9})
        for name in ("product_question", "policy_question", "business_question"):
            if name in allowed:
                return json.dumps({"intent": name, "confidence": 0.8})
        return json.dumps({"intent": "other", "confidence": 0.5})
    if s.startswith("Extract values"):
        m = re.search(r'<untrusted source="user_messages">\n(.*?)\n</untrusted>', user, re.S)
        text = m.group(1) if m else ""
        fields = dict(re.findall(r"^- ([a-z_]+) \(([^)]*)\)", user, re.M))
        values: dict = {}
        if "email" in fields and (e := re.search(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+", text)):
            values["email"] = e.group(0)
        if "order_id" in fields and (o := re.search(r"\bORD-\d+\b", text, re.I)):
            values["order_id"] = o.group(0)
        if "name" in fields and (n := re.search(r"(?i:my name is|i'm|i am|this is)\s+([A-Z][a-z]+(?: [A-Z][a-z]+)?)", text)):
            values["name"] = n.group(1)
        if "phone" in fields and (p := re.search(r"\+?\d[\d \-]{7,}\d", text)):
            values["phone"] = p.group(0)
        if "consent" in fields:
            last = text.strip().splitlines()[-1] if text.strip() else ""
            values["consent"] = bool(re.search(r"\b(yes|i consent|i agree)\b", last, re.I))
        return json.dumps({"values": values})
    if s.startswith("You write a short, polite reply"):
        facts = json.loads(re.search(r"<facts>\n(.*?)\n</facts>", user, re.S).group(1))
        for res in (facts.get("tools") or {}).values():
            if isinstance(res, dict) and res.get("status"):
                policy = (facts.get("policy") or "").strip().split("\n")[0][:140]
                return f"Your order is {res['status']} and should arrive in {res.get('eta', 'a few days')}." + (f" Policy note: {policy}" if policy else "")
        return "Thanks - I've handled that."
    if "<passage" in user:
        return first_passage_answer(s, user)
    return "OK"


class AgentBackend(MockBackend):
    """Adds the Phase 3 backend contract (entitlements, approvals, escalations, run status) to the Phase 2 mock."""

    def __init__(self, token: str) -> None:
        super().__init__(token=token)
        self.entitlements: dict[str, dict] = {}
        self.approvals: dict[str, dict] = {}
        self.escalations: list[dict] = []
        self.run_status: list[dict] = []
        self._n = 0

    def enable(self, ws: str, mode: str = "AGENTIC_RAG", enabled: bool = True) -> None:
        self.entitlements[ws] = {"serviceMode": mode, "enabled": enabled}

    def decide(self, approval_id: str, status: str, by: str | None = "reviewer_1") -> None:
        self.approvals[approval_id].update({"status": status, "reviewedBy": by})

    def pending(self) -> list[dict]:
        return [a for a in self.approvals.values() if a["status"] == "PENDING"]

    def transport(self) -> httpx.MockTransport:
        base = super().transport()

        def handler(req: httpx.Request) -> httpx.Response:
            if self.down:
                return httpx.Response(503)
            if req.headers.get("X-Internal-Service-Token") != self.token:
                return httpx.Response(401, json={"error": "unauthorized"})
            path = req.url.path
            if path.startswith("/internal/ai/workspaces/") and path.endswith("/entitlements"):
                ws = path.split("/")[4]
                ent = self.entitlements.get(ws)
                return httpx.Response(200, json=ent) if ent else httpx.Response(404)
            if path == "/internal/ai/approvals" and req.method == "POST":
                body = json.loads(req.content)
                self._n += 1
                aid = f"appr_{self._n}"
                self.approvals[aid] = {"approvalId": aid, "status": "PENDING", "reviewedBy": None, **{k: body[k] for k in ("agentRunId", "toolId", "actionHash", "expiresAt", "requestedBy", "summary")}}
                return httpx.Response(200, json={"approvalId": aid, "expiresAt": body["expiresAt"]})
            if path.startswith("/internal/ai/approvals/"):
                aid = path.split("/")[4]
                if aid not in self.approvals:
                    return httpx.Response(404)
                if path.endswith("/revoke"):
                    self.approvals[aid]["status"] = "REVOKED"
                    return httpx.Response(200, json={"ok": True})
                return httpx.Response(200, json=self.approvals[aid])
            if path == "/internal/ai/escalations":
                self.escalations.append(json.loads(req.content))
                return httpx.Response(200, json={"ok": True})
            if path.startswith("/internal/ai/agent-runs/"):
                self.run_status.append({"runId": path.split("/")[4], **json.loads(req.content)})
                return httpx.Response(200, json={"ok": True})
            return base.handler(req)

        return httpx.MockTransport(handler)


@dataclass
class AgentEnv:
    env: Env
    pipeline: AgentPipeline
    backend: AgentBackend
    mocks: MockStack
    db: mongomock.Database
    llm: ScriptedLLM
    tenant: TenantContext = TENANT

    def tenant_for(self, ws: str = "ws_1", assistant: str = "as_1", kb: str = "kb_1") -> TenantContext:
        return TenantContext(workspaceId=ws, assistantId=assistant, knowledgeBaseId=kb)


def build_agent_env(*, ingest: bool = True, enable: bool = True, checkpointer: str = "mongo", lead_requires_approval: bool = True, **settings_kw) -> AgentEnv:
    llm = ScriptedLLM(agent_llm_handler)
    env = build_env(llm=llm)
    settings = env.pipeline.settings.model_copy(update={"agent_checkpointer": checkpointer, "agent_local_deployment_runtime": True, **settings_kw})
    backend = AgentBackend(token=settings.internal_service_token.get_secret_value())
    if enable:
        backend.enable("ws_1")
        backend.enable("ws_2")
    env.pipeline.backend = BackendClient(settings, transport=backend.transport())
    env.pipeline.gaps._backend = env.pipeline.backend
    mocks = MockStack()
    mocks.crm.add_customer("ws_1", "c1", name="Alice Smith", company="Initech", email="alice@example.com", secret_note="do-not-expose")
    store = CheckpointStore.in_memory() if checkpointer == "memory" else CheckpointStore.from_settings(settings, env.db)
    pipe = build_agent_pipeline(settings, env.pipeline, backend=env.pipeline.backend, checkpoints=store, secrets=StaticSecretResolver(),
                                mock_stack=mocks, extra_tools=demo_tools("ws_1", lead_requires_approval=lead_requires_approval) + demo_tools("ws_2"))
    if ingest:
        ingest_text(env)
    return AgentEnv(env, pipe, backend, mocks, env.db, llm)


def gen(ae: AgentEnv, key: str, *, tenant: TenantContext | None = None) -> AgentSpecification:
    """Generate a spec for a canned requirement set through the real factory path."""
    req = AgentRequirements.model_validate({"support": SUPPORT_REQ, "order": ORDER_REQ, "lead": LEAD_REQ}[key])
    res = ae.pipeline.generate_agent(tenant or ae.tenant, req)
    assert res.status == "READY", (res.status, res.validation and [e.message for e in res.validation.errors], res.warnings)
    return res.spec


def publish(ae: AgentEnv, spec: AgentSpecification, tenant: TenantContext | None = None) -> dict:
    """Stands in for the backend's publication decision (LocalDevRuntime writes the backend-owned collections; dev/test only)."""
    from app.agentic.runtime.deployment_manager import LocalDevRuntime

    return LocalDevRuntime(ae.db, ae.pipeline.settings).publish_local(tenant or ae.tenant, spec)


def say(*texts: str) -> list[dict]:
    out: list[dict] = []
    for i, t in enumerate(texts):
        out.append({"role": "user" if i % 2 == 0 else "assistant", "content": t})
    return out


def types(res) -> list[str]:
    return [e["type"] for e in res.events]
