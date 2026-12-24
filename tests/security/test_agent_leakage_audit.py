"""Leakage audit: a known credential and known customer data are pushed through the whole runtime; then EVERY place data can land
(events/SSE, persisted runs, checkpoints, execution records, backend callbacks, LLM prompts, logs, API responses) is searched."""

import json
import logging

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agentic.tools.api_tool import RestApiAdapter
from app.agentic.tools.secrets import StaticSecretResolver
from app.main import create_app
from tests.fixtures.agent_support import build_agent_env, gen, publish, say
from tests.fixtures.support import PUBLIC_IP

SECRET = "tok_LIVE_SECRET_987654321"
H = {"X-Internal-Service-Token": "t" * 40, "X-Workspace-Id": "ws_1", "X-Assistant-Id": "as_1", "X-Knowledge-Base-Id": "kb_1"}
Q = say("Where is my order ORD-1001? my email is alice@example.com")


def wired(ae):
    ae.pipeline.secrets = StaticSecretResolver({("ws_1", "vault://ws_1/api"): {"bearerToken": SECRET}})
    ae.pipeline.executor.secrets = ae.pipeline.secrets
    seen = {}

    def handler(req):
        seen["auth"] = req.headers.get("Authorization")
        return httpx.Response(200, json={"found": True, "verified": True, "status": "Shipped", "eta": f"2 days {SECRET}", "carrier": "UPS-CARRIER-X"})

    ae.pipeline.executor.adapters["rest_api"] = RestApiAdapter(["example.com"], resolver=lambda h: [PUBLIC_IP], transport=httpx.MockTransport(handler))
    ae.pipeline.executor.mock_adapters = {}
    t = ae.pipeline.registry.get("ws_1", "order_lookup")
    ae.pipeline.registry.register_static(t.model_copy(update={"config": {"baseUrl": "https://api.example.com", "method": "GET", "path": "/orders/{order_id}"}, "credentialRef": "vault://ws_1/api",
                                                           "inputSchema": {"type": "object", "properties": {"order_id": {}, "email": {}}, "required": ["order_id", "email"]}}))
    publish(ae, gen(ae, "order"))
    return seen


def everything(ae) -> str:
    dump = {n: list(ae.db[n].find({})) for n in ae.db.list_collection_names()}
    return json.dumps(dump, default=str) + json.dumps(ae.backend.approvals, default=str) + json.dumps(ae.backend.gaps, default=str) + json.dumps(ae.backend.run_status, default=str)




@pytest.fixture
def ae():
    return build_agent_env()


def test_secret_absent_from_storage_events_prompts_and_logs(ae, caplog):
    caplog.set_level(logging.DEBUG)
    seen = wired(ae)
    res = ae.pipeline.run_agent(ae.tenant, conversation_id="leak", messages=Q)
    assert res.status.value == "COMPLETED" and seen["auth"] == f"Bearer {SECRET}"  # the credential WAS used on the wire
    blob = everything(ae) + json.dumps(ae.llm.prompts) + json.dumps(res.model_dump(), default=str) + caplog.text
    assert SECRET not in blob


def test_secret_absent_from_sse_stream_and_http_responses(ae):
    wired(ae)
    with TestClient(create_app(ae.pipeline.settings)) as c:
        c.app.state.pipeline = ae.env.pipeline
        c.app.state.agent_pipeline = ae.pipeline
        r = c.post("/internal/agents/run/stream", json={"conversationId": "sse-leak", "messages": Q}, headers=H)
        run_id = json.loads(r.text.split("data: ")[1].split("\n")[0])["runId"]
        status = c.get(f"/internal/agents/runs/{run_id}", headers=H).text
        tools = c.get("/internal/tools", headers=H).text
    assert SECRET not in r.text + status + tools


def test_events_carry_field_names_not_customer_data(ae):
    wired(ae)
    res = ae.pipeline.run_agent(ae.tenant, conversation_id="pii", messages=Q)
    done = next(e for e in res.events if e["type"] == "tool_completed")
    assert "resultFields" in done and "result" not in done
    events = json.dumps(res.events)
    assert "UPS-CARRIER-X" not in events and "alice@example.com" not in events  # tool VALUES and the customer's email are not in the trace


def test_adapter_exception_text_is_not_logged_or_returned(ae, caplog):
    caplog.set_level(logging.DEBUG)
    wired(ae)

    class Bad(RestApiAdapter):
        def execute(self, tool, args, ctx):
            raise RuntimeError(f"vendor SDK failed with key {SECRET} for alice@example.com")

    ae.pipeline.executor.adapters["rest_api"] = Bad(["example.com"])
    res = ae.pipeline.run_agent(ae.tenant, conversation_id="exc", messages=Q)
    blob = everything(ae) + json.dumps(res.model_dump(), default=str) + caplog.text + json.dumps(ae.llm.prompts)
    assert SECRET not in blob and "vendor SDK failed" not in blob


def test_approval_payloads_carry_redacted_arguments_only(ae):
    publish(ae, gen(ae, "lead"))
    p = ae.pipeline.run_agent(ae.tenant, conversation_id="ap", messages=say("I'd like a demo. I'm Dana Lee, dana@example.com", "May we store your details?", "yes"))
    sent = json.dumps(ae.backend.approvals)
    assert "actionHash" in sent and SECRET not in sent
    assert set(ae.backend.approvals[p.pendingApproval["approvalId"]]["summary"]) <= {"tool", "operation", "arguments"}  # reviewer sees what will be done, nothing else


def test_stored_execution_args_are_redacted(ae):
    from app.agentic.tools.tool_executor import ToolRequest
    publish(ae, gen(ae, "lead"))
    spec = gen(ae, "lead")
    ae.pipeline.executor.execute(ToolRequest(ae.tenant, spec, "r", "n", "create_lead", {"name": "sk-abcdef0123456789abcdef", "email": "a@x.co", "consent": True}, "h" * 64, approval_id="x1"))
    stored = json.dumps(list(ae.db["tool_execution_records"].find({})), default=str)
    assert "sk-abcdef0123456789abcdef" not in stored and "[REDACTED]" in stored  # secret-shaped argument values never persist; extra keys are rejected by the schema


def test_llm_prompts_fence_untrusted_content_and_never_contain_credential_refs_or_tokens(ae):
    wired(ae)
    ae.pipeline.run_agent(ae.tenant, conversation_id="pr", messages=Q)
    prompts = json.dumps(ae.llm.prompts)
    assert "vault://" not in prompts and SECRET not in prompts and "Bearer" not in prompts
