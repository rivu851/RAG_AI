"""Step 5: generate a typed workflow graph (JSON), never code.

`compose_workflow` is a deterministic composer: it assembles trusted node types from the requirements and the
tools selected from the authorized registry, using a small library of flow patterns (knowledge Q&A, slot
collection -> tool -> response, approval-gated actions, escalation). `generate_with_llm` lets a model propose a
WorkflowDefinition instead; the proposal is parsed into the same typed schema and must pass the validator, and
the caller falls back to the composer otherwise. The LLM can never introduce tools or node types that are not in
the schema/registry."""

from __future__ import annotations

import logging

from app.agentic.factory.tool_selector import ToolSelection
from app.agentic.llm_json import structured_complete
from app.config.llm_config import LLMProvider
from app.prompts import agent_prompts as P
from app.schemas.agent import (
    AgentRequirements, ApprovalGate, NodeType, Predicate, RetryPolicy, SlotSpec, ToolDefinition, WorkflowCondition,
    WorkflowDefinition, WorkflowEdge, WorkflowNode,
)

logger = logging.getLogger(__name__)
DENIED = ["denied", "expired", "revoked"]


def _cond(field: str, op: str, value=None) -> WorkflowCondition:
    return WorkflowCondition(all=[Predicate(field=field, op=op, value=value)])


class _B:
    def __init__(self) -> None:
        self.nodes: dict[str, WorkflowNode] = {}
        self.edges: list[WorkflowEdge] = []
        self.gates: list[ApprovalGate] = []

    def node(self, id_: str, type_: NodeType, **kw) -> str:
        self.nodes[id_] = WorkflowNode(id=id_, type=type_, **kw)
        return id_

    def edge(self, s: str, t: str, cond: WorkflowCondition | None = None, default: bool = False, label: str | None = None) -> None:
        self.edges.append(WorkflowEdge(source=s, target=t, condition=cond, default=default if cond is None and default else False, label=label))


def _tool_inputs(tool: ToolDefinition, slots: list[SlotSpec]) -> dict[str, str]:
    props = (tool.inputSchema or {}).get("properties", {})
    names = {s.name for s in slots}
    mapping: dict[str, str] = {}
    for p in props:
        if p in names:
            mapping[p] = f"slots.{p}"
        elif p in ("query", "message", "text"):
            mapping[p] = "input.message"
    return mapping


_TYPED = ("email", "phone", "order_id")
_FROM_MESSAGE = ("query", "message", "text")
DEFAULT_CONSENT = "May we store these details so our team can contact you? Please reply yes to consent."


def align_slots(req: AgentRequirements, sel: ToolSelection) -> AgentRequirements:
    """Make the collected slots match the selected tools' arguments. The analyser names fields freely
    ("customer_email") and may omit some; a tool only receives what its input schema asks for, by name."""
    req = req.model_copy(deep=True)
    tools = {t.toolId: t for t in sel.tools}
    for intent in (i for i in req.intents if i.kind == "action"):
        tool = tools.get(sel.capability_map.get(intent.capability or "") or "")
        if tool is None:
            continue
        schema = tool.inputSchema or {}
        props, required = schema.get("properties", {}), set(schema.get("required", []))
        for name, spec in props.items():
            mine = [s for s in req.inputRequirements if not s.forIntents or intent.name in s.forIntents]
            if name in _FROM_MESSAGE or any(s.name == name for s in mine):
                continue
            consent = spec.get("const") is True
            match = next((s for s in mine if s.name not in props and (
                s.name.endswith(f"_{name}") or (name in _TYPED and s.type == name) or (consent and s.consent))), None)
            if match is None:
                if name not in required:
                    continue
                label = name.replace("_", " ")
                match = SlotSpec(name=name, description=label, forIntents=[intent.name],
                                 question=DEFAULT_CONSENT if consent else f"Could you please provide your {label}?")
                req.inputRequirements.append(match)
            match.name = name
            match.required = name in required
            if consent:
                match.type, match.consent = "boolean", True
            elif name in _TYPED:
                match.type = name
    return req


def _result_template(node_id: str, tool: ToolDefinition) -> str:
    props = [p for p in (tool.outputSchema or {}).get("properties", {}) if p not in ("found", "verified", "dryRun", "created", "updated", "sent")]
    if tool.sideEffects:
        ref = next((p for p in props if p.lower().endswith("id")), None)
        return "Done - your request was completed." + (f" Reference: {{tool.{node_id}.{ref}}}." if ref else "")
    parts = "; ".join(f"{p}: {{tool.{node_id}.{p}}}" for p in props[:5])
    return f"Here is what I found - {parts}." if parts else "Here is the information you asked for."


def compose_workflow(req: AgentRequirements, sel: ToolSelection, *, needs_knowledge: bool) -> tuple[WorkflowDefinition, list[str]]:
    b = _B()
    notes: list[str] = []
    tools = {t.toolId: t for t in sel.tools}
    b.node("validate_input", NodeType.INPUT_VALIDATION, description="Validate and screen the user's message")
    b.node("end_blocked", NodeType.TERMINAL, terminalStatus="COMPLETED", description="Input rejected")
    b.node("finalize", NodeType.OUTPUT_VALIDATION, description="Sanitize the final response")
    b.node("end_ok", NodeType.TERMINAL, terminalStatus="COMPLETED")
    b.node("handle_error", NodeType.ERROR_HANDLER, description="Safe fallback for unrecoverable errors")
    b.node("end_failed", NodeType.TERMINAL, terminalStatus="FAILED")
    b.edge("finalize", "end_ok", default=True)
    b.edge("handle_error", "end_failed", default=True)
    b.edge("validate_input", "end_blocked", _cond("guard.blocked", "eq", True))

    escalate_msg = "I'm passing this to a member of our team who will follow up with you."
    b.node("escalate", NodeType.HUMAN_ESCALATION, config={"reason": "unresolved", "message": escalate_msg}, description="Hand over to a human")
    b.edge("escalate", "finalize", default=True)

    knowledge_entry: str | None = None
    if needs_knowledge:
        b.node("retrieve_knowledge", NodeType.RAG, config={"mode": "answer"}, description="Grounded answer with citations")
        b.node("escalate_unanswered", NodeType.HUMAN_ESCALATION, config={"reason": "knowledge_gap", "message": escalate_msg}, description="Unanswered knowledge question")
        b.edge("retrieve_knowledge", "finalize", _cond("rag.sufficient", "eq", True))
        b.edge("retrieve_knowledge", "escalate_unanswered", default=True)
        b.edge("escalate_unanswered", "finalize", default=True)
        knowledge_entry = "retrieve_knowledge"
    default_entry = knowledge_entry or "escalate"

    intents = req.intents
    if not intents:
        b.edge("validate_input", default_entry, default=True)
    else:
        b.node("classify_intent", NodeType.INTENT_CLASSIFIER, description="Classify the user's intent")
        b.edge("validate_input", "classify_intent", default=True)
        know = [i.name for i in intents if i.kind == "knowledge"]
        if know and knowledge_entry:
            b.edge("classify_intent", knowledge_entry, _cond("intent", "in", know))
        for i in intents:
            if i.kind == "escalate":
                b.edge("classify_intent", "escalate", _cond("intent", "eq", i.name))
            elif i.kind == "action":
                entry = _action_flow(b, req, sel, tools, i.name, i.capability, needs_knowledge, notes)
                b.edge("classify_intent", entry, _cond("intent", "eq", i.name))
        b.edge("classify_intent", default_entry, default=True)  # "other" and anything unmatched

    if not any(e.target == "escalate" for e in b.edges):  # unused pattern: do not emit unreachable nodes
        b.nodes.pop("escalate", None)
        b.edges = [e for e in b.edges if e.source != "escalate"]
    wf = WorkflowDefinition(
        entryPoint="validate_input", nodes=list(b.nodes.values()), edges=b.edges, approvalGates=b.gates, fallbackNode="handle_error",
        terminationConditions=["A terminal node is reached", "An execution limit is hit", "The run is cancelled"],
    )
    return wf, notes


def _action_flow(b: _B, req: AgentRequirements, sel: ToolSelection, tools: dict, intent: str, capability: str | None, needs_knowledge: bool, notes: list[str]) -> str:
    tool_id = sel.capability_map.get(capability or "")
    tool = tools.get(tool_id or "")
    if tool is None:
        notes.append(f"intent '{intent}': no authorized tool for capability '{capability}' - routed to human escalation")
        return "escalate"
    slots = [s for s in req.inputRequirements if not s.forIntents or intent in s.forIntents]
    needed = {p for p in (tool.inputSchema or {}).get("required", [])}
    slots = [s for s in slots if s.name in needed or s.consent or s.name in (tool.inputSchema or {}).get("properties", {})]
    entry = None
    prev = None
    nxt = f"call_{capability}"
    if slots:
        cid = f"collect_{intent}"
        b.node(cid, NodeType.SLOT_COLLECTION, config={"slots": [s.name for s in slots], **({"consentText": req.leadConsentText} if req.leadConsentText and any(s.consent for s in slots) else {})},
               description="Collect and validate required details")
        b.edge(cid, "finalize", _cond("slots_missing_count", "gt", 0), label="ask the user for the missing detail")
        b.edge(cid, nxt, default=True)
        entry = cid
    retry = RetryPolicy(maxAttempts=2 if (tool.supportsIdempotencyKey or not tool.sideEffects) else 1)
    b.node(nxt, NodeType.TOOL, toolId=tool.toolId, inputMapping=_tool_inputs(tool, slots), retry=retry, timeoutSeconds=min(tool.timeoutSeconds, 60), description=tool.description[:200])
    entry = entry or nxt
    gated = tool.requiresApproval or (req.approvalRequired is True and tool.sideEffects)
    if gated:
        b.gates.append(ApprovalGate(forNode=nxt, reason=f"Approval required to run {tool.name}"))
    out_props = (tool.outputSchema or {}).get("properties", {})
    reply = f"reply_{capability}"
    b.node(reply, NodeType.RESPONSE, config={"source": "template", "template": _result_template(nxt, tool)})
    b.edge(reply, "finalize", default=True)
    if gated:
        b.node(f"denied_{capability}", NodeType.RESPONSE, config={"source": "template", "template": "This action wasn't approved, so I haven't done anything. A team member can follow up if needed."})
        b.edge(f"denied_{capability}", "finalize", default=True)
        b.edge(nxt, f"denied_{capability}", WorkflowCondition(any=[Predicate(field="approval.status", op="in", value=DENIED)]))
    if "found" in out_props:
        b.node(f"notfound_{capability}", NodeType.RESPONSE, config={"source": "template", "template": "I couldn't find a matching record for the details provided."})
        b.edge(f"notfound_{capability}", "finalize", default=True)
        b.edge(nxt, f"notfound_{capability}", _cond(f"tool.{nxt}.found", "eq", False))
    if "verified" in out_props:
        b.node(f"unverified_{capability}", NodeType.RESPONSE, config={"source": "template", "template": "I couldn't verify those details against our records, so I can't share that information."})
        b.edge(f"unverified_{capability}", "finalize", default=True)
        b.edge(nxt, f"unverified_{capability}", _cond(f"tool.{nxt}.verified", "eq", False))
    if needs_knowledge and not tool.sideEffects:
        pol = f"policy_{capability}"
        b.node(pol, NodeType.RAG, config={"mode": "retrieve_only", "outputVar": "policy_text", "topK": 3}, description="Retrieve relevant business policies (read-only)")
        b.edge(nxt, pol, default=True)
        b.node(reply, NodeType.RESPONSE, config={"source": "llm", "instruction": f"Report the result of '{tool.name}' to the customer and mention only policies that are relevant."})
        b.edge(pol, reply, default=True)
    else:
        b.edge(nxt, reply, default=True)
    return entry


def generate_with_llm(llm: LLMProvider, req: AgentRequirements, sel: ToolSelection, *, usage: dict | None = None) -> WorkflowDefinition | None:
    """Optional model-proposed graph. Returns None when the proposal cannot even be parsed into the typed schema."""
    catalog = [{"toolId": t.toolId, "operation": t.operation, "requiresApproval": t.requiresApproval} for t in sel.tools]
    prompt = (f"Node types: {[t.value for t in NodeType]}\nTools you may reference: {catalog}\n"
              f"Intents: {[i.name for i in req.intents]}\nRequirements: {req.model_dump_json()}")
    try:
        return structured_complete(llm, WorkflowDefinition, prompt, system=P.WORKFLOW_SYSTEM, max_output_tokens=4000, usage_sink=usage)
    except Exception:
        logger.info("llm_workflow_unparseable")
        return None
