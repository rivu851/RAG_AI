"""Trusted node implementations. Workflows only select and configure these; no workflow-provided code runs.

Each factory returns `fn(state) -> partial state update`. Errors raised as AppError are converted into
`lastError` by the compiler's wrapper so the graph can route to fallback paths."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from app.agentic.graphs.conditions import resolve_mapping_value, resolve_path
from app.agentic.graphs.nodes.catalog import render_template
from app.agentic.graphs.state import last_user_message
from app.agentic.guardrails.input_guard import check_input, fence_untrusted
from app.agentic.guardrails.output_guard import sanitize_response
from app.agentic.guardrails.tool_guard import action_hash
from app.agentic.llm_json import StructuredOutputError, extract_json
from app.agentic.runtime.context import RuntimeContext
from app.agentic.tools.tool_executor import ApprovalMissing, ToolRequest
from app.prompts import agent_prompts as P
from app.schemas.agent import ApprovalStatus, NodeType, SlotSpec, WorkflowNode
from app.utils.exceptions import AppError, ConfigurationError, ProviderError, ToolError
from app.utils.redaction import redact

NodeFn = Callable[[dict], dict]
_EMAIL = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_PHONE = re.compile(r"^\+?[0-9][0-9\s\-().]{6,18}[0-9]$")
_ORDER = re.compile(r"^[A-Za-z0-9\-]{4,30}$")
_AFFIRM = re.compile(r"\b(yes|yep|yeah|agree|agreed|consent|i consent|i agree|ok|okay|sure|go ahead|please do|that'?s fine)\b", re.I)


def _usage(res_usage: dict | None) -> dict:
    return {k: int(v) for k, v in (res_usage or {}).items()}


def _llm(ctx: RuntimeContext):
    if ctx.llm is None:
        raise ConfigurationError("An LLM provider is not configured for this runtime")
    return ctx.llm


def _convo(state: dict, limit: int = 8) -> str:
    msgs = (state.get("messages") or [])[-limit:]
    return "\n".join(f"{m['role']}: {m['content'][:1000]}" for m in msgs)


def _llm_json(ctx: RuntimeContext, system: str, prompt: str, max_tokens: int = 400) -> tuple[Any, dict]:
    res = _llm(ctx).complete(prompt, system=system, temperature=0.0, max_output_tokens=max_tokens)
    try:
        return extract_json(res.text), _usage(res.usage)
    except (json.JSONDecodeError, ValueError) as exc:
        raise StructuredOutputError("Model returned invalid JSON") from exc


# ---------------------------------------------------------------- nodes
def input_validation(ctx: RuntimeContext, node: WorkflowNode) -> NodeFn:
    def run(state):
        g = check_input(last_user_message(state))
        update: dict = {"guard": {"flagged": g.flagged, "blocked": g.blocked}}
        if g.blocked:
            update["response"] = "I couldn't process that message. Please send a shorter, non-empty question."
        if g.flagged:
            ctx.emit("input_flagged", nodeId=node.id, reasons=g.reasons)
        return update

    return run


def intent_classifier(ctx: RuntimeContext, node: WorkflowNode) -> NodeFn:
    def run(state):
        names = [i.name for i in ctx.spec.intents]
        if not names:
            return {"currentIntent": "other"}
        desc = "\n".join(f"- {i.name}: {i.description} (examples: {'; '.join(i.examples[:3])})" for i in ctx.spec.intents)
        data, usage = _llm_json(ctx, P.INTENT_SYSTEM, f"Allowed intents:\n{desc}\n- other: anything else\n\n{fence_untrusted('conversation', _convo(state))}", 120)
        intent = str(data.get("intent", "other")) if isinstance(data, dict) else "other"
        conf = data.get("confidence", 1.0) if isinstance(data, dict) else 0.0
        if intent not in names or not isinstance(conf, (int, float)) or conf < float(node.config.get("minConfidence", 0.0)):
            intent = "other"
        return {"currentIntent": intent, "usage": usage}

    return run


def _validate_slot(slot: SlotSpec, raw: Any, user_text: str) -> Any | None:
    """Code (not the LLM) decides validity. Free-text values must literally appear in the user's messages."""
    if raw is None or raw == "":
        return None
    if slot.type == "boolean":
        if not isinstance(raw, bool):
            return None
        if slot.consent:
            return True if raw and _AFFIRM.search(user_text) else None
        return raw
    text = str(raw).strip()
    if not text or text.lower() not in user_text.lower():
        return None  # grounded extraction only: never accept values the user did not write
    if slot.pattern and not re.fullmatch(slot.pattern, text):
        return None
    if slot.type == "email":
        return text.lower() if _EMAIL.match(text) else None
    if slot.type == "phone":
        return text if _PHONE.match(text) else None
    if slot.type == "order_id":
        return text if _ORDER.match(text) else None
    if slot.type == "integer":
        return int(text) if re.fullmatch(r"-?\d{1,12}", text) else None
    if slot.type == "enum":
        match = next((e for e in (slot.enum or []) if e.lower() == text.lower()), None)
        return match
    return text[:300]


def slot_collection(ctx: RuntimeContext, node: WorkflowNode) -> NodeFn:
    wanted = node.config.get("slots") or [s.name for s in ctx.spec.slots]
    slots = [s for s in ctx.spec.slots if s.name in wanted]

    def run(state):
        user_text = "\n".join(m["content"] for m in state.get("messages", []) if m["role"] == "user")
        fields = "\n".join(f"- {s.name} ({s.type}{', consent' if s.consent else ''}): {s.description}" for s in slots)
        data, usage = _llm_json(ctx, P.SLOT_SYSTEM, f"Fields:\n{fields}\n\n{fence_untrusted('user_messages', user_text)}", 300)
        values = data.get("values", {}) if isinstance(data, dict) else {}
        found = dict(state.get("slots") or {})
        for s in slots:
            v = _validate_slot(s, values.get(s.name), user_text)
            if v is not None:
                found[s.name] = v
        missing = [s for s in slots if s.required and found.get(s.name) in (None, "", False)]
        update: dict = {"slots": found, "slotsMissing": [s.name for s in missing], "usage": usage, "needsInput": bool(missing)}
        if missing:
            first = missing[0]
            if first.consent and node.config.get("consentText"):
                question = str(node.config["consentText"])
            else:
                question = first.question or f"Could you please provide your {first.description or first.name.replace('_', ' ')}?"
            update["response"] = question
        return update

    return run


def llm_reasoning(ctx: RuntimeContext, node: WorkflowNode) -> NodeFn:
    def run(state):
        ctxt = json.dumps(redact({"slots": state.get("slots"), "tools": state.get("toolResults")}), default=str)[:3000]
        res = _llm(ctx).complete(f"Instruction: {node.config.get('instruction', 'Respond helpfully')}\n\n{fence_untrusted('context', ctxt)}\n{fence_untrusted('conversation', _convo(state))}", system=P.REASONING_SYSTEM, temperature=0.2, max_output_tokens=400)
        out = res.text.strip()[:2000]
        return {"vars": {str(node.config.get("outputVar", "reasoning")): out}, "usage": _usage(res.usage)}

    return run


def planner(ctx: RuntimeContext, node: WorkflowNode) -> NodeFn:
    options = [str(o) for o in node.config.get("options", [])]

    def run(state):
        data, usage = _llm_json(ctx, P.PLANNER_SYSTEM, f"Options: {options}\n{fence_untrusted('conversation', _convo(state))}", 100)
        choice = str(data.get("choice", "")) if isinstance(data, dict) else ""
        if choice not in options:
            choice = options[0] if options else ""
        return {"vars": {str(node.config.get("outputVar", "plan_choice")): choice}, "usage": usage}

    return run


def router(ctx, node) -> NodeFn:
    return lambda state: {}


def memory_retrieval(ctx: RuntimeContext, node: WorkflowNode) -> NodeFn:
    def run(state):
        view = ctx.memory.window(state.get("messages") or [])
        update: dict = {"vars": {"memory_summary": view.summary or ""}}
        if view.usage:
            update["usage"] = _usage(view.usage)
        return update

    return run


def state_update(ctx, node: WorkflowNode) -> NodeFn:
    def run(state):
        out = {}
        for dest, ref in (node.config.get("set") or {}).items():
            out[dest.split(".", 1)[1]] = resolve_mapping_value(state, ref)
        return {"vars": out}

    return run


def rag(ctx: RuntimeContext, node: WorkflowNode) -> NodeFn:
    cfg = node.config

    def run(state):
        question = render_template(cfg["queryTemplate"], state) if cfg.get("queryTemplate") else last_user_message(state)
        kw = dict(top_k=cfg.get("topK") or (ctx.spec.knowledge.topK if ctx.spec.knowledge else None), mode=cfg.get("retrievalMode") or (ctx.spec.knowledge.mode if ctx.spec.knowledge else None),
                  knowledge_version=ctx.knowledge_version)
        if cfg.get("mode") == "retrieve_only":
            r = ctx.rag.retrieve_only(ctx.tenant, question, **kw)
            text = "\n\n".join(p["text"][:600] for p in r.passages[:4])
            ctx.emit("retrieval_completed", nodeId=node.id, passages=len(r.passages), sufficient=r.sufficient, knowledgeVersion=r.knowledge_version)
            return {"rag": {"status": r.status, "sufficient": r.sufficient, "best_score": r.best_score, "gap_detected": False},
                    "retrievedContext": [{"chunkId": p["chunkId"], "title": p.get("title"), "text": p["text"][:600]} for p in r.passages[:6]],
                    "vars": {str(cfg.get("outputVar", "policy_text")): text}}
        r = ctx.rag.answer(ctx.tenant, question, state.get("messages") or [], record_gaps=not ctx.sandbox, **kw)
        ctx.emit("retrieval_completed", nodeId=node.id, status=r.status, sufficient=r.sufficient, citations=len(r.citations), knowledgeVersion=r.knowledge_version, gapDetected=r.gap_detected)
        update: dict = {"rag": {"status": r.status, "sufficient": r.status == "answered", "best_score": r.best_score, "gap_detected": r.gap_detected},
                        "citations": r.citations, "usage": _usage(r.usage)}
        if r.status == "answered":
            update["response"] = r.answer
            update["vars"] = {"rag_confidence": (r.confidence or {}).get("score")}
        return update

    return run


def _build_args(ctx_state: dict, mapping: dict[str, str]) -> dict[str, Any]:
    args = {}
    for name, ref in mapping.items():
        v = resolve_mapping_value(ctx_state, ref)
        if v is not None:
            args[name] = v
    return args


def _apply_outputs(node: WorkflowNode, output: dict) -> dict:
    out = {}
    for dest, src in node.outputMapping.items():
        cur: Any = output
        for part in src.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        out[dest.split(".", 1)[1]] = cur
    return out


def tool(ctx: RuntimeContext, node: WorkflowNode) -> NodeFn:
    def run(state):
        ctx.limits.before_tool_call(state)
        args = _build_args(state, node.inputMapping)
        req = ToolRequest(ctx.tenant, ctx.spec, ctx.run_id, node.id, node.toolId or "", args, "", sandbox=ctx.sandbox, permitted=ctx.permitted_tools)
        tool_def = ctx.executor.authorize(req)  # allowlist, workspace registry, scopes, argument schema
        req.action_hash = action_hash(ctx.tenant.workspace_id, ctx.run_id, node.id, tool_def, args)
        update: dict = {}
        if ctx.executor.needs_approval(tool_def, ctx.spec, node.id):
            gate = next((g for g in ctx.spec.workflow.approvalGates if g.forNode == node.id), None)
            verdict = ctx.approvals.gate(
                ctx, node_id=node.id, tool_id=tool_def.toolId, action_hash=req.action_hash,
                summary={"tool": tool_def.name, "operation": tool_def.operation, "arguments": redact(args)},
                ttl=gate.ttlSeconds if gate else None, reason=gate.reason if gate else "Sensitive action requires approval",
            )
            update["approval"] = {"status": verdict.status.value.lower(), "decision": verdict.status.value.lower(), "approvalId": verdict.approval_id}
            update["pendingApproval"] = None
            if not verdict.approved:
                ctx.emit("approval_resolved", nodeId=node.id, status=verdict.status.value, reason=verdict.reason)
                update["lastError"] = {"code": f"approval_{verdict.status.value.lower()}", "message": verdict.reason or "not approved", "node": node.id, "retryable": False}
                update["errors"] = [update["lastError"]]
                return update
            ctx.emit("approval_resolved", nodeId=node.id, status="APPROVED", reviewedBy=verdict.reviewed_by)
            ctx.executor.authorize(req)  # permissions / integration availability are re-checked after approval
            req.approval_id = verdict.approval_id
        ctx.emit("tool_started", nodeId=node.id, toolId=tool_def.toolId, operation=tool_def.operation)
        resp = ctx.executor.execute(req)
        ctx.emit("tool_completed", nodeId=node.id, toolId=tool_def.toolId, replayed=resp.replayed, dryRun=resp.dry_run, attempts=resp.attempts, resultFields=sorted(str(k) for k in resp.output)[:30])  # field NAMES only: values (customer data) never go into events/traces
        update.update({"toolResults": {node.id: resp.output}, "toolCallCount": state.get("toolCallCount", 0) + 1, "vars": _apply_outputs(node, resp.output)})
        return update

    return run


def human_approval(ctx: RuntimeContext, node: WorkflowNode) -> NodeFn:
    def run(state):
        args = _build_args(state, node.inputMapping)
        pseudo = type("T", (), {"toolId": "workflow_gate", "operation": node.id})()
        ah = action_hash(ctx.tenant.workspace_id, ctx.run_id, node.id, pseudo, args)  # type: ignore[arg-type]
        verdict = ctx.approvals.gate(ctx, node_id=node.id, tool_id="workflow_gate", action_hash=ah, summary={"action": node.config.get("action", node.id), "arguments": redact(args)},
                                      ttl=node.config.get("ttlSeconds"), reason=str(node.config.get("reason", "Approval required")))
        upd: dict = {"approval": {"status": verdict.status.value.lower(), "decision": verdict.status.value.lower(), "approvalId": verdict.approval_id}, "pendingApproval": None}
        if not verdict.approved:
            err = {"code": f"approval_{verdict.status.value.lower()}", "message": verdict.reason or "not approved", "node": node.id, "retryable": False}
            upd.update({"lastError": err, "errors": [err]})
        return upd

    return run


def output_validation(ctx: RuntimeContext, node: WorkflowNode) -> NodeFn:
    def run(state):
        text, problems = sanitize_response(state.get("response") or "", ctx.secrets_to_redact)
        if "empty_response" in problems:
            raise AppError("Empty response")
        if problems:
            ctx.emit("output_sanitized", nodeId=node.id, problems=problems)
        return {"response": text[: int(node.config.get("maxChars", 4000))]}

    return run


def response(ctx: RuntimeContext, node: WorkflowNode) -> NodeFn:
    cfg = node.config

    def run(state):
        src = cfg.get("source", "template")
        if src == "rag":
            if not state.get("response"):
                raise AppError("No grounded answer available")
            return {}
        if src == "template":
            return {"response": render_template(str(cfg.get("template", "")), state), "needsInput": False}
        facts = json.dumps(redact({"slots": state.get("slots"), "tools": state.get("toolResults"), "policy": (state.get("vars") or {}).get("policy_text", "")[:1500]}), default=str)
        res = _llm(ctx).complete(f"Instruction: {cfg.get('instruction', 'Reply to the customer.')}\n<facts>\n{facts}\n</facts>\n{fence_untrusted('conversation', _convo(state, 4))}", system=P.RESPONSE_SYSTEM, temperature=0.2, max_output_tokens=ctx.spec.modelConfig.maxOutputTokens)
        return {"response": res.text.strip(), "usage": _usage(res.usage)}

    return run


def human_escalation(ctx: RuntimeContext, node: WorkflowNode) -> NodeFn:
    def run(state):
        reason = str(node.config.get("reason", "unresolved"))
        event = {"agentRunId": ctx.run_id, "conversationId": ctx.conversation_id, "reason": reason, "intent": state.get("currentIntent"),
                 "question": last_user_message(state)[:500]}
        notified = False
        if ctx.backend is not None and not ctx.sandbox:
            try:
                ctx.backend.post_escalation(ctx.tenant, event)
                notified = True
            except Exception:  # escalation delivery failure must be visible but must not crash the run
                ctx.emit("escalation_delivery_failed", nodeId=node.id)
        ctx.emit("escalated", nodeId=node.id, reason=reason, notified=notified)
        msg = str(node.config.get("message", "I'm passing this to a member of our team who will follow up with you."))
        return {"escalated": True, "response": render_template(msg, state)}

    return run


def error_handler(ctx: RuntimeContext, node: WorkflowNode) -> NodeFn:
    def run(state):
        # Never leak internals: user text is configured, the error code stays in state/traces.
        msg = str(node.config.get("message", "Sorry, I couldn't complete that request right now. Please try again later."))
        return {"response": render_template(msg, state), "lastError": None}

    return run


def terminal(ctx: RuntimeContext, node: WorkflowNode) -> NodeFn:
    def run(state):
        status = node.terminalStatus or "COMPLETED"
        return {"executionStatus": status, "terminalStatus": status}

    return run


FACTORIES: dict[NodeType, Callable[[RuntimeContext, WorkflowNode], NodeFn]] = {
    NodeType.INPUT_VALIDATION: input_validation, NodeType.INTENT_CLASSIFIER: intent_classifier, NodeType.SLOT_COLLECTION: slot_collection,
    NodeType.LLM_REASONING: llm_reasoning, NodeType.PLANNER: planner, NodeType.ROUTER: router, NodeType.RAG: rag, NodeType.TOOL: tool,
    NodeType.MEMORY_RETRIEVAL: memory_retrieval, NodeType.STATE_UPDATE: state_update, NodeType.HUMAN_APPROVAL: human_approval,
    NodeType.OUTPUT_VALIDATION: output_validation, NodeType.RESPONSE: response, NodeType.HUMAN_ESCALATION: human_escalation,
    NodeType.ERROR_HANDLER: error_handler, NodeType.TERMINAL: terminal,
}
