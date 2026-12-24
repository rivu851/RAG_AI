"""Compile a validated AgentSpecification into an executable LangGraph StateGraph.

Only trusted node implementations (graphs/nodes/impl.py) are instantiated; the spec contributes node ids,
types, declarative config, edges and restricted conditions. No eval/exec, no generated code."""

from __future__ import annotations

import logging
from typing import Any

import jsonschema
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph

from app.agentic.graphs.conditions import eval_condition
from app.agentic.graphs.nodes import impl
from app.agentic.graphs.state import AgentState
from app.agentic.runtime.context import RunCancelled, RuntimeContext
from app.schemas.agent import NodeType, SubgraphDefinition, WorkflowEdge, WorkflowNode
from app.utils.exceptions import AppError, LimitExceededError

logger = logging.getLogger(__name__)
FAIL_NODE = "__fail__"


def _error_update(exc: Exception, node: WorkflowNode) -> dict[str, Any]:
    if isinstance(exc, AppError):
        code, msg, retryable = exc.code, exc.message if hasattr(exc, "message") else str(exc), getattr(exc, "retryable", False)
    else:
        code, msg, retryable = "internal_error", "Unexpected error", False
    err = {"code": code, "message": str(msg)[:300], "node": node.id, "retryable": retryable}
    return {"lastError": err, "errors": [err]}


def _wrap(ctx: RuntimeContext, node: WorkflowNode, fn):
    def run(state: dict) -> dict:
        ctx.check_cancel()
        visits = (state.get("nodeVisits") or {}).get(node.id, 0) + 1
        ctx.limits.before_node(state, node.id, node.maxVisits, visits)
        ctx.emit("node_started", nodeId=node.id, nodeType=node.type.value)
        try:
            update = fn(state) or {}
        except (GraphBubbleUp, RunCancelled, LimitExceededError):
            raise
        except Exception as exc:  # converted to routable state, never leaks internals
            if not isinstance(exc, AppError):
                logger.exception("node_failed", extra={"node": node.id})
            update = _error_update(exc, node)
            ctx.emit("node_failed", nodeId=node.id, code=update["lastError"]["code"])
        update = dict(update)
        update.setdefault("lastError", None)
        usage = update.get("usage")
        if usage:  # token accounting is cumulative, merged by reducer: keep totals coherent
            usage.setdefault("totalTokens", usage.get("promptTokens", 0) + usage.get("completionTokens", 0))
            prev = state.get("usage") or {}
            update["usage"] = {k: prev.get(k, 0) + v for k, v in usage.items()}
        update["stepCount"] = update.get("stepCount", state.get("stepCount", 0)) + 1
        update["currentNode"] = node.id
        update["nodeVisits"] = {node.id: visits}
        return update

    return run


def _router(node: WorkflowNode, edges: list[WorkflowEdge], fallback: str | None, error_types_stop: bool):
    conditional = [e for e in edges if e.condition is not None]
    plain = [e for e in edges if e.condition is None]
    default = next((e for e in plain if e.default), None) or (plain[0] if len(plain) == 1 and not conditional else None)

    def route(state: dict) -> str:
        for e in conditional:  # explicit author intent wins, including routes on errors/denials
            if eval_condition(state, e.condition):  # type: ignore[arg-type]
                return e.target
        if state.get("lastError"):
            target = node.onError or fallback
            if target and target != node.id and not error_types_stop:
                return target
            return FAIL_NODE
        return default.target if default else FAIL_NODE

    return route


def _fail_node(ctx: RuntimeContext):
    def run(state: dict) -> dict:
        err = state.get("lastError") or {"code": "workflow_failed"}
        return {"executionStatus": "FAILED", "terminalStatus": "FAILED", "response": state.get("response") or "Sorry, I couldn't complete that request.",
                "errors": [] if state.get("lastError") else [err], "currentNode": FAIL_NODE}

    return run


def build_state_graph(
    ctx: RuntimeContext, *, nodes: list[WorkflowNode], edges: list[WorkflowEdge], entry: str, fallback: str | None,
    subgraphs: dict[str, SubgraphDefinition] | None = None,
) -> StateGraph:
    g = StateGraph(AgentState)
    by_id = {n.id: n for n in nodes}
    for n in nodes:
        if n.type == NodeType.SUBGRAPH:
            fn = _subgraph_node(ctx, n, (subgraphs or {})[n.subgraphId or ""])
        else:
            fn = impl.FACTORIES[n.type](ctx, n)
        g.add_node(n.id, _wrap(ctx, n, fn))
    g.add_node(FAIL_NODE, _fail_node(ctx))
    g.add_edge(START, entry)
    g.add_edge(FAIL_NODE, END)
    for n in nodes:
        out = [e for e in edges if e.source == n.id]
        if n.type == NodeType.TERMINAL:
            g.add_edge(n.id, END)
            continue
        stop = n.type == NodeType.ERROR_HANDLER or n.id == fallback
        targets = {e.target for e in out} | {FAIL_NODE}
        if n.onError:
            targets.add(n.onError)
        if fallback:
            targets.add(fallback)
        g.add_conditional_edges(n.id, _router(n, out, fallback, stop), {t: t for t in targets})
    return g


def _subgraph_node(ctx: RuntimeContext, node: WorkflowNode, sub: SubgraphDefinition):
    def run(state: dict) -> dict:
        inputs = {k: impl.resolve_mapping_value(state, ref) for k, ref in node.inputMapping.items()}
        try:
            jsonschema.validate(inputs, sub.inputSchema or {"type": "object"})
        except jsonschema.ValidationError as exc:
            raise AppError(f"Subgraph input invalid: {exc.message[:120]}") from exc
        base_steps = state.get("stepCount", 0)
        child_limits = ctx.limits.child(max_steps_abs=base_steps + sub.maxSteps, timeout_seconds=sub.timeoutSeconds)
        from dataclasses import replace

        sub_ctx = replace(ctx, limits=child_limits, permitted_tools=list(sub.permittedToolIds))
        graph = build_state_graph(sub_ctx, nodes=sub.nodes, edges=sub.edges, entry=sub.entryPoint, fallback=None).compile()
        init = {k: v for k, v in state.items() if k in ("workspaceId", "assistantId", "knowledgeBaseId", "conversationId", "agentRunId", "messages", "slots", "stepCount", "toolCallCount", "usage", "knowledgeVersion")}
        init.update({"vars": inputs, "executionStatus": "RUNNING", "nodeVisits": {}})
        result = graph.invoke(init, {"recursion_limit": sub.maxSteps * 3 + 10})
        if result.get("executionStatus") == "FAILED" or result.get("lastError"):
            raise AppError(f"Subgraph '{sub.id}' failed")
        wanted = set((sub.outputSchema or {}).get("properties", {}).keys())
        outputs = {k: v for k, v in (result.get("vars") or {}).items() if not wanted or k in wanted}
        try:
            jsonschema.validate(outputs, sub.outputSchema or {"type": "object"})
        except jsonschema.ValidationError as exc:
            raise AppError(f"Subgraph output invalid: {exc.message[:120]}") from exc
        update: dict[str, Any] = {"vars": outputs, "toolCallCount": result.get("toolCallCount", state.get("toolCallCount", 0)),
                                  "stepCount": result.get("stepCount", base_steps), "toolResults": result.get("toolResults") or {}}
        if result.get("usage"):
            update["usage"] = {k: v - (state.get("usage") or {}).get(k, 0) for k, v in result["usage"].items()}
        if result.get("response"):
            update["response"] = result["response"]
        return update

    return run


def compile_workflow(ctx: RuntimeContext, checkpointer=None):
    wf = ctx.spec.workflow
    graph = build_state_graph(
        ctx, nodes=wf.nodes, edges=wf.edges, entry=wf.entryPoint, fallback=wf.fallbackNode,
        subgraphs={s.id: s for s in wf.subgraphs},
    )
    return graph.compile(checkpointer=checkpointer)
