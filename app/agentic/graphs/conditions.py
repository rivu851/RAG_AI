"""Restricted condition / path evaluation. No expression language, no attribute walking, no eval."""

from __future__ import annotations

from typing import Any

from app.agentic.graphs.state import last_user_message
from app.schemas.agent import Predicate, STATE_PATH, WorkflowCondition


def resolve_path(state: dict[str, Any], path: str) -> Any:
    if not STATE_PATH.match(path):
        raise ValueError(f"illegal state path: {path}")
    head, _, rest = path.partition(".")
    if path == "intent":
        return state.get("currentIntent")
    if path == "last_error":
        e = state.get("lastError")
        return e.get("code") if e else None
    if path == "step_count":
        return state.get("stepCount", 0)
    if path == "tool_call_count":
        return state.get("toolCallCount", 0)
    if path == "errors_count":
        return len(state.get("errors") or [])
    if path == "slots_missing_count":
        return len(state.get("slotsMissing") or [])
    if head == "approval":
        return (state.get("approval") or {}).get(rest)
    if head == "rag":
        return (state.get("rag") or {}).get(rest)
    if head == "guard":
        return (state.get("guard") or {}).get(rest)
    if head == "slots":
        return (state.get("slots") or {}).get(rest)
    if head == "vars":
        return (state.get("vars") or {}).get(rest)
    if head == "tool":
        node_id, _, fld = rest.rpartition(".")
        return ((state.get("toolResults") or {}).get(node_id) or {}).get(fld)
    if head == "input":
        return last_user_message(state) if rest == "message" else (state.get("vars") or {}).get(f"input_{rest}")
    return None


def _cmp(op: str, actual: Any, expected: Any) -> bool:
    try:
        if op == "eq":
            return actual == expected
        if op == "neq":
            return actual != expected
        if op == "in":
            return actual in expected
        if op == "not_in":
            return actual not in expected
        if op == "exists":
            return actual is not None
        if op == "not_exists":
            return actual is None
        if op == "truthy":
            return bool(actual)
        if op == "falsy":
            return not actual
        if op == "contains":
            return expected in actual if isinstance(actual, (str, list, tuple)) else False
        if actual is None or isinstance(actual, bool):
            return False
        if op == "gt":
            return actual > expected
        if op == "gte":
            return actual >= expected
        if op == "lt":
            return actual < expected
        if op == "lte":
            return actual <= expected
    except TypeError:
        return False
    return False


def eval_predicate(state: dict, p: Predicate) -> bool:
    return _cmp(p.op, resolve_path(state, p.field), p.value)


def eval_condition(state: dict, c: WorkflowCondition) -> bool:
    ok_all = all(eval_predicate(state, p) for p in c.all)
    ok_any = any(eval_predicate(state, p) for p in c.any) if c.any else True
    return ok_all and ok_any


def resolve_mapping_value(state: dict, ref: str) -> Any:
    """`const:<literal>` or a whitelisted state path."""
    if ref.startswith("const:"):
        return ref[6:]
    return resolve_path(state, ref)
