"""Typed LangGraph state. Nodes return partial updates; reducers merge list/dict channels."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def merge_dict(left: dict | None, right: dict | None) -> dict:
    out = dict(left or {})
    out.update(right or {})
    return out


class AgentState(TypedDict, total=False):
    # identity (pinned for the lifetime of a run)
    workspaceId: str
    assistantId: str
    knowledgeBaseId: str
    conversationId: str
    agentRunId: str
    agentSpecId: str
    agentVersion: int
    knowledgeVersion: int
    # conversation window (history owned by the backend; passed in per run)
    messages: Annotated[list[dict], operator.add]
    # routing / progress
    currentIntent: str | None
    currentNode: str | None
    executionStatus: str  # RUNNING | COMPLETED | FAILED | APPROVAL_REQUIRED | CANCELLED
    stepCount: int
    toolCallCount: int
    nodeVisits: Annotated[dict, merge_dict]
    # data
    retrievedContext: list[dict]
    toolResults: Annotated[dict, merge_dict]
    slots: Annotated[dict, merge_dict]
    slotsMissing: list[str]
    vars: Annotated[dict, merge_dict]
    rag: dict
    guard: dict
    approval: dict
    pendingApproval: dict | None
    response: str | None
    citations: list[dict]
    needsInput: bool
    escalated: bool
    usage: Annotated[dict, merge_dict]
    errors: Annotated[list[dict], operator.add]
    lastError: dict | None
    terminalStatus: str | None


def last_user_message(state: dict[str, Any]) -> str:
    for m in reversed(state.get("messages") or []):
        if m.get("role") == "user":
            return str(m.get("content", ""))
    return ""
