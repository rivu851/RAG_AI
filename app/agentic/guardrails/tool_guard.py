"""Tool guard: allowlist + approval hashing. Pure functions, no LLM involvement."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from app.schemas.agent import AgentSpecification, ToolDefinition
from app.utils.exceptions import TenantScopeError


def assert_tool_allowed(spec: AgentSpecification, tool_id: str, permitted: list[str] | None = None) -> None:
    if tool_id not in spec.toolIds:
        raise TenantScopeError(f"Tool '{tool_id}' is not in this agent's tool list")
    if permitted is not None and tool_id not in permitted:
        raise TenantScopeError(f"Tool '{tool_id}' is not permitted in this subgraph")


def action_hash(workspace_id: str, run_id: str, node_id: str, tool: ToolDefinition, args: dict[str, Any]) -> str:
    """Binds an approval to exactly this action: tenant, run, node, tool+operation and canonical arguments."""
    body = {"ws": workspace_id, "run": run_id, "node": node_id, "tool": tool.toolId, "op": tool.operation, "args": args}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def idempotency_key(run_id: str, node_id: str, action: str) -> str:
    return hashlib.sha256(f"{run_id}:{node_id}:{action}".encode()).hexdigest()[:48]
