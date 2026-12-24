"""Runtime permission checks that never depend on LLM output."""

from __future__ import annotations

from app.schemas.agent import AgentSpecification, ToolDefinition
from app.schemas.tenant import TenantContext
from app.utils.exceptions import EntitlementError, TenantScopeError


def assert_spec_ownership(spec: AgentSpecification, tenant: TenantContext) -> None:
    if spec.workspaceId != tenant.workspace_id or spec.assistantId != tenant.assistant_id:
        raise TenantScopeError("Agent specification does not belong to this workspace/assistant")
    if spec.knowledge and spec.knowledge.knowledgeBaseId != tenant.knowledge_base_id:
        raise TenantScopeError("Agent specification is bound to a different knowledge base")


def assert_entitled(entitlements: dict) -> None:
    if not (entitlements.get("enabled", True) and entitlements.get("serviceMode") == "AGENTIC_RAG"):
        raise EntitlementError("This workspace is not entitled to AGENTIC_RAG")


def assert_scopes(tool: ToolDefinition, granted: list[str]) -> None:
    missing = [s for s in tool.requiredScopes if s not in granted]
    if missing:
        raise TenantScopeError(f"Agent has not been granted required scopes for {tool.toolId}: {', '.join(missing)}")
