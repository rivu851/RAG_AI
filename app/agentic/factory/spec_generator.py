"""Step 6: wrap the workflow into a complete AgentSpecification (DRAFT)."""

from __future__ import annotations

from app.agentic.factory.tool_selector import ToolSelection
from app.config.settings import Settings
from app.schemas.agent import (
    AgentRequirements, AgentSpecification, AgentStatus, DeploymentConfig, ExecutionPolicy, IntentSpec, KnowledgeConfig,
    MemoryConfig, ModelConfig, SlotSpec, WorkflowDefinition,
)
from app.schemas.tenant import TenantContext


def generate_spec(
    tenant: TenantContext, req: AgentRequirements, workflow: WorkflowDefinition, sel: ToolSelection, settings: Settings,
    *, version: int = 1, needs_knowledge: bool = True, model: str | None = None,
) -> AgentSpecification:
    scopes = sorted({s for t in sel.tools for s in t.requiredScopes})  # PROPOSED grants; the backend authorizes them at publication
    n_nodes = len(workflow.nodes)
    policies = ExecutionPolicy(
        maxSteps=min(max(15, n_nodes * 2), settings.agent_max_steps_ceiling),
        maxToolCalls=min(max(8, sum(1 for n in workflow.nodes if n.toolId) * 2), settings.agent_max_tool_calls_ceiling),
        timeoutSeconds=min(120, settings.agent_timeout_ceiling_seconds),
        maxTokens=min(20000, settings.agent_max_tokens_ceiling),
        grantedScopes=scopes,
    )
    hosts = sorted({str(t.config["baseUrl"]).split("//", 1)[-1].split("/", 1)[0] for t in sel.tools if t.adapterType == "rest_api" and t.config.get("baseUrl")})
    return AgentSpecification(
        workspaceId=tenant.workspace_id, assistantId=tenant.assistant_id, version=version,
        name=(req.agentName or "Agent")[:100], description=req.purpose[:500], status=AgentStatus.DRAFT, requirements=req, workflow=workflow,
        knowledge=KnowledgeConfig(knowledgeBaseId=tenant.knowledge_base_id) if needs_knowledge else None,
        toolIds=sorted(t.toolId for t in sel.tools), modelConfig=ModelConfig(model=model),
        memoryConfig=MemoryConfig(), policies=policies, deployment=DeploymentConfig(egressAllowlist=hosts),
        intents=[IntentSpec.model_validate(i.model_dump()) for i in req.intents],
        slots=[SlotSpec.model_validate(s.model_dump()) for s in req.inputRequirements],
    )
