"""Step 8: compile a VALIDATED specification into an executable LangGraph (smoke build)."""

from __future__ import annotations

from dataclasses import dataclass

from app.agentic.factory.agent_validator import validate_spec
from app.agentic.graphs.graph_builder import compile_workflow
from app.agentic.runtime.context import RuntimeContext
from app.agentic.runtime.execution_limits import ExecutionLimits
from app.agentic.tools.tool_registry import ToolRegistry
from app.config.settings import Settings
from app.schemas.agent import AgentSpecification, AgentStatus, ValidationReport
from app.schemas.tenant import TenantContext
from app.utils.exceptions import BadRequestError


@dataclass
class BuildResult:
    status: AgentStatus
    specHash: str
    nodeCount: int
    edgeCount: int
    report: ValidationReport


def build_agent(spec: AgentSpecification, registry: ToolRegistry, tenant: TenantContext, settings: Settings) -> BuildResult:
    """Refuses unvalidated specs; compiles with trusted node implementations only (no eval/exec)."""
    report = validate_spec(spec, registry, tenant, settings)
    if not report.valid:
        raise BadRequestError("Specification failed validation and cannot be built", details={"errors": [e.model_dump() for e in report.errors][:20]})
    ctx = RuntimeContext(
        tenant=tenant, spec=spec, run_id="build-check", conversation_id="build", knowledge_version=0, settings=settings, llm=None, rag=None,
        executor=None, approvals=None, memory=None, limits=ExecutionLimits.from_policy(spec.policies, settings),
    )
    graph = compile_workflow(ctx)  # raises if LangGraph rejects the topology
    wf = spec.workflow
    return BuildResult(AgentStatus.BUILT, spec.canonical_hash(), len(wf.nodes), len(wf.edges), report)
