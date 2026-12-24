"""Agent routes - scaffolding only (business logic not implemented yet)."""

from fastapi import APIRouter

from app.dependencies.auth import InternalAuth
from app.schemas.common import NotImplementedResponse
from app.utils.exceptions import NotImplementedYetError

router = APIRouter(prefix="/agent", tags=["agent"], dependencies=[InternalAuth])


@router.get("/status", response_model=NotImplementedResponse, status_code=501)
async def status() -> NotImplementedResponse:
    raise NotImplementedYetError("Agent is not implemented yet")


# ---------------------------------------------------------------------------
# Canonical internal API (Phase 3: AGENTIC_RAG)
# ---------------------------------------------------------------------------
import json
import logging
from typing import Annotated

from fastapi import Depends, Path, Query
from fastapi.responses import StreamingResponse
from starlette.concurrency import iterate_in_threadpool

from app.agentic.agent_pipeline import AgentPipeline, AnalysisResult, GenerateResult, RunResult, TestReport
from app.agentic.tools.tool_registry import InvalidToolPayload, ToolRegistry
from app.dependencies.agents import get_agent_pipeline
from app.dependencies.auth import CurrentTenant
from app.dependencies.pipeline import ensure_tenant_matches, run_blocking
from app.schemas.agent import ToolDefinition
from app.schemas.agent_api import (
    AnalyzeRequest, ClarifyRequest, GenerateRequest, ResumeRequest, RunRequest, SpecRequest, TestRequest, ToolValidateRequest, ValidateResponse,
)
from app.utils.exceptions import AppError, BadRequestError

logger = logging.getLogger(__name__)
internal_router = APIRouter(prefix="/internal/agents", tags=["agents"], dependencies=[InternalAuth])
tools_router = APIRouter(prefix="/internal/tools", tags=["tools"], dependencies=[InternalAuth])
Pipe = Annotated[AgentPipeline, Depends(get_agent_pipeline)]
RunId = Annotated[str, Path(pattern=r"^[0-9a-fA-F]{24}$")]


def _sse(event: dict) -> str:
    return f"event: {event.get('type', 'message')}\ndata: {json.dumps(event, default=str)}\n\n"


# ---- factory ----------------------------------------------------------------
@internal_router.post("/analyze", response_model=AnalysisResult, summary="Natural-language requirements -> structured requirements (+ clarification questions)")
async def analyze(req: AnalyzeRequest, tenant: CurrentTenant, pipe: Pipe) -> AnalysisResult:
    ensure_tenant_matches(req, tenant)
    return await run_blocking(pipe.analyze_requirements, tenant, req.description)


@internal_router.post("/clarify", response_model=AnalysisResult, summary="Apply clarification answers; returns more questions or READY")
async def clarify(req: ClarifyRequest, tenant: CurrentTenant, pipe: Pipe) -> AnalysisResult:
    ensure_tenant_matches(req, tenant)
    return await run_blocking(pipe.analyze_requirements, tenant, "", prior=req.requirements, answers=req.answers, round_no=req.round)


@internal_router.post("/generate", response_model=GenerateResult, summary="Resolve knowledge + tools, generate workflow and a DRAFT/VALIDATED specification")
async def generate(req: GenerateRequest, tenant: CurrentTenant, pipe: Pipe) -> GenerateResult:
    ensure_tenant_matches(req, tenant)
    return await run_blocking(pipe.generate_agent, tenant, req.requirements, version=req.version, workflow=req.workflow, use_llm_workflow=req.useLlmWorkflow, clarification_round=req.round)


@internal_router.post("/validate", response_model=ValidateResponse, summary="Validate a specification (structure, tools, tenancy, limits, approvals)")
async def validate(req: SpecRequest, tenant: CurrentTenant, pipe: Pipe) -> ValidateResponse:
    ensure_tenant_matches(req, tenant)
    spec, report = await run_blocking(pipe.validate_agent, tenant, req.spec)
    return ValidateResponse(spec=spec, validation=report.model_dump())


@internal_router.post("/build", response_model=dict, summary="Compile a validated specification (smoke build)")
async def build(req: SpecRequest, tenant: CurrentTenant, pipe: Pipe) -> dict:
    ensure_tenant_matches(req, tenant)
    spec, res = await run_blocking(pipe.build_agent, tenant, req.spec)
    return {"status": spec.status.value, "specHash": res.specHash, "nodes": res.nodeCount, "edges": res.edgeCount, "validation": res.report.model_dump()}


@internal_router.post("/test", response_model=TestReport, summary="Sandbox test run (mock/dry-run tools; never real side effects)")
async def test(req: TestRequest, tenant: CurrentTenant, pipe: Pipe) -> TestReport:
    ensure_tenant_matches(req, tenant)
    return await run_blocking(pipe.test_agent, tenant, req.spec, req.cases)


@internal_router.post("/prepare-deployment", response_model=dict, summary="Deployment configuration for a TESTED specification (does not deploy)")
async def prepare_deployment(req: SpecRequest, tenant: CurrentTenant, pipe: Pipe) -> dict:
    ensure_tenant_matches(req, tenant)
    return await run_blocking(pipe.prepare_deployment, tenant, req.spec)


# ---- runtime ----------------------------------------------------------------
@internal_router.post("/run", response_model=RunResult, summary="Run the ACTIVE published agent for this assistant")
async def run(req: RunRequest, tenant: CurrentTenant, pipe: Pipe) -> RunResult:
    ensure_tenant_matches(req, tenant)
    return await run_blocking(pipe.run_agent, tenant, conversation_id=req.conversationId, messages=[m.model_dump() for m in req.messages], version=req.version, requested_by=req.requestedBy)


def _stream_response(events) -> StreamingResponse:
    async def gen():
        try:
            async for ev in iterate_in_threadpool(events):
                yield _sse(ev)
        except AppError as exc:
            yield _sse({"type": "run_failed", "code": exc.code, "message": exc.message})
        except Exception:
            logger.exception("agent_stream_failed")
            yield _sse({"type": "run_failed", "code": "internal_error", "message": "Internal server error"})

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@internal_router.post(
    "/run/stream", summary="Run with Server-Sent Events", response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}, "description": "run_started, node_started, retrieval_completed, tool_started, tool_completed, approval_required, response_delta, run_completed | run_failed | run_cancelled. Reconnect: GET /runs/{runId}?afterSeq=n"}},
)
async def run_stream(req: RunRequest, tenant: CurrentTenant, pipe: Pipe) -> StreamingResponse:
    ensure_tenant_matches(req, tenant)
    await run_blocking(pipe.require_entitlement, tenant)  # fail with a proper HTTP status before streaming starts
    return _stream_response(pipe.stream_agent(tenant, conversation_id=req.conversationId, messages=[m.model_dump() for m in req.messages], version=req.version, requested_by=req.requestedBy))


@internal_router.get("/runs/{runId}", response_model=RunResult, summary="Run status (poll / recover after a dropped stream)")
async def get_run(runId: RunId, tenant: CurrentTenant, pipe: Pipe, afterSeq: Annotated[int, Query(ge=0)] = 0) -> RunResult:
    return await run_blocking(pipe.get_run_status, tenant, runId, afterSeq)


@internal_router.post("/runs/{runId}/resume", response_model=RunResult, summary="Resume after an approval decision (or recover a stale run)",
                      responses={200: {"content": {"text/event-stream": {}}, "description": "When `stream=true` the body is an SSE stream"}})
async def resume(runId: RunId, req: ResumeRequest, tenant: CurrentTenant, pipe: Pipe):
    ensure_tenant_matches(req, tenant)
    if not req.recover and not (req.approvalId and req.decision):
        raise BadRequestError("approvalId and decision are required to resume an approval")
    decision = {"approvalId": req.approvalId, "decision": req.decision, "reviewedBy": req.reviewedBy}
    if req.stream and not req.recover:
        return _stream_response(pipe.stream_resume(tenant, runId, decision))
    return await run_blocking(pipe.resume_agent, tenant, runId, decision, recover=req.recover)


@internal_router.post("/runs/{runId}/cancel", response_model=RunResult, summary="Cancel a run (revokes a pending approval)")
async def cancel(runId: RunId, tenant: CurrentTenant, pipe: Pipe) -> RunResult:
    return await run_blocking(pipe.cancel_agent, tenant, runId)


# ---- tools ------------------------------------------------------------------
@tools_router.get("", response_model=list[ToolDefinition], summary="Tools this workspace may use (platform + workspace-specific)")
async def list_tools(tenant: CurrentTenant, pipe: Pipe, includeDisabled: bool = False) -> list[ToolDefinition]:
    return await run_blocking(pipe.registry.list, tenant.workspace_id, include_disabled=includeDisabled)


@tools_router.post("/validate", response_model=dict, summary="Validate a tool definition (schemas, risk/approval consistency, REST config)")
async def validate_tool(req: ToolValidateRequest, tenant: CurrentTenant) -> dict:
    ensure_tenant_matches(req, tenant)
    problems = ToolRegistry.validate_definition(req.tool)
    if req.tool.workspaceId not in ("platform", tenant.workspace_id):
        problems.append("tool.workspaceId does not match the authenticated workspace")
    if req.sampleArguments is not None:
        try:
            ToolRegistry.validate_args(req.tool, req.sampleArguments)
        except InvalidToolPayload as exc:
            problems.append(exc.message)
    return {"valid": not problems, "problems": problems}
