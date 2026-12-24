"""Knowledge routes - scaffolding only (business logic not implemented yet)."""

from fastapi import APIRouter

from app.dependencies.auth import InternalAuth
from app.schemas.common import NotImplementedResponse
from app.utils.exceptions import NotImplementedYetError

router = APIRouter(prefix="/knowledge", tags=["knowledge"], dependencies=[InternalAuth])


@router.get("/status", response_model=NotImplementedResponse, status_code=501)
async def status() -> NotImplementedResponse:
    raise NotImplementedYetError("Knowledge is not implemented yet")


# ---------------------------------------------------------------------------
# Canonical internal API
# ---------------------------------------------------------------------------
from typing import Annotated

from fastapi import Depends, Path, Response

from app.dependencies.auth import CurrentTenant
from app.dependencies.pipeline import ensure_tenant_matches, get_job_service, get_pipeline, run_blocking
from app.rag.rag_pipeline import RagPipeline
from app.schemas.rag import IndexApprovedRequest, IndexApprovedResponse, IngestionJobResponse, ReindexRequest
from app.services.ingestion_jobs import IngestionJobService

internal_router = APIRouter(prefix="/internal/knowledge", tags=["knowledge"], dependencies=[InternalAuth])


@internal_router.post("/index-approved", response_model=IndexApprovedResponse, summary="Index, replace or revoke a human-approved answer")
async def index_approved(req: IndexApprovedRequest, tenant: CurrentTenant, pipeline: Annotated[RagPipeline, Depends(get_pipeline)]) -> IndexApprovedResponse:
    ensure_tenant_matches(req, tenant)
    out = await run_blocking(pipeline.index_approved_qa, tenant, req.qa)
    return IndexApprovedResponse(
        action=out.action, sourceId=out.source_id,
        knowledgeVersion=out.result.knowledge_version if out.result else None, gapResolved=out.gap_resolved,
    )


@internal_router.post("/reindex", response_model=IngestionJobResponse, status_code=202, summary="Re-index a source (re-embed or re-fetch)")
async def reindex(req: ReindexRequest, tenant: CurrentTenant, jobs: Annotated[IngestionJobService, Depends(get_job_service)], response: Response) -> IngestionJobResponse:
    ensure_tenant_matches(req, tenant)
    job, replay = await run_blocking(jobs.submit_reindex, tenant, req)
    if replay:
        response.status_code = 200
    return jobs.to_response(tenant, job, replay)


@internal_router.delete("/sources/{sourceId}", summary="Delete a source and its indexed content")
async def delete_source(sourceId: Annotated[str, Path(pattern=r"^[0-9a-fA-F]{24}$")], tenant: CurrentTenant, pipeline: Annotated[RagPipeline, Depends(get_pipeline)]) -> dict:
    removed = await run_blocking(pipeline.delete_source, tenant, sourceId)
    return {"deleted": True, "removedChunks": removed}
