"""Ingestion routes - scaffolding only (business logic not implemented yet)."""

from fastapi import APIRouter

from app.dependencies.auth import InternalAuth
from app.schemas.common import NotImplementedResponse
from app.utils.exceptions import NotImplementedYetError

router = APIRouter(prefix="/ingestion", tags=["ingestion"], dependencies=[InternalAuth])


@router.get("/status", response_model=NotImplementedResponse, status_code=501)
async def status() -> NotImplementedResponse:
    raise NotImplementedYetError("Ingestion is not implemented yet")


# ---------------------------------------------------------------------------
# Canonical internal API
# ---------------------------------------------------------------------------
from typing import Annotated

from fastapi import Depends, Response

from app.dependencies.auth import CurrentTenant
from app.dependencies.pipeline import ensure_tenant_matches, get_job_service, run_blocking
from app.schemas.rag import IngestionJobRequest, IngestionJobResponse
from app.services.ingestion_jobs import IngestionJobService

internal_router = APIRouter(prefix="/internal/ingestion", tags=["ingestion"], dependencies=[InternalAuth])
Jobs = Annotated[IngestionJobService, Depends(get_job_service)]


@internal_router.post("/jobs", response_model=IngestionJobResponse, status_code=202, summary="Submit an ingestion job (async via Celery)")
async def submit_job(req: IngestionJobRequest, tenant: CurrentTenant, jobs: Jobs, response: Response) -> IngestionJobResponse:
    ensure_tenant_matches(req, tenant)
    job, replay = await run_blocking(jobs.submit_ingest, tenant, req)
    if replay:
        response.status_code = 200  # idempotent replay of an earlier submission
    return jobs.to_response(tenant, job, replay)


@internal_router.get("/jobs/{jobId}", response_model=IngestionJobResponse, summary="Job status and progress")
async def job_status(jobId: str, tenant: CurrentTenant, jobs: Jobs) -> IngestionJobResponse:
    return await run_blocking(jobs.get, tenant, jobId)
