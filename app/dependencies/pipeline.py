"""FastAPI dependencies that expose the RAG pipeline and job service.

Tests (and future composition roots) can pre-set `app.state.pipeline`; otherwise it is
built lazily from Settings on first use so the API still boots when e.g. MONGODB_URI is
unset in development (health endpoints keep working)."""

from __future__ import annotations

import asyncio
import threading
from typing import Annotated

from fastapi import Depends, Request

from app.rag.rag_pipeline import RagPipeline
from app.schemas.rag import TenantBody
from app.schemas.tenant import TenantContext
from app.services.ingestion_jobs import IngestionJobService
from app.services.pipeline_factory import build_pipeline
from app.utils.exceptions import TenantScopeError

_lock = threading.Lock()


def get_pipeline(request: Request) -> RagPipeline:
    state = request.app.state
    if getattr(state, "pipeline", None) is None:
        with _lock:
            if getattr(state, "pipeline", None) is None:
                state.pipeline = build_pipeline(state.settings, mongo=state.mongo)
    return state.pipeline


def _celery_dispatch(job_id: str, tenant: dict) -> None:
    from app.workers.ingestion_tasks import dispatch_job  # lazy: importing it builds the Celery app

    dispatch_job(job_id, tenant)


def get_job_service(request: Request, pipeline: Annotated[RagPipeline, Depends(get_pipeline)]) -> IngestionJobService:
    dispatcher = getattr(request.app.state, "job_dispatcher", None) or _celery_dispatch
    return IngestionJobService(pipeline.db, pipeline, request.app.state.settings, dispatcher)


def ensure_tenant_matches(body: TenantBody, tenant: TenantContext) -> None:
    """Body-supplied ids are optional, but must equal the authenticated headers."""
    pairs = (
        ("workspaceId", body.workspaceId, tenant.workspace_id),
        ("assistantId", body.assistantId, tenant.assistant_id),
        ("knowledgeBaseId", body.knowledgeBaseId, tenant.knowledge_base_id),
    )
    for name, supplied, authenticated in pairs:
        if supplied is not None and supplied != authenticated:
            raise TenantScopeError(f"{name} in the body does not match the authenticated tenant context")


async def run_blocking(fn, *args, **kwargs):
    """Run CPU/IO-blocking pipeline work off the event loop."""
    return await asyncio.to_thread(fn, *args, **kwargs)
