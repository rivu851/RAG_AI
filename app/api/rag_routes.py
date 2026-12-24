"""RAG routes - scaffolding only (business logic not implemented yet)."""

from fastapi import APIRouter

from app.dependencies.auth import InternalAuth
from app.schemas.common import NotImplementedResponse
from app.utils.exceptions import NotImplementedYetError

router = APIRouter(prefix="/rag", tags=["rag"], dependencies=[InternalAuth])


@router.get("/status", response_model=NotImplementedResponse, status_code=501)
async def status() -> NotImplementedResponse:
    raise NotImplementedYetError("RAG is not implemented yet")


# ---------------------------------------------------------------------------
# Canonical internal API
# ---------------------------------------------------------------------------
import json
import logging
import time
from typing import Annotated

from fastapi import Depends
from fastapi.responses import StreamingResponse
from starlette.concurrency import iterate_in_threadpool

from app.dependencies.auth import CurrentTenant
from app.dependencies.pipeline import ensure_tenant_matches, get_pipeline, run_blocking
from app.rag.rag_pipeline import QueryOptions, RagPipeline
from app.schemas.rag import RagQueryRequest, RagQueryResponse, RetrieveRequest, RetrieveResponse
from app.utils.exceptions import AppError

logger = logging.getLogger(__name__)
internal_router = APIRouter(prefix="/internal/rag", tags=["rag"], dependencies=[InternalAuth])
Pipeline = Annotated[RagPipeline, Depends(get_pipeline)]


def _opts(req) -> QueryOptions:
    return QueryOptions(top_k=req.topK, mode=req.mode, min_score=req.minScore)


@internal_router.post("/query", response_model=RagQueryResponse, summary="Grounded answer with citations")
async def rag_query(req: RagQueryRequest, tenant: CurrentTenant, pipeline: Pipeline) -> RagQueryResponse:
    ensure_tenant_matches(req, tenant)
    return await run_blocking(pipeline.query, tenant, req.question, req.history, _opts(req))


@internal_router.post("/retrieve", response_model=RetrieveResponse, summary="Retrieve evidence passages without generation")
async def rag_retrieve(req: RetrieveRequest, tenant: CurrentTenant, pipeline: Pipeline) -> RetrieveResponse:
    ensure_tenant_matches(req, tenant)
    t0 = time.perf_counter()
    result, _vec, _t = await run_blocking(pipeline.retrieve, tenant, req.query, _opts(req))
    a = result.assessment
    from app.schemas.rag import EvidenceOut

    return RetrieveResponse(
        passages=pipeline.to_passages(result.chunks),
        evidence=EvidenceOut(sufficient=a.sufficient, bestScore=a.best_score, threshold=a.threshold, retrieved=a.retrieved, used=a.used, reason=a.reason),
        mode=result.mode, knowledgeVersion=result.knowledge_version, latencyMs=round((time.perf_counter() - t0) * 1000, 2),
    )


def _sse(event: dict) -> bytes:
    return f"event: {event['event']}\ndata: {json.dumps(event['data'], default=str)}\n\n".encode()


@internal_router.post(
    "/query/stream",
    summary="Streaming answer (Server-Sent Events)",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}, "description": "Events: `meta`, `token`*, `final` (authoritative, validated citations) or `error`."}},
)
async def rag_query_stream(req: RagQueryRequest, tenant: CurrentTenant, pipeline: Pipeline) -> StreamingResponse:
    ensure_tenant_matches(req, tenant)
    # Retrieval happens before the response starts so failures return proper HTTP status codes.
    prepared = await run_blocking(pipeline.prepare_query, tenant, req.question, req.history, _opts(req))

    async def events():
        try:
            async for ev in iterate_in_threadpool(pipeline.stream_prepared(prepared)):
                yield _sse(ev)
        except AppError as exc:
            yield _sse({"event": "error", "data": {"code": exc.code, "message": exc.message}})
        except Exception:
            logger.exception("stream_failed")
            yield _sse({"event": "error", "data": {"code": "internal_error", "message": "Internal server error"}})

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
