"""Public health probes (no auth: used by orchestrators; expose no tenant data)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.schemas.common import DependencyStatus, HealthResponse, LiveResponse, ReadyResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/health", tags=["health"])

VERSION = "0.1.0"


@router.get("", response_model=HealthResponse, summary="Service info")
async def health(request: Request) -> HealthResponse:
    s = request.app.state.settings
    return HealthResponse(service=s.app_name, environment=s.app_env, version=VERSION)


@router.get("/live", response_model=LiveResponse, summary="Liveness probe")
async def live() -> LiveResponse:
    return LiveResponse()


async def _check(name: str, configured: bool, fn: Callable[[], None]) -> tuple[str, DependencyStatus]:
    if not configured:
        return name, DependencyStatus(status="not_configured")
    try:
        await asyncio.wait_for(asyncio.to_thread(fn), timeout=6)
        return name, DependencyStatus(status="ok")
    except Exception as exc:  # noqa: BLE001 - report, never raise from a probe
        logger.warning("readiness_check_failed", extra={"dependency": name, "error": type(exc).__name__})
        return name, DependencyStatus(status="error", detail=type(exc).__name__)


@router.get(
    "/ready",
    response_model=ReadyResponse,
    responses={503: {"model": ReadyResponse}},
    summary="Readiness probe (MongoDB, Redis, object storage)",
)
async def ready(request: Request):
    state = request.app.state
    s = state.settings
    results = await asyncio.gather(
        _check("mongodb", state.mongo.configured, state.mongo.ping),
        _check("redis", True, state.redis.ping),
        _check("object_storage", s.s3_configured, lambda: state.storage().ping()),
    )
    deps = dict(results)
    errors = [n for n, d in deps.items() if d.status == "error"]
    # Unconfigured deps are tolerated only outside strict envs (config validation
    # already guarantees they are set in staging/production).
    body = ReadyResponse(status="not_ready" if errors else "ready", dependencies=deps)
    return JSONResponse(status_code=503 if errors else 200, content=body.model_dump())
