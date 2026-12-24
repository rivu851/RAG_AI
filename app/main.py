"""RAGBOT_AI — private AI microservice (FastAPI application factory)."""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import FastAPI, Request, Response

from app.api import agent_routes, health_routes, ingestion_routes, knowledge_routes, rag_routes
from app.config.database import MongoManager
from app.config.redis import RedisManager
from app.config.settings import Settings, get_settings
from app.services.storage_service import ObjectStorage
from app.utils.exceptions import register_exception_handlers
from app.utils.logging import configure_logging, request_id_ctx

logger = logging.getLogger(__name__)
REQUEST_ID_HEADER = "X-Request-Id"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.app_name, settings.app_env)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        mongo, redis = MongoManager(settings), RedisManager(settings)
        app.state.settings = settings
        app.state.mongo = mongo
        app.state.redis = redis
        app.state.storage = lru_cache(maxsize=1)(lambda: ObjectStorage(settings))
        logger.info("startup", extra={"env": settings.app_env})
        if settings.is_production:
            # Fail closed: do not serve traffic without our datastores.
            mongo.ping()
            redis.ping()
        try:
            yield
        finally:
            mongo.close()
            redis.close()
            logger.info("shutdown")

    docs = settings.docs_enabled
    app = FastAPI(
        title=settings.app_name,
        version=health_routes.VERSION,
        description="Private AI microservice for RAGBOT. Called only by RAGBOT_BE.",
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )
    # Also available before lifespan runs (e.g. TestClient without a context manager).
    app.state.settings = settings

    @app.middleware("http")
    async def request_context(request: Request, call_next: Callable[[Request], Awaitable[Response]]):
        rid = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        token = request_id_ctx.set(rid[:64])
        try:
            response = await call_next(request)
        finally:
            request_id_ctx.reset(token)
        response.headers[REQUEST_ID_HEADER] = rid[:64]
        return response

    register_exception_handlers(app)
    for module in (health_routes, rag_routes, agent_routes, ingestion_routes, knowledge_routes):
        app.include_router(module.router, include_in_schema=module is health_routes)  # legacy /<x>/status scaffolds stay hidden
    for module in (rag_routes, ingestion_routes, knowledge_routes, agent_routes):
        app.include_router(module.internal_router)
    app.include_router(agent_routes.tools_router)
    return app


app = create_app()
