"""Domain exceptions and centralised FastAPI exception handlers.

Every error leaves the service in one envelope:
{"error": {"code": ..., "message": ..., "requestId": ..., "details": ...}}
Internal details are never leaked for unhandled exceptions.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config.settings import ConfigurationError
from app.utils.logging import request_id_ctx

logger = logging.getLogger(__name__)


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str | None = None, *, details: Any = None) -> None:
        super().__init__(message or self.code)
        self.message = message or self.code
        self.details = details


class AuthenticationError(AppError):
    status_code, code = 401, "unauthenticated"


class ForbiddenError(AppError):
    status_code, code = 403, "forbidden"


class NotFoundError(AppError):
    status_code, code = 404, "not_found"


class TenantScopeError(AppError):
    status_code, code = 400, "tenant_scope_violation"


class ServiceUnavailableError(AppError):
    status_code, code = 503, "service_unavailable"


class NotImplementedYetError(AppError):
    status_code, code = 501, "not_implemented"


def _envelope(status: int, code: str, message: str, details: Any = None, headers: dict | None = None):
    body = {"error": {"code": code, "message": message, "requestId": request_id_ctx.get()}}
    if details is not None:
        body["error"]["details"] = details
    return JSONResponse(status_code=status, content=body, headers=headers)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError):
        if exc.status_code >= 500 and exc.status_code != 501:
            logger.error("app_error", extra={"code": exc.code}, exc_info=exc)
        return _envelope(exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        details = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return _envelope(422, "validation_error", "Request validation failed", details)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException):
        return _envelope(exc.status_code, "http_error", str(exc.detail), headers=getattr(exc, "headers", None))

    @app.exception_handler(ConfigurationError)
    async def _not_configured(_: Request, exc: ConfigurationError):
        logger.error("not_configured", extra={"error": str(exc)})
        return _envelope(503, "service_not_configured", "A required capability is not configured")

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        logger.error("unhandled_exception", exc_info=exc)
        return _envelope(500, "internal_error", "Internal server error")


class UnsafeUrlError(AppError):
    """URL rejected by SSRF / allowlist / robots policy (permanent, not retried)."""

    status_code, code = 400, "unsafe_url"


class InvalidContentError(AppError):
    """Uploaded/fetched content failed validation (permanent, not retried)."""

    status_code, code = 422, "invalid_content"


class ProviderError(AppError):
    """Upstream LLM/embedding provider failed: an operational error, not a knowledge gap."""

    status_code, code = 502, "provider_error"


class ConflictError(AppError):
    status_code, code = 409, "conflict"


class BadRequestError(AppError):
    status_code, code = 400, "bad_request"


class EntitlementError(AppError):
    status_code, code = 403, "entitlement_required"


class LimitExceededError(AppError):
    """An execution limit (steps, tool calls, tokens, time, concurrency) was hit."""

    status_code, code = 429, "limit_exceeded"


class ToolError(AppError):
    status_code, code = 502, "tool_error"

    def __init__(self, message: str | None = None, *, retryable: bool = False, details=None) -> None:
        super().__init__(message, details=details)
        self.retryable = retryable
