from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class ErrorBody(BaseModel):
    code: str
    message: str
    requestId: str | None = None
    details: object | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class LiveResponse(BaseModel):
    status: Literal["alive"] = "alive"


class DependencyStatus(BaseModel):
    status: Literal["ok", "error", "not_configured"]
    detail: str | None = None


class ReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    dependencies: dict[str, DependencyStatus]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str
    environment: str
    version: str


class NotImplementedResponse(BaseModel):
    status: Literal["not_implemented"] = "not_implemented"
