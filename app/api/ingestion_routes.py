"""Ingestion routes - scaffolding only (business logic not implemented yet)."""

from fastapi import APIRouter

from app.dependencies.auth import InternalAuth
from app.schemas.common import NotImplementedResponse
from app.utils.exceptions import NotImplementedYetError

router = APIRouter(prefix="/ingestion", tags=["ingestion"], dependencies=[InternalAuth])


@router.get("/status", response_model=NotImplementedResponse, status_code=501)
async def status() -> NotImplementedResponse:
    raise NotImplementedYetError("Ingestion is not implemented yet")
