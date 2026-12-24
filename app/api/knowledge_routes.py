"""Knowledge routes - scaffolding only (business logic not implemented yet)."""

from fastapi import APIRouter

from app.dependencies.auth import InternalAuth
from app.schemas.common import NotImplementedResponse
from app.utils.exceptions import NotImplementedYetError

router = APIRouter(prefix="/knowledge", tags=["knowledge"], dependencies=[InternalAuth])


@router.get("/status", response_model=NotImplementedResponse, status_code=501)
async def status() -> NotImplementedResponse:
    raise NotImplementedYetError("Knowledge is not implemented yet")
