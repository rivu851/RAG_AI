"""Client for AI -> RAGBOT_BE callbacks (e.g. job status). Contract is mocked for now."""

from __future__ import annotations

import httpx

from app.config.settings import Settings
from app.dependencies.auth import TOKEN_HEADER


class BackendClient:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        headers = {}
        if settings.internal_service_token:
            headers[TOKEN_HEADER] = settings.internal_service_token.get_secret_value()
        self._client = httpx.Client(
            base_url=settings.backend_base_url, headers=headers, timeout=10.0, transport=transport
        )

    def post_job_status(self, job_id: str, status: str, detail: str | None = None) -> dict:
        resp = self._client.post(
            f"/internal/ai/jobs/{job_id}/status", json={"status": status, "detail": detail}
        )
        resp.raise_for_status()
        return resp.json()

    def close(self) -> None:
        self._client.close()
