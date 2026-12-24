"""Client for AI -> RAGBOT_BE calls. Contract is mocked locally until the backend exists.

Contract (all requests carry X-Internal-Service-Token and the tenant headers):
  GET  /internal/ai/knowledge-bases/{kbId}/active-version  -> {"activeVersion": int}
  POST /internal/ai/jobs/{jobId}/status                    -> {"ok": true}
  POST /internal/ai/knowledge-gaps                         -> {"ok": true}
  POST /internal/ai/knowledge-published                    -> {"ok": true}
"""

from __future__ import annotations

import httpx

from app.config.settings import Settings
from app.dependencies.auth import TOKEN_HEADER
from app.schemas.tenant import TenantContext


def tenant_headers(tenant: TenantContext) -> dict[str, str]:
    return {
        "X-Workspace-Id": tenant.workspace_id,
        "X-Assistant-Id": tenant.assistant_id,
        "X-Knowledge-Base-Id": tenant.knowledge_base_id,
    }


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

    def get_active_knowledge_version(self, tenant: TenantContext) -> int:
        resp = self._client.get(
            f"/internal/ai/knowledge-bases/{tenant.knowledge_base_id}/active-version", headers=tenant_headers(tenant)
        )
        resp.raise_for_status()
        return int(resp.json()["activeVersion"])

    def post_knowledge_gap(self, tenant: TenantContext, event: dict) -> dict:
        resp = self._client.post("/internal/ai/knowledge-gaps", json=event, headers=tenant_headers(tenant))
        resp.raise_for_status()
        return resp.json()

    def post_knowledge_published(self, tenant: TenantContext, event: dict) -> dict:
        resp = self._client.post("/internal/ai/knowledge-published", json=event, headers=tenant_headers(tenant))
        resp.raise_for_status()
        return resp.json()

    def close(self) -> None:
        self._client.close()
