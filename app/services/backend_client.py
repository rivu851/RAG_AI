"""Client for AI -> RAGBOT_BE calls. Contract is mocked locally until the backend exists.

Contract (all requests carry X-Internal-Service-Token and the tenant headers):
  GET  /internal/ai/knowledge-bases/{kbId}/active-version  -> {"activeVersion": int}
  POST /internal/ai/jobs/{jobId}/status                    -> {"ok": true}
  POST /internal/ai/knowledge-gaps                         -> {"ok": true}
  POST /internal/ai/knowledge-published                    -> {"ok": true}
Phase 3 (agents):
  GET  /internal/ai/workspaces/{ws}/entitlements           -> {"serviceMode": "RAG_ONLY"|"AGENTIC_RAG", "enabled": bool}
  POST /internal/ai/approvals                              -> {"approvalId": str, "expiresAt": iso8601}
  GET  /internal/ai/approvals/{approvalId}                 -> {approvalId,status,actionHash,reviewedBy,expiresAt,agentRunId}
  POST /internal/ai/approvals/{approvalId}/revoke          -> {"ok": true}
  POST /internal/ai/escalations                            -> {"ok": true}
  POST /internal/ai/agent-runs/{runId}/status              -> {"ok": true}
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

    # ---- agents ---------------------------------------------------------
    def get_entitlements(self, tenant: TenantContext) -> dict:
        resp = self._client.get(f"/internal/ai/workspaces/{tenant.workspace_id}/entitlements", headers=tenant_headers(tenant))
        resp.raise_for_status()
        return resp.json()

    def create_approval(self, tenant: TenantContext, payload: dict) -> dict:
        resp = self._client.post("/internal/ai/approvals", json=payload, headers=tenant_headers(tenant))
        resp.raise_for_status()
        return resp.json()

    def get_approval(self, tenant: TenantContext, approval_id: str) -> dict:
        resp = self._client.get(f"/internal/ai/approvals/{approval_id}", headers=tenant_headers(tenant))
        resp.raise_for_status()
        return resp.json()

    def revoke_approval(self, tenant: TenantContext, approval_id: str) -> dict:
        resp = self._client.post(f"/internal/ai/approvals/{approval_id}/revoke", headers=tenant_headers(tenant))
        resp.raise_for_status()
        return resp.json()

    def post_escalation(self, tenant: TenantContext, event: dict) -> dict:
        resp = self._client.post("/internal/ai/escalations", json=event, headers=tenant_headers(tenant))
        resp.raise_for_status()
        return resp.json()

    def post_agent_run_status(self, tenant: TenantContext, run_id: str, status: dict) -> dict:
        resp = self._client.post(f"/internal/ai/agent-runs/{run_id}/status", json=status, headers=tenant_headers(tenant))
        resp.raise_for_status()
        return resp.json()

    def close(self) -> None:
        self._client.close()
