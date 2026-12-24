"""Internal service authentication (RAGBOT_BE -> RAGBOT_AI).

The service is private: every non-health route requires the shared
`X-Internal-Service-Token`. If no token is configured the check FAILS CLOSED
(503) in every environment — there is no "auth off" switch.
"""

from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import Depends, Header, Request

from app.config.settings import Settings
from app.schemas.tenant import TenantContext
from app.utils.exceptions import AuthenticationError, ServiceUnavailableError

TOKEN_HEADER = "X-Internal-Service-Token"


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def require_internal_service(
    settings: Annotated[Settings, Depends(get_app_settings)],
    x_internal_service_token: Annotated[str | None, Header(alias=TOKEN_HEADER)] = None,
) -> None:
    expected = settings.internal_service_token
    if expected is None:
        raise ServiceUnavailableError("Internal service authentication is not configured")
    if not x_internal_service_token:
        raise AuthenticationError("Missing internal service token")
    if not hmac.compare_digest(
        x_internal_service_token.encode(), expected.get_secret_value().encode()
    ):
        raise AuthenticationError("Invalid internal service token")


def get_tenant_context(
    _: Annotated[None, Depends(require_internal_service)],
    x_workspace_id: Annotated[str, Header(alias="X-Workspace-Id")],
    x_assistant_id: Annotated[str, Header(alias="X-Assistant-Id")],
    x_knowledge_base_id: Annotated[str, Header(alias="X-Knowledge-Base-Id")],
) -> TenantContext:
    """Tenant ids come from headers set by the trusted backend, after auth."""
    return TenantContext(
        workspaceId=x_workspace_id,
        assistantId=x_assistant_id,
        knowledgeBaseId=x_knowledge_base_id,
    )


InternalAuth = Depends(require_internal_service)
CurrentTenant = Annotated[TenantContext, Depends(get_tenant_context)]
