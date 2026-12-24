"""Active knowledge-version resolution.

Authoritative source is the backend (trusted contract). The effective version is
clamped to what this service has actually published, so a version that is still
being indexed can never be served:  effective = min(backend_active, ai_published).
`local` (development only) trusts the AI service's own published version.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from pymongo.database import Database

from app.config.settings import Settings
from app.repositories.knowledge import KnowledgeStateRepository
from app.schemas.tenant import TenantContext
from app.services.backend_client import BackendClient
from app.utils.exceptions import ServiceUnavailableError


class KnowledgeVersionResolver(ABC):
    @abstractmethod
    def resolve(self, tenant: TenantContext) -> int: ...


class LocalVersionResolver(KnowledgeVersionResolver):
    """Development only (rejected in staging/production by Settings)."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def resolve(self, tenant: TenantContext) -> int:
        return KnowledgeStateRepository(self._db, tenant).published_version()


class BackendVersionResolver(KnowledgeVersionResolver):
    def __init__(self, db: Database, backend: BackendClient) -> None:
        self._db, self._backend = db, backend

    def resolve(self, tenant: TenantContext) -> int:
        try:
            active = self._backend.get_active_knowledge_version(tenant)
        except Exception as exc:  # backend down / non-2xx: operational, never "no knowledge"
            raise ServiceUnavailableError("Could not resolve the active knowledge version from the backend") from exc
        published = KnowledgeStateRepository(self._db, tenant).published_version()
        return max(0, min(int(active), published))


def get_version_resolver(settings: Settings, db: Database, backend: BackendClient) -> KnowledgeVersionResolver:
    if settings.knowledge_version_source == "local":
        return LocalVersionResolver(db)
    return BackendVersionResolver(db, backend)
