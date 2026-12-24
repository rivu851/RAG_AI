import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.storage_service import ObjectStorage
from app.schemas.tenant import TenantContext
from app.utils.exceptions import TenantScopeError
from tests.conftest import PROD_ENV
from app.config.settings import Settings


def test_production_disables_swagger():
    app = create_app(Settings(_env_file=None, **PROD_ENV))
    # Do not start lifespan: it would ping real datastores.
    c = TestClient(app)
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert c.get(path).status_code == 404


def test_storage_keys_are_tenant_prefixed_and_traversal_blocked():
    t = TenantContext(workspaceId="w", assistantId="a", knowledgeBaseId="k")
    assert ObjectStorage.tenant_key(t, "docs/a.pdf") == "w/a/k/docs/a.pdf"
    assert ObjectStorage.tenant_key(t, "/x.pdf") == "w/a/k/x.pdf"
    for bad in ("../other/x", "..", ""):
        with pytest.raises(TenantScopeError):
            ObjectStorage.tenant_key(t, bad)


def test_logs_redact_sensitive_extras():
    import json, logging
    from app.utils.logging import JsonFormatter
    rec = logging.LogRecord("n", logging.INFO, "f", 1, "msg", (), None)
    rec.api_key = "abc"
    out = json.loads(JsonFormatter("s", "e").format(rec))
    assert out["api_key"] == "***"
