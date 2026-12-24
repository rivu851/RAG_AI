import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import make_settings


def test_missing_token_401(client):
    assert client.get("/rag/status").status_code == 401


def test_wrong_token_401(client):
    assert client.get("/rag/status", headers={"X-Internal-Service-Token": "nope"}).status_code == 401


@pytest.mark.parametrize("path", ["/rag/status", "/agent/status", "/ingestion/status", "/knowledge/status"])
def test_valid_token_reaches_scaffold(client, auth_headers, path):
    assert client.get(path, headers=auth_headers).status_code == 501


def test_unconfigured_token_fails_closed():
    s = make_settings(internal_service_token=None)
    with TestClient(create_app(s)) as c:
        r = c.get("/rag/status", headers={"X-Internal-Service-Token": "anything"})
        assert r.status_code == 503
        assert c.get("/health/live").status_code == 200  # probes stay public


def test_tenant_dependency(client, tenant_headers):
    from app.dependencies.auth import CurrentTenant

    @client.app.get("/_whoami")
    def whoami(t: CurrentTenant):
        return t.as_filter()

    assert client.get("/_whoami", headers=tenant_headers).json() == {
        "workspaceId": "ws_1", "assistantId": "as_1", "knowledgeBaseId": "kb_1"}
    # tenant headers without a valid token never reach the handler
    assert client.get("/_whoami", headers={k: v for k, v in tenant_headers.items() if k != "X-Internal-Service-Token"}).status_code == 401
    # valid token but missing tenant headers -> validation error
    assert client.get("/_whoami", headers={"X-Internal-Service-Token": tenant_headers["X-Internal-Service-Token"]}).status_code == 422
