from fastapi.testclient import TestClient

from app.main import create_app
from app.utils.exceptions import NotFoundError
from tests.conftest import make_settings


def test_validation_error_envelope(client, auth_headers):
    r = client.get("/rag/status", headers=auth_headers)
    assert r.status_code == 501
    assert r.json()["error"]["code"] == "not_implemented"


def test_app_error_and_unhandled_do_not_leak():
    app = create_app(make_settings())

    @app.get("/boom")
    def boom():
        raise RuntimeError("secret internals")

    @app.get("/nf")
    def nf():
        raise NotFoundError("nothing here")

    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/boom")
        assert r.status_code == 500
        assert "secret internals" not in r.text
        assert r.json()["error"]["code"] == "internal_error"
        assert c.get("/nf").json()["error"]["code"] == "not_found"
        assert c.get("/does-not-exist").json()["error"]["code"] == "http_error"
