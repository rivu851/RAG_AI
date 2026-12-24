def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["service"] == "RAGBOT_AI"
    assert r.headers["X-Request-Id"]


def test_live(client):
    assert client.get("/health/live").json() == {"status": "alive"}


def test_ready_reports_redis_down_as_503(client):
    class Down:
        def ping(self):
            raise ConnectionError("down")

    client.app.state.redis = Down()
    r = client.get("/health/ready")
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "not_ready"
    assert body["dependencies"]["redis"] == {"status": "error", "detail": "ConnectionError"}
    assert body["dependencies"]["mongodb"]["status"] == "not_configured"


def test_ready_ok_with_healthy_deps(client):
    class Up:
        def ping(self):
            return None

    client.app.state.redis = Up()
    r = client.get("/health/ready")
    assert r.status_code == 200 and r.json()["status"] == "ready"


def test_swagger_available_in_dev_and_test(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200
