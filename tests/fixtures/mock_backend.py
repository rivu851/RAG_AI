"""Mocked RAGBOT_BE contract for local development / tests only."""
import httpx


def mock_backend_transport(expected_token: str) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("X-Internal-Service-Token") != expected_token:
            return httpx.Response(401, json={"error": "unauthorized"})
        if request.url.path.startswith("/internal/ai/jobs/") and request.url.path.endswith("/status"):
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    return httpx.MockTransport(handler)
