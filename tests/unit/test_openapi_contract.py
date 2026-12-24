"""docs/openapi-internal.json must match the live FastAPI application (regenerate: python scripts/export_openapi.py)."""

import json
from pathlib import Path

from app.main import create_app
from tests.conftest import make_settings

DOC = Path(__file__).resolve().parents[2] / "docs" / "openapi-internal.json"


def test_exported_openapi_matches_the_application():
    live = json.loads(json.dumps(create_app(make_settings()).openapi(), sort_keys=True))
    assert json.loads(DOC.read_text(encoding="utf-8")) == live, "docs/openapi-internal.json is stale: run python scripts/export_openapi.py"


def test_every_internal_route_is_documented_and_protected():
    spec = json.loads(DOC.read_text(encoding="utf-8"))
    internal = {p: v for p, v in spec["paths"].items() if p.startswith("/internal")}
    assert len(internal) >= 20
    for path, ops in internal.items():
        for method, op in ops.items():
            names = {p["name"] for p in op.get("parameters", [])}
            assert {"X-Internal-Service-Token"} <= names or "security" in op or any("Token" in n for n in names), f"{method.upper()} {path} has no documented auth"
