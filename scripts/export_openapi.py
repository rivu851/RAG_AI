"""Export the internal OpenAPI contract to docs/openapi-internal.json (no infrastructure needed)."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from tests.conftest import make_settings  # noqa: E402  (a throw-away dev/test Settings object; secrets are fake)
from app.main import create_app  # noqa: E402

spec = create_app(make_settings()).openapi()
out = ROOT / "docs" / "openapi-internal.json"
out.write_text(json.dumps(spec, indent=2, sort_keys=True), encoding="utf-8")
print(f"wrote {out} ({len(spec['paths'])} paths)")
