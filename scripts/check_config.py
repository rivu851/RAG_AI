"""Validate the current environment: `python scripts/check_config.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import ConfigurationError, Settings

try:
    s = Settings()
except (ConfigurationError, ValueError) as exc:
    print(f"CONFIG INVALID: {exc}")
    sys.exit(1)
print(f"OK env={s.app_env}; missing for production: {s.missing_required() or 'none'}")
