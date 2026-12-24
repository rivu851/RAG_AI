"""Create the indexes the agent runtime relies on (idempotency + approval uniqueness are enforced by unique indexes).
Run once per environment:  python scripts/create_agent_indexes.py [--include-backend-owned]
Backend-owned collections (agent_specs, tools, deployments, action_approvals) are normally indexed by RAGBOT_BE; the flag is for local development."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.database import MongoManager  # noqa: E402
from app.config.settings import Settings  # noqa: E402
from app.repositories.agents import ensure_agent_indexes  # noqa: E402

s = Settings()
created = ensure_agent_indexes(MongoManager(s).db, include_backend_owned="--include-backend-owned" in sys.argv)
print("ensured indexes:", ", ".join(created))
