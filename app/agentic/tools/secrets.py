"""Credential resolution. The LLM only ever sees `credentialRef` strings, never values."""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod


class SecretResolver(ABC):
    @abstractmethod
    def resolve(self, workspace_id: str, credential_ref: str | None) -> dict | None:
        """Return the secret material for a reference scoped to a workspace, or None if unavailable."""


class EnvSecretResolver(SecretResolver):
    """Reads `RAGBOT_SECRET__<WORKSPACE>__<REF>` (JSON). Placeholder for a real secret manager
    (Vault / AWS Secrets Manager / GCP Secret Manager) with workload identity in production."""

    @staticmethod
    def _key(workspace_id: str, ref: str) -> str:
        norm = lambda v: re.sub(r"[^A-Za-z0-9]", "_", v).upper()
        return f"RAGBOT_SECRET__{norm(workspace_id)}__{norm(ref)}"

    def resolve(self, workspace_id, credential_ref):
        if not credential_ref:
            return None
        raw = os.getenv(self._key(workspace_id, credential_ref))
        if not raw:
            return None
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return val if isinstance(val, dict) else None


class StaticSecretResolver(SecretResolver):
    """Tests / local demos only."""

    def __init__(self, secrets: dict[tuple[str, str], dict] | None = None) -> None:
        self._s = secrets or {}

    def resolve(self, workspace_id, credential_ref):
        return self._s.get((workspace_id, credential_ref or ""))
