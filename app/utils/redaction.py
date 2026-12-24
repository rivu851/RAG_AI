"""Secret / sensitive-value redaction for logs, traces, events and API responses."""

from __future__ import annotations

import re
from typing import Any

_SENSITIVE_KEY = re.compile(r"(token|secret|password|passwd|api[_-]?key|authorization|credential|cookie|private[_-]?key|bearer)", re.I)
_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),                 # Google API keys
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),                  # generic sk- keys
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-~+/=]{12,}"),   # bearer tokens
    re.compile(r"eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),  # JWT
    re.compile(r"(?i)(?:AKIA|ASIA)[0-9A-Z]{16}"),           # AWS key ids
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]
MASK = "[REDACTED]"


def redact_text(text: str, secrets: list[str] | None = None) -> str:
    for s in secrets or []:
        if s and len(s) >= 6:
            text = text.replace(s, MASK)
    for pat in _PATTERNS:
        text = pat.sub(MASK, text)
    return text


def redact(value: Any, secrets: list[str] | None = None, *, max_str: int = 500, depth: int = 0) -> Any:
    """Deep-redact: sensitive keys are masked, secret-looking strings are scrubbed, long strings truncated."""
    if depth > 8:
        return "[TRUNCATED]"
    if isinstance(value, dict):
        return {k: (MASK if _SENSITIVE_KEY.search(str(k)) else redact(v, secrets, max_str=max_str, depth=depth + 1)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v, secrets, max_str=max_str, depth=depth + 1) for v in list(value)[:50]]
    if isinstance(value, str):
        out = redact_text(value, secrets)
        return out if len(out) <= max_str else out[:max_str] + "…"
    return value


def scrub_strings(value: Any, secrets: list[str] | None = None, depth: int = 0) -> Any:
    """Replace secret values / secret-shaped strings anywhere in a structure (keys are left alone). Used on tool OUTPUTS so an
    integration that echoes a credential back can never put it into prompts, traces or responses."""
    if depth > 12:
        return value
    if isinstance(value, dict):
        return {k: scrub_strings(v, secrets, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub_strings(v, secrets, depth + 1) for v in value]
    if isinstance(value, str):
        return redact_text(value, secrets)
    return value


def secret_values(secret: dict | None) -> list[str]:
    return [str(v) for v in (secret or {}).values() if isinstance(v, (str, int)) and len(str(v)) >= 6]
