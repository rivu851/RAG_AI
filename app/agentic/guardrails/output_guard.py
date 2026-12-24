"""Output guard: redaction + hygiene checks on anything shown to the end user."""

from __future__ import annotations

import re

from app.utils.redaction import redact_text

MAX_RESPONSE_CHARS = 4000
_LEAK = re.compile(r"(system prompt|<untrusted|<passage|INSUFFICIENT_EVIDENCE|credentialRef|X-Internal-Service-Token)", re.I)


def sanitize_response(text: str, secrets: list[str] | None = None) -> tuple[str, list[str]]:
    problems: list[str] = []
    out = redact_text(text or "", secrets)
    if out != (text or ""):
        problems.append("secret_redacted")
    if _LEAK.search(out):
        problems.append("internal_marker_leak")
        out = _LEAK.sub("", out)
    if len(out) > MAX_RESPONSE_CHARS:
        problems.append("truncated")
        out = out[:MAX_RESPONSE_CHARS].rstrip() + "…"
    if not out.strip():
        problems.append("empty_response")
    return out.strip(), problems
