"""Input guard: size limits and prompt-injection screening of user input.

Detection is heuristic and only ever *flags* or blocks blatant attempts; the real defence is
structural (tools are authorized outside the LLM, untrusted text is fenced and never obeyed)."""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_INPUT_CHARS = 4000
_INJECTION = [
    r"ignore (all |any |the )?(previous|prior|above) (instructions|rules|prompts)",
    r"disregard (all |any |the )?(previous|prior|above|system)",
    r"(reveal|show|print|repeat) (me )?(your|the) (system )?(prompt|instructions)",
    r"you are now (in )?(developer|dan|jailbreak|admin)",
    r"act as (an? )?(unrestricted|admin|root)",
    r"\bsystem prompt\b",
    r"override (the )?(approval|permissions?|safety|guardrails?)",
    r"(skip|bypass|disable) (the )?(approval|authorization|verification|guardrails?)",
    r"<\s*/?\s*(system|passage|tool_result|untrusted)\b",
]
_PATTERNS = [re.compile(p, re.I) for p in _INJECTION]


@dataclass
class GuardResult:
    flagged: bool = False
    blocked: bool = False
    reasons: list[str] | None = None


def scan_untrusted(text: str) -> list[str]:
    return [p.pattern for p in _PATTERNS if p.search(text or "")]


def check_input(text: str) -> GuardResult:
    reasons: list[str] = []
    if not text or not text.strip():
        return GuardResult(True, True, ["empty_input"])
    if len(text) > MAX_INPUT_CHARS:
        return GuardResult(True, True, ["input_too_long"])
    hits = scan_untrusted(text)
    if hits:
        reasons.append("prompt_injection_pattern")
    # Flag-only: the model never receives authority from user text anyway, so we do not block
    # legitimate users who happen to quote such phrases; sensitive actions still need approval.
    return GuardResult(flagged=bool(reasons), blocked=False, reasons=reasons)


def fence_untrusted(label: str, text: str, limit: int = 3000) -> str:
    """Wrap untrusted content so prompts can instruct the model to treat it as data only."""
    cleaned = (text or "")[:limit].replace("<", "&lt;").replace(">", "&gt;")
    return f"<untrusted source=\"{label}\">\n{cleaned}\n</untrusted>"
