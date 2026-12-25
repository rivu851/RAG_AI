"""Step 1: natural-language business requirements -> structured AgentRequirements (LLM + Pydantic validation)."""

from __future__ import annotations

import re

from app.agentic.guardrails.input_guard import fence_untrusted
from app.agentic.llm_json import structured_complete
from app.config.llm_config import LLMProvider
from app.prompts import agent_prompts as P
from app.schemas.agent import AgentRequirements, ClarificationAnswer

_SNAKE = re.compile(r"[^a-z0-9]+")


def _snake(v: str) -> str:
    s = _SNAKE.sub("_", v.lower()).strip("_")
    return (s if s and s[0].isalpha() else f"x_{s}")[:40]


def normalize(req: AgentRequirements) -> AgentRequirements:
    """Deterministic clean-up of LLM output (names only; nothing is invented)."""
    for i in req.intents:
        i.name = _snake(i.name)
        if i.capability:
            i.capability = _snake(i.capability)
    for s in req.inputRequirements:
        s.name = _snake(s.name)
        s.forIntents = [_snake(x) for x in s.forIntents]
    req.requiredToolCapabilities = sorted({_snake(c) for c in req.requiredToolCapabilities})
    return req


def analyze(llm: LLMProvider, description: str, *, usage: dict | None = None) -> AgentRequirements:
    prompt = f"Business description:\n{fence_untrusted('business_description', description, 8000)}\n\nReturn the requirements JSON."
    return normalize(structured_complete(llm, AgentRequirements, prompt, system=P.ANALYZER_SYSTEM, max_output_tokens=3000, usage_sink=usage))


def merge_answers(llm: LLMProvider, req: AgentRequirements, answers: list[ClarificationAnswer], *, usage: dict | None = None) -> AgentRequirements:
    """Apply the owner's clarification answers; the model may only restate what the answers say."""
    qa = "\n".join(f"Q({a.questionId}): {a.question or ''}\nA: {a.answer}" for a in answers)
    prompt = f"Current requirements JSON:\n{req.model_dump_json()}\n\nClarification answers:\n{fence_untrusted('answers', qa, 6000)}"
    merged = structured_complete(llm, AgentRequirements, prompt, system=P.MERGE_SYSTEM, max_output_tokens=3000, usage_sink=usage)
    # Answered ones drop out; so does anything that is just an answer echoed back as a "question".
    said = [a.answer.strip().lower() for a in answers if a.answer.strip()]
    merged.openQuestions = [q for q in merged.openQuestions if q not in req.openQuestions and not any(q.strip().lower() in s or s in q.lower() for s in said)]
    return normalize(merged)
