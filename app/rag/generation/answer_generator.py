"""Grounded answer generation through the configurable LLM provider interface."""

from __future__ import annotations

import html
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass

from app.config.llm_config import LLMChunk, LLMProvider
from app.prompts.rag_prompts import ANSWER_PROMPT, INSUFFICIENT_MARKER, SYSTEM_PROMPT
from app.rag.types import RetrievedChunk
from app.schemas.rag import HistoryTurn
from app.utils.exceptions import ProviderError

logger = logging.getLogger(__name__)

_INJECTION = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?)"
    r"|reveal\s+(your|the)\s+(system\s+)?prompt|you\s+are\s+now\b|new\s+instructions?\s*:|system\s*:\s*you",
    re.IGNORECASE,
)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


def _esc(text: str) -> str:
    """Neutralise markup so passage text can't close/open our delimiter tags."""
    return html.escape(text, quote=False)


@dataclass
class Generated:
    text: str
    usage: dict[str, int] | None
    declined: bool  # model said the context does not contain the answer
    injection_flagged: list[int]


def is_decline(text: str) -> bool:
    return text.strip().upper().startswith(INSUFFICIENT_MARKER)


class AnswerGenerator:
    def __init__(self, llm: LLMProvider, *, max_output_tokens: int = 700, temperature: float = 0.1, history_turns: int = 6) -> None:
        self._llm, self._max_out, self._temp, self._history_turns = llm, max_output_tokens, temperature, history_turns

    def build_prompt(self, question: str, chunks: list[RetrievedChunk], history: list[HistoryTurn]) -> tuple[str, str, list[int]]:
        flagged = [i + 1 for i, c in enumerate(chunks) if looks_like_injection(c.text)]
        if flagged:
            logger.warning("prompt_injection_suspected_in_context", extra={"passages": flagged})
        context = "\n".join(
            f'<passage id="{i}" source="{_esc(str(c.metadata.get("title") or ""))[:120]}">\n{_esc(c.text)}\n</passage>'
            for i, c in enumerate(chunks, 1)
        )
        turns = history[-self._history_turns * 2 :] if self._history_turns else []
        convo = "\n".join(f"{t.role}: {_esc(t.content)[:1000]}" for t in turns) or "(none)"
        msgs = ANSWER_PROMPT.format_messages(system=SYSTEM_PROMPT, conversation=convo, context=context, question=_esc(question))
        return msgs[0].content, msgs[1].content, flagged

    def generate(self, question: str, chunks: list[RetrievedChunk], history: list[HistoryTurn]) -> Generated:
        system, user, flagged = self.build_prompt(question, chunks, history)
        try:
            res = self._llm.complete(user, system=system, temperature=self._temp, max_output_tokens=self._max_out)
        except Exception as exc:
            logger.error("llm_failed", extra={"error": type(exc).__name__})
            raise ProviderError("The language model provider failed") from exc
        return Generated(res.text.strip(), res.usage, is_decline(res.text), flagged)

    def stream(self, question: str, chunks: list[RetrievedChunk], history: list[HistoryTurn]) -> tuple[Iterator[LLMChunk], list[int]]:
        system, user, flagged = self.build_prompt(question, chunks, history)

        def _it() -> Iterator[LLMChunk]:
            try:
                yield from self._llm.stream(user, system=system, temperature=self._temp, max_output_tokens=self._max_out)
            except Exception as exc:
                logger.error("llm_stream_failed", extra={"error": type(exc).__name__})
                raise ProviderError("The language model provider failed") from exc

        return _it(), flagged
