"""Short-term conversation context. The backend owns history; each run receives a message window.

This module only trims/normalizes that window (and optionally summarizes older turns). Nothing here is
persisted outside the run's checkpoint and nothing is ever written to the knowledge base."""

from __future__ import annotations

from dataclasses import dataclass

from app.agentic.memory.summarizer import summarize
from app.config.llm_config import LLMProvider
from app.schemas.agent import MemoryConfig


@dataclass
class MemoryView:
    messages: list[dict]
    summary: str | None = None
    usage: dict | None = None


class ConversationMemory:
    def __init__(self, config: MemoryConfig, llm: LLMProvider | None = None) -> None:
        self.cfg, self.llm = config, llm

    def window(self, messages: list[dict]) -> MemoryView:
        msgs = [{"role": m["role"], "content": str(m["content"])[:4000]} for m in messages if m.get("role") in ("user", "assistant")]
        limit = max(self.cfg.windowTurns * 2, 1)
        if len(msgs) <= limit:
            return MemoryView(msgs)
        older, recent = msgs[:-limit], msgs[-limit:]
        if self.cfg.summarize and self.llm and len(msgs) >= self.cfg.summarizeAfterTurns:
            text, usage = summarize(self.llm, older)
            return MemoryView(recent, text, usage)
        return MemoryView(recent)
