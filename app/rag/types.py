"""Plain data types shared across the RAG modules (no I/O, no framework deps)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Section:
    """A heading-scoped block of text from a parsed document."""

    text: str
    headings: list[str] = field(default_factory=list)  # breadcrumb, outermost first
    page: int | None = None


@dataclass
class ParsedDocument:
    title: str
    sections: list[Section]
    source_url: str | None = None
    source_type: str = "text"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(s.text for s in self.sections)


@dataclass
class Chunk:
    text: str
    chunk_index: int
    content_hash: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    source_id: str
    text: str
    metadata: dict[str, Any]
    chunk_index: int
    content_hash: str
    knowledge_version: int
    similarity: float | None = None  # cosine similarity in [-1, 1]; None for lexical-only hits
    lexical_score: float | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    retrieval: list[str] = field(default_factory=list)  # e.g. ["vector", "lexical"]


@dataclass
class EvidenceAssessment:
    sufficient: bool
    best_score: float | None
    threshold: float
    retrieved: int
    used: int
    reason: str
