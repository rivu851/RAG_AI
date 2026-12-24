"""RAG tool: thin, tenant-scoped, read-only wrapper over the shared RagPipeline.

It reuses retrieval (vector/keyword/hybrid + rerank), grounded generation, citation validation, confidence and
knowledge-gap detection. The only write it can cause is the same tenant-scoped knowledge-gap record RAG_ONLY
produces (suppressed in sandbox). The knowledge version is pinned per run (never newer than what is published)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.rag.rag_pipeline import QueryOptions, RagPipeline
from app.schemas.rag import HistoryTurn
from app.schemas.tenant import TenantContext


@dataclass
class RagToolResult:
    status: str  # answered | insufficient_evidence | retrieved | no_evidence
    sufficient: bool
    answer: str | None
    citations: list[dict]
    passages: list[dict]
    best_score: float | None
    confidence: dict | None
    knowledge_version: int
    gap_detected: bool = False
    gap_reason: str | None = None
    usage: dict = field(default_factory=dict)


class RagTool:
    def __init__(self, pipeline: RagPipeline) -> None:
        self.pipeline = pipeline

    def _options(self, top_k: int | None, mode: str | None, version: int | None, record_gaps: bool) -> QueryOptions:
        return QueryOptions(top_k=top_k, mode=mode, knowledge_version=version, record_gaps=record_gaps)

    def retrieve_only(self, tenant: TenantContext, query: str, *, top_k: int | None = None, mode: str | None = None, knowledge_version: int | None = None) -> RagToolResult:
        result, _vec, _t = self.pipeline.retrieve(tenant, query, self._options(top_k, mode, knowledge_version, False))
        passages = [p.model_dump() for p in self.pipeline.to_passages(result.chunks)]
        a = result.assessment
        return RagToolResult("retrieved" if a.sufficient else "no_evidence", a.sufficient, None, [], passages, a.best_score, None, result.knowledge_version)

    def answer(self, tenant: TenantContext, question: str, history: list[dict], *, top_k: int | None = None, mode: str | None = None,
               knowledge_version: int | None = None, record_gaps: bool = True) -> RagToolResult:
        turns = [HistoryTurn(role=m["role"], content=m["content"][:4000]) for m in history[:-1] if m.get("role") in ("user", "assistant") and m.get("content")]
        resp = self.pipeline.query(tenant, question, turns[-8:], self._options(top_k, mode, knowledge_version, record_gaps))
        ok = resp.status == "answered"
        return RagToolResult(
            resp.status, resp.evidence.sufficient, resp.answer if ok else None, [c.model_dump() for c in resp.citations], [],
            resp.evidence.bestScore, resp.confidence.model_dump() if resp.confidence else None, resp.knowledgeVersion,
            gap_detected=resp.knowledgeGap.detected, gap_reason=resp.knowledgeGap.reason, usage=resp.tokenUsage.model_dump() if resp.tokenUsage else {},
        )
