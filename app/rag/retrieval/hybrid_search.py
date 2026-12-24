"""Retrieval orchestration: vector, keyword or hybrid (RRF), dedup, rerank, thresholds."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Literal

from app.rag.retrieval.lexical_search import LexicalSearcher
from app.rag.retrieval.reranker import Reranker
from app.rag.retrieval.vector_search import VectorSearcher
from app.rag.types import EvidenceAssessment, RetrievedChunk
from app.schemas.tenant import TenantContext
from app.utils.exceptions import BadRequestError

logger = logging.getLogger(__name__)

Mode = Literal["vector", "keyword", "hybrid"]
RRF_K = 60


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    assessment: EvidenceAssessment
    mode: str
    knowledge_version: int
    timings_ms: dict[str, float] = field(default_factory=dict)


def reciprocal_rank_fusion(rankings: list[list[RetrievedChunk]], k: int = RRF_K) -> list[RetrievedChunk]:
    """Merge ranked lists: score(d) = sum 1 / (k + rank). Rank-based, so scores of different kinds need no calibration."""
    merged: dict[str, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, 1):
            cur = merged.get(chunk.chunk_id)
            if cur is None:
                cur = merged[chunk.chunk_id] = chunk
                cur.fused_score = 0.0
                cur.retrieval = list(chunk.retrieval)
            else:
                cur.retrieval = sorted(set(cur.retrieval) | set(chunk.retrieval))
                if cur.similarity is None:
                    cur.similarity = chunk.similarity
                if cur.lexical_score is None:
                    cur.lexical_score = chunk.lexical_score
            cur.fused_score += 1.0 / (k + rank)
    return sorted(merged.values(), key=lambda c: c.fused_score or 0.0, reverse=True)


def _shingles(text: str) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + 3]) for i in range(max(1, len(words) - 2))}


def dedupe_context(chunks: list[RetrievedChunk], near_duplicate: float = 0.85) -> list[RetrievedChunk]:
    """Drop exact (content hash) and near-duplicate chunks, keeping the best-ranked one."""
    kept: list[RetrievedChunk] = []
    hashes: set[str] = set()
    shingles: list[set[str]] = []
    for c in chunks:
        if c.content_hash and c.content_hash in hashes:
            continue
        sh = _shingles(c.text)
        if any(len(sh & o) / max(1, len(sh | o)) >= near_duplicate for o in shingles):
            continue
        hashes.add(c.content_hash)
        shingles.append(sh)
        kept.append(c)
    return kept


class HybridRetriever:
    def __init__(
        self,
        vector: VectorSearcher,
        lexical: LexicalSearcher | None = None,
        reranker: Reranker | None = None,
        *,
        embedding_model: str,
        min_score: float = 0.30,
        min_chunks: int = 1,
        default_top_k: int = 6,
        candidates: int = 40,
    ) -> None:
        self.vector, self.lexical, self.reranker = vector, lexical, reranker
        self.embedding_model = embedding_model
        self.min_score, self.min_chunks = min_score, min_chunks
        self.default_top_k, self.candidates = default_top_k, candidates

    @property
    def lexical_enabled(self) -> bool:
        return self.lexical is not None

    def resolve_mode(self, requested: Mode | None) -> Mode:
        if requested in (None, "hybrid"):
            return "hybrid" if self.lexical else "vector"  # vector-only fallback when lexical is not configured
        if requested == "keyword" and not self.lexical:
            raise BadRequestError("Keyword search is not configured (set LEXICAL_SEARCH_INDEX)")
        return requested

    def retrieve(
        self,
        tenant: TenantContext,
        query: str,
        query_vector: list[float],
        *,
        knowledge_version: int,
        top_k: int | None = None,
        mode: Mode | None = None,
        min_score: float | None = None,
    ) -> RetrievalResult:
        top_k = top_k or self.default_top_k
        threshold = self.min_score if min_score is None else min_score
        mode = self.resolve_mode(mode)
        timings: dict[str, float] = {}
        cands = max(self.candidates, top_k)

        t = time.perf_counter()
        vec_hits = self.vector.search(
            tenant, query_vector, embedding_model=self.embedding_model, version=knowledge_version,
            top_k=cands, candidates=max(cands * 4, 100),
        ) if mode in ("vector", "hybrid") else []
        timings["vectorMs"] = round((time.perf_counter() - t) * 1000, 2)

        lex_hits: list[RetrievedChunk] = []
        if mode in ("keyword", "hybrid") and self.lexical:
            t = time.perf_counter()
            lex_hits = self.lexical.search(tenant, query, query_vector=query_vector, embedding_model=self.embedding_model, version=knowledge_version, limit=cands)
            timings["lexicalMs"] = round((time.perf_counter() - t) * 1000, 2)

        if mode == "vector":
            ranked = vec_hits
        elif mode == "keyword":
            ranked = lex_hits
        else:
            ranked = reciprocal_rank_fusion([vec_hits, lex_hits])

        # Defence in depth: whatever the backend returned, never leak other versions/tenants' rows.
        ranked = [c for c in ranked if c.knowledge_version <= knowledge_version]

        retrieved = len(ranked)
        relevant = [c for c in ranked if c.similarity is not None and c.similarity >= threshold]
        relevant = dedupe_context(relevant)
        if self.reranker and relevant:
            t = time.perf_counter()
            relevant = self.reranker.rerank(query, relevant[: max(top_k * 2, top_k)])
            timings["rerankMs"] = round((time.perf_counter() - t) * 1000, 2)
        final = relevant[:top_k]

        best = max((c.similarity for c in ranked if c.similarity is not None), default=None)
        sufficient = len(final) >= self.min_chunks
        if retrieved == 0:
            reason = "no_candidates"
        elif not final:
            reason = "below_relevance_threshold"
        elif not sufficient:
            reason = "too_few_relevant_chunks"
        else:
            reason = "ok"
        assessment = EvidenceAssessment(
            sufficient=sufficient, best_score=best, threshold=threshold, retrieved=retrieved, used=len(final), reason=reason
        )
        return RetrievalResult(final, assessment, mode, knowledge_version, timings)
