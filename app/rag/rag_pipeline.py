"""Central RAG pipeline (RAG_ONLY mode). Independent of the Agentic runtime.

All methods are synchronous and thread-safe; FastAPI calls them through
`asyncio.to_thread`, Celery workers call them directly. Phase 3 can register
`retrieve` / `query` as a tool without changes.
"""

from __future__ import annotations

import base64
import binascii
import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from bson import ObjectId
from pymongo.database import Database

from app.config.llm_config import LLMProvider
from app.config.settings import ConfigurationError, Settings
from app.learning.approved_qa_processor import ApprovedQAOutcome, ApprovedQAProcessor
from app.learning.knowledge_index_updater import ApprovedKnowledgeIndexUpdater
from app.learning.question_deduplicator import QuestionDeduplicator
from app.learning.unanswered_detector import GapOutcome, KnowledgeGapService, detect_unanswered
from app.prompts.rag_prompts import INSUFFICIENT_MARKER
from app.rag.embeddings.embedding_service import EmbeddingProvider
from app.rag.generation.answer_generator import AnswerGenerator, is_decline
from app.rag.generation.citation_generator import build_citations
from app.rag.generation.confidence_evaluator import evaluate_confidence
from app.rag.indexing import IndexResult, KnowledgeIndexer, Progress
from app.rag.ingestion.chunker import Chunker
from app.rag.ingestion.content_cleaner import clean_document, clean_text
from app.rag.ingestion.document_parser import parse_approved_qa, parse_file, parse_text
from app.rag.ingestion.safe_fetch import SafeFetcher
from app.rag.ingestion.website_crawler import WebsiteCrawler
from app.rag.retrieval.hybrid_search import HybridRetriever, RetrievalResult
from app.rag.types import ParsedDocument, RetrievedChunk
from app.repositories.knowledge import SourceRepository
from app.schemas.knowledge import ApprovedQAInput, IngestionSpec, SourceType
from app.schemas.rag import (
    ConfidenceOut, EvidenceOut, HistoryTurn, KnowledgeGapOut, RagQueryResponse, RetrievedPassage, TokenUsage,
)
from app.schemas.tenant import TenantContext
from app.services.backend_client import BackendClient
from app.services.knowledge_version import KnowledgeVersionResolver
from app.utils.exceptions import InvalidContentError, NotFoundError, ProviderError

logger = logging.getLogger(__name__)


class _SkipGapRecording(Exception):
    pass


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)


@dataclass
class QueryOptions:
    top_k: int | None = None
    mode: str | None = None
    min_score: float | None = None
    record_gaps: bool = True  # sandbox/test runs must not pollute real knowledge gaps
    knowledge_version: int | None = None  # pin (agents): effective version = min(pinned, currently published)


@dataclass
class PreparedQuery:
    tenant: TenantContext
    question: str
    history: list[HistoryTurn]
    retrieval: RetrievalResult
    vector: list[float]
    started: float
    timings: dict[str, float] = field(default_factory=dict)
    record_gaps: bool = True

    @property
    def sufficient(self) -> bool:
        return self.retrieval.assessment.sufficient


class RagPipeline:
    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        embedder: EmbeddingProvider,
        retriever: HybridRetriever,
        version_resolver: KnowledgeVersionResolver,
        llm: LLMProvider | None = None,
        backend: BackendClient | None = None,
        storage_factory: Callable[[], Any] | None = None,
        fetcher_factory: Callable[[list[str]], SafeFetcher] | None = None,
    ) -> None:
        self.settings, self.db, self.embedder, self.retriever = settings, db, embedder, retriever
        self.versions, self.llm, self.backend = version_resolver, llm, backend
        self._storage_factory = storage_factory
        self._fetcher_factory = fetcher_factory or self._default_fetcher
        self.dedup = QuestionDeduplicator(db, similarity_threshold=settings.gap_similarity_threshold)
        self.gaps = KnowledgeGapService(self.dedup, backend)
        self._generator = (
            AnswerGenerator(llm, max_output_tokens=settings.llm_max_output_tokens, history_turns=settings.history_max_turns) if llm else None
        )

    # ------------------------------------------------------------------ #
    # building blocks
    def _chunker(self) -> Chunker:
        self.embedder.warmup()
        return Chunker(
            self.embedder.count_tokens,
            max_tokens=self.settings.chunk_max_tokens,
            overlap_tokens=self.settings.chunk_overlap_tokens,
            min_tokens=self.settings.chunk_min_tokens,
            model_max_tokens=self.embedder.max_input_tokens + 2,
        )

    def indexer(self, tenant: TenantContext) -> KnowledgeIndexer:
        return KnowledgeIndexer(self.db, tenant, self.embedder, self._chunker(), self.settings, self.retriever.vector,
                                active_version=lambda: self.versions.resolve(tenant))

    def _default_fetcher(self, allowed: list[str]) -> SafeFetcher:
        s = self.settings
        return SafeFetcher(
            allowed_domains=allowed, global_allowlist=s.crawl_global_allowlist, user_agent=s.crawl_user_agent,
            timeout=s.crawl_timeout_seconds, max_bytes=s.crawl_max_page_bytes, max_redirects=s.crawl_max_redirects,
        )

    def _require_generator(self) -> AnswerGenerator:
        if self._generator is None:
            raise ConfigurationError("No LLM provider is configured (GEMINI_API_KEY / LLM_MODEL)")
        return self._generator

    def _notify_published(self, tenant: TenantContext, kind: str, source_id: str | None, version: int | None) -> None:
        if self.backend is None:
            return
        try:
            self.backend.post_knowledge_published(
                tenant, {"event": kind, "sourceId": source_id, "knowledgeVersion": version}
            )
        except Exception as exc:  # the index is already consistent; backend can re-poll active-version
            logger.warning("publish_notification_failed", extra={"error": type(exc).__name__})

    # ------------------------------------------------------------------ #
    # ingestion
    def register_source(self, tenant: TenantContext, spec: IngestionSpec, source_id: str | None = None) -> ObjectId:
        sources = SourceRepository(self.db, tenant)
        dumped = spec.model_dump(mode="json", exclude_none=True)
        if source_id:
            oid = ObjectId(source_id)
            if not sources.find_one({"_id": oid}):
                raise NotFoundError("Source not found")
            sources.update_one({"_id": oid}, {"$set": {"spec": dumped, "sourceType": spec.sourceType.value, "name": spec.name}})
            return oid
        return sources.register(dumped, name=spec.name or spec.url or (spec.file.filename if spec.file else None))

    def _produce(self, tenant: TenantContext, spec: IngestionSpec, progress: Progress) -> list[ParsedDocument]:
        s = self.settings
        t = spec.sourceType
        if t in (SourceType.WEBSITE_URL, SourceType.WEBSITE_CRAWL, SourceType.SITEMAP):
            host = urlsplit(spec.url).hostname or ""
            fetcher = self._fetcher_factory(spec.allowedDomains or [host])
            crawler = WebsiteCrawler(
                fetcher, user_agent=s.crawl_user_agent, respect_robots=s.crawl_respect_robots, max_pages=s.crawl_max_pages,
                max_depth=s.crawl_max_depth, delay_seconds=s.crawl_delay_seconds,
                on_progress=lambda done, total: progress("crawling", 2 + int(6 * done / max(total, 1))),
            )
            try:
                if t == SourceType.WEBSITE_URL:
                    report = crawler.ingest_url(spec.url)
                elif t == SourceType.WEBSITE_CRAWL:
                    report = crawler.crawl(spec.url, max_pages=spec.maxPages, max_depth=spec.maxDepth)
                else:
                    report = crawler.crawl_sitemap(spec.url, max_pages=spec.maxPages)
            finally:
                fetcher.close()
            if report.skipped:
                logger.info("crawl_skipped_pages", extra={"count": len(report.skipped)})
            return report.documents
        if t == SourceType.FILE:
            f = spec.file
            if f.contentBase64:
                try:
                    data = base64.b64decode(f.contentBase64, validate=True)
                except (binascii.Error, ValueError) as exc:
                    raise InvalidContentError("contentBase64 is not valid base64") from exc
                if len(data) > s.max_inline_bytes:
                    raise InvalidContentError("Inline file exceeds the inline size limit; upload to object storage instead")
            else:
                if self._storage_factory is None:
                    raise ConfigurationError("Object storage is not configured")
                data = self._storage_factory().get(tenant, f.storageKey)  # tenant-prefixed, traversal-checked
            return [clean_document(parse_file(data, f.filename, max_bytes=s.max_file_bytes, max_pdf_pages=s.max_pdf_pages, max_chars=s.max_document_chars))]
        if t == SourceType.RAW_TEXT:
            text = clean_text(spec.text or "")
            if len(text) > s.max_document_chars:
                raise InvalidContentError("Text exceeds the size limit")
            return [clean_document(parse_text(text, spec.name or "Text", source_type="raw_text"))]
        if t == SourceType.APPROVED_QA:
            q = spec.qa
            return [parse_approved_qa(q.question, q.answer, approval_id=q.approvalId, approved_by=q.approvedBy)]
        raise InvalidContentError(f"Unsupported source type {t}")

    def ingest_source(
        self, tenant: TenantContext, source_id: str | ObjectId, spec: IngestionSpec | None = None, *, force: bool = False,
        progress: Progress | None = None,
    ) -> IndexResult:
        oid = ObjectId(source_id)
        sources = SourceRepository(self.db, tenant)
        if spec is None:
            src = sources.find_one({"_id": oid})
            if not src:
                raise NotFoundError("Source not found")
            spec = IngestionSpec.model_validate(src["spec"])
        progress = progress or (lambda stage, pct: None)
        result = self.indexer(tenant).ingest(oid, lambda: self._produce(tenant, spec, progress), progress=progress, force=force)
        if not result.unchanged:
            self._notify_published(tenant, "SOURCE_PUBLISHED", result.source_id, result.knowledge_version)
        return result

    def reindex_source(
        self, tenant: TenantContext, source_id: str | ObjectId, *, refetch: bool = False, progress: Progress | None = None
    ) -> IndexResult:
        oid = ObjectId(source_id)
        if not SourceRepository(self.db, tenant).find_one({"_id": oid}):
            raise NotFoundError("Source not found")
        if refetch:
            return self.ingest_source(tenant, oid, force=True, progress=progress)
        ix = self.indexer(tenant)
        result = ix.ingest(oid, lambda: ix.load_published_documents(oid), progress=progress, force=True)
        self._notify_published(tenant, "SOURCE_REINDEXED", result.source_id, result.knowledge_version)
        return result

    def delete_source(self, tenant: TenantContext, source_id: str | ObjectId) -> int:
        oid = ObjectId(source_id)
        if not SourceRepository(self.db, tenant).find_one({"_id": oid}):
            raise NotFoundError("Source not found")
        removed = self.indexer(tenant).delete_source(oid)
        self._notify_published(tenant, "SOURCE_DELETED", str(oid), None)
        return removed

    # ------------------------------------------------------------------ #
    # retrieval
    def retrieve(self, tenant: TenantContext, query: str, options: QueryOptions | None = None) -> tuple[RetrievalResult, list[float], dict[str, float]]:
        o = options or QueryOptions()
        timings: dict[str, float] = {}
        t = time.perf_counter()
        version = self.versions.resolve(tenant)
        if o.knowledge_version is not None:
            version = min(version, o.knowledge_version)  # a pin can never expose unpublished knowledge
        timings["versionMs"] = _ms(t)
        t = time.perf_counter()
        vector = self.embedder.embed_query(query)
        timings["embedMs"] = _ms(t)
        t = time.perf_counter()
        result = self.retriever.retrieve(tenant, query, vector, knowledge_version=version, top_k=o.top_k, mode=o.mode, min_score=o.min_score)  # type: ignore[arg-type]
        timings["retrieveMs"] = _ms(t)
        timings.update({f"retrieve.{k}": v for k, v in result.timings_ms.items()})
        return result, vector, timings

    @staticmethod
    def to_passages(chunks: list[RetrievedChunk]) -> list[RetrievedPassage]:
        return [
            RetrievedPassage(
                chunkId=c.chunk_id, documentId=c.document_id, sourceId=c.source_id, text=c.text,
                title=c.metadata.get("title"), sourceUrl=c.metadata.get("sourceUrl"), headings=c.metadata.get("headings", []),
                pageNumber=c.metadata.get("pageNumber"), similarity=c.similarity, lexicalScore=c.lexical_score,
                fusedScore=c.fused_score, rerankScore=c.rerank_score, retrievedBy=c.retrieval,
            )
            for c in chunks
        ]

    # ------------------------------------------------------------------ #
    # answering
    def _retrieval_query(self, question: str, history: list[HistoryTurn]) -> str:
        """Short follow-ups ("and the price?") borrow the previous user turn for retrieval only."""
        if history and len(question.split()) < 6:
            prev = next((t.content for t in reversed(history) if t.role == "user"), "")
            return f"{prev[:300]} {question}".strip()
        return question

    def prepare_query(self, tenant: TenantContext, question: str, history: list[HistoryTurn] | None = None, options: QueryOptions | None = None) -> PreparedQuery:
        started = time.perf_counter()
        history = history or []
        result, vector, timings = self.retrieve(tenant, self._retrieval_query(question, history), options)
        return PreparedQuery(tenant, question, history, result, vector, started, timings, record_gaps=(options.record_gaps if options else True))

    def _evidence_out(self, p: PreparedQuery) -> EvidenceOut:
        a = p.retrieval.assessment
        return EvidenceOut(sufficient=a.sufficient, bestScore=a.best_score, threshold=a.threshold, retrieved=a.retrieved, used=a.used, reason=a.reason)

    def _fallback(self, p: PreparedQuery, *, gap_reason: str, usage: dict | None = None, assessment_reason: str | None = None) -> RagQueryResponse:
        a = p.retrieval.assessment
        decision = detect_unanswered(a, model_declined=gap_reason == "model_declined", uncited_answer=gap_reason == "uncited_answer")
        if not decision.is_gap:  # assessment was sufficient but nothing usable came back
            decision.is_gap, decision.reason = True, gap_reason
        try:
            if not p.record_gaps:
                raise _SkipGapRecording
            outcome = self.gaps.record(p.tenant, p.question, decision, a, knowledge_version=p.retrieval.knowledge_version, question_vector=p.vector)
        except _SkipGapRecording:
            outcome = GapOutcome(True, reason=decision.reason)
        except Exception:  # recording a gap must never turn a valid fallback into an error
            logger.exception("knowledge_gap_record_failed")
            outcome = GapOutcome(True, reason=decision.reason)
        ev = self._evidence_out(p)
        if assessment_reason:
            ev.reason = assessment_reason
        return RagQueryResponse(
            answer=self.settings.insufficient_evidence_message, status="insufficient_evidence", citations=[], evidence=ev,
            confidence=None,
            knowledgeGap=KnowledgeGapOut(detected=True, gapId=outcome.gap_id, deduplicated=outcome.deduplicated, reportedToBackend=outcome.reported, reason=outcome.reason),
            knowledgeVersion=p.retrieval.knowledge_version, latencyMs=_ms(p.started), latencyBreakdownMs=p.timings,
            tokenUsage=self._usage(usage), model=getattr(self.llm, "name", None),
        )

    @staticmethod
    def _usage(u: dict | None) -> TokenUsage | None:
        return TokenUsage(**u) if u else None

    def _finalize(self, p: PreparedQuery, text: str, usage: dict | None, declined: bool) -> RagQueryResponse:
        if declined or is_decline(text):
            return self._fallback(p, gap_reason="model_declined", usage=usage)
        chunks = p.retrieval.chunks
        cites = build_citations(text, chunks, p.question)
        if not cites.citations or cites.groundedness == 0.0:
            logger.info("answer_rejected_uncited", extra={"invalid_ids": cites.invalid_ids})
            return self._fallback(p, gap_reason="uncited_answer", usage=usage)
        conf: ConfidenceOut = evaluate_confidence(p.retrieval.assessment, cites)
        return RagQueryResponse(
            answer=cites.text, status="answered", citations=cites.citations, evidence=self._evidence_out(p), confidence=conf,
            knowledgeGap=KnowledgeGapOut(detected=False), knowledgeVersion=p.retrieval.knowledge_version,
            latencyMs=_ms(p.started), latencyBreakdownMs=p.timings, tokenUsage=self._usage(usage), model=getattr(self.llm, "name", None),
        )

    def answer_prepared(self, p: PreparedQuery) -> RagQueryResponse:
        if not p.sufficient:
            return self._fallback(p, gap_reason="no_relevant_evidence")
        gen = self._require_generator()
        t = time.perf_counter()
        out = gen.generate(p.question, p.retrieval.chunks, p.history)  # ProviderError propagates: operational, not a gap
        p.timings["generateMs"] = _ms(t)
        return self._finalize(p, out.text, out.usage, out.declined)

    def query(self, tenant: TenantContext, question: str, history: list[HistoryTurn] | None = None, options: QueryOptions | None = None) -> RagQueryResponse:
        return self.answer_prepared(self.prepare_query(tenant, question, history, options))

    def stream_prepared(self, p: PreparedQuery) -> Iterator[dict[str, Any]]:
        """Yield SSE-style events: meta, token*, final. The `final` event is authoritative
        (validated citations, cleaned text); streamed tokens are provisional."""
        yield {"event": "meta", "data": {"knowledgeVersion": p.retrieval.knowledge_version, "evidence": self._evidence_out(p).model_dump()}}
        if not p.sufficient:
            yield {"event": "final", "data": self._fallback(p, gap_reason="no_relevant_evidence").model_dump(mode="json")}
            return
        gen = self._require_generator()
        chunks_iter, _ = gen.stream(p.question, p.retrieval.chunks, p.history)
        t = time.perf_counter()
        buf, gated, declined, usage, full = "", False, False, None, []
        for ch in chunks_iter:
            usage = ch.usage or usage
            if not ch.text:
                continue
            full.append(ch.text)
            if gated:
                if not declined:
                    yield {"event": "token", "data": {"text": ch.text}}
                continue
            buf += ch.text  # hold back until we know it is not the decline marker
            if len(buf) >= len(INSUFFICIENT_MARKER) + 2 or not INSUFFICIENT_MARKER.startswith(buf.strip().upper()):
                gated, declined = True, is_decline(buf)
                if not declined:
                    yield {"event": "token", "data": {"text": buf}}
        if not gated and buf and not is_decline(buf):
            yield {"event": "token", "data": {"text": buf}}
        p.timings["generateMs"] = _ms(t)
        text = "".join(full).strip()
        yield {"event": "final", "data": self._finalize(p, text, usage, is_decline(text)).model_dump(mode="json")}

    def stream_query(self, tenant: TenantContext, question: str, history: list[HistoryTurn] | None = None, options: QueryOptions | None = None) -> Iterator[dict[str, Any]]:
        yield from self.stream_prepared(self.prepare_query(tenant, question, history, options))

    # ------------------------------------------------------------------ #
    # learning
    def index_approved_qa(self, tenant: TenantContext, qa: ApprovedQAInput) -> ApprovedQAOutcome:
        updater = ApprovedKnowledgeIndexUpdater(self.indexer(tenant))
        outcome = ApprovedQAProcessor(updater, self.dedup).process(tenant, qa)
        if outcome.action in ("indexed", "replaced", "revoked"):
            self._notify_published(tenant, f"APPROVED_QA_{outcome.action.upper()}", outcome.source_id, outcome.result.knowledge_version if outcome.result else None)
        return outcome
