"""Knowledge indexing: chunk -> embed -> store -> verify -> publish.

Versioning model
* Each KB has a monotonically increasing `knowledgeVersion` (see KnowledgeStateRepository).
* New chunks are written with a freshly allocated version N+k that is HIGHER than the
  published one, so retrieval (`knowledgeVersion <= published`) cannot see them yet.
* Allocate, write, verify and publish happen under a per-KB lock. Without it, publishing a
  later version would expose the half-written rows of an earlier one. Embedding, the slow
  part, runs before the lock is taken.
* Superseded chunks are not deleted at publication: they get `retiredVersion = <new version>`,
  because the backend's active version (and pinned agent runs) may still be older. They are
  purged later, once the active version has passed them and the retention time is over.
* Any failure before publication deletes the unpublished rows; the previous version is untouched.
  Rows left behind by a killed process are cleared by the next holder of the lock.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from bson import ObjectId
from pymongo.database import Database
from pymongo.errors import PyMongoError

from app.config.settings import Settings
from app.rag.embeddings.embedding_service import EmbeddingProvider
from app.rag.ingestion.chunker import Chunker
from app.rag.retrieval.vector_search import LIVE, VectorSearcher
from app.rag.types import Chunk, ParsedDocument, Section
from app.repositories.knowledge import (
    ChunkRepository,
    DocumentRepository,
    KnowledgeStateRepository,
    SourceRepository,
    utcnow,
)
from app.schemas.tenant import TenantContext
from app.utils.exceptions import InvalidContentError, NotFoundError, ProviderError, ServiceUnavailableError

logger = logging.getLogger(__name__)
Progress = Callable[[str, int], None]


@dataclass
class IndexResult:
    source_id: str
    source_version: int
    knowledge_version: int
    documents: int
    chunks: int
    unchanged: bool = False


class KnowledgeIndexer:
    def __init__(
        self,
        db: Database,
        tenant: TenantContext,
        embedder: EmbeddingProvider,
        chunker: Chunker,
        settings: Settings,
        searcher: VectorSearcher | None = None,
        active_version: Callable[[], int] | None = None,
    ) -> None:
        self.active_version = active_version
        self.tenant, self.embedder, self.chunker, self.settings, self.searcher = tenant, embedder, chunker, settings, searcher
        self.sources = SourceRepository(db, tenant)
        self.docs = DocumentRepository(db, tenant)
        self.chunks = ChunkRepository(db, tenant)
        self.state = KnowledgeStateRepository(db, tenant)

    # ------------------------------------------------------------------ #
    def index_documents(
        self, source_id: ObjectId, parsed: list[ParsedDocument], *, progress: Progress | None = None
    ) -> IndexResult:
        progress = progress or (lambda stage, pct: None)
        progress("chunking", 10)
        per_doc: list[tuple[ParsedDocument, list[Chunk]]] = []
        seen_hashes: set[str] = set()
        for doc in parsed:
            kept = []
            for ch in self.chunker.chunk_document(doc):
                if ch.content_hash not in seen_hashes:  # duplicate content across pages/files
                    seen_hashes.add(ch.content_hash)
                    kept.append(ch)
            for i, ch in enumerate(kept):
                ch.chunk_index = i
            if kept:
                per_doc.append((doc, kept))
        total_chunks = sum(len(c) for _, c in per_doc)
        if not total_chunks:
            raise InvalidContentError("No indexable content after cleaning")

        progress("embedding", 25)
        flat = [c for _, chunks in per_doc for c in chunks]
        vectors: list[list[float]] = []
        step = max(1, self.settings.embedding_batch_size * 4)
        for i in range(0, len(flat), step):
            try:
                vectors.extend(self.embedder.embed_documents([c.text for c in flat[i : i + step]]))
            except ValueError as exc:
                raise InvalidContentError(str(exc)) from exc
            progress("embedding", 25 + int(45 * min(1.0, (i + step) / len(flat))))
        self.embedder.validate_vectors(vectors)

        with self._publish_lock() as renew:
            return self._write_and_publish(source_id, per_doc, vectors, total_chunks, renew, progress)

    @contextmanager
    def _publish_lock(self) -> Iterator[Callable[[], None]]:
        owner = uuid.uuid4().hex
        ttl = self.settings.index_ready_timeout_seconds + 300
        deadline = time.monotonic() + self.settings.knowledge_lock_wait_seconds
        while not self.state.try_lock(owner, ttl):
            if time.monotonic() >= deadline:  # transient: the ingestion job is retried
                raise ServiceUnavailableError("Another indexing job is publishing to this knowledge base")
            time.sleep(0.2)

        def renew() -> None:
            if not self.state.renew_lock(owner, ttl):
                raise ServiceUnavailableError("Lost the publish lock; version not published")

        try:
            yield renew
        finally:
            self.state.unlock(owner)

    def _tidy(self) -> None:
        """Under the lock: undo what a killed job left behind, then purge chunks nobody can query any more."""
        published = self.state.published_version()
        self.chunks.delete_many({"knowledgeVersion": {"$gt": published}})
        self.chunks.restore({"retiredVersion": {"$gt": published, "$lt": LIVE}})
        if self.active_version is None:
            return
        try:
            active = self.active_version()
        except Exception:  # backend unreachable: keep everything, purge next time
            logger.warning("purge_skipped_no_active_version")
            return
        keep = max(self.settings.superseded_retention_seconds, self.settings.agent_approval_ttl_seconds)
        self.chunks.purge_retired(active, time.time() - keep)

    def _write_and_publish(self, source_id, per_doc, vectors, total_chunks, renew, progress) -> IndexResult:
        if not self.sources.find_one({"_id": source_id}):
            raise NotFoundError("Source was deleted while it was being indexed")
        self._tidy()
        source_version = self.sources.next_source_version(source_id)
        knowledge_version = self.state.allocate_version()
        try:
            progress("storing", 75)
            it = iter(vectors)
            now = utcnow()
            for doc, chunks in per_doc:
                renew()
                doc_id = self.docs.insert_one(
                    {
                        "sourceId": source_id,
                        "title": doc.title,
                        "metadata": {**doc.metadata, "sourceUrl": doc.source_url, "sourceType": doc.source_type},
                        "version": source_version,
                    }
                )
                rows = [
                    {
                        "sourceId": source_id,
                        "documentId": doc_id,
                        "text": ch.text,
                        "embedding": next(it),
                        "embeddingModel": self.embedder.model_id,
                        "sourceVersion": source_version,
                        "knowledgeVersion": knowledge_version,
                        "retiredVersion": LIVE,
                        "chunkIndex": ch.chunk_index,
                        "contentHash": ch.content_hash,
                        "metadata": {**ch.metadata, "tokenCount": ch.token_count},
                        "createdAt": now,
                        "updatedAt": now,
                    }
                    for ch in chunks
                ]
                self.chunks.insert_many(rows)

            progress("verifying", 88)
            stored = self.chunks.count_version(source_id, knowledge_version)
            if stored != total_chunks:
                raise ServiceUnavailableError(f"Index verification failed: stored {stored} of {total_chunks} chunks")
            if self.searcher is not None and self.settings.verify_index_readiness:
                ready = self.searcher.wait_until_indexed(
                    self.tenant, vectors[0], embedding_model=self.embedder.model_id,
                    version=knowledge_version, timeout=self.settings.index_ready_timeout_seconds,
                )
                if not ready:
                    raise ServiceUnavailableError("Vector index did not become ready in time; version not published")

            progress("publishing", 95)
            renew()
            if not self.sources.find_one({"_id": source_id}):
                raise NotFoundError("Source was deleted while it was being indexed")
            self.chunks.retire(source_id, knowledge_version)  # old rows stay visible below this version
            self.state.publish(knowledge_version)  # <- the switch: queries may now see the new rows
        except Exception:
            self._discard_unpublished(source_id, source_version)
            self.chunks.restore({"retiredVersion": knowledge_version})
            raise

        self.docs.delete_many({"sourceId": source_id, "version": {"$lt": source_version}})
        self.sources.update_one({"_id": source_id}, {"$set": {"publishedSourceVersion": source_version, "lastKnowledgeVersion": knowledge_version}})
        return IndexResult(str(source_id), source_version, knowledge_version, len(per_doc), total_chunks)

    def _discard_unpublished(self, source_id: ObjectId, source_version: int) -> None:
        try:
            self.chunks.delete_many({"sourceId": source_id, "sourceVersion": source_version})
            self.docs.delete_many({"sourceId": source_id, "version": source_version})
        except Exception:  # cleanup is best effort; the next lock holder clears leftovers
            logger.exception("cleanup_after_failed_index_failed")

    # ------------------------------------------------------------------ #
    def ingest(
        self, source_id: ObjectId, produce: Callable[[], list[ParsedDocument]], *, progress: Progress | None = None, force: bool = False
    ) -> IndexResult:
        """Source lifecycle: REGISTERED -> PROCESSING -> READY | FAILED (previous published version survives a failure)."""
        from app.rag.ingestion.content_cleaner import content_hash

        self.sources.set_status(source_id, "PROCESSING", error=None)
        try:
            parsed = produce()
            doc_hash = content_hash("\n".join(d.text for d in parsed))
            src = self.sources.find_one({"_id": source_id}) or {}
            if not force and src.get("contentHash") == doc_hash and src.get("publishedSourceVersion", 0) > 0:
                self.sources.set_status(source_id, "READY", error=None)
                return IndexResult(str(source_id), src["publishedSourceVersion"], self.state.published_version(), 0, 0, unchanged=True)
            result = self.index_documents(source_id, parsed, progress=progress)
            self.sources.set_status(source_id, "READY", contentHash=doc_hash, error=None, lastIndexedAt=utcnow())
            return result
        except Exception as exc:
            self.sources.set_status(source_id, "FAILED", error=getattr(exc, "message", None) or type(exc).__name__)
            raise

    def delete_source(self, source_id: ObjectId) -> int:
        # Removal is immediate at every version. The source row goes first so an in-flight job will not publish it.
        self.sources.delete_one({"_id": source_id})
        removed = self.chunks.delete_source(source_id)
        self.docs.delete_many({"sourceId": source_id})
        owner = uuid.uuid4().hex
        if self.state.try_lock(owner, 30):  # busy: that job's own publish advances the version
            try:
                self._tidy()
                self.state.bump_published()
            finally:
                self.state.unlock(owner)
        return removed

    def load_published_documents(self, source_id: ObjectId) -> list[ParsedDocument]:
        """Rebuild parsed documents from stored chunk texts so they can be re-embedded without refetching."""
        src = self.sources.find_one({"_id": source_id})
        if not src or not src.get("publishedSourceVersion"):
            raise InvalidContentError("Source has no published content to re-index")
        rows = list(self.chunks.published_chunks(source_id, src["publishedSourceVersion"]))
        if not rows:
            raise InvalidContentError("Source has no stored chunks to re-index")
        docs = {d["_id"]: d for d in self.docs.find({"sourceId": source_id, "version": src["publishedSourceVersion"]}, limit=100000)}
        by_doc: dict[ObjectId, list[dict]] = {}
        for r in rows:
            by_doc.setdefault(r["documentId"], []).append(r)
        parsed: list[ParsedDocument] = []
        for doc_id, items in by_doc.items():
            d = docs.get(doc_id, {})
            meta = d.get("metadata", {})
            parsed.append(
                ParsedDocument(
                    title=d.get("title", "Untitled"),
                    sections=[Section(r["text"], r.get("metadata", {}).get("headings", []), r.get("metadata", {}).get("pageNumber")) for r in sorted(items, key=lambda x: x["chunkIndex"])],
                    source_url=meta.get("sourceUrl"), source_type=meta.get("sourceType", "text"),
                    metadata={k: v for k, v in meta.items() if k not in ("sourceUrl", "sourceType")},
                )
            )
        return parsed
