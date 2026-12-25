"""MongoDB Atlas Vector Search.

The tenant, embedding-model and knowledge-version filters are placed INSIDE the
`$vectorSearch` stage (pre-filtering) — never applied after the fact and never
delegated to the generic repository, which cannot wrap an aggregation stage.
"""

from __future__ import annotations

import logging
import math
import time
from abc import ABC, abstractmethod
from typing import Any

from pymongo.database import Database
from pymongo.errors import PyMongoError

from app.rag.types import RetrievedChunk
from app.schemas.tenant import TenantContext
from app.utils.exceptions import ServiceUnavailableError, TenantScopeError

logger = logging.getLogger(__name__)

CHUNKS_COLLECTION = "chunks"
# `retiredVersion` of a chunk that nothing has replaced. A replaced chunk carries the knowledge version that
# replaced it, so queries still on an older version keep seeing it. Exact as a double (Atlas Search numbers).
LIVE = 2**53


def _require_scope(tenant: TenantContext) -> None:
    if not tenant.workspace_id or not tenant.knowledge_base_id:
        raise TenantScopeError("workspaceId and knowledgeBaseId are required for retrieval")


def version_clause(version: int, exact: bool) -> dict[str, Any]:
    return {"knowledgeVersion": {"$eq": version} if exact else {"$lte": version}}


def build_vector_filter(tenant: TenantContext, embedding_model: str, version: int, exact: bool = False) -> dict[str, Any]:
    _require_scope(tenant)
    return {
        "$and": [
            {"workspaceId": {"$eq": tenant.workspace_id}},
            {"knowledgeBaseId": {"$eq": tenant.knowledge_base_id}},
            {"embeddingModel": {"$eq": embedding_model}},
            version_clause(version, exact),
            {"retiredVersion": {"$gt": version}},
        ]
    }


def build_vector_pipeline(
    tenant: TenantContext,
    vector: list[float],
    *,
    index_name: str,
    embedding_model: str,
    version: int,
    top_k: int,
    candidates: int,
    exact_version: bool = False,
) -> list[dict[str, Any]]:
    return [
        {
            "$vectorSearch": {
                "index": index_name,
                "path": "embedding",
                "queryVector": vector,
                "numCandidates": max(candidates, top_k),
                "limit": top_k,
                "filter": build_vector_filter(tenant, embedding_model, version, exact_version),
            }
        },
        {"$project": {"embedding": 0, "score": {"$meta": "vectorSearchScore"}}},
    ]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def to_retrieved(doc: dict[str, Any], **kw: Any) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=str(doc["_id"]),
        document_id=str(doc["documentId"]),
        source_id=str(doc["sourceId"]),
        text=doc["text"],
        metadata=doc.get("metadata", {}),
        chunk_index=doc.get("chunkIndex", 0),
        content_hash=doc.get("contentHash", ""),
        knowledge_version=doc.get("knowledgeVersion", 0),
        **kw,
    )


class VectorSearcher(ABC):
    @abstractmethod
    def search(
        self, tenant: TenantContext, vector: list[float], *, embedding_model: str, version: int,
        top_k: int, candidates: int, exact_version: bool = False,
    ) -> list[RetrievedChunk]:
        """Return chunks with `similarity` = cosine similarity in [-1, 1], best first."""

    def wait_until_indexed(
        self, tenant: TenantContext, vector: list[float], *, embedding_model: str, version: int, timeout: float
    ) -> bool:
        """Poll until chunks of exactly `version` are searchable (Atlas indexes asynchronously)."""
        deadline = time.monotonic() + timeout
        while True:
            if self.search(tenant, vector, embedding_model=embedding_model, version=version, top_k=1, candidates=10, exact_version=True):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(min(2.0, max(0.1, deadline - time.monotonic())))


class AtlasVectorSearcher(VectorSearcher):
    def __init__(self, db: Database, index_name: str) -> None:
        self._col = db[CHUNKS_COLLECTION]
        self._index = index_name

    def search(self, tenant, vector, *, embedding_model, version, top_k, candidates, exact_version=False):
        pipeline = build_vector_pipeline(
            tenant, vector, index_name=self._index, embedding_model=embedding_model,
            version=version, top_k=top_k, candidates=candidates, exact_version=exact_version,
        )
        try:
            docs = list(self._col.aggregate(pipeline, maxTimeMS=15000))
        except PyMongoError as exc:
            logger.error("vector_search_failed", extra={"error": type(exc).__name__})
            raise ServiceUnavailableError("Vector search is unavailable") from exc
        # Atlas cosine score = (1 + cos) / 2  ->  recover cosine similarity.
        return [to_retrieved(d, similarity=2.0 * float(d["score"]) - 1.0, retrieval=["vector"]) for d in docs]
