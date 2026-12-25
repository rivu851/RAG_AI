"""Keyword retrieval through an Atlas Search (`$search`) index. Optional."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from pymongo.database import Database
from pymongo.errors import PyMongoError

from app.rag.retrieval.vector_search import CHUNKS_COLLECTION, _require_scope, cosine, to_retrieved
from app.rag.types import RetrievedChunk
from app.schemas.tenant import TenantContext
from app.utils.exceptions import ServiceUnavailableError

logger = logging.getLogger(__name__)


def build_lexical_pipeline(
    tenant: TenantContext, query: str, *, index_name: str, embedding_model: str, version: int, limit: int, exact_version: bool = False
) -> list[dict[str, Any]]:
    _require_scope(tenant)
    rng = {"path": "knowledgeVersion", "lte": version}
    if exact_version:
        rng["gte"] = version
    return [
        {
            "$search": {
                "index": index_name,
                "compound": {
                    "must": [{"text": {"query": query, "path": "text"}}],
                    "filter": [
                        {"equals": {"path": "workspaceId", "value": tenant.workspace_id}},
                        {"equals": {"path": "knowledgeBaseId", "value": tenant.knowledge_base_id}},
                        {"equals": {"path": "embeddingModel", "value": embedding_model}},
                        {"range": rng},
                        {"range": {"path": "retiredVersion", "gt": version}},
                    ],
                },
            }
        },
        {"$limit": limit},
        {"$addFields": {"lexicalScore": {"$meta": "searchScore"}}},
    ]


class LexicalSearcher(ABC):
    @abstractmethod
    def search(
        self, tenant: TenantContext, query: str, *, query_vector: list[float], embedding_model: str, version: int, limit: int
    ) -> list[RetrievedChunk]:
        """Keyword hits, best first. `similarity` is filled from stored embeddings when available."""


class AtlasLexicalSearcher(LexicalSearcher):
    def __init__(self, db: Database, index_name: str) -> None:
        self._col = db[CHUNKS_COLLECTION]
        self._index = index_name

    def search(self, tenant, query, *, query_vector, embedding_model, version, limit):
        pipeline = build_lexical_pipeline(tenant, query, index_name=self._index, embedding_model=embedding_model, version=version, limit=limit)
        try:
            docs = list(self._col.aggregate(pipeline, maxTimeMS=15000))
        except PyMongoError as exc:
            logger.error("lexical_search_failed", extra={"error": type(exc).__name__})
            raise ServiceUnavailableError("Keyword search is unavailable") from exc
        out = []
        for d in docs:
            emb = d.pop("embedding", None)
            sim = cosine(query_vector, emb) if emb else None
            out.append(to_retrieved(d, similarity=sim, lexical_score=float(d.get("lexicalScore", 0.0)), retrieval=["lexical"]))
        return out
