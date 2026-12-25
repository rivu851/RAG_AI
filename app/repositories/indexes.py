"""MongoDB index definitions: regular indexes plus Atlas Search / Vector Search definitions."""

from __future__ import annotations

from typing import Any

from pymongo import ASCENDING, IndexModel
from pymongo.database import Database

from app.rag.retrieval.vector_search import LIVE

SCOPE = [("workspaceId", ASCENDING), ("knowledgeBaseId", ASCENDING)]


def vector_index_definition(dimensions: int) -> dict[str, Any]:
    """Atlas Vector Search definition for `chunks`: cosine, with the tenant/version filter fields."""
    return {
        "fields": [
            {"type": "vector", "path": "embedding", "numDimensions": dimensions, "similarity": "cosine"},
            {"type": "filter", "path": "workspaceId"},
            {"type": "filter", "path": "knowledgeBaseId"},
            {"type": "filter", "path": "knowledgeVersion"},
            {"type": "filter", "path": "retiredVersion"},
            {"type": "filter", "path": "embeddingModel"},
        ]
    }


def lexical_index_definition() -> dict[str, Any]:
    """Atlas Search definition for keyword retrieval (optional)."""
    return {
        "mappings": {
            "dynamic": False,
            "fields": {
                "text": {"type": "string"},
                "workspaceId": {"type": "token"},
                "knowledgeBaseId": {"type": "token"},
                "embeddingModel": {"type": "token"},
                "knowledgeVersion": {"type": "number"},
                "retiredVersion": {"type": "number"},
            },
        }
    }


def ensure_indexes(db: Database) -> list[str]:
    created: list[str] = []
    # Rows written before `retiredVersion` existed would be filtered out of every query.
    db["chunks"].update_many({"retiredVersion": {"$exists": False}}, {"$set": {"retiredVersion": LIVE}})
    spec = {
        "sources": [IndexModel(SCOPE + [("status", ASCENDING)]), IndexModel(SCOPE + [("key", ASCENDING)], sparse=True)],
        "documents": [IndexModel(SCOPE + [("sourceId", ASCENDING), ("version", ASCENDING)])],
        "chunks": [
            IndexModel(SCOPE + [("sourceId", ASCENDING), ("sourceVersion", ASCENDING)]),
            IndexModel(SCOPE + [("sourceId", ASCENDING), ("knowledgeVersion", ASCENDING)]),
        ],
        "knowledge_state": [IndexModel(SCOPE, unique=True)],
        "ingestion_jobs": [
            IndexModel(SCOPE + [("idempotencyKey", ASCENDING)], unique=True, partialFilterExpression={"idempotencyKey": {"$type": "string"}}),
            IndexModel(SCOPE + [("status", ASCENDING)]),
        ],
        "knowledge_gaps": [
            IndexModel(SCOPE + [("questionHash", ASCENDING)], unique=True, partialFilterExpression={"status": "OPEN"}),
            IndexModel(SCOPE + [("status", ASCENDING), ("lastSeenAt", ASCENDING)]),
        ],
    }
    for coll, models in spec.items():
        created += db[coll].create_indexes(models)
    return created
