"""Knowledge-domain repositories.

Knowledge is shared by every assistant of a knowledge base, so these are scoped
by workspaceId + knowledgeBaseId (not assistantId). `ChunkRepository` is for
writes/maintenance only: similarity retrieval goes through the vector searcher,
which applies its own tenant + version filter inside `$vectorSearch`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from pymongo.errors import DuplicateKeyError

from app.repositories.base import TenantRepository


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class KnowledgeRepository(TenantRepository):
    scope_fields = ("workspaceId", "knowledgeBaseId")

    def insert_one(self, doc):  # stamp timestamps uniformly
        now = utcnow()
        return super().insert_one({"createdAt": now, "updatedAt": now, **doc})

    def update_one(self, flt, update):
        update = {**update}
        update["$set"] = {**update.get("$set", {}), "updatedAt": utcnow()}
        return super().update_one(flt, update)


class SourceRepository(KnowledgeRepository):
    collection_name = "sources"

    def register(self, spec: dict[str, Any], *, key: str | None = None, name: str | None = None) -> ObjectId:
        return self.insert_one(
            {
                "sourceType": spec["sourceType"],
                "name": name,
                "key": key,  # stable external key (e.g. approvalId) for replacement
                "spec": spec,
                "status": "REGISTERED",
                "publishedSourceVersion": 0,
                "latestSourceVersion": 0,
                "contentHash": None,
                "error": None,
            }
        )

    def set_status(self, source_id: ObjectId, status: str, **extra: Any) -> None:
        self.update_one({"_id": source_id}, {"$set": {"status": status, **extra}})

    def next_source_version(self, source_id: ObjectId) -> int:
        doc = self.find_one_and_update({"_id": source_id}, {"$inc": {"latestSourceVersion": 1}})
        return int(doc["latestSourceVersion"])


class DocumentRepository(KnowledgeRepository):
    collection_name = "documents"


class ChunkRepository(KnowledgeRepository):
    collection_name = "chunks"

    def delete_source_versions_before(self, source_id: ObjectId, source_version: int) -> int:
        return self.delete_many({"sourceId": source_id, "sourceVersion": {"$lt": source_version}})

    def delete_source(self, source_id: ObjectId) -> int:
        return self.delete_many({"sourceId": source_id})

    def count_version(self, source_id: ObjectId, knowledge_version: int) -> int:
        return self.count({"sourceId": source_id, "knowledgeVersion": knowledge_version})

    def published_chunks(self, source_id: ObjectId, source_version: int, limit: int = 100000):
        return self.find({"sourceId": source_id, "sourceVersion": source_version}, limit=limit, sort=[("chunkIndex", 1)])


class KnowledgeStateRepository(KnowledgeRepository):
    """One row per knowledge base: latest allocated and published knowledge version."""

    collection_name = "knowledge_state"

    def ensure(self) -> dict[str, Any]:
        state = self.find_one()
        if state:
            return state
        try:
            self.insert_one({"latestVersion": 0, "publishedVersion": 0})
        except DuplicateKeyError:
            pass
        return self.find_one()

    def allocate_version(self) -> int:
        self.ensure()
        doc = self.find_one_and_update({}, {"$inc": {"latestVersion": 1}})
        return int(doc["latestVersion"])

    def published_version(self) -> int:
        return int(self.ensure()["publishedVersion"])

    def publish(self, version: int) -> int:
        self.ensure()
        self.update_one({}, {"$max": {"publishedVersion": version}})
        return self.published_version()

    def bump_published(self) -> int:
        """Advance published version with no new content (e.g. deletions)."""
        v = self.allocate_version()
        return self.publish(v)


class JobRepository(KnowledgeRepository):
    collection_name = "ingestion_jobs"

    def find_by_idempotency_key(self, key: str) -> dict[str, Any] | None:
        return self.find_one({"idempotencyKey": key})

    def progress(self, job_id: ObjectId, stage: str, percent: int, **extra: Any) -> None:
        self.update_one({"_id": job_id}, {"$set": {"progress": {"stage": stage, "percent": percent, **extra}}})


class GapRepository(KnowledgeRepository):
    collection_name = "knowledge_gaps"
