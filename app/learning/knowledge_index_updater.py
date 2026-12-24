"""Index updates for human-approved answers (publish, replace, revoke)."""

from __future__ import annotations

from bson import ObjectId

from app.rag.indexing import IndexResult, KnowledgeIndexer
from app.rag.ingestion.document_parser import parse_approved_qa
from app.schemas.knowledge import ApprovedQAInput


class ApprovedKnowledgeIndexUpdater:
    def __init__(self, indexer: KnowledgeIndexer) -> None:
        self._ix = indexer

    def find_source(self, approval_id: str) -> dict | None:
        return self._ix.sources.find_one({"sourceType": "approved_qa", "key": approval_id})

    def upsert(self, qa: ApprovedQAInput) -> tuple[ObjectId, IndexResult, bool]:
        """Index (or replace) one approved answer. Returns (source_id, result, replaced)."""
        existing = self.find_source(qa.approvalId)
        replaced = existing is not None
        if existing:
            source_id = existing["_id"]
            self._ix.sources.update_one({"_id": source_id}, {"$set": {"spec": {"sourceType": "approved_qa", "qa": qa.model_dump()}}})
        else:
            source_id = self._ix.sources.register(
                {"sourceType": "approved_qa", "qa": qa.model_dump()}, key=qa.approvalId, name=qa.question[:200]
            )
        result = self._ix.ingest(
            source_id, lambda: [parse_approved_qa(qa.question, qa.answer, approval_id=qa.approvalId, approved_by=qa.approvedBy)]
        )
        return source_id, result, replaced

    def revoke(self, approval_id: str) -> bool:
        existing = self.find_source(approval_id)
        if not existing:
            return False
        self._ix.delete_source(existing["_id"])
        return True
