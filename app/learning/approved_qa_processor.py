"""Processes administrator decisions on knowledge gaps.

Only APPROVED answers are indexed. REJECTED / PENDING are refused and never
touch the index. REVOKED removes a previously approved answer. The underlying
LLM is never trained or fine-tuned: approval only adds retrievable knowledge.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from bson import ObjectId

from app.learning.knowledge_index_updater import ApprovedKnowledgeIndexUpdater
from app.learning.question_deduplicator import QuestionDeduplicator
from app.rag.indexing import IndexResult
from app.schemas.knowledge import ApprovedQAInput
from app.schemas.tenant import TenantContext
from app.utils.exceptions import BadRequestError

logger = logging.getLogger(__name__)


@dataclass
class ApprovedQAOutcome:
    action: str  # "indexed" | "replaced" | "unchanged" | "revoked" | "not_found"
    source_id: str | None
    result: IndexResult | None
    gap_resolved: bool = False


class ApprovedQAProcessor:
    def __init__(self, updater: ApprovedKnowledgeIndexUpdater, dedup: QuestionDeduplicator | None = None) -> None:
        self._updater, self._dedup = updater, dedup

    def process(self, tenant: TenantContext, qa: ApprovedQAInput) -> ApprovedQAOutcome:
        if qa.status in ("REJECTED", "PENDING"):
            raise BadRequestError(f"Answer is {qa.status}; only APPROVED answers can be indexed", details={"code": "not_approved"})
        if qa.status == "REVOKED":
            removed = self._updater.revoke(qa.approvalId)
            return ApprovedQAOutcome("revoked" if removed else "not_found", None, None)

        source_id, result, replaced = self._updater.upsert(qa)
        resolved = False
        if qa.gapId and self._dedup is not None:
            self._dedup.resolve(tenant, ObjectId(qa.gapId), "ANSWERED")
            resolved = True
        action = "unchanged" if result.unchanged else ("replaced" if replaced else "indexed")
        return ApprovedQAOutcome(action, str(source_id), result, resolved)
