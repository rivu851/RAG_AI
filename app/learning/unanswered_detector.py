"""Unanswered-question detection and tenant-scoped knowledge-gap events.

A knowledge gap is ONLY created when retrieval/generation positively shows the
knowledge base lacks the answer. Provider or database outages raise operational
errors upstream and never reach this module.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from app.learning.question_deduplicator import DedupResult, QuestionDeduplicator
from app.rag.types import EvidenceAssessment
from app.schemas.tenant import TenantContext
from app.services.backend_client import BackendClient

logger = logging.getLogger(__name__)
GapReason = Literal["no_relevant_evidence", "model_declined", "uncited_answer"]


@dataclass
class GapDecision:
    is_gap: bool
    reason: str | None = None


def detect_unanswered(
    assessment: EvidenceAssessment, *, model_declined: bool = False, uncited_answer: bool = False
) -> GapDecision:
    if not assessment.sufficient:
        return GapDecision(True, "no_relevant_evidence")
    if model_declined:
        return GapDecision(True, "model_declined")
    if uncited_answer:
        return GapDecision(True, "uncited_answer")
    return GapDecision(False)


@dataclass
class GapOutcome:
    detected: bool
    gap_id: str | None = None
    deduplicated: bool = False
    reported: bool = False
    reason: str | None = None


REPORT_MILESTONES = {1, 10, 50, 250}  # report on first sighting and when a gap keeps recurring


class KnowledgeGapService:
    def __init__(self, deduplicator: QuestionDeduplicator, backend: BackendClient | None) -> None:
        self._dedup, self._backend = deduplicator, backend

    def record(
        self, tenant: TenantContext, question: str, decision: GapDecision, assessment: EvidenceAssessment,
        *, knowledge_version: int, question_vector: list[float] | None = None,
    ) -> GapOutcome:
        if not decision.is_gap:
            return GapOutcome(detected=False)
        res: DedupResult = self._dedup.register(tenant, question, question_vector)
        outcome = GapOutcome(True, str(res.gap_id), deduplicated=not res.is_new, reason=decision.reason)
        if res.occurrences in REPORT_MILESTONES and self._backend is not None:
            event = {
                "eventType": "KNOWLEDGE_GAP_DETECTED",
                "gapId": str(res.gap_id),
                "workspaceId": tenant.workspace_id,
                "assistantId": tenant.assistant_id,
                "knowledgeBaseId": tenant.knowledge_base_id,
                "question": res.canonical_question[:500],
                "occurrences": res.occurrences,
                "reason": decision.reason,
                "evidence": {"bestScore": assessment.best_score, "threshold": assessment.threshold, "retrieved": assessment.retrieved},
                "knowledgeVersion": knowledge_version,
            }
            try:
                self._backend.post_knowledge_gap(tenant, event)
                outcome.reported = True
            except Exception as exc:  # backend outage must not break answering the end user
                logger.warning("knowledge_gap_report_failed", extra={"error": type(exc).__name__, "gap_id": outcome.gap_id})
        return outcome
