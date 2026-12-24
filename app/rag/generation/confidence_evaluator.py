"""Deterministic confidence derived from measured signals only.

No LLM self-assessment is used and nothing is invented: the score is a documented
weighted mean of (1) best retrieval similarity, (2) share of claims carrying a valid
citation and (3) share of cited claims whose numbers/terms appear in the cited passages.
Fallback answers get no confidence at all."""

from __future__ import annotations

from app.rag.generation.citation_generator import CitationResult
from app.rag.types import EvidenceAssessment
from app.schemas.rag import ConfidenceOut

WEIGHTS = {"retrieval": 0.4, "citationCoverage": 0.3, "groundedness": 0.3}


def evaluate_confidence(assessment: EvidenceAssessment, citations: CitationResult) -> ConfidenceOut:
    comps = {
        "retrieval": round(max(0.0, min(1.0, assessment.best_score or 0.0)), 3),
        "citationCoverage": round(citations.coverage, 3),
        "groundedness": round(citations.groundedness, 3),
    }
    score = round(sum(WEIGHTS[k] * v for k, v in comps.items()), 3)
    level = "high" if score >= 0.7 else "medium" if score >= 0.45 else "low"
    return ConfidenceOut(score=score, level=level, components=comps)
