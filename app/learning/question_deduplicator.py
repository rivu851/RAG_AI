"""Question deduplication: exact (normalised hash) then semantic (embedding cosine)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from bson import ObjectId
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from app.rag.retrieval.vector_search import cosine
from app.repositories.knowledge import GapRepository, utcnow
from app.schemas.tenant import TenantContext

_STOP = {"a", "an", "the", "is", "are", "do", "does", "can", "could", "you", "i", "we", "please", "to", "of", "your", "my", "about", "tell", "me"}


def normalize_question(q: str) -> str:
    words = re.findall(r"\w+", q.lower())
    return " ".join(w for w in words if w not in _STOP) or " ".join(words)


def question_hash(q: str) -> str:
    return hashlib.sha256(normalize_question(q).encode()).hexdigest()


@dataclass
class DedupResult:
    gap_id: ObjectId
    is_new: bool
    occurrences: int
    canonical_question: str


class QuestionDeduplicator:
    SCAN_LIMIT = 200

    def __init__(self, db: Database, *, similarity_threshold: float = 0.92) -> None:
        self._db, self._threshold = db, similarity_threshold

    def register(self, tenant: TenantContext, question: str, vector: list[float] | None = None) -> DedupResult:
        repo = GapRepository(self._db, tenant)
        qh = question_hash(question)
        # Re-opened gaps (status ANSWERED/DISMISSED) are ignored: a repeat after approval is a new signal.
        hit = repo.find_one({"questionHash": qh, "status": "OPEN"})
        if hit is None and vector is not None:
            best, best_doc = 0.0, None
            for d in repo.find({"status": "OPEN", "embedding": {"$exists": True}}, limit=self.SCAN_LIMIT, sort=[("lastSeenAt", -1)]):
                s = cosine(vector, d["embedding"])
                if s > best:
                    best, best_doc = s, d
            if best_doc is not None and best >= self._threshold:
                hit = best_doc
        if hit is not None:
            updated = repo.find_one_and_update({"_id": hit["_id"]}, {"$inc": {"occurrences": 1}, "$set": {"lastSeenAt": utcnow()}})
            return DedupResult(hit["_id"], False, int(updated["occurrences"]), hit["canonicalQuestion"])
        try:
            gid = repo.insert_one(
                {
                    "questionHash": qh, "canonicalQuestion": question.strip()[:500], "embedding": vector,
                    "occurrences": 1, "status": "OPEN", "lastSeenAt": utcnow(),
                }
            )
        except DuplicateKeyError:  # concurrent request created it first
            again = repo.find_one({"questionHash": qh, "status": "OPEN"})
            updated = repo.find_one_and_update({"_id": again["_id"]}, {"$inc": {"occurrences": 1}})
            return DedupResult(again["_id"], False, int(updated["occurrences"]), again["canonicalQuestion"])
        return DedupResult(gid, True, 1, question.strip()[:500])

    def resolve(self, tenant: TenantContext, gap_id: ObjectId, status: str = "ANSWERED") -> None:
        GapRepository(self._db, tenant).update_one({"_id": gap_id}, {"$set": {"status": status}})
