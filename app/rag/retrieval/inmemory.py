"""DEVELOPMENT / TEST ONLY searchers over a (mongomock) `chunks` collection.

These emulate the *semantics* of the Atlas stages (tenant + model + version
pre-filter, cosine ranking, keyword scoring) so the pipeline can be exercised
without Atlas. They are NOT evidence that Atlas Vector Search works.
"""

from __future__ import annotations

import re

from pymongo.database import Database

from app.rag.retrieval.lexical_search import LexicalSearcher
from app.rag.retrieval.vector_search import CHUNKS_COLLECTION, LIVE, VectorSearcher, cosine, to_retrieved


def _matches(doc, tenant, embedding_model, version, exact):
    if doc.get("workspaceId") != tenant.workspace_id or doc.get("knowledgeBaseId") != tenant.knowledge_base_id:
        return False
    if embedding_model is not None and doc.get("embeddingModel") != embedding_model:
        return False
    if doc.get("retiredVersion", LIVE) <= version:
        return False
    kv = doc.get("knowledgeVersion", 0)
    return kv == version if exact else kv <= version


class InMemoryVectorSearcher(VectorSearcher):
    def __init__(self, db: Database) -> None:
        self._col = db[CHUNKS_COLLECTION]

    def search(self, tenant, vector, *, embedding_model, version, top_k, candidates, exact_version=False):
        scored = []
        for d in self._col.find({}):
            if _matches(d, tenant, embedding_model, version, exact_version):
                scored.append((cosine(vector, d["embedding"]), d))
        scored.sort(key=lambda p: p[0], reverse=True)
        out = []
        for sim, d in scored[:top_k]:
            d = {k: v for k, v in d.items() if k != "embedding"}
            out.append(to_retrieved(d, similarity=sim, retrieval=["vector"]))
        return out


class InMemoryLexicalSearcher(LexicalSearcher):
    def __init__(self, db: Database) -> None:
        self._col = db[CHUNKS_COLLECTION]

    def search(self, tenant, query, *, query_vector, embedding_model, version, limit):
        terms = set(re.findall(r"\w+", query.lower()))
        scored = []
        for d in self._col.find({}):
            if not _matches(d, tenant, embedding_model, version, False):
                continue
            words = re.findall(r"\w+", d["text"].lower())
            score = sum(words.count(t) for t in terms)
            if score:
                scored.append((float(score), d))
        scored.sort(key=lambda p: p[0], reverse=True)
        return [
            to_retrieved({k: v for k, v in d.items() if k != "embedding"},
                         similarity=cosine(query_vector, d["embedding"]), lexical_score=s, retrieval=["lexical"])
            for s, d in scored[:limit]
        ]
