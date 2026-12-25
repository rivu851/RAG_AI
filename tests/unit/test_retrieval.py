import pytest
from bson import ObjectId

from app.rag.retrieval.hybrid_search import HybridRetriever, dedupe_context, reciprocal_rank_fusion
from app.rag.retrieval.inmemory import InMemoryLexicalSearcher, InMemoryVectorSearcher
from app.rag.retrieval.lexical_search import build_lexical_pipeline
from app.rag.retrieval.reranker import Reranker
from app.rag.retrieval.vector_search import build_vector_pipeline
from app.rag.types import RetrievedChunk
from app.repositories.indexes import lexical_index_definition, vector_index_definition
from app.utils.exceptions import BadRequestError
import mongomock
from tests.fixtures.support import OTHER_KB, OTHER_WS, TENANT, HashingEmbedder

E = HashingEmbedder()
MODEL = E.model_id


def rc(cid, text="t", sim=0.5, version=1, h=None, **kw):
    return RetrievedChunk(cid, "d", "s", text, {}, 0, h or cid, version, similarity=sim, **kw)


def test_vector_pipeline_applies_tenant_filters_inside_vector_search_stage():
    pipe = build_vector_pipeline(TENANT, [0.1] * 384, index_name="idx", embedding_model=MODEL, version=7, top_k=5, candidates=50)
    stage = pipe[0]["$vectorSearch"]
    assert stage["index"] == "idx" and stage["path"] == "embedding" and stage["limit"] == 5 and stage["numCandidates"] == 50
    flt = stage["filter"]["$and"]
    assert {"workspaceId": {"$eq": "ws_1"}} in flt and {"knowledgeBaseId": {"$eq": "kb_1"}} in flt
    assert {"embeddingModel": {"$eq": MODEL}} in flt and {"knowledgeVersion": {"$lte": 7}} in flt
    assert "$match" not in str(pipe[1:])  # no post-filtering; the filter lives in the vector stage only
    assert pipe[1]["$project"]["embedding"] == 0


def test_vector_pipeline_exact_version_and_candidate_floor():
    stage = build_vector_pipeline(TENANT, [0.0], index_name="i", embedding_model=MODEL, version=3, top_k=10, candidates=2, exact_version=True)[0]["$vectorSearch"]
    assert {"knowledgeVersion": {"$eq": 3}} in stage["filter"]["$and"] and stage["numCandidates"] == 10


def test_lexical_pipeline_filters_tenant_and_version_inside_search_stage():
    stage = build_lexical_pipeline(TENANT, "refund", index_name="txt", embedding_model=MODEL, version=4, limit=9)[0]["$search"]
    f = stage["compound"]["filter"]
    assert {"equals": {"path": "workspaceId", "value": "ws_1"}} in f and {"equals": {"path": "knowledgeBaseId", "value": "kb_1"}} in f
    assert {"range": {"path": "knowledgeVersion", "lte": 4}} in f and {"equals": {"path": "embeddingModel", "value": MODEL}} in f


def test_index_definitions():
    d = vector_index_definition(384)["fields"]
    assert d[0] == {"type": "vector", "path": "embedding", "numDimensions": 384, "similarity": "cosine"}
    assert {f["path"] for f in d if f["type"] == "filter"} == {"workspaceId", "knowledgeBaseId", "knowledgeVersion", "retiredVersion", "embeddingModel"}
    assert lexical_index_definition()["mappings"]["fields"]["text"]["type"] == "string"


def test_rrf_prefers_documents_found_by_both_rankers():
    vec = [rc("a"), rc("b"), rc("c")]
    lex = [rc("c"), rc("a"), rc("d")]
    fused = reciprocal_rank_fusion([vec, lex])
    ids = [c.chunk_id for c in fused]
    assert ids[:2] == ["a", "c"] and set(ids) == {"a", "b", "c", "d"}
    assert fused[0].fused_score == pytest.approx(1 / 61 + 1 / 62)


def test_dedupe_context_exact_and_near_duplicates():
    a = rc("a", "Standard shipping takes five business days for all orders worldwide.", h="h1")
    b = rc("b", "different text entirely about refunds and receipts", h="h2")
    dup_hash = rc("c", "other words", h="h1")
    near = rc("d", "Standard shipping takes five business days for all orders worldwide!", h="h3")
    assert [c.chunk_id for c in dedupe_context([a, b, dup_hash, near])] == ["a", "b"]


def _seed(db, items):
    now = None
    for tenant, text, version, model in items:
        db["chunks"].insert_one({
            "workspaceId": tenant.workspace_id, "knowledgeBaseId": tenant.knowledge_base_id, "sourceId": ObjectId(), "documentId": ObjectId(),
            "text": text, "embedding": E.embed_query(text), "embeddingModel": model, "sourceVersion": 1, "knowledgeVersion": version,
            "chunkIndex": 0, "contentHash": text, "metadata": {"title": "T"},
        })


@pytest.fixture
def db():
    return mongomock.MongoClient()["r"]


def retriever(db, lexical=True, **kw):
    return HybridRetriever(InMemoryVectorSearcher(db), InMemoryLexicalSearcher(db) if lexical else None, embedding_model=MODEL, min_score=0.3, **kw)


def test_isolation_by_tenant_version_and_model(db):
    _seed(db, [
        (TENANT, "shipping takes five business days", 1, MODEL),
        (TENANT, "shipping takes ten business days unpublished", 5, MODEL),  # newer than published
        (OTHER_KB, "shipping takes seven business days other kb", 1, MODEL),
        (OTHER_WS, "shipping takes nine business days other workspace", 1, MODEL),
        (TENANT, "shipping takes three business days wrong model", 1, "other/model"),
    ])
    q = "how many business days shipping take"
    r = retriever(db).retrieve(TENANT, q, E.embed_query(q), knowledge_version=2, mode="hybrid")
    assert [c.text for c in r.chunks] == ["shipping takes five business days"]
    r5 = retriever(db).retrieve(TENANT, q, E.embed_query(q), knowledge_version=5)
    assert len(r5.chunks) == 2 and r5.knowledge_version == 5
    assert retriever(db).retrieve(TENANT, q, E.embed_query(q), knowledge_version=0).chunks == []


def test_vector_only_when_lexical_not_configured(db):
    _seed(db, [(TENANT, "refund policy thirty days", 1, MODEL)])
    r = retriever(db, lexical=False)
    assert r.resolve_mode(None) == "vector" and r.resolve_mode("hybrid") == "vector"
    with pytest.raises(BadRequestError):
        r.resolve_mode("keyword")
    res = r.retrieve(TENANT, "refund policy", E.embed_query("refund policy"), knowledge_version=1)
    assert res.mode == "vector" and res.chunks[0].retrieval == ["vector"]


def test_hybrid_merges_vector_and_lexical_hits(db):
    _seed(db, [(TENANT, "refund policy thirty days receipt", 1, MODEL), (TENANT, "shipping rates worldwide delivery", 1, MODEL)])
    q = "refund"
    res = retriever(db).retrieve(TENANT, q, E.embed_query(q), knowledge_version=1, mode="hybrid", min_score=0.0)
    top = res.chunks[0]
    assert top.text.startswith("refund") and set(top.retrieval) == {"vector", "lexical"} and top.fused_score > 0


def test_keyword_mode(db):
    _seed(db, [(TENANT, "refund policy thirty days", 1, MODEL)])
    res = retriever(db).retrieve(TENANT, "refund", E.embed_query("refund"), knowledge_version=1, mode="keyword", min_score=0.0)
    assert res.mode == "keyword" and res.chunks[0].lexical_score == 1.0


def test_relevance_threshold_and_assessment(db):
    _seed(db, [(TENANT, "refund policy thirty days", 1, MODEL)])
    q = "completely unrelated astronomy question"
    res = retriever(db).retrieve(TENANT, q, E.embed_query(q), knowledge_version=1)
    a = res.assessment
    assert not a.sufficient and a.reason == "below_relevance_threshold" and a.retrieved == 1 and a.used == 0 and a.threshold == 0.3
    empty = retriever(db).retrieve(TENANT, q, E.embed_query(q), knowledge_version=0)
    assert empty.assessment.reason == "no_candidates"
    ok = retriever(db).retrieve(TENANT, "refund policy", E.embed_query("refund policy"), knowledge_version=1)
    assert ok.assessment.sufficient and ok.assessment.reason == "ok" and ok.assessment.best_score > 0.5


def test_top_k_is_configurable(db):
    _seed(db, [(TENANT, f"refund policy variant {i} number {i * 7}", 1, MODEL) for i in range(8)])
    q = "refund policy variant"
    assert len(retriever(db).retrieve(TENANT, q, E.embed_query(q), knowledge_version=1, top_k=3, min_score=0.0).chunks) == 3


def test_optional_reranker_reorders(db):
    _seed(db, [(TENANT, "refund policy alpha", 1, MODEL), (TENANT, "refund policy beta", 1, MODEL)])

    class Prefer(Reranker):
        def rerank(self, query, chunks):
            for c in chunks:
                c.rerank_score = 1.0 if "beta" in c.text else 0.0
            return sorted(chunks, key=lambda c: -c.rerank_score)

    r = HybridRetriever(InMemoryVectorSearcher(db), None, Prefer(), embedding_model=MODEL, min_score=0.0)
    res = r.retrieve(TENANT, "refund policy", E.embed_query("refund policy"), knowledge_version=1)
    assert res.chunks[0].text.endswith("beta") and res.chunks[0].rerank_score == 1.0 and "rerankMs" in res.timings_ms
