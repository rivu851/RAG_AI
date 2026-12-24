"""REAL-service integration tests.

These touch real infrastructure and are skipped (and therefore reported as UNVERIFIED) unless it is
available. Run with `pytest -rs tests/integration/test_real_services.py` to see the skip reasons.

  * real embeddings : downloads/loads sentence-transformers/all-MiniLM-L6-v2 (needs the model cached or network)
  * Atlas           : needs MONGODB_URI of an Atlas cluster with the vector index created
                      (python scripts/create_atlas_indexes.py --wait 180) and RAGBOT_TEST_ATLAS=1
  * Redis/Celery    : needs a reachable Redis at REDIS_URL
  * Gemini          : needs GEMINI_API_KEY + LLM_MODEL
"""

import os
import time

import pytest

from app.config.settings import Settings
from app.rag.embeddings.embedding_service import SentenceTransformerProvider
from app.rag.ingestion.chunker import Chunker


def _real_settings() -> Settings:
    return Settings()  # reads .env / environment


# ---------------------------------------------------------------- embeddings
@pytest.fixture(scope="module")
def real_embedder():
    p = SentenceTransformerProvider("sentence-transformers/all-MiniLM-L6-v2", 384, batch_size=8, device="cpu")
    try:
        p.warmup()
    except Exception as exc:  # no network / not cached
        pytest.skip(f"real embedding model unavailable: {type(exc).__name__}: {exc}")
    return p


def test_real_minilm_dimension_normalisation_and_limits(real_embedder):
    v = real_embedder.embed_documents(["Standard shipping takes five business days.", "Refunds are issued within thirty days."])
    assert len(v) == 2 and all(len(x) == 384 for x in v)
    assert abs(sum(x * x for x in v[0]) - 1.0) < 1e-3  # normalised
    assert real_embedder.max_input_tokens == 254
    q = real_embedder.embed_query("how long does delivery take?")
    sim = lambda a, b: sum(x * y for x, y in zip(a, b))
    assert sim(q, v[0]) > sim(q, v[1])  # semantic ordering, not just lexical overlap
    assert real_embedder.embed_query("how long does delivery take?") is q  # query cache


def test_real_tokenizer_chunks_fit_the_model(real_embedder):
    text = " ".join(f"Sentence {i} explains feature number {i} of the product in considerable detail." for i in range(120))
    from app.rag.types import ParsedDocument, Section

    ch = Chunker(real_embedder.count_tokens, max_tokens=500, model_max_tokens=real_embedder.max_input_tokens + 2)
    chunks = ch.chunk_document(ParsedDocument("T", [Section(text, ["H"])]))
    assert chunks and all(c.token_count <= 254 for c in chunks)
    real_embedder.embed_documents([c.text for c in chunks])  # would raise EmbeddingInputTooLong otherwise


# ---------------------------------------------------------------- Atlas
ATLAS = bool(os.getenv("MONGODB_URI")) and os.getenv("RAGBOT_TEST_ATLAS") == "1"


@pytest.mark.skipif(not ATLAS, reason="UNVERIFIED: set MONGODB_URI (Atlas) and RAGBOT_TEST_ATLAS=1; run scripts/create_atlas_indexes.py first")
def test_real_atlas_vector_search_end_to_end(real_embedder):
    from app.config.database import MongoManager
    from app.rag.indexing import KnowledgeIndexer
    from app.rag.retrieval.vector_search import AtlasVectorSearcher
    from app.repositories.knowledge import SourceRepository
    from app.rag.types import ParsedDocument, Section
    from app.schemas.tenant import TenantContext
    import uuid

    s = _real_settings()
    mongo = MongoManager(s)
    mongo.ping()
    tenant = TenantContext(workspaceId=f"test-{uuid.uuid4().hex[:8]}", assistantId="a", knowledgeBaseId="kb")
    other = TenantContext(workspaceId=f"test-{uuid.uuid4().hex[:8]}", assistantId="a", knowledgeBaseId="kb")
    searcher = AtlasVectorSearcher(mongo.db, s.mongodb_vector_index)
    chunker = Chunker(real_embedder.count_tokens, max_tokens=120, model_max_tokens=256)
    ix = KnowledgeIndexer(mongo.db, tenant, real_embedder, chunker, s.model_copy(update={"index_ready_timeout_seconds": 180}), searcher)
    sid = SourceRepository(mongo.db, tenant).register({"sourceType": "raw_text"})
    try:
        res = ix.index_documents(sid, [ParsedDocument("Shipping", [Section("Standard shipping takes five business days.", ["Shipping"])])])
        vec = real_embedder.embed_query("how many days does delivery take")
        hits = searcher.search(tenant, vec, embedding_model=real_embedder.model_id, version=res.knowledge_version, top_k=3, candidates=50)
        assert hits and "five business days" in hits[0].text and hits[0].similarity > 0.3
        assert searcher.search(other, vec, embedding_model=real_embedder.model_id, version=res.knowledge_version, top_k=3, candidates=50) == []
        assert searcher.search(tenant, vec, embedding_model=real_embedder.model_id, version=0, top_k=3, candidates=50) == []
    finally:
        for coll in ("chunks", "documents", "sources", "knowledge_state"):
            mongo.db[coll].delete_many({"workspaceId": {"$in": [tenant.workspace_id, other.workspace_id]}})
        mongo.close()


# ---------------------------------------------------------------- Redis / Celery
def _redis_up() -> bool:
    try:
        import redis

        redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"), socket_connect_timeout=1).ping()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _redis_up(), reason="UNVERIFIED: no reachable Redis at REDIS_URL")
def test_real_redis_ping():
    from app.config.redis import RedisManager

    RedisManager(_real_settings()).ping()


# ---------------------------------------------------------------- Gemini
@pytest.mark.skipif(not (os.getenv("GEMINI_API_KEY") and os.getenv("LLM_MODEL")), reason="UNVERIFIED: GEMINI_API_KEY / LLM_MODEL not set")
def test_real_gemini_complete_and_stream():
    from app.config.llm_config import get_llm_provider

    llm = get_llm_provider(_real_settings())
    res = llm.complete("Reply with the single word: pong", temperature=0)
    assert "pong" in res.text.lower()
    assert "".join(c.text for c in llm.stream("Say hello in one short sentence.")).strip()
