"""Builds the production RagPipeline from Settings (used by the API and Celery workers)."""

from __future__ import annotations

import threading
from functools import lru_cache

from app.config.database import MongoManager
from app.config.llm_config import LLMProvider, get_llm_provider
from app.config.settings import ConfigurationError, Settings
from app.rag.embeddings.embedding_service import get_embedding_provider
from app.rag.retrieval.hybrid_search import HybridRetriever
from app.rag.retrieval.lexical_search import AtlasLexicalSearcher
from app.rag.retrieval.reranker import get_reranker
from app.rag.retrieval.vector_search import AtlasVectorSearcher
from app.rag.rag_pipeline import RagPipeline
from app.services.backend_client import BackendClient
from app.services.knowledge_version import get_version_resolver
from app.services.storage_service import ObjectStorage

_lock = threading.Lock()


def build_pipeline(settings: Settings, mongo: MongoManager | None = None, backend: BackendClient | None = None) -> RagPipeline:
    mongo = mongo or MongoManager(settings)
    if not mongo.configured:
        raise ConfigurationError("MONGODB_URI is required for the knowledge pipeline")
    db = mongo.db
    backend = backend or BackendClient(settings)
    embedder = get_embedding_provider(settings)
    llm: LLMProvider | None = None
    if settings.gemini_api_key and settings.llm_model:
        llm = get_llm_provider(settings)
    retriever = HybridRetriever(
        AtlasVectorSearcher(db, settings.mongodb_vector_index),
        AtlasLexicalSearcher(db, settings.lexical_search_index) if settings.lexical_search_index else None,
        get_reranker(settings),
        embedding_model=embedder.model_id, min_score=settings.min_relevance_score, min_chunks=settings.min_evidence_chunks,
        default_top_k=settings.retrieval_top_k, candidates=settings.retrieval_candidates,
    )
    storage = lru_cache(maxsize=1)(lambda: ObjectStorage(settings))
    return RagPipeline(
        settings=settings, db=db, embedder=embedder, retriever=retriever, llm=llm, backend=backend,
        version_resolver=get_version_resolver(settings, db, backend), storage_factory=storage,
    )


_worker_pipeline: RagPipeline | None = None


def get_worker_pipeline(settings: Settings) -> RagPipeline:
    """One pipeline (and one embedding model) per worker process."""
    global _worker_pipeline
    with _lock:
        if _worker_pipeline is None:
            _worker_pipeline = build_pipeline(settings)
        return _worker_pipeline
