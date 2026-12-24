import asyncio
import threading
import time

import pytest

from app.config.settings import ConfigurationError
from app.rag.embeddings.embedding_service import EmbeddingInputTooLong, SentenceTransformerProvider, get_embedding_provider
from app.utils.exceptions import ProviderError
from tests.conftest import make_settings
from tests.fixtures.support import HashingEmbedder


def test_hashing_embedder_dimension_and_normalisation():
    e = HashingEmbedder()
    v = e.embed_documents(["shipping takes five days", "refund policy"])
    assert len(v) == 2 and all(len(x) == 384 for x in v)
    assert abs(sum(x * x for x in v[0]) - 1.0) < 1e-6


def test_validate_vectors_rejects_wrong_dimension():
    with pytest.raises(ProviderError, match="dimension"):
        HashingEmbedder().validate_vectors([[0.1] * 10])


def test_oversize_input_is_an_error_not_silent_truncation():
    with pytest.raises(EmbeddingInputTooLong):
        HashingEmbedder().embed_documents(["word " * 400])


def test_settings_defaults_target_minilm_384():
    s = make_settings()
    assert s.embedding_model_name == "sentence-transformers/all-MiniLM-L6-v2" and s.embedding_dim == 384
    assert s.embedding_device == "cpu" and s.embedding_batch_size == 32


def test_provider_is_lazy_and_shared():
    s = make_settings()
    p1, p2 = get_embedding_provider(s), get_embedding_provider(s)
    assert p1 is p2 and p1._model is None  # nothing loaded until first use


def test_unknown_provider_rejected():
    with pytest.raises(ValueError):
        make_settings(embedding_provider="nope")


def test_dimension_mismatch_detected_on_load(monkeypatch):
    class FakeST:
        max_seq_length = 256
        def __init__(self, *a, **k): pass
        def get_sentence_embedding_dimension(self): return 768

    import sentence_transformers
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeST)
    p = SentenceTransformerProvider("some/model", 384)
    with pytest.raises(ConfigurationError, match="768"):
        p.warmup()


def test_async_embedding_does_not_block_event_loop():
    class Slow(HashingEmbedder):
        def embed_documents(self, texts):
            time.sleep(0.3)
            return super().embed_documents(texts)

    async def scenario():
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        t = asyncio.create_task(ticker())
        await Slow().aembed_documents(["hello world"])
        t.cancel()
        return ticks

    assert asyncio.run(scenario()) > 10  # loop kept running while the embedder slept in a worker thread


def test_model_load_is_thread_safe(monkeypatch):
    loads = []

    class FakeST:
        max_seq_length = 256
        def __init__(self, *a, **k):
            loads.append(1); time.sleep(0.05)
        def get_sentence_embedding_dimension(self): return 384

    import sentence_transformers
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeST)
    p = SentenceTransformerProvider("m", 384)
    ts = [threading.Thread(target=p.warmup) for _ in range(6)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(loads) == 1 and p.max_input_tokens == 254
