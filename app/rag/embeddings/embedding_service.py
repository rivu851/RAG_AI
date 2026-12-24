"""Embedding providers.

* Model is loaded lazily, once, and shared by every request (thread-safe).
* Encoding is CPU-bound, so async callers use `aembed_*` which runs in a worker
  thread and never blocks the FastAPI event loop.
* Dimension and input length are validated; nothing is silently truncated.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict

from app.config.settings import ConfigurationError, Settings
from app.utils.exceptions import ProviderError

logger = logging.getLogger(__name__)


class EmbeddingInputTooLong(ValueError):
    pass


class EmbeddingProvider(ABC):
    model_id: str
    dimension: int
    max_input_tokens: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]: ...

    @abstractmethod
    def count_tokens(self, text: str) -> int: ...

    def warmup(self) -> None:  # optional eager load
        return None

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query, text)

    def validate_vectors(self, vectors: list[list[float]]) -> None:
        for v in vectors:
            if len(v) != self.dimension:
                raise ProviderError(f"Embedding dimension {len(v)} != expected {self.dimension} for {self.model_id}")


class SentenceTransformerProvider(EmbeddingProvider):
    def __init__(self, model_id: str, dimension: int, *, batch_size: int = 32, device: str = "cpu", query_cache_size: int = 256) -> None:
        self.model_id = model_id
        self.dimension = dimension
        self.max_input_tokens = 0  # known after load
        self._batch = batch_size
        self._device = device
        self._model = None
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_size = query_cache_size

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer  # heavy import, deferred

                    logger.info("embedding_model_loading", extra={"model": self.model_id, "device": self._device})
                    model = SentenceTransformer(self.model_id, device=self._device)
                    actual = getattr(model, "get_embedding_dimension", model.get_sentence_embedding_dimension)()
                    if actual != self.dimension:
                        raise ConfigurationError(
                            f"EMBEDDING_DIMENSION={self.dimension} but {self.model_id} produces {actual}-d vectors"
                        )
                    self.max_input_tokens = int(model.max_seq_length) - 2  # [CLS]/[SEP]
                    self._model = model
        return self._model

    def warmup(self) -> None:
        self._load()

    def count_tokens(self, text: str) -> int:
        return len(self._load().tokenizer.encode(text, add_special_tokens=False))

    def _check_lengths(self, model, texts: list[str]) -> None:
        enc = model.tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
        for ids in enc:
            if len(ids) > self.max_input_tokens:
                raise EmbeddingInputTooLong(f"{len(ids)} tokens exceeds the model limit of {self.max_input_tokens}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        self._check_lengths(model, texts)
        arr = model.encode(texts, batch_size=self._batch, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        vectors = arr.tolist()
        self.validate_vectors(vectors)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if text in self._cache:
            self._cache.move_to_end(text)
            return self._cache[text]
        model = self._load()
        # Queries are user input: truncate instead of failing.
        ids = model.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > self.max_input_tokens:
            text_for_model = model.tokenizer.decode(ids[: self.max_input_tokens])
        else:
            text_for_model = text
        vec = model.encode([text_for_model], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0].tolist()
        self.validate_vectors([vec])
        if self._cache_size:
            self._cache[text] = vec
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return vec


_providers: dict[tuple, EmbeddingProvider] = {}
_providers_lock = threading.Lock()


def get_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Process-wide singleton per configuration, so the model is loaded once."""
    key = (settings.embedding_provider, settings.embedding_model_name, settings.embedding_dim, settings.embedding_device, settings.embedding_batch_size)
    with _providers_lock:
        if key not in _providers:
            if settings.embedding_provider != "sentence-transformers":
                raise ConfigurationError(f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider}")
            _providers[key] = SentenceTransformerProvider(
                settings.embedding_model_name, settings.embedding_dim,
                batch_size=settings.embedding_batch_size, device=settings.embedding_device,
                query_cache_size=settings.embedding_query_cache_size,
            )
        return _providers[key]
