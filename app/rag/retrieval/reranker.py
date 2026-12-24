"""Optional cross-encoder reranking. Disabled unless RERANKER_MODEL is set."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod

from app.config.settings import Settings
from app.rag.types import RetrievedChunk


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Return chunks reordered best-first with `rerank_score` set."""


class CrossEncoderReranker(Reranker):
    def __init__(self, model_id: str, device: str = "cpu") -> None:
        self._model_id, self._device = model_id, device
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(self._model_id, device=self._device)
        return self._model

    def rerank(self, query, chunks):
        if len(chunks) < 2:
            return chunks
        scores = self._load().predict([(query, c.text) for c in chunks], show_progress_bar=False)
        for c, s in zip(chunks, scores):
            c.rerank_score = float(s)
        return sorted(chunks, key=lambda c: c.rerank_score, reverse=True)


def get_reranker(settings: Settings) -> Reranker | None:
    return CrossEncoderReranker(settings.reranker_model, settings.embedding_device) if settings.reranker_model else None
