"""Configurable LLM provider interface.

Business logic depends only on `LLMProvider`; the concrete provider is picked
from `LLM_PROVIDER`. Add a provider by subclassing and registering it in
`_REGISTRY`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import httpx

from app.config.settings import ConfigurationError, Settings


class LLMProvider(ABC):
    name: str

    @abstractmethod
    def generate(self, prompt: str, *, system: str | None = None, temperature: float = 0.2) -> str:
        """Return the completion text for a prompt."""

    @abstractmethod
    def health_check(self) -> None:
        """Raise if the provider is unreachable or misconfigured."""


class GeminiProvider(LLMProvider):
    name = "gemini"
    _BASE = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, api_key: str, model: str, timeout: float = 30.0) -> None:
        self._model = model
        self._client = httpx.Client(
            base_url=self._BASE,
            headers={"x-goog-api-key": api_key},  # header, never in the URL
            timeout=timeout,
        )

    def generate(self, prompt: str, *, system: str | None = None, temperature: float = 0.2) -> str:
        body: dict = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        resp = self._client.post(f"/models/{self._model}:generateContent", json=body)
        resp.raise_for_status()
        parts = resp.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts)

    def health_check(self) -> None:
        self._client.get(f"/models/{self._model}").raise_for_status()


def _build_gemini(settings: Settings) -> LLMProvider:
    if settings.gemini_api_key is None or not settings.llm_model:
        raise ConfigurationError("GEMINI_API_KEY and LLM_MODEL are required for the gemini provider")
    return GeminiProvider(settings.gemini_api_key.get_secret_value(), settings.llm_model)


_REGISTRY: dict[str, Callable[[Settings], LLMProvider]] = {"gemini": _build_gemini}


def get_llm_provider(settings: Settings) -> LLMProvider:
    try:
        return _REGISTRY[settings.llm_provider](settings)
    except KeyError as exc:
        raise ConfigurationError(f"Unknown LLM_PROVIDER: {settings.llm_provider}") from exc
