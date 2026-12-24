"""Configurable LLM provider interface.

Business logic depends only on `LLMProvider`; the concrete provider is picked
from `LLM_PROVIDER`. Add a provider by subclassing and registering it in
`_REGISTRY`.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import httpx

from app.config.settings import ConfigurationError, Settings


@dataclass
class LLMResult:
    text: str
    usage: dict[str, int] | None = None  # {"promptTokens", "completionTokens", "totalTokens"} when the provider reports it


@dataclass
class LLMChunk:
    text: str = ""
    usage: dict[str, int] | None = None  # set on the final chunk when available


class LLMProvider(ABC):
    name: str

    @abstractmethod
    def generate(self, prompt: str, *, system: str | None = None, temperature: float = 0.2) -> str:
        """Return the completion text for a prompt."""

    @abstractmethod
    def health_check(self) -> None:
        """Raise if the provider is unreachable or misconfigured."""

    # Additive API used by the RAG pipeline. Defaults wrap generate() so simple providers keep working.
    def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.2, max_output_tokens: int | None = None) -> LLMResult:
        return LLMResult(self.generate(prompt, system=system, temperature=temperature))

    def stream(self, prompt: str, *, system: str | None = None, temperature: float = 0.2, max_output_tokens: int | None = None) -> Iterator[LLMChunk]:
        res = self.complete(prompt, system=system, temperature=temperature, max_output_tokens=max_output_tokens)
        yield LLMChunk(res.text, res.usage)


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

    def _body(self, prompt, system, temperature, max_output_tokens) -> dict:
        cfg: dict = {"temperature": temperature}
        if max_output_tokens:
            cfg["maxOutputTokens"] = max_output_tokens
        body: dict = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": cfg}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return body

    @staticmethod
    def _usage(payload: dict) -> dict[str, int] | None:
        u = payload.get("usageMetadata")
        if not u:
            return None
        return {
            "promptTokens": u.get("promptTokenCount", 0),
            "completionTokens": u.get("candidatesTokenCount", 0),
            "totalTokens": u.get("totalTokenCount", 0),
        }

    @staticmethod
    def _text(payload: dict) -> str:
        cands = payload.get("candidates") or []
        if not cands:
            raise ValueError("Gemini returned no candidates" + (f" (blocked: {payload['promptFeedback']})" if "promptFeedback" in payload else ""))
        parts = (cands[0].get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts)

    def generate(self, prompt: str, *, system: str | None = None, temperature: float = 0.2) -> str:
        return self.complete(prompt, system=system, temperature=temperature).text

    def complete(self, prompt, *, system=None, temperature=0.2, max_output_tokens=None) -> LLMResult:
        resp = self._client.post(
            f"/models/{self._model}:generateContent", json=self._body(prompt, system, temperature, max_output_tokens)
        )
        resp.raise_for_status()
        payload = resp.json()
        return LLMResult(self._text(payload), self._usage(payload))

    def stream(self, prompt, *, system=None, temperature=0.2, max_output_tokens=None) -> Iterator[LLMChunk]:
        with self._client.stream(
            "POST", f"/models/{self._model}:streamGenerateContent", params={"alt": "sse"},
            json=self._body(prompt, system, temperature, max_output_tokens),
        ) as resp:
            resp.raise_for_status()
            usage = None
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                payload = json.loads(line[5:].strip())
                usage = self._usage(payload) or usage
                text = self._text(payload) if payload.get("candidates") else ""
                if text:
                    yield LLMChunk(text)
            yield LLMChunk("", usage)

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
