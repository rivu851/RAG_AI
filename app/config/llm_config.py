"""Configurable LLM provider interface.

Business logic depends only on `LLMProvider`; the concrete provider is picked
from `LLM_PROVIDER`. Add a provider by subclassing and registering it in
`_REGISTRY`.
"""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import httpx

from app.config.settings import ConfigurationError, Settings
from app.utils.exceptions import ProviderError

logger = logging.getLogger(__name__)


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

    RETRY_STATUS = frozenset({429, 500, 502, 503, 504})

    def __init__(self, api_key: str, model: str, timeout: float = 60.0, *, max_retries: int = 3, max_wait: float = 20.0,
                 transport: httpx.BaseTransport | None = None, sleep: Callable[[float], None] = time.sleep) -> None:
        self._model = model
        self._max_retries, self._max_wait, self._sleep = max_retries, max_wait, sleep
        self._client = httpx.Client(
            transport=transport,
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

    @staticmethod
    def _server_delay(resp: httpx.Response) -> float | None:
        """How long the API asks us to wait: Retry-After header, or `retryDelay` in the error details."""
        try:
            if header := resp.headers.get("retry-after"):
                return float(header)
            resp.read()
            for d in resp.json()["error"].get("details", []):
                if delay := d.get("retryDelay"):
                    return float(str(delay).rstrip("s"))
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        return None

    def _send(self, method: str, url: str, *, stream: bool = False, **kwargs) -> httpx.Response:
        """Send with bounded retries for rate limits, server errors and network failures. Raises ProviderError."""
        timeouts = 0
        for attempt in range(self._max_retries + 1):
            delay = float(2**attempt)
            try:
                resp = self._client.send(self._client.build_request(method, url, **kwargs), stream=stream)
            except httpx.TransportError as exc:
                timeouts += isinstance(exc, httpx.TimeoutException)
                reason, retry = type(exc).__name__, timeouts < 2  # one repeat: each timeout already cost a full wait
            else:
                if resp.is_success:
                    return resp
                wanted = self._server_delay(resp)
                resp.close()
                delay = delay if wanted is None else wanted
                reason = f"HTTP {resp.status_code}"
                retry = resp.status_code in self.RETRY_STATUS and delay <= self._max_wait  # a visitor cannot wait longer
            if not retry or attempt == self._max_retries:
                raise ProviderError(f"The language model provider failed ({reason})")
            logger.warning("llm_retry", extra={"reason": reason, "delaySeconds": delay})
            self._sleep(delay)
        raise ProviderError("The language model provider failed")  # unreachable

    def generate(self, prompt: str, *, system: str | None = None, temperature: float = 0.2) -> str:
        return self.complete(prompt, system=system, temperature=temperature).text

    def complete(self, prompt, *, system=None, temperature=0.2, max_output_tokens=None) -> LLMResult:
        resp = self._send("POST", f"/models/{self._model}:generateContent", json=self._body(prompt, system, temperature, max_output_tokens))
        payload = resp.json()
        return LLMResult(self._text(payload), self._usage(payload))

    def stream(self, prompt, *, system=None, temperature=0.2, max_output_tokens=None) -> Iterator[LLMChunk]:
        # Retries happen before the first byte only; a stream that breaks midway is not repeated.
        resp = self._send(
            "POST", f"/models/{self._model}:streamGenerateContent", stream=True, params={"alt": "sse"},
            json=self._body(prompt, system, temperature, max_output_tokens),
        )
        try:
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
        finally:
            resp.close()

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
