"""External REST adapter with destination allowlisting, scoped auth, timeouts and response caps.

Only endpoints explicitly registered on the tool (config.baseUrl + config.path + config.method) can be called;
the LLM supplies only parameter VALUES, which are validated against the tool input schema first.
Connections go through PinnedIPTransport so DNS answers are validated and the validated IP is the one used."""

from __future__ import annotations

import ipaddress
import json
import time
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from app.agentic.tools.base import AdapterContext, AdapterTimeout, ToolAdapter, ToolOutcome
from app.rag.ingestion.pinned_transport import PinnedIPTransport
from app.rag.ingestion.safe_fetch import Resolver, host_allowed, system_resolver
from app.utils.exceptions import ConfigurationError, ToolError, UnsafeUrlError

MAX_RESPONSE_BYTES = 256 * 1024
ALLOWED_METHODS = {"GET", "POST", "PUT", "PATCH"}
_PLACEHOLDER = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


class RestApiAdapter(ToolAdapter):
    adapter_type = "rest_api"

    def __init__(self, allowed_hosts: list[str], *, resolver: Resolver = system_resolver, transport: httpx.BaseTransport | None = None) -> None:
        self.allowed_hosts = [h.lower() for h in allowed_hosts]
        self._resolver, self._transport = resolver, transport

    def _build(self, tool, args: dict[str, Any]) -> tuple[str, str, dict, Any]:
        cfg = tool.config
        base, path, method = str(cfg.get("baseUrl", "")), str(cfg.get("path", "")), str(cfg.get("method", "")).upper()
        if method not in ALLOWED_METHODS:
            raise ToolError(f"HTTP method '{method}' is not allowed")
        parts = urlsplit(base)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise UnsafeUrlError("REST tools must use https URLs without credentials")
        host = parts.hostname.lower()
        try:
            ipaddress.ip_address(host)
            raise UnsafeUrlError("REST tools must use hostnames, not IP literals")
        except ValueError:
            pass
        if not host_allowed(host, self.allowed_hosts):
            raise UnsafeUrlError(f"Host '{host}' is not in the REST destination allowlist")
        if not path.startswith("/") or ".." in path or "//" in path or "?" in path or "#" in path:
            raise ToolError("Invalid endpoint path")
        remaining = dict(args)

        def sub(m: re.Match) -> str:
            name = m.group(1)
            if name not in remaining:
                raise ToolError(f"Missing path parameter '{name}'")
            return quote(str(remaining.pop(name)), safe="")

        url = f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}{_PLACEHOLDER.sub(sub, path)}"
        query = body = None
        if method == "GET":
            query = {k: v for k, v in remaining.items() if isinstance(v, (str, int, float, bool))}
        else:
            body = remaining
        return method, url, query or {}, body

    execution_mode = "deadline"  # httpx deadlines are enforced on the socket and by a total-time check; nothing is left running

    def execute(self, tool, args, ctx):
        method, url, query, body = self._build(tool, args)
        deadline = time.monotonic() + tool.timeoutSeconds
        headers = {"Accept": "application/json", "User-Agent": "ragbot-agent/1"}
        secret = ctx.secret or {}
        if tool.credentialRef:
            if not secret:
                raise ConfigurationError("Credentials for this integration are not available")
            if "bearerToken" in secret:
                headers["Authorization"] = f"Bearer {secret['bearerToken']}"
            elif "apiKey" in secret:
                headers[str(secret.get("headerName", "X-API-Key"))] = str(secret["apiKey"])
        if ctx.idempotency_key and tool.supportsIdempotencyKey:
            headers["Idempotency-Key"] = ctx.idempotency_key
        transport = PinnedIPTransport(self._resolver, inner=self._transport)  # always validates + pins; `_transport` is only the inner hop (tests)
        try:
            timeout = httpx.Timeout(tool.timeoutSeconds, connect=min(5.0, tool.timeoutSeconds))
            with httpx.Client(transport=transport, timeout=timeout, follow_redirects=False) as client:  # redirects are NOT followed
                with client.stream(method, url, params=query or None, json=body, headers=headers) as resp:
                    chunks, size = [], 0
                    for part in resp.iter_bytes():
                        if time.monotonic() > deadline:  # per-read timeouts alone would let a slow-drip response run forever
                            raise AdapterTimeout("External API exceeded its total deadline", request_sent=True)
                        size += len(part)
                        if size > MAX_RESPONSE_BYTES:
                            raise ToolError("Response too large")
                        chunks.append(part)
                    status = resp.status_code
        except (httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ConnectError) as exc:  # nothing was sent: definitively not performed
            raise ToolError("External API unreachable", retryable=True) from exc
        except (httpx.TimeoutException, httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError) as exc:  # sent; outcome unknown
            raise AdapterTimeout("External API did not answer in time", request_sent=True) from exc
        except httpx.TransportError as exc:
            raise ToolError("External API unreachable", retryable=True) from exc
        raw = b"".join(chunks)
        if 300 <= status < 400:
            raise ToolError("External API attempted a redirect (not followed)")
        if status >= 500 or status == 429:
            raise ToolError(f"External API returned {status}", retryable=True)
        if status >= 400:
            raise ToolError(f"External API rejected the request ({status})")
        try:
            data = json.loads(raw or b"{}")
        except json.JSONDecodeError as exc:
            raise ToolError("External API returned invalid JSON") from exc
        if not isinstance(data, dict):
            data = {"data": data}
        return ToolOutcome(data, side_effect_performed=method != "GET")


class MockRestAdapter(ToolAdapter):
    """Local/test adapter: handlers are registered by name and referenced from tool.config.mockHandler."""

    adapter_type = "rest_api"
    is_mock = True

    def __init__(self) -> None:
        self.handlers: dict[str, Callable[[dict, str], dict]] = {}
        self.calls: list[tuple[str, dict]] = []

    def register(self, name: str, fn: Callable[[dict, str], dict]) -> None:
        self.handlers[name] = fn

    def execute(self, tool, args, ctx):
        name = tool.config.get("mockHandler")
        fn = self.handlers.get(name or "")
        if fn is None:
            raise ConfigurationError(f"No mock handler '{name}' registered")
        self.calls.append((tool.toolId, dict(args)))
        out = fn(args, ctx.workspace_id)
        return ToolOutcome(out, side_effect_performed=bool(tool.sideEffects))
