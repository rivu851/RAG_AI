"""Connection-level SSRF defence: resolve once, validate, and connect to the validated IP.

`PinnedIPTransport` wraps an httpx transport. For every request it resolves the host
itself, rejects any non-public answer, then rewrites the request to the chosen IP
literal while keeping the original `Host` header and TLS SNI/hostname verification.
Because the socket is opened to the very address that was validated, a DNS answer that
changes between "check" and "connect" (DNS rebinding) cannot redirect the connection.
"""

from __future__ import annotations

import ipaddress

import httpx

from app.rag.ingestion.safe_fetch import Resolver, is_public_ip, system_resolver
from app.utils.exceptions import UnsafeUrlError


class PinnedIPTransport(httpx.BaseTransport):
    def __init__(self, resolver: Resolver = system_resolver, inner: httpx.BaseTransport | None = None) -> None:
        self._resolver = resolver
        self._inner = inner or httpx.HTTPTransport(retries=0)

    def _pick_ip(self, host: str) -> str:
        try:
            ipaddress.ip_address(host)
            addresses = [host]
        except ValueError:
            addresses = self._resolver(host)
        if not addresses:
            raise UnsafeUrlError(f"No DNS records for {host}")
        if any(not is_public_ip(a) for a in addresses):
            raise UnsafeUrlError(f"{host} resolves to a non-public address")
        return addresses[0]

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        ip = self._pick_ip(host)
        if ip == host:
            return self._inner.handle_request(request)
        pinned = httpx.Request(
            request.method,
            request.url.copy_with(host=ip),
            headers=request.headers,
            stream=request.stream,
            extensions={**request.extensions, "sni_hostname": host.encode()},
        )
        # Keep the original authority for virtual hosting / cert checks.
        port = request.url.port
        pinned.headers["Host"] = host if port is None else f"{host}:{port}"
        return self._inner.handle_request(pinned)

    def close(self) -> None:
        self._inner.close()
