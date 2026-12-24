"""SSRF-hardened HTTP fetching.

Every hop (initial URL and each redirect) is validated:
  * scheme must be http/https, no credentials in the URL, only ports 80/443/8080/8443
  * host must match the domain allowlist (request-level and optional global one)
  * every DNS answer must be a public address (loopback/private/link-local/
    multicast/reserved/unspecified/IPv4-mapped-private are all blocked)
Redirects are followed manually (never by httpx) so they are re-validated.
Response bodies are streamed with a hard byte cap.

DNS rebinding: the default transport (`PinnedIPTransport`) resolves the host itself,
validates every answer and connects to that exact IP, so the connection cannot be
redirected after validation. Network-level egress rules that block private ranges are
still REQUIRED in production as defence in depth (proxies, IPv6 oddities, library bugs).
"""

from __future__ import annotations

import ipaddress
import logging
import socket
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx

from app.utils.exceptions import InvalidContentError, UnsafeUrlError

logger = logging.getLogger(__name__)

ALLOWED_PORTS = {None, 80, 443, 8080, 8443}
Resolver = Callable[[str], list[str]]


def system_resolver(host: str) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeUrlError(f"DNS resolution failed for {host}") from exc
    return sorted({info[4][0] for info in infos})


def is_public_ip(ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip.split("%")[0])
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return not (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
        or (isinstance(addr, ipaddress.IPv4Address) and addr in ipaddress.ip_network("100.64.0.0/10"))  # CGNAT
    ) and addr.is_global


def host_allowed(host: str, allowed: list[str]) -> bool:
    host = host.lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in allowed)


@dataclass
class FetchResult:
    url: str  # final URL after redirects
    status: int
    content_type: str
    body: bytes
    redirects: list[str]


class SafeFetcher:
    def __init__(
        self,
        *,
        allowed_domains: list[str],
        global_allowlist: list[str] | None = None,
        user_agent: str = "RAGBOT-Crawler/1.0",
        timeout: float = 10.0,
        max_bytes: int = 5_000_000,
        max_redirects: int = 5,
        resolver: Resolver = system_resolver,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._allowed = [d.lower() for d in allowed_domains]
        self._global = [d.lower() for d in (global_allowlist or [])]
        self._max_bytes = max_bytes
        self._max_redirects = max_redirects
        self._resolver = resolver
        if transport is None:
            from app.rag.ingestion.pinned_transport import PinnedIPTransport

            transport = PinnedIPTransport(resolver)  # connect to the validated IP: closes the DNS-rebinding window
        self._client = httpx.Client(
            headers={"User-Agent": user_agent, "Accept": "text/html,application/xhtml+xml,text/plain,application/xml;q=0.9,*/*;q=0.1"},
            timeout=timeout,
            follow_redirects=False,
            transport=transport,
            trust_env=False,  # ignore proxy env vars that could bypass our checks
        )

    # -- policy -----------------------------------------------------------
    def validate_url(self, url: str) -> str:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https"):
            raise UnsafeUrlError("Only http(s) URLs are allowed")
        if not parts.hostname:
            raise UnsafeUrlError("URL has no host")
        if parts.username or parts.password:
            raise UnsafeUrlError("Credentials in URLs are not allowed")
        try:
            port = parts.port
        except ValueError as exc:
            raise UnsafeUrlError("Invalid port") from exc
        if port not in ALLOWED_PORTS:
            raise UnsafeUrlError(f"Port {port} is not allowed")
        host = parts.hostname.lower().rstrip(".")
        if not self._allowed or not host_allowed(host, self._allowed):
            raise UnsafeUrlError(f"Domain {host} is not in the allowed domains")
        if self._global and not host_allowed(host, self._global):
            raise UnsafeUrlError(f"Domain {host} is not permitted by the global allowlist")
        self._check_dns(host)
        return url

    def is_allowed_host(self, url: str) -> bool:
        host = (urlsplit(url).hostname or "").lower()
        return bool(host) and host_allowed(host, self._allowed)

    def _check_dns(self, host: str) -> None:
        try:
            ipaddress.ip_address(host)
            addresses = [host]  # literal IP: validate directly
        except ValueError:
            addresses = self._resolver(host)
        if not addresses:
            raise UnsafeUrlError(f"No DNS records for {host}")
        bad = [a for a in addresses if not is_public_ip(a)]
        if bad:
            raise UnsafeUrlError(f"{host} resolves to a non-public address")

    # -- fetching ---------------------------------------------------------
    def fetch(self, url: str, *, accept_types: tuple[str, ...] | None = None) -> FetchResult:
        redirects: list[str] = []
        current = url
        for _ in range(self._max_redirects + 1):
            self.validate_url(current)
            with self._client.stream("GET", current) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        raise InvalidContentError("Redirect without Location header")
                    current = urljoin(current, location)
                    redirects.append(current)
                    continue
                ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                if accept_types is not None and resp.status_code == 200 and not any(ctype.startswith(t) for t in accept_types):
                    raise InvalidContentError(f"Unsupported content type: {ctype or 'unknown'}")
                declared = resp.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > self._max_bytes:
                    raise InvalidContentError("Response exceeds the size limit")
                body = bytearray()
                for piece in resp.iter_bytes():
                    body.extend(piece)
                    if len(body) > self._max_bytes:
                        raise InvalidContentError("Response exceeds the size limit")
                return FetchResult(current, resp.status_code, ctype, bytes(body), redirects)
        raise UnsafeUrlError("Too many redirects")

    def close(self) -> None:
        self._client.close()
