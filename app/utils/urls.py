"""URL normalisation for deduplication and citation stability."""

from __future__ import annotations

import posixpath
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

_TRACKING = {"fbclid", "gclid", "msclkid", "mc_cid", "mc_eid", "ref", "igshid", "_ga"}
_DEFAULT_PORTS = {"http": 80, "https": 443}
_SKIP_EXT = (
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico", ".css", ".js", ".mp4", ".mp3",
    ".zip", ".gz", ".woff", ".woff2", ".ttf", ".xml.gz",
)


def normalize_url(url: str, base: str | None = None) -> str | None:
    """Return a canonical URL, or None if it is not a crawlable http(s) page URL."""
    if base:
        url = urljoin(base, url)
    parts = urlsplit(url.strip())
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None
    scheme, host = parts.scheme.lower(), parts.hostname.lower().rstrip(".")
    port = parts.port
    netloc = host if port in (None, _DEFAULT_PORTS[scheme]) else f"{host}:{port}"
    path = posixpath.normpath(parts.path) if parts.path else "/"
    if parts.path.endswith("/") and path != "/":
        path = path  # trailing slash dropped: /a/ and /a are the same page for our purposes
    if not path.startswith("/"):
        path = "/" + path
    if path.lower().endswith(_SKIP_EXT):
        return None
    query = sorted(
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING
    )
    return urlunsplit((scheme, netloc, path, urlencode(query), ""))  # fragment dropped
