"""Website ingestion: single URL, bounded same-domain crawl, and sitemap crawl.

Always goes through `SafeFetcher` (SSRF/allowlist/redirect validation) and
honours robots.txt. Preserves page URL, title and heading path for citations.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup, Tag

from app.rag.ingestion.content_cleaner import clean_document, content_hash
from app.rag.ingestion.safe_fetch import SafeFetcher
from app.rag.types import ParsedDocument, Section
from app.utils.exceptions import InvalidContentError, UnsafeUrlError
from app.utils.urls import normalize_url

logger = logging.getLogger(__name__)

_DROP_TAGS = ["script", "style", "noscript", "template", "svg", "iframe", "nav", "footer", "header", "aside", "form", "button", "dialog"]
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_BLOCKS = ("p", "li", "pre", "blockquote", "td", "th", "dd", "dt", "figcaption", "tr")
_HTML_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
_XML_TYPES = ("application/xml", "text/xml", "application/xhtml")


def extract_page(html: str | bytes, url: str) -> tuple[ParsedDocument, list[str]]:
    """Parse HTML into heading-scoped sections plus outgoing links."""
    soup = BeautifulSoup(html, "lxml")
    links = [a["href"] for a in soup.find_all("a", href=True)]
    robots_meta = soup.find("meta", attrs={"name": "robots"})
    if robots_meta and "noindex" in (robots_meta.get("content") or "").lower():
        raise InvalidContentError("Page is marked noindex")

    title = ""
    og = soup.find("meta", attrs={"property": "og:title"})
    if og and og.get("content"):
        title = og["content"].strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()

    for t in soup(_DROP_TAGS):
        t.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    if not title:
        h1 = root.find("h1")
        title = h1.get_text(" ", strip=True) if h1 else (urlsplit(url).path.strip("/") or urlsplit(url).netloc)

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            sections.append(Section(text="\n".join(buf), headings=[h for _, h in stack]))
            buf.clear()

    for el in root.descendants:
        if not isinstance(el, Tag):
            continue
        if el.name in _HEADINGS:
            flush()
            level, text = _HEADINGS[el.name], el.get_text(" ", strip=True)
            if text:
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, text))
        elif el.name in _BLOCKS:
            if el.name in ("li", "p", "dd", "dt", "figcaption", "blockquote", "pre") and el.find(_BLOCKS):
                continue  # nested blocks are emitted by their own element
            if el.name == "tr":
                cells = [c.get_text(" ", strip=True) for c in el.find_all(["td", "th"])]
                text = " | ".join(c for c in cells if c)
            elif el.name in ("td", "th"):
                continue  # handled via its row
            else:
                text = el.get_text(" ", strip=True)
            if text:
                buf.append(("- " + text) if el.name == "li" else text)
    flush()
    if not sections:  # no block structure: fall back to plain text
        txt = root.get_text("\n", strip=True)
        if txt:
            sections.append(Section(text=txt, headings=[]))

    doc = ParsedDocument(title=title, sections=sections, source_url=url, source_type="website", metadata={"sourceUrl": url})
    canonical = soup.find("link", rel="canonical")
    if canonical and canonical.get("href"):
        doc.metadata["canonicalUrl"] = canonical["href"]
    return doc, links


def parse_sitemap(xml: bytes) -> tuple[list[str], list[str]]:
    """Return (page_urls, nested_sitemap_urls)."""
    soup = BeautifulSoup(xml, "xml")
    pages = [loc.get_text(strip=True) for u in soup.find_all("url") for loc in u.find_all("loc")]
    nested = [loc.get_text(strip=True) for s in soup.find_all("sitemap") for loc in s.find_all("loc")]
    return pages, nested


@dataclass
class CrawlReport:
    documents: list[ParsedDocument] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)  # {url, reason}


class WebsiteCrawler:
    def __init__(
        self,
        fetcher: SafeFetcher,
        *,
        user_agent: str = "RAGBOT-Crawler/1.0",
        respect_robots: bool = True,
        max_pages: int = 50,
        max_depth: int = 3,
        delay_seconds: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> None:
        self._f = fetcher
        self._ua = user_agent
        self._respect_robots = respect_robots
        self._max_pages = max_pages
        self._max_depth = max_depth
        self._delay = delay_seconds
        self._sleep = sleep
        self._robots: dict[str, RobotFileParser | None] = {}
        self._progress = on_progress or (lambda done, total: None)

    # -- robots -----------------------------------------------------------
    def _robots_for(self, url: str) -> RobotFileParser | None:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin in self._robots:
            return self._robots[origin]
        rp = RobotFileParser()
        try:
            res = self._f.fetch(f"{origin}/robots.txt")
            if res.status == 200:
                rp.parse(res.body.decode("utf-8", errors="replace").splitlines())
            elif 400 <= res.status < 500:
                rp.parse([])  # no robots.txt: everything allowed
            else:
                rp.parse(["User-agent: *", "Disallow: /"])  # 5xx: be conservative
        except (UnsafeUrlError, InvalidContentError):
            raise
        except Exception:  # network failure: be conservative
            logger.warning("robots_fetch_failed", extra={"origin": origin})
            rp.parse(["User-agent: *", "Disallow: /"])
        self._robots[origin] = rp
        return rp

    def allowed_by_robots(self, url: str) -> bool:
        if not self._respect_robots:
            return True
        rp = self._robots_for(url)
        return rp is None or rp.can_fetch(self._ua, url)

    def _crawl_delay(self, url: str) -> float:
        rp = self._robots.get(f"{urlsplit(url).scheme}://{urlsplit(url).netloc}")
        d = rp.crawl_delay(self._ua) if rp else None
        return min(float(d), 10.0) if d else self._delay

    # -- page -------------------------------------------------------------
    def fetch_page(self, url: str) -> tuple[ParsedDocument, list[str]]:
        norm = normalize_url(url)
        if not norm:
            raise UnsafeUrlError("Not a crawlable http(s) URL")
        self._f.validate_url(norm)
        if not self.allowed_by_robots(norm):
            raise UnsafeUrlError("Disallowed by robots.txt")
        res = self._f.fetch(norm, accept_types=_HTML_TYPES)
        if res.status != 200:
            raise InvalidContentError(f"HTTP {res.status} for {norm}")
        final = normalize_url(res.url) or norm
        doc, links = extract_page(res.body, final)
        doc.metadata["fetchedUrl"] = norm
        return doc, links

    # -- modes ------------------------------------------------------------
    def ingest_url(self, url: str) -> CrawlReport:
        report = CrawlReport()
        doc, _ = self.fetch_page(url)
        report.documents.append(clean_document(doc))
        self._progress(1, 1)
        return report

    def crawl(self, start_url: str, *, max_pages: int | None = None, max_depth: int | None = None) -> CrawlReport:
        max_pages = min(max_pages or self._max_pages, self._max_pages)
        max_depth = self._max_depth if max_depth is None else min(max_depth, self._max_depth)
        start = normalize_url(start_url)
        if not start:
            raise UnsafeUrlError("Not a crawlable http(s) URL")
        self._f.validate_url(start)  # the start URL must be valid or the whole job fails
        report, seen_urls, seen_hashes = CrawlReport(), {start}, set()
        queue: deque[tuple[str, int]] = deque([(start, 0)])
        while queue and len(report.documents) < max_pages:
            url, depth = queue.popleft()
            try:
                doc, links = self.fetch_page(url)
            except (UnsafeUrlError, InvalidContentError) as exc:
                if url == start:
                    raise
                report.skipped.append({"url": url, "reason": exc.message})
                continue
            except Exception as exc:  # transient fetch error on a non-start page: skip it
                if url == start:
                    raise
                report.skipped.append({"url": url, "reason": type(exc).__name__})
                continue
            cleaned = clean_document(doc)
            h = content_hash(cleaned.text)
            if cleaned.sections and h not in seen_hashes:
                seen_hashes.add(h)
                report.documents.append(cleaned)
            elif cleaned.sections:
                report.skipped.append({"url": url, "reason": "duplicate_content"})
            self._progress(len(report.documents), max_pages)
            if depth < max_depth:
                for href in links:
                    nxt = normalize_url(href, base=doc.source_url or url)
                    if nxt and nxt not in seen_urls and self._f.is_allowed_host(nxt):
                        seen_urls.add(nxt)
                        queue.append((nxt, depth + 1))
            if queue and self._crawl_delay(url) > 0:
                self._sleep(self._crawl_delay(url))
        return report

    def crawl_sitemap(self, sitemap_url: str, *, max_pages: int | None = None) -> CrawlReport:
        max_pages = min(max_pages or self._max_pages, self._max_pages)
        report = CrawlReport()
        pages: list[str] = []
        pending, visited = [(sitemap_url, 0)], set()
        while pending and len(pages) < max_pages:
            sm_url, depth = pending.pop(0)
            if sm_url in visited or depth > 2:
                continue
            visited.add(sm_url)
            self._f.validate_url(sm_url)
            res = self._f.fetch(sm_url, accept_types=_XML_TYPES + ("text/plain",))
            if res.status != 200:
                if depth == 0:
                    raise InvalidContentError(f"Sitemap returned HTTP {res.status}")
                continue
            found, nested = parse_sitemap(res.body)
            for u in found:
                n = normalize_url(u)
                if n and n not in pages:
                    pages.append(n)
            pending.extend((n, depth + 1) for n in nested)
        seen_hashes: set[str] = set()
        for i, url in enumerate(pages[:max_pages], 1):
            try:
                doc, _ = self.fetch_page(url)
            except Exception as exc:  # per-page failures never abort a sitemap run
                report.skipped.append({"url": url, "reason": getattr(exc, "message", type(exc).__name__)})
                continue
            cleaned = clean_document(doc)
            h = content_hash(cleaned.text)
            if cleaned.sections and h not in seen_hashes:
                seen_hashes.add(h)
                report.documents.append(cleaned)
            self._progress(i, min(len(pages), max_pages))
        if not report.documents:
            raise InvalidContentError("Sitemap yielded no ingestible pages")
        return report
