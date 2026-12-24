import pytest

from app.rag.ingestion.website_crawler import WebsiteCrawler, extract_page, parse_sitemap
from app.utils.exceptions import InvalidContentError, UnsafeUrlError
from tests.fixtures.support import html_page, make_fetcher, site_transport, PUBLIC_IP
from app.rag.ingestion.safe_fetch import SafeFetcher

BASE = "https://example.com"


def crawler(pages, **kw):
    return WebsiteCrawler(make_fetcher(pages), **kw)


def test_extract_page_headings_title_and_noise_removal():
    html = html_page("Pricing | Acme", "<h1>Pricing</h1><p>Plans start at $10.</p><h2>Teams</h2><p>Team plan is $50.</p><ul><li>SSO</li></ul>")
    doc, _ = extract_page(html, f"{BASE}/pricing")
    assert doc.title == "Pricing | Acme"
    assert doc.source_url == f"{BASE}/pricing"
    paths = [s.headings for s in doc.sections]
    assert ["Pricing"] in paths and ["Pricing", "Teams"] in paths
    text = doc.text
    assert "menu" not in text and "Acme" not in text.replace("Pricing | Acme", "")
    assert "- SSO" in text


def test_noindex_pages_rejected():
    html = '<html><head><meta name="robots" content="noindex"></head><body><p>hidden</p></body></html>'
    with pytest.raises(InvalidContentError):
        extract_page(html, BASE)


def test_single_url_ingestion():
    pages = {f"{BASE}/a": html_page("A", "<p>Alpha content about shipping.</p>")}
    report = crawler(pages, respect_robots=False).ingest_url(f"{BASE}/a")
    assert len(report.documents) == 1 and "Alpha" in report.documents[0].text


def test_crawl_follows_same_site_links_dedupes_and_limits_depth():
    pages = {
        f"{BASE}/": html_page("Home", "<p>Welcome to Acme home page content.</p>", ["/a", "/b?utm_source=x", "https://other.org/x", "/a#frag"]),
        f"{BASE}/a": html_page("A", "<p>Page A has unique content about returns.</p>", ["/deep"]),
        f"{BASE}/b": html_page("B", "<p>Page B has different content about warranty.</p>"),
        f"{BASE}/deep": html_page("Deep", "<p>Too deep for depth one.</p>"),
    }
    rep = crawler(pages, respect_robots=False, max_depth=1).crawl(f"{BASE}/")
    urls = sorted(d.source_url for d in rep.documents)
    assert urls == [f"{BASE}/", f"{BASE}/a", f"{BASE}/b"]  # no other.org, no /deep, utm stripped


def test_crawl_respects_max_pages():
    pages = {f"{BASE}/": html_page("H", "<p>root page words</p>", [f"/p{i}" for i in range(10)])}
    for i in range(10):
        pages[f"{BASE}/p{i}"] = html_page(f"P{i}", f"<p>unique page number {i} content words here</p>")
    rep = crawler(pages, respect_robots=False, max_pages=4).crawl(f"{BASE}/")
    assert len(rep.documents) == 4


def test_duplicate_page_content_skipped():
    same = html_page("Same", "<p>This exact sentence is repeated on two different URLs for sure.</p>")
    pages = {f"{BASE}/": html_page("H", "<p>root has its own text</p>", ["/x", "/y"]), f"{BASE}/x": same, f"{BASE}/y": same}
    rep = crawler(pages, respect_robots=False).crawl(f"{BASE}/")
    assert len(rep.documents) == 2
    assert any(s["reason"] == "duplicate_content" for s in rep.skipped)


def test_robots_txt_disallow_is_honoured():
    pages = {
        f"{BASE}/robots.txt": "User-agent: *\nDisallow: /private\n",
        f"{BASE}/": html_page("H", "<p>public home text</p>", ["/private/x", "/ok"]),
        f"{BASE}/ok": html_page("OK", "<p>ok page text here</p>"),
        f"{BASE}/private/x": html_page("Secret", "<p>do not index</p>"),
    }
    rep = crawler(pages).crawl(f"{BASE}/")
    assert {d.title for d in rep.documents} == {"H", "OK"}
    assert any("robots" in s["reason"] for s in rep.skipped)


def test_robots_blocking_start_url_fails_job():
    pages = {f"{BASE}/robots.txt": "User-agent: *\nDisallow: /\n", f"{BASE}/": html_page("H", "<p>x y z</p>")}
    with pytest.raises(UnsafeUrlError, match="robots"):
        crawler(pages).crawl(f"{BASE}/")


def test_robots_5xx_is_conservative_and_4xx_allows():
    p5 = {f"{BASE}/robots.txt": (503, "text/plain", "down"), f"{BASE}/": html_page("H", "<p>words words</p>")}
    with pytest.raises(UnsafeUrlError):
        crawler(p5).ingest_url(f"{BASE}/")
    p4 = {f"{BASE}/": html_page("H", "<p>words words</p>")}  # robots.txt -> 404 -> allowed
    assert crawler(p4).ingest_url(f"{BASE}/").documents


def test_crawl_never_leaves_allowed_domain_even_via_redirect():
    pages = {f"{BASE}/": html_page("H", "<p>home words</p>", ["/go"]), f"{BASE}/go": ("redirect", "https://evil.org/x")}
    rep = crawler(pages, respect_robots=False).crawl(f"{BASE}/")
    assert len(rep.documents) == 1 and rep.skipped


def test_start_url_outside_allowlist_fails():
    with pytest.raises(UnsafeUrlError):
        WebsiteCrawler(make_fetcher({}, allowed=["example.com"]), respect_robots=False).crawl("https://other.org/")


def test_sitemap_index_and_pages():
    index = f'<?xml version="1.0"?><sitemapindex><sitemap><loc>{BASE}/sm1.xml</loc></sitemap></sitemapindex>'
    sm1 = f'<?xml version="1.0"?><urlset><url><loc>{BASE}/a</loc></url><url><loc>{BASE}/b</loc></url><url><loc>{BASE}/missing</loc></url></urlset>'
    pages = {
        f"{BASE}/sitemap.xml": index, f"{BASE}/sm1.xml": sm1,
        f"{BASE}/a": html_page("A", "<p>alpha sitemap page content</p>"), f"{BASE}/b": html_page("B", "<p>bravo sitemap page content</p>"),
    }
    rep = crawler(pages, respect_robots=False).crawl_sitemap(f"{BASE}/sitemap.xml")
    assert {d.title for d in rep.documents} == {"A", "B"}
    assert any("missing" in s["url"] for s in rep.skipped)


def test_parse_sitemap():
    pages, nested = parse_sitemap(b'<urlset><url><loc>https://e.com/a</loc></url></urlset>')
    assert pages == ["https://e.com/a"] and nested == []


def test_crawl_delay_honoured_with_injected_sleep():
    pages = {
        f"{BASE}/robots.txt": "User-agent: *\nCrawl-delay: 2\n",
        f"{BASE}/": html_page("H", "<p>home words here</p>", ["/a"]), f"{BASE}/a": html_page("A", "<p>a words here today</p>"),
    }
    slept = []
    crawler(pages, sleep=slept.append).crawl(f"{BASE}/")
    assert slept == [2.0]
