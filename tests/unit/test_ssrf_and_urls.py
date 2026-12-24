import pytest

from app.rag.ingestion.safe_fetch import SafeFetcher, host_allowed, is_public_ip
from app.utils.exceptions import InvalidContentError, UnsafeUrlError
from app.utils.urls import normalize_url
from tests.fixtures.support import PUBLIC_IP, make_fetcher, site_transport


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5", "172.16.3.4", "192.168.1.1", "169.254.169.254", "0.0.0.0", "::1", "fe80::1", "fc00::1",
                                "::ffff:127.0.0.1", "::ffff:10.1.1.1", "100.64.0.1", "224.0.0.1", "not-an-ip"])
def test_non_public_addresses_blocked(ip):
    assert not is_public_ip(ip)


def test_public_addresses_allowed():
    assert is_public_ip("93.184.216.34") and is_public_ip("2606:2800:220:1:248:1893:25c8:1946")


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "ftp://example.com/x", "gopher://example.com", "http://user:pw@example.com/", "http://example.com:22/",
    "http://127.0.0.1/", "http://[::1]/", "http://169.254.169.254/latest/meta-data/", "http://evil.com/", "http:///nohost",
])
def test_validate_rejects(url):
    f = make_fetcher({})
    with pytest.raises(UnsafeUrlError):
        f.validate_url(url)


def test_literal_private_ip_blocked_even_if_allowlisted():
    f = make_fetcher({}, allowed=["127.0.0.1"])
    with pytest.raises(UnsafeUrlError):
        f.validate_url("http://127.0.0.1/")


def test_dns_resolving_to_private_blocked():
    f = make_fetcher({}, resolver=lambda h: ["10.0.0.7"])
    with pytest.raises(UnsafeUrlError, match="non-public"):
        f.validate_url("https://example.com/")


def test_dns_mixed_answers_blocked():
    f = make_fetcher({}, resolver=lambda h: [PUBLIC_IP, "127.0.0.1"])
    with pytest.raises(UnsafeUrlError):
        f.validate_url("https://example.com/")


def test_redirect_to_private_host_is_revalidated():
    pages = {"https://example.com/a": ("redirect", "http://127.0.0.1/admin")}
    f = make_fetcher(pages, allowed=["example.com", "127.0.0.1"])
    with pytest.raises(UnsafeUrlError):
        f.fetch("https://example.com/a")


def test_redirect_to_non_allowlisted_domain_blocked():
    pages = {"https://example.com/a": ("redirect", "https://other.org/x")}
    with pytest.raises(UnsafeUrlError, match="allowed domains"):
        make_fetcher(pages).fetch("https://example.com/a")


def test_redirect_dns_rebinding_to_internal_name_blocked():
    pages = {"https://example.com/a": ("redirect", "https://internal.example.com/x")}
    f = make_fetcher(pages, resolver=lambda h: ["10.0.0.1"] if h.startswith("internal") else [PUBLIC_IP])
    with pytest.raises(UnsafeUrlError):
        f.fetch("https://example.com/a")


def test_redirect_loop_limited():
    pages = {"https://example.com/a": ("redirect", "https://example.com/a")}
    with pytest.raises(UnsafeUrlError, match="Too many redirects"):
        make_fetcher(pages, max_redirects=3).fetch("https://example.com/a")


def test_safe_redirect_followed():
    pages = {"https://example.com/a": ("redirect", "/b"), "https://example.com/b": "<html>ok</html>"}
    res = make_fetcher(pages).fetch("https://example.com/a")
    assert res.url == "https://example.com/b" and res.status == 200 and res.redirects == ["https://example.com/b"]


def test_size_cap_enforced_while_streaming():
    pages = {"https://example.com/big": (200, "text/html", "x" * 5000)}
    with pytest.raises(InvalidContentError, match="size limit"):
        make_fetcher(pages, max_bytes=1000).fetch("https://example.com/big")


def test_content_type_filter():
    pages = {"https://example.com/bin": (200, "application/octet-stream", "abc")}
    with pytest.raises(InvalidContentError, match="Unsupported content type"):
        make_fetcher(pages).fetch("https://example.com/bin", accept_types=("text/html",))


def test_allowlist_matches_subdomains_not_suffix_tricks():
    assert host_allowed("docs.example.com", ["example.com"])
    assert not host_allowed("evilexample.com", ["example.com"])
    assert not host_allowed("example.com.evil.org", ["example.com"])


def test_global_allowlist_further_restricts():
    f = SafeFetcher(allowed_domains=["example.com"], global_allowlist=["corp.org"], resolver=lambda h: [PUBLIC_IP], transport=site_transport({}))
    with pytest.raises(UnsafeUrlError, match="global allowlist"):
        f.validate_url("https://example.com/")


def test_empty_allowlist_rejects_everything():
    with pytest.raises(UnsafeUrlError):
        SafeFetcher(allowed_domains=[], resolver=lambda h: [PUBLIC_IP], transport=site_transport({})).validate_url("https://example.com/")


def test_normalize_url():
    n = normalize_url
    assert n("HTTPS://Example.COM:443/a/../b/?utm_source=x&b=2&a=1#frag") == "https://example.com/b?a=1&b=2"
    assert n("/docs/", base="https://example.com/x/y") == "https://example.com/docs"
    assert n("https://example.com") == "https://example.com/"
    assert n("mailto:a@b.com") is None and n("javascript:alert(1)") is None
    assert n("https://example.com/logo.png") is None
    assert n("http://example.com:8080/x") == "http://example.com:8080/x"
