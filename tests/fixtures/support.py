"""Shared test doubles. Everything here is MOCKED: it proves our logic, not Atlas/Gemini/the network."""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import httpx
import mongomock
import numpy as np

from app.config.llm_config import LLMChunk, LLMProvider, LLMResult
from app.rag.embeddings.embedding_service import EmbeddingInputTooLong, EmbeddingProvider
from app.rag.ingestion.safe_fetch import SafeFetcher
from app.rag.rag_pipeline import RagPipeline
from app.rag.retrieval.hybrid_search import HybridRetriever
from app.rag.retrieval.inmemory import InMemoryLexicalSearcher, InMemoryVectorSearcher
from app.schemas.tenant import TenantContext
from app.services.backend_client import BackendClient
from app.services.knowledge_version import LocalVersionResolver
from tests.conftest import make_settings

TENANT = TenantContext(workspaceId="ws_1", assistantId="as_1", knowledgeBaseId="kb_1")
OTHER_KB = TenantContext(workspaceId="ws_1", assistantId="as_1", knowledgeBaseId="kb_2")
OTHER_WS = TenantContext(workspaceId="ws_2", assistantId="as_1", knowledgeBaseId="kb_1")
PUBLIC_IP = "93.184.216.34"
_STOP = {"the", "a", "an", "is", "are", "of", "to", "and", "or", "in", "on", "for", "do", "does", "what", "how", "your", "you", "i", "we", "it", "with", "at", "be", "by", "can"}


class HashingEmbedder(EmbeddingProvider):
    """Deterministic 384-d bag-of-words embedder: overlapping vocabulary => high cosine."""

    model_id = "test/hashing-384"
    dimension = 384
    max_input_tokens = 254

    def __init__(self) -> None:
        self.calls = 0
        self.fail_after: int | None = None

    def count_tokens(self, text: str) -> int:
        return len(re.findall(r"\w+|[^\w\s]", text))

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dimension)
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            if len(w) > 3 and w.endswith("s"):
                w = w[:-1]  # crude stemming so "days"/"day" match
            if w in _STOP:
                continue
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            v[h % self.dimension] += 1.0
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed_documents(self, texts):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise ConnectionError("embedding backend went away")
        for t in texts:
            if self.count_tokens(t) > self.max_input_tokens:
                raise EmbeddingInputTooLong("too long")
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class ScriptedLLM(LLMProvider):
    name = "scripted"

    def __init__(self, handler: Callable[[str, str], str] | None = None) -> None:
        self.handler = handler or (lambda system, user: "Answer based on the context [1].")
        self.prompts: list[tuple[str, str]] = []
        self.fail: Exception | None = None
        self.fail_mid_stream = False

    def _text(self, prompt, system):
        self.prompts.append((system or "", prompt))
        if self.fail:
            raise self.fail
        return self.handler(system or "", prompt)

    def generate(self, prompt, *, system=None, temperature=0.2):
        return self._text(prompt, system)

    def complete(self, prompt, *, system=None, temperature=0.2, max_output_tokens=None):
        return LLMResult(self._text(prompt, system), {"promptTokens": 10, "completionTokens": 5, "totalTokens": 15})

    def stream(self, prompt, *, system=None, temperature=0.2, max_output_tokens=None) -> Iterator[LLMChunk]:
        text = self._text(prompt, system)
        words = text.split(" ")
        for i, w in enumerate(words):
            if self.fail_mid_stream and i == 2:
                raise ConnectionError("stream dropped")
            yield LLMChunk(w + (" " if i < len(words) - 1 else ""))
        yield LLMChunk("", {"promptTokens": 10, "completionTokens": 5, "totalTokens": 15})

    def health_check(self):
        return None


def first_passage_answer(system: str, user: str) -> str:
    """LLM stub that quotes the first passage of <context> and cites it."""
    m = re.search(r'<passage id="1"[^>]*>\n(.*?)\n</passage>', user, re.S)
    return (m.group(1).split("\n")[0] if m else "unknown") + " [1]"


@dataclass
class MockBackend:
    """Stateful stand-in for RAGBOT_BE's internal contract."""

    token: str
    active_versions: dict[str, int] = field(default_factory=dict)
    gaps: list[dict] = field(default_factory=list)
    published: list[dict] = field(default_factory=list)
    job_status: list[dict] = field(default_factory=list)
    down: bool = False

    def transport(self) -> httpx.MockTransport:
        def handler(req: httpx.Request) -> httpx.Response:
            if self.down:
                return httpx.Response(503)
            if req.headers.get("X-Internal-Service-Token") != self.token:
                return httpx.Response(401, json={"error": "unauthorized"})
            path = req.url.path
            if req.method == "GET" and path.startswith("/internal/ai/knowledge-bases/") and path.endswith("/active-version"):
                kb = path.split("/")[-2]
                return httpx.Response(200, json={"activeVersion": self.active_versions.get(kb, 0)})
            body = json.loads(req.content or b"{}")
            if path == "/internal/ai/knowledge-gaps":
                self.gaps.append(body)
            elif path == "/internal/ai/knowledge-published":
                self.published.append(body)
            elif path.endswith("/status"):
                self.job_status.append(body)
            else:
                return httpx.Response(404)
            return httpx.Response(200, json={"ok": True})

        return httpx.MockTransport(handler)


def site_transport(pages: dict[str, tuple[int, str, str] | str], hits: list[str] | None = None) -> httpx.MockTransport:
    """pages: url -> html | (status, content_type, body) | ("redirect", location)."""

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if hits is not None:
            hits.append(url)
        page = pages.get(url)
        if page is None:
            return httpx.Response(404, text="nope", headers={"content-type": "text/plain"})
        if isinstance(page, str):
            ctype = "application/xml" if page.lstrip().startswith("<?xml") or "<urlset" in page else "text/html"
            if url.endswith("robots.txt"):
                ctype = "text/plain"
            return httpx.Response(200, text=page, headers={"content-type": ctype})
        if page[0] == "redirect":
            return httpx.Response(302, headers={"location": page[1]})
        status, ctype, body = page
        return httpx.Response(status, text=body, headers={"content-type": ctype})

    return httpx.MockTransport(handler)


def make_fetcher(pages, allowed=("example.com",), resolver=None, **kw) -> SafeFetcher:
    return SafeFetcher(
        allowed_domains=list(allowed), resolver=resolver or (lambda host: [PUBLIC_IP]), transport=site_transport(pages), **kw
    )


def html_page(title: str, body: str, links: list[str] | None = None) -> str:
    a = "".join(f'<a href="{l}">link</a>' for l in links or [])
    return f"<html><head><title>{title}</title></head><body><nav>menu menu</nav><main>{body}{a}</main><footer>© Acme</footer></body></html>"


@dataclass
class Env:
    pipeline: RagPipeline
    db: mongomock.Database
    embedder: HashingEmbedder
    llm: ScriptedLLM
    backend: MockBackend
    pages: dict


def build_env(*, lexical: bool = True, pages: dict | None = None, llm: ScriptedLLM | None = None, **settings_kw) -> Env:
    settings = make_settings(
        knowledge_version_source="local", crawl_respect_robots=True, index_ready_timeout_seconds=0.2,
        chunk_max_tokens=60, chunk_overlap_tokens=10, dev_sync_ingestion=True, **settings_kw,
    )
    client = mongomock.MongoClient()
    db = client["ragbot_test"]
    embedder = HashingEmbedder()
    backend = MockBackend(token=settings.internal_service_token.get_secret_value())
    backend_client = BackendClient(settings, transport=backend.transport())
    retriever = HybridRetriever(
        InMemoryVectorSearcher(db), InMemoryLexicalSearcher(db) if lexical else None, None,
        embedding_model=embedder.model_id, min_score=settings.min_relevance_score, min_chunks=1, default_top_k=4, candidates=20,
    )
    llm = llm or ScriptedLLM(first_passage_answer)
    site = pages if pages is not None else {}
    pipeline = RagPipeline(
        settings=settings, db=db, embedder=embedder, retriever=retriever, llm=llm, backend=backend_client,
        version_resolver=LocalVersionResolver(db),
        fetcher_factory=lambda allowed: make_fetcher(site, allowed=allowed),
    )
    return Env(pipeline, db, embedder, llm, backend, site)


# ---- file builders ----------------------------------------------------------
def make_pdf(pages: list[list[tuple[str, int]]], title: str | None = None) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        y = 72
        for text, size in lines:
            page.insert_text((72, y), text, fontsize=size)
            y += size * 1.8
    if title:
        doc.set_metadata({"title": title})
    out = doc.tobytes()
    doc.close()
    return out


def make_docx(paragraphs: list[tuple[str, str]], table: list[list[str]] | None = None, title: str | None = None) -> bytes:
    import docx

    d = docx.Document()
    if title:
        d.core_properties.title = title
    for style, text in paragraphs:
        if style.startswith("Heading"):
            d.add_heading(text, level=int(style.split()[-1]))
        else:
            d.add_paragraph(text)
    if table:
        t = d.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, val in enumerate(row):
                t.cell(r, c).text = val
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


CORPUS = (
    "# Shipping\nWe ship worldwide. Standard shipping takes five business days. Orders over fifty dollars ship free.\n\n"
    "# Returns\nReturns are accepted within thirty days of delivery with the original receipt. "
    "Refunds are issued to the original payment method."
)
SHIPPING_Q = "How many business days does standard shipping take?"
UNKNOWN_Q = "Who is the CEO of the company and what is their favourite colour?"


def ingest_text(env: Env, text: str = CORPUS, name: str = "Policies", tenant: TenantContext = TENANT, source_id: str | None = None):
    from app.schemas.knowledge import IngestionSpec

    spec = IngestionSpec(sourceType="raw_text", text=text, name=name)
    sid = env.pipeline.register_source(tenant, spec, source_id)
    return sid, env.pipeline.ingest_source(tenant, sid, spec)
