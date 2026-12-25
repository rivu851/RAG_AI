"""Citation extraction and validation. Citations are never invented: each one is
a passage that was actually retrieved and that the model explicitly referenced."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.rag.types import RetrievedChunk
from app.schemas.rag import Citation

_MARKER = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?!\[\d)|\n+")
_NUMBER = re.compile(r"\d[\d,.]*")
_WORD = re.compile(r"[A-Za-z\u00C0-\u024F]{4,}")
SNIPPET_CHARS = 280
# "one" is left out: it is usually not a quantity ("no one", "one of our team").
_NUMBER_WORDS = {w: str(n) for n, w in enumerate("two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), 2)}
_NUMBER_WORDS |= {w: str(n * 10) for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)} | {"hundred": "100"}
_NUMBER_WORD = re.compile(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b")


def _numbers(text: str) -> set[str]:
    low = text.lower()
    return {n.strip(".,") for n in _NUMBER.findall(low)} | {_NUMBER_WORDS[w] for w in _NUMBER_WORD.findall(low)}


@dataclass
class SentenceCheck:
    text: str
    cited: list[int]
    supported: bool


@dataclass
class CitationResult:
    text: str  # answer with invalid markers removed
    citations: list[Citation]
    invalid_ids: list[int] = field(default_factory=list)
    sentences: list[SentenceCheck] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        subst = [s for s in self.sentences]
        return sum(1 for s in subst if s.cited) / len(subst) if subst else 0.0

    @property
    def groundedness(self) -> float:
        cited = [s for s in self.sentences if s.cited]
        return sum(1 for s in cited if s.supported) / len(cited) if cited else 0.0


def extract_ids(text: str) -> list[int]:
    ids: list[int] = []
    for m in _MARKER.finditer(text):
        for part in m.group(1).split(","):
            n = int(part)
            if n not in ids:
                ids.append(n)
    return ids


def _supported(sentence: str, passages: list[str], question: str = "") -> bool:
    """A cited sentence is supported when its numbers all appear in the cited passages
    and it shares enough content words with them. A number taken from the question is accepted only next to
    one the passages do contain ("your $80 order is over the $50 threshold"), never on its own."""
    body = _MARKER.sub("", sentence)
    blob = " ".join(passages).lower()
    known = _numbers(blob)
    foreign = [n for n in (m.strip(".,") for m in _NUMBER.findall(body)) if n not in blob and n not in known]
    if foreign:
        anchored = bool(_numbers(body) & known)
        if not anchored or not set(foreign) <= _numbers(question):
            return False
    words = {w.lower() for w in _WORD.findall(body)}
    if not words:
        return True
    overlap = sum(1 for w in words if w in blob)
    return overlap / len(words) >= 0.3


def build_citations(answer: str, chunks: list[RetrievedChunk], question: str = "") -> CitationResult:
    by_index = {i + 1: c for i, c in enumerate(chunks)}
    valid, invalid = [], []
    for n in extract_ids(answer):
        (valid if n in by_index else invalid).append(n)

    def _strip_invalid(m: re.Match) -> str:
        keep = [p.strip() for p in m.group(1).split(",") if int(p) in by_index]
        return "[" + ", ".join(keep) + "]" if keep else ""

    clean = re.sub(r"[ \t]{2,}", " ", _MARKER.sub(_strip_invalid, answer)).strip()

    sentences: list[SentenceCheck] = []
    for raw in _SENTENCE.split(answer):
        raw = raw.strip()
        if len(re.findall(r"\w+", _MARKER.sub("", raw))) < 4:
            continue  # headings / fragments are not factual claims
        ids = [i for i in extract_ids(raw) if i in by_index]
        sentences.append(SentenceCheck(raw, ids, bool(ids) and _supported(raw, [by_index[i].text for i in ids], question)))

    citations = []
    for n in valid:
        c = by_index[n]
        meta = c.metadata
        citations.append(
            Citation(
                index=n, chunkId=c.chunk_id, documentId=c.document_id, sourceId=c.source_id,
                title=meta.get("title"), sourceUrl=meta.get("sourceUrl"), headings=meta.get("headings", []),
                pageNumber=meta.get("pageNumber"), snippet=c.text[:SNIPPET_CHARS], similarity=c.similarity,
            )
        )
    return CitationResult(clean, citations, invalid, sentences)
