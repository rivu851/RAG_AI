"""Tokenizer-aware recursive chunker.

Splits each heading-scoped section paragraph -> sentence -> word until every
piece fits `max_tokens`, then packs pieces into chunks with sentence-level
overlap. A chunk also ends at a paragraph break once it holds `paragraph_tokens`:
one vector for several subjects matches none of them well, so a question about
one would fall below the relevance threshold. A final verification pass guarantees no chunk exceeds `max_tokens`
as measured by the supplied token counter (the embedding model's tokenizer in
production), so nothing is silently truncated at embedding time.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable

from app.rag.ingestion.content_cleaner import content_hash
from app.rag.types import Chunk, ParsedDocument

TokenCounter = Callable[[str], int]

_WORDLIKE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n+")


def approx_token_counter(text: str) -> int:
    """Conservative (over-estimating) wordpiece estimate for when no tokenizer is loaded."""
    total = 0.0
    for tok in _WORDLIKE.findall(text):
        total += 1.5 + (max(0, len(tok) - 12) // 4)  # long unbroken strings explode into many wordpieces
    return math.ceil(total)


class Chunker:
    def __init__(
        self,
        count_tokens: TokenCounter = approx_token_counter,
        *,
        max_tokens: int = 200,
        overlap_tokens: int = 30,
        min_tokens: int = 8,
        model_max_tokens: int | None = None,
        paragraph_tokens: int = 24,
    ) -> None:
        # Leave room for [CLS]/[SEP] special tokens.
        limit = max_tokens if model_max_tokens is None else min(max_tokens, model_max_tokens - 2)
        if limit < 8:
            raise ValueError("max_tokens too small")
        self.count = count_tokens
        self.max_tokens = limit
        self.overlap = min(overlap_tokens, limit // 3)
        self.min_tokens = min_tokens
        # shorter paragraphs (a heading, a list item) stay with what follows
        self.paragraph_tokens = min(paragraph_tokens, limit)

    # -- splitting --------------------------------------------------------
    def _split_words(self, text: str) -> list[str]:
        out, cur = [], []
        for word in text.split():
            trial = " ".join(cur + [word])
            if cur and self.count(trial) > self.max_tokens:
                out.append(" ".join(cur))
                cur = [word]
            else:
                cur.append(word)
        if cur:
            out.append(" ".join(cur))
        # A single "word" can still be too long (URLs, base64): hard split by characters.
        final: list[str] = []
        for piece in out:
            while self.count(piece) > self.max_tokens:
                cut = max(1, int(len(piece) * self.max_tokens / max(self.count(piece), 1)) - 1)
                final.append(piece[:cut])
                piece = piece[cut:]
            final.append(piece)
        return [p for p in final if p.strip()]

    def _units(self, text: str) -> list[tuple[str, bool]]:
        """Pieces that each fit a chunk, marked where a new paragraph starts."""
        units: list[tuple[str, bool]] = []
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if not para:
                continue
            if self.count(para) <= self.max_tokens:
                units.append((para, True))
                continue
            first = len(units)
            for sent in _SENTENCE.split(para):
                sent = sent.strip()
                if not sent:
                    continue
                pieces = [sent] if self.count(sent) <= self.max_tokens else self._split_words(sent)
                units.extend((piece, False) for piece in pieces)
            if len(units) > first:
                units[first] = (units[first][0], True)
        return units

    def _pack(self, units: list[tuple[str, bool]]) -> list[str]:
        chunks: list[str] = []
        cur: list[tuple[str, int, bool]] = []
        total = 0

        def joined() -> str:
            # blank lines are kept, so a later re-index from stored chunks still sees the paragraphs
            return "".join(("\n\n" if starts else "\n") + u if i else u for i, (u, _, starts) in enumerate(cur))

        for unit, new_paragraph in units:
            n = self.count(unit)
            if cur and new_paragraph and total >= self.paragraph_tokens:
                chunks.append(joined())
                cur, total = [], 0  # no overlap: it would mix the two subjects again
            elif cur and total + n > self.max_tokens:
                chunks.append(joined())
                # carry overlap: trailing units totalling <= overlap tokens
                carry, ct = [], 0
                for item in reversed(cur):
                    if ct + item[1] > self.overlap:
                        break
                    carry.insert(0, item)
                    ct += item[1]
                cur, total = carry, ct
                if total + n > self.max_tokens:  # overlap would not leave room
                    cur, total = [], 0
            cur.append((unit, n, new_paragraph))
            total += n
        if cur:
            chunks.append(joined())
        return chunks

    # -- public -----------------------------------------------------------
    def chunk_document(self, doc: ParsedDocument) -> list[Chunk]:
        pieces: list[tuple[str, dict]] = []
        for sec in doc.sections:
            meta = {
                "title": doc.title,
                "sourceUrl": doc.source_url,
                "sourceType": doc.source_type,
                "headings": sec.headings,
                "headingPath": " > ".join(sec.headings),
                "pageNumber": sec.page,
                **{k: v for k, v in doc.metadata.items() if k in ("filename", "approvalId", "approvedBy", "approved", "canonicalUrl")},
            }
            for text in self._pack(self._units(sec.text)):
                pieces.append((text, meta))

        # Merge tiny pieces into the previous chunk of the same section when they fit.
        merged: list[tuple[str, dict]] = []
        for text, meta in pieces:
            if (
                merged
                and self.count(text) < self.min_tokens
                and merged[-1][1] is meta
                and self.count(merged[-1][0] + "\n" + text) <= self.max_tokens
            ):
                merged[-1] = (merged[-1][0] + "\n" + text, meta)
            else:
                merged.append((text, meta))

        chunks: list[Chunk] = []
        for text, meta in merged:
            n = self.count(text)
            if n > self.max_tokens:  # defence in depth: never emit an oversize chunk
                raise AssertionError(f"chunk of {n} tokens exceeds limit {self.max_tokens}")
            chunks.append(Chunk(text=text, chunk_index=len(chunks), content_hash=content_hash(text), token_count=n, metadata=dict(meta)))
        return chunks
