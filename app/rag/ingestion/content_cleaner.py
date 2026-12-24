"""Text cleaning, boilerplate removal and hashing."""

from __future__ import annotations

import hashlib
import re
import unicodedata

from app.rag.types import ParsedDocument, Section

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_SPACES = re.compile(r"[ \t\f\v\u00a0]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_BOILERPLATE = re.compile(
    r"^(skip to (main )?content|accept (all )?cookies?|we use cookies.*|cookie (settings|policy|preferences)|"
    r"all rights reserved.*|copyright\s*(©|\(c\)).*|©.*|back to top|share (this|on) .*|follow us.*|"
    r"subscribe to our newsletter.*|sign up for our newsletter.*|privacy policy|terms (of (use|service)|& conditions))$",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)  # PDF line-wrap hyphenation
    lines = [_SPACES.sub(" ", ln).strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if not _BOILERPLATE.match(ln)]
    return _MANY_NEWLINES.sub("\n\n", "\n".join(lines)).strip()


def normalize_for_hash(text: str) -> str:
    return _SPACES.sub(" ", unicodedata.normalize("NFKC", text)).strip().lower()


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()


def clean_document(doc: ParsedDocument, *, dedupe: bool = True) -> ParsedDocument:
    """Clean every section, drop empties, and remove exact duplicate paragraphs."""
    seen: set[str] = set()
    out: list[Section] = []
    for sec in doc.sections:
        paras = []
        for para in clean_text(sec.text).split("\n\n"):
            para = para.strip()
            if not para:
                continue
            h = content_hash(para)
            if dedupe and len(para) > 40 and h in seen:  # short strings legitimately repeat
                continue
            seen.add(h)
            paras.append(para)
        if paras:
            out.append(Section(text="\n\n".join(paras), headings=[clean_text(h) for h in sec.headings if h.strip()], page=sec.page))
    return ParsedDocument(
        title=clean_text(doc.title) or "Untitled",
        sections=out,
        source_url=doc.source_url,
        source_type=doc.source_type,
        metadata=doc.metadata,
    )


def document_hash(doc: ParsedDocument) -> str:
    return content_hash(doc.text)
