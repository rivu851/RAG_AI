"""PDF parsing with PyMuPDF. Preserves page numbers and detected headings."""

from __future__ import annotations

import pymupdf

from app.rag.types import ParsedDocument, Section
from app.utils.exceptions import InvalidContentError

PDF_MAGIC = b"%PDF-"


def parse_pdf(data: bytes, filename: str, *, max_pages: int = 500, max_chars: int = 5_000_000) -> ParsedDocument:
    if not data.lstrip(b"\x00\r\n ")[:5] == PDF_MAGIC:
        raise InvalidContentError("File is not a valid PDF")
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise InvalidContentError("PDF could not be opened") from exc
    with pdf:
        if pdf.needs_pass or pdf.is_encrypted:
            raise InvalidContentError("Encrypted PDFs are not supported")
        if pdf.page_count == 0:
            raise InvalidContentError("PDF has no pages")
        if pdf.page_count > max_pages:
            raise InvalidContentError(f"PDF has {pdf.page_count} pages; the limit is {max_pages}")

        sections: list[Section] = []
        stack: list[str] = []
        total = 0
        page_lines = [_page_lines(page) for page in pdf]
        weights: dict[float, int] = {}
        for lines in page_lines:
            for text, size in lines:
                weights[round(size, 1)] = weights.get(round(size, 1), 0) + len(text)
        # Body text = the font size carrying most characters across the whole document.
        body_size = max(weights, key=weights.get) if weights else 0
        for page, lines in zip(pdf, page_lines):
            if not lines:
                continue
            buf: list[str] = []
            for text, size in lines:
                if size >= body_size * 1.2 and len(text) <= 120 and not text.endswith((".", ",", ";")):
                    if buf:
                        sections.append(Section("\n".join(buf), list(stack), page.number + 1))
                        buf = []
                    stack = [text] if size >= body_size * 1.5 or not stack else stack[:1] + [text]
                else:
                    buf.append(text)
            if buf:
                sections.append(Section("\n".join(buf), list(stack), page.number + 1))
            total += sum(len(s.text) for s in sections[-3:])
            if total > max_chars:
                raise InvalidContentError("PDF text exceeds the size limit")
        title = (pdf.metadata or {}).get("title") or ""
        if not title.strip():
            title = next((s.headings[0] for s in sections if s.headings), filename.rsplit(".", 1)[0])
        if not sections:
            raise InvalidContentError("PDF contains no extractable text (scanned PDFs need OCR, not supported)")
        return ParsedDocument(
            title=title.strip(), sections=sections, source_type="pdf",
            metadata={"filename": filename, "pageCount": pdf.page_count},
        )


def _page_lines(page) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            if spans:
                out.append(("".join(s["text"] for s in spans).strip(), max(s["size"] for s in spans)))
    return out
