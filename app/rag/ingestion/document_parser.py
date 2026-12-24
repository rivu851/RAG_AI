"""DOCX / TXT / raw text / approved Q&A parsing and uploaded-file validation."""

from __future__ import annotations

import io
import zipfile

import docx

from app.rag.ingestion.pdf_parser import parse_pdf
from app.rag.types import ParsedDocument, Section
from app.utils.exceptions import InvalidContentError

_MAX_UNZIPPED = 100_000_000  # zip-bomb guard
_EXT_TYPES = {"pdf": "pdf", "docx": "docx", "txt": "txt", "md": "txt", "text": "txt"}


def detect_file_type(filename: str, data: bytes) -> str:
    """Decide by extension AND verify the bytes match (no trusting client content-types)."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    kind = _EXT_TYPES.get(ext)
    if kind is None:
        raise InvalidContentError(f"Unsupported file type: .{ext or '?'} (allowed: pdf, docx, txt, md)")
    if kind == "pdf" and not data.lstrip(b"\x00\r\n ")[:5] == b"%PDF-":
        raise InvalidContentError("File content does not match .pdf")
    if kind == "docx" and not data.startswith(b"PK"):
        raise InvalidContentError("File content does not match .docx")
    if kind == "txt" and b"\x00" in data[:4096]:
        raise InvalidContentError("Binary content is not valid text")
    return kind


def parse_docx(data: bytes, filename: str) -> ParsedDocument:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = set(z.namelist())
            if "word/document.xml" not in names or "[Content_Types].xml" not in names:
                raise InvalidContentError("Not a valid DOCX file")
            if sum(i.file_size for i in z.infolist()) > _MAX_UNZIPPED:
                raise InvalidContentError("DOCX expands beyond the allowed size")
        document = docx.Document(io.BytesIO(data))
    except InvalidContentError:
        raise
    except Exception as exc:
        raise InvalidContentError("DOCX could not be parsed") from exc

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush():
        if buf:
            sections.append(Section("\n".join(buf), [h for _, h in stack]))
            buf.clear()

    body = document.element.body
    para_by_el = {p._p: p for p in document.paragraphs}
    table_by_el = {t._tbl: t for t in document.tables}
    for child in body.iterchildren():
        if child in para_by_el:
            p = para_by_el[child]
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name if p.style is not None else "") or ""
            if style == "Title" or style.startswith("Heading"):
                flush()
                level = 0 if style == "Title" else int(style.split()[-1]) if style.split()[-1].isdigit() else 1
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, text))
            else:
                buf.append(("- " + text) if "List" in style else text)
        elif child in table_by_el:
            for row in table_by_el[child].rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    buf.append(" | ".join(dict.fromkeys(cells)))
    flush()
    title = (document.core_properties.title or "").strip()
    if not title:
        title = next((s.headings[0] for s in sections if s.headings), filename.rsplit(".", 1)[0])
    if not sections:
        raise InvalidContentError("DOCX contains no text")
    return ParsedDocument(title=title, sections=sections, source_type="docx", metadata={"filename": filename})


def decode_text(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16") if data[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise InvalidContentError("Text could not be decoded")


def parse_text(text: str, title: str, *, source_type: str = "text", metadata: dict | None = None) -> ParsedDocument:
    """Plain/markdown text; markdown `#` headings become the heading path."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush():
        if buf and "".join(buf).strip():
            sections.append(Section("\n".join(buf), [h for _, h in stack]))
        buf.clear()

    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#") and stripped.lstrip("#").startswith(" "):
            flush()
            level = len(stripped) - len(stripped.lstrip("#"))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, stripped.lstrip("#").strip()))
        else:
            buf.append(line)
    flush()
    if not sections:
        raise InvalidContentError("Text is empty")
    return ParsedDocument(title=title, sections=sections, source_type=source_type, metadata=metadata or {})


def parse_file(data: bytes, filename: str, *, max_bytes: int, max_pdf_pages: int = 500, max_chars: int = 5_000_000) -> ParsedDocument:
    if not data:
        raise InvalidContentError("File is empty")
    if len(data) > max_bytes:
        raise InvalidContentError(f"File exceeds the {max_bytes} byte limit")
    kind = detect_file_type(filename, data)
    if kind == "pdf":
        doc = parse_pdf(data, filename, max_pages=max_pdf_pages, max_chars=max_chars)
    elif kind == "docx":
        doc = parse_docx(data, filename)
    else:
        text = decode_text(data)
        doc = parse_text(text, filename.rsplit(".", 1)[0], source_type="txt", metadata={"filename": filename})
    if sum(len(s.text) for s in doc.sections) > max_chars:
        raise InvalidContentError("Document text exceeds the size limit")
    return doc


def parse_approved_qa(question: str, answer: str, *, approval_id: str, approved_by: str | None = None) -> ParsedDocument:
    text = f"Question: {question.strip()}\nAnswer: {answer.strip()}"
    return ParsedDocument(
        title=question.strip()[:200],
        sections=[Section(text=text, headings=[question.strip()[:200]])],
        source_type="approved_qa",
        metadata={"approvalId": approval_id, "approvedBy": approved_by, "approved": True},
    )
