import io
import zipfile

import pytest

from app.rag.ingestion.document_parser import decode_text, parse_file, parse_text
from app.utils.exceptions import InvalidContentError
from tests.fixtures.support import make_docx, make_pdf

LIMIT = dict(max_bytes=5_000_000)


def test_pdf_pages_and_headings_preserved():
    pdf = make_pdf(
        [[("Shipping Policy", 24), ("We ship worldwide within five days.", 11), ("Orders over fifty dollars ship free.", 11)],
         [("Returns", 24), ("Returns are accepted within thirty days.", 11)]],
        title="Acme Policies",
    )
    doc = parse_file(pdf, "policies.pdf", **LIMIT)
    assert doc.title == "Acme Policies" and doc.source_type == "pdf" and doc.metadata["pageCount"] == 2
    by_page = {s.page: s for s in doc.sections}
    assert by_page[1].headings == ["Shipping Policy"] and "ship worldwide" in by_page[1].text
    assert by_page[2].headings == ["Returns"] and "thirty days" in by_page[2].text


def test_pdf_title_falls_back_to_first_heading():
    doc = parse_file(make_pdf([[("Big Title", 26), ("body text goes here for the page.", 11)]]), "x.pdf", **LIMIT)
    assert doc.title == "Big Title"


def test_pdf_page_limit_and_garbage():
    pdf = make_pdf([[("A", 20), ("text body one", 11)]] * 3)
    with pytest.raises(InvalidContentError, match="limit"):
        parse_file(pdf, "x.pdf", max_pdf_pages=2, **LIMIT)
    with pytest.raises(InvalidContentError):
        parse_file(b"%PDF-1.4 this is not really a pdf", "x.pdf", **LIMIT)


def test_pdf_without_text_rejected():
    import pymupdf
    d = pymupdf.open(); d.new_page(); data = d.tobytes()
    with pytest.raises(InvalidContentError, match="no extractable text"):
        parse_file(data, "blank.pdf", **LIMIT)


def test_docx_headings_tables_and_title():
    data = make_docx(
        [("Heading 1", "Warranty"), ("Normal", "All products carry a two year warranty."), ("Heading 2", "Exclusions"), ("Normal", "Water damage is excluded.")],
        table=[["Plan", "Price"], ["Basic", "$10"]], title="Warranty Guide",
    )
    doc = parse_file(data, "w.docx", **LIMIT)
    assert doc.title == "Warranty Guide"
    heads = [s.headings for s in doc.sections]
    assert ["Warranty"] in heads and ["Warranty", "Exclusions"] in heads
    assert "Basic | $10" in doc.text


def test_docx_rejects_spoofed_and_corrupt():
    with pytest.raises(InvalidContentError):
        parse_file(b"PK\x03\x04garbage", "x.docx", **LIMIT)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("hello.txt", "hi")
    with pytest.raises(InvalidContentError, match="Not a valid DOCX"):
        parse_file(buf.getvalue(), "x.docx", **LIMIT)


def test_txt_and_markdown_headings():
    doc = parse_file(b"# Intro\nHello world.\n\n## Details\nMore info here.\n", "notes.md", **LIMIT)
    assert [s.headings for s in doc.sections] == [["Intro"], ["Intro", "Details"]]
    assert doc.title == "notes"


def test_text_encodings():
    assert decode_text("caf\u00e9".encode("utf-8-sig")) == "caf\u00e9"
    assert decode_text("caf\u00e9".encode("cp1252")) == "caf\u00e9"
    assert "hi" in decode_text("hi".encode("utf-16"))


@pytest.mark.parametrize("name,data", [
    ("evil.exe", b"MZ..."), ("noext", b"abc"), ("a.pdf", b"not a pdf"), ("a.txt", b"bin\x00ary"), ("a.docx", b"plain text"),
])
def test_file_validation_rejects(name, data):
    with pytest.raises(InvalidContentError):
        parse_file(data, name, **LIMIT)


def test_empty_and_oversize_files():
    with pytest.raises(InvalidContentError, match="empty"):
        parse_file(b"", "a.txt", **LIMIT)
    with pytest.raises(InvalidContentError, match="limit"):
        parse_file(b"x" * 100, "a.txt", max_bytes=50)


def test_parse_text_empty_rejected():
    with pytest.raises(InvalidContentError):
        parse_text("   \n ", "t")
