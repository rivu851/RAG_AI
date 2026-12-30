import pytest

from app.rag.ingestion.chunker import Chunker, approx_token_counter
from app.rag.ingestion.content_cleaner import clean_document, clean_text, content_hash
from app.rag.types import ParsedDocument, Section
from tests.fixtures.support import HashingEmbedder


def test_clean_text_normalises():
    raw = "Hello\u200b   world\x00\r\n\r\n\r\n\r\nCookie Policy\nAll rights reserved 2024\nexam-\nple word\u00a0here"
    out = clean_text(raw)
    assert out == "Hello world\n\nexample word here"


def test_clean_document_dedupes_paragraphs_and_drops_empty_sections():
    para = "This long paragraph appears twice in the document and should be deduplicated."
    doc = ParsedDocument("T", [Section(f"{para}\n\nunique one here", ["A"]), Section(f"{para}", ["B"]), Section("   ", ["C"])], source_url="u")
    out = clean_document(doc)
    assert [s.headings for s in out.sections] == [["A"]]
    assert para in out.sections[0].text and out.sections[0].text.count(para) == 1


def test_content_hash_is_stable_and_whitespace_insensitive():
    assert content_hash("Hello   World") == content_hash(" hello world ")
    assert content_hash("a") != content_hash("b")


def _doc(text, headings=("H1",), page=3):
    return ParsedDocument("Title", [Section(text, list(headings), page)], source_url="https://e.com/p", source_type="website")


LONG = " ".join(f"Sentence number {i} talks about product feature {i} in some detail." for i in range(60))


def test_chunks_never_exceed_limit_and_keep_metadata():
    ch = Chunker(approx_token_counter, max_tokens=60, overlap_tokens=10)
    chunks = ch.chunk_document(_doc(LONG))
    assert len(chunks) > 3
    assert all(c.token_count <= 60 and approx_token_counter(c.text) <= 60 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    c0 = chunks[0]
    assert c0.metadata["sourceUrl"] == "https://e.com/p" and c0.metadata["headings"] == ["H1"]
    assert c0.metadata["pageNumber"] == 3 and c0.metadata["title"] == "Title" and c0.metadata["headingPath"] == "H1"
    assert len(c0.content_hash) == 64


def test_chunks_cover_all_content_with_overlap():
    ch = Chunker(approx_token_counter, max_tokens=60, overlap_tokens=25)
    chunks = ch.chunk_document(_doc(LONG))
    joined = "\n".join(c.text for c in chunks)
    for i in range(60):
        assert f"Sentence number {i} " in joined
    overlaps = sum(1 for a, b in zip(chunks, chunks[1:]) if a.text.splitlines()[-1] in b.text)
    assert overlaps >= 1


def test_unbreakable_token_is_hard_split():
    chunks = Chunker(approx_token_counter, max_tokens=20, overlap_tokens=0).chunk_document(_doc("x" * 2000))
    assert all(c.token_count <= 20 for c in chunks) and len(chunks) > 1


def test_model_limit_caps_chunk_size():
    e = HashingEmbedder()
    ch = Chunker(e.count_tokens, max_tokens=1000, model_max_tokens=e.max_input_tokens + 2)
    assert ch.max_tokens == e.max_input_tokens
    for c in ch.chunk_document(_doc(LONG * 3)):
        e.embed_documents([c.text])  # raises EmbeddingInputTooLong if oversize


def test_sections_are_not_merged_and_small_section_is_kept():
    doc = ParsedDocument("T", [Section("Short one.", ["A"], 1), Section("Another short.", ["B"], 2)])
    chunks = Chunker(approx_token_counter, max_tokens=60).chunk_document(doc)
    assert [c.metadata["headings"] for c in chunks] == [["A"], ["B"]]


def test_identical_text_same_hash():
    ch = Chunker(approx_token_counter, max_tokens=60)
    a = ch.chunk_document(_doc("Same text here."))[0]
    b = ch.chunk_document(_doc("Same   text here."))[0]
    assert a.content_hash == b.content_hash


def test_tiny_limit_rejected():
    with pytest.raises(ValueError):
        Chunker(approx_token_counter, max_tokens=4)


def test_separate_subjects_get_separate_chunks_and_short_lines_stay_with_what_follows():
    delivery = "Delivery: we deliver within 8 km of the shop. Delivery costs 60 rupees and is free above 800 rupees."
    returns = "Returns: if something is wrong with your order, tell us within 2 hours for a replacement or refund."
    text = f"Our policies\n\n{delivery}\n\n{returns}"
    chunks = Chunker(approx_token_counter).chunk_document(_doc(text))
    assert [c.text for c in chunks] == [f"Our policies\n\n{delivery}", returns]
    # re-indexing reads stored chunk text back: the paragraphs must still be visible in it
    short = Chunker(approx_token_counter).chunk_document(_doc("Menu\n\nBread"))
    assert short[0].text == "Menu\n\nBread"
