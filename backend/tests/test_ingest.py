import pytest

from app.chunking import chunk_pages, split_text
from app.pdf import InvalidPdf, extract_pages


def test_extracts_text_per_page(sample_pdf):
    pages = extract_pages(sample_pdf)
    assert [n for n, _ in pages] == [1, 2, 3, 4]
    assert "45.000 pesos" in pages[1][1]


def test_rejects_non_pdfs():
    with pytest.raises(InvalidPdf):
        extract_pages(b"not a pdf at all")


def test_chunks_respect_size_and_keep_overlap():
    text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(60))
    chunks = split_text(text, size=200, overlap=60)
    assert all(len(c) <= 200 + 60 for c in chunks)
    assert len(chunks) > 5
    # Each chunk starts with words from the end of the previous one.
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.split()[0] in prev


def test_very_long_sentence_is_cut():
    chunks = split_text("x" * 1000, size=300, overlap=50)
    assert all(len(c) <= 300 for c in chunks)
    assert len(chunks) >= 4


def test_size_must_exceed_overlap():
    with pytest.raises(ValueError):
        split_text("a", size=10, overlap=10)


def test_chunks_remember_their_page():
    chunks = chunk_pages([(1, "Uno. Dos."), (3, "Tres.")], size=100, overlap=10)
    assert [(c.page, c.index) for c in chunks] == [(1, 0), (3, 1)]
