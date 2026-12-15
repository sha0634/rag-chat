"""Edge cases: PDFs, unicode, big files, odd queries, hostile filenames."""

import time

import pytest
from pypdf import PdfWriter

from rag.documents import chunk_text, get_collection, ingest, read_file, safe_filename
from rag.search import bm25_search, search


def make_text_pdf(path, text):
    """Write a minimal one-page PDF containing `text` (no extra libraries needed)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
         b"/Resources << /Font << /F1 5 0 R >> >> >>"),
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.write_bytes(bytes(out))


def test_pdf_text_is_extracted_and_searchable(indexed, tmp_path):
    pdf = tmp_path / "manual.pdf"
    make_text_pdf(pdf, "The zorblax valve must be tightened to 42 newton metres.")
    assert "zorblax" in read_file(pdf)
    assert ingest(pdf) == 1
    assert bm25_search("zorblax valve", k=1)[0].source == "manual.pdf"


def test_scanned_or_blank_pdf_gives_zero_chunks(indexed, tmp_path):
    pdf = tmp_path / "scan.pdf"
    w = PdfWriter()
    w.add_blank_page(width=612, height=792)
    with open(pdf, "wb") as f:
        w.write(f)
    assert ingest(pdf) == 0
    assert get_collection().get(where={"source": "scan.pdf"})["ids"] == []


def test_unicode_and_emoji(indexed, tmp_path):
    f = tmp_path / "hindi.md"
    f.write_text("नमस्ते दुनिया 🚀 Café crème. Der Übergang ist schön.", encoding="utf-8")
    assert ingest(f) == 1
    assert bm25_search("Übergang", k=1)[0].source == "hindi.md"
    assert bm25_search("नमस्ते", k=1)[0].source == "hindi.md"


@pytest.mark.slow
def test_large_file_ingests_quickly(indexed, tmp_path):
    f = tmp_path / "big.txt"
    f.write_text("Lorem ipsum dolor sit amet. " * 40_000)  # ~1.1 MB
    start = time.time()
    n = ingest(f)
    assert n == len(chunk_text(f.read_text())) > 1000
    assert time.time() - start < 120


@pytest.mark.parametrize("query", ["", "   ", "?!", "a" * 5000])
@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid", "hybrid_rerank"])
def test_odd_queries_dont_crash(indexed, mode, query):
    assert isinstance(search(query, k=3, mode=mode), list)


def test_k_larger_than_corpus(indexed):
    # Chroma's HNSW index is *approximate*, so it may return slightly fewer than all chunks.
    n = get_collection().count()
    assert 0.99 * n <= len(search("deployments", k=10_000, mode="vector")) <= n


@pytest.mark.parametrize("name, expected", [
    ("report.pdf", "report.pdf"),
    ("../../etc/passwd", "passwd"),
    ("/abs/path/notes.md", "notes.md"),
    ("..\\..\\windows\\evil.txt", "evil.txt"),
])
def test_safe_filename_strips_directories(name, expected):
    assert safe_filename(name) == expected


@pytest.mark.parametrize("name", ["", ".", "..", "../", "   "])
def test_safe_filename_rejects_empty(name):
    with pytest.raises(ValueError, match="invalid filename"):
        safe_filename(name)
