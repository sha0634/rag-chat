import pytest

from rag.documents import chunk_text, get_collection, ingest


def test_chunks_respect_size_and_overlap():
    text = "".join(chr(97 + i % 26) for i in range(2500))
    chunks = chunk_text(text, size=1000, overlap=100)
    assert [len(c) for c in chunks] == [1000, 1000, 700]
    assert chunks[0][-100:] == chunks[1][:100]  # overlap is shared


def test_empty_and_whitespace_text_gives_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("abc", size=10, overlap=10)


def test_reingest_replaces_chunks(indexed, tmp_path):
    f = tmp_path / "note.md"
    f.write_text("first version " * 200)
    first = ingest(f)
    f.write_text("short")
    assert ingest(f) == 1 < first
    stored = get_collection().get(where={"source": "note.md"})
    assert stored["documents"] == ["short"]
