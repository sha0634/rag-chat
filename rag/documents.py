"""Reading, chunking and ingesting documents into the vector store."""

from __future__ import annotations

from pathlib import Path

import chromadb
from pypdf import PdfReader

from rag import config

SUPPORTED = {".pdf", ".txt", ".md"}

_clients: dict = {}


def get_collection():
    """Local on-disk Chroma collection (Chroma's built-in MiniLM embeddings)."""
    path = str(config.DB_PATH)
    if path not in _clients:
        _clients[path] = chromadb.PersistentClient(path=path)
    return _clients[path].get_or_create_collection(config.COLLECTION)


def safe_filename(name: str) -> str:
    """Strip directories from an uploaded filename (blocks ../ path traversal)."""
    cleaned = Path(name.replace("\\", "/")).name.strip()
    if cleaned in ("", ".", ".."):
        raise ValueError(f"invalid filename: {name!r}")
    return cleaned


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    size = size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start : start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def ingest(path: Path) -> int:
    """Chunk and embed one file. Re-ingesting the same file replaces its chunks."""
    from rag import search  # local import avoids a cycle

    chunks = chunk_text(read_file(path))
    col = get_collection()
    col.delete(where={"source": path.name})
    if chunks:
        col.add(
            ids=[f"{path.name}::{i}" for i in range(len(chunks))],
            documents=chunks,
            metadatas=[{"source": path.name, "chunk": i} for i in range(len(chunks))],
        )
    search.invalidate_bm25()
    return len(chunks)


def ingest_folder(folder: Path) -> dict[str, int]:
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED)
    return {f.name: ingest(f) for f in files}
