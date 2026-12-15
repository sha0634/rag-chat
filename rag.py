"""Core RAG logic: ingest documents, retrieve relevant chunks, answer with Claude."""

from __future__ import annotations

from pathlib import Path

import anthropic
import chromadb
from pypdf import PdfReader

DB_PATH = Path(__file__).parent / "chroma_db"
COLLECTION = "docs"
CHUNK_SIZE = 1500  # characters (~375 tokens)
CHUNK_OVERLAP = 200
MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """You answer questions using only the provided context excerpts.
Cite sources inline like [source.pdf, chunk 3]. If the context doesn't contain
the answer, say so plainly instead of guessing."""


def _collection():
    # Local on-disk store; uses Chroma's built-in MiniLM embedding model (no GPU needed).
    client = chromadb.PersistentClient(path=str(DB_PATH))
    return client.get_or_create_collection(COLLECTION)


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start : start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def ingest(path: Path) -> int:
    """Chunk and embed one file. Re-ingesting the same file replaces its chunks."""
    chunks = chunk_text(read_file(path))
    if not chunks:
        return 0
    col = _collection()
    col.delete(where={"source": path.name})
    col.add(
        ids=[f"{path.name}::{i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=[{"source": path.name, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)


def retrieve(question: str, k: int = 4) -> list[dict]:
    col = _collection()
    if col.count() == 0:
        return []
    res = col.query(query_texts=[question], n_results=min(k, col.count()))
    return [
        {"text": doc, "source": meta["source"], "chunk": meta["chunk"], "distance": dist}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def answer(question: str, chunks: list[dict], history: list[dict] | None = None):
    """Stream Claude's answer. Yields text pieces."""
    context = "\n\n".join(
        f"<excerpt source=\"{c['source']}\" chunk=\"{c['chunk']}\">\n{c['text']}\n</excerpt>"
        for c in chunks
    )
    messages = list(history or []) + [
        {"role": "user", "content": f"<context>\n{context}\n</context>\n\nQuestion: {question}"}
    ]
    client = anthropic.Anthropic()
    with client.beta.messages.stream(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=messages,
        thinking={"type": "adaptive"},
        output_config={"effort": "low"},  # simple Q&A; raise for harder questions
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # retry on a fallback model if a safety classifier declines
    ) as stream:
        for text in stream.text_stream:
            yield text
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        yield "\n\n_(The model declined to answer this request.)_"
    elif final.stop_reason == "max_tokens":
        yield "\n\n_(Answer truncated.)_"
