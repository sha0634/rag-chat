"""Settings. Values are read at call time, so tests/eval can override them."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DB_PATH = Path(os.environ.get("RAG_DB_PATH", ROOT / "chroma_db"))
COLLECTION = "docs"
CHUNK_SIZE = 1000  # characters
CHUNK_OVERLAP = 150

CLAUDE_MODEL = "claude-opus-5-5"

# Local model via Ollama. Needs a tool-capable model for agent mode
# (e.g. llama3.1:8b, qwen2.5:7b, or llama3.2:3b on low-RAM machines).
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
MODEL_CACHE = Path(os.environ.get("RAG_MODEL_CACHE", Path.home() / ".cache" / "fastembed"))

SEARCH_MODES = ["vector", "bm25", "hybrid", "hybrid_rerank"]
DEFAULT_SEARCH_MODE = "hybrid_rerank"

SYSTEM_PROMPT = """You answer questions using only the provided context excerpts.
Cite sources inline like [source.md, chunk 3]. If the context doesn't contain
the answer, say you don't know instead of guessing."""

AGENT_PROMPT = """You answer questions about the user's documents. You cannot see
the documents directly: use the search_docs tool to find relevant excerpts.
Search as many times as you need, rephrasing or narrowing the query when results
are off-topic, and search separately for each part of a multi-part question.
Answer only from what the searches returned, cite sources inline like
[source.md, chunk 3], and say you don't know if the documents don't cover it."""
