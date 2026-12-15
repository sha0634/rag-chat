"""Retrieval: vector search, BM25 keyword search, fusion, and re-ranking.

Modes:
  vector         embeddings only - good at meaning, weak at exact terms/IDs
  bm25           keywords only   - good at exact terms, weak at paraphrases
  hybrid         both, merged with Reciprocal Rank Fusion (RRF)
  hybrid_rerank  hybrid candidates re-scored by a cross-encoder (most accurate)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from rank_bm25 import BM25Okapi

from rag import config
from rag.documents import get_collection

CANDIDATES = 20  # how many results each retriever contributes before fusion/rerank


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    chunk: int
    score: float = 0.0


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


# ---------- vector ----------

def vector_search(query: str, k: int) -> list[Chunk]:
    col = get_collection()
    n = col.count()
    if n == 0:
        return []
    res = col.query(query_texts=[query], n_results=min(k, n))
    return [
        Chunk(id=i, text=d, source=m["source"], chunk=m["chunk"], score=-dist)
        for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


# ---------- BM25 ----------

_bm25_cache: dict = {}


def invalidate_bm25() -> None:
    _bm25_cache.clear()


def _bm25_index():
    key = str(config.DB_PATH)
    if key not in _bm25_cache:
        data = get_collection().get()
        chunks = [
            Chunk(id=i, text=d, source=m["source"], chunk=m["chunk"])
            for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])
        ]
        index = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None
        _bm25_cache[key] = (index, chunks)
    return _bm25_cache[key]


def bm25_search(query: str, k: int) -> list[Chunk]:
    index, chunks = _bm25_index()
    if index is None:
        return []
    scores = index.get_scores(tokenize(query))
    ranked = sorted(zip(chunks, scores), key=lambda cs: cs[1], reverse=True)
    return [replace(c, score=float(s)) for c, s in ranked[:k] if s > 0]


# ---------- fusion & rerank ----------

def rrf(result_lists: list[list[Chunk]], k: int = 60) -> list[Chunk]:
    """Reciprocal Rank Fusion: score = sum over lists of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for results in result_lists:
        for rank, c in enumerate(results, start=1):
            scores[c.id] = scores.get(c.id, 0.0) + 1.0 / (k + rank)
            by_id.setdefault(c.id, c)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [replace(by_id[i], score=scores[i]) for i in ordered]


_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        _reranker = TextCrossEncoder(model_name=config.RERANK_MODEL, cache_dir=str(config.MODEL_CACHE))
    return _reranker


def rerank(query: str, chunks: list[Chunk], k: int) -> list[Chunk]:
    """Cross-encoder reads (query, chunk) together - slower but more accurate than embeddings."""
    if not chunks:
        return []
    scores = list(_get_reranker().rerank(query, [c.text for c in chunks]))
    ranked = sorted(zip(chunks, scores), key=lambda cs: cs[1], reverse=True)
    return [replace(c, score=float(s)) for c, s in ranked[:k]]


# ---------- entry point ----------

def search(query: str, k: int = 4, mode: str = config.DEFAULT_SEARCH_MODE) -> list[Chunk]:
    if mode == "vector":
        return vector_search(query, k)
    if mode == "bm25":
        return bm25_search(query, k)
    if mode not in ("hybrid", "hybrid_rerank"):
        raise ValueError(f"unknown search mode {mode!r}; choose from {config.SEARCH_MODES}")
    fused = rrf([vector_search(query, CANDIDATES), bm25_search(query, CANDIDATES)])
    if mode == "hybrid":
        return fused[:k]
    return rerank(query, fused[:CANDIDATES], k)
