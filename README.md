# Chat with your docs (RAG)

[![CI](https://github.com/sha0634/rag-chat/actions/workflows/ci.yml/badge.svg)](https://github.com/sha0634/rag-chat/actions/workflows/ci.yml)

Ask questions about your PDFs and notes and get answers with citations. Built as a
learning project. It covers hybrid retrieval, re-ranking, agentic RAG, local
vs. hosted LLMs, and an evaluation harness that measures every change.

## Features

- **Hybrid search.** Vector search (embeddings) and BM25 keyword search, merged with
  Reciprocal Rank Fusion, then re-ranked by a cross-encoder.
- **Two model backends.** Claude (Anthropic API) or any local model through **Ollama** (free, private).
- **Agent mode.** The model calls a `search_docs` tool itself. It can search several times,
  rephrase queries, and split multi-part questions.
- **Evaluation harness.** 30 test questions. Measures retrieval hit rate, recall and MRR
  per search mode, plus answer accuracy per backend.
- **Engineering.** Unit tests, a Dockerfile with docker-compose, and GitHub Actions CI with a
  retrieval-quality gate.

## How it works

```
             ┌── vector search (Chroma + MiniLM) ──┐
question ────┤                                     ├─ RRF fusion ─ cross-encoder rerank ─ top-k chunks
             └── BM25 keyword search ──────────────┘                                          │
                                                                                              ▼
                                                     Claude / Ollama ── answer with [source, chunk] citations
```

In **agent mode** the model receives a `search_docs` tool instead of pre-fetched chunks
and runs the pipeline above as many times as it needs.

| Path | Purpose |
|---|---|
| `rag/documents.py` | Read PDF/TXT/MD, chunk, store in Chroma |
| `rag/search.py` | Vector, BM25, RRF fusion, cross-encoder rerank |
| `rag/llm.py` | Classic RAG answer step (Claude or Ollama, streamed) |
| `rag/agent.py` | Agentic tool-calling loop (Claude or Ollama) |
| `app.py` | Streamlit chat UI |
| `eval/` | Test questions and evaluation runner |
| `docs/` | Sample (fictional) documents used by the app and the eval |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python ingest.py                      # index ./docs
```

**Option 1: free local model (Ollama)**
```bash
brew install ollama                   # or https://ollama.com/download
ollama serve &                        # listens on 127.0.0.1:11434
ollama pull llama3.1:8b               # ~5 GB; use llama3.2:3b on 8-16 GB machines
streamlit run app.py                  # pick "Ollama" in the sidebar
```

**Option 2: Claude.** Get a key at console.anthropic.com.
```bash
python run.py                         # asks for the key (hidden input), then starts the app
# or: export ANTHROPIC_API_KEY=sk-ant-... && streamlit run app.py
```

The app opens at http://127.0.0.1:8501 and only accepts connections from your machine.

## Docker

```bash
docker compose up --build                          # app only (Claude backend)
docker compose --profile ollama up --build         # app + Ollama container
docker compose exec ollama ollama pull llama3.1:8b
```

The port is published on `127.0.0.1` only. If you use plain `docker run`, keep it that way:
`docker run -p 127.0.0.1:8501:8501 rag-chat`. A bare `-p 8501:8501` exposes the app to your whole network. The Ollama container publishes no port at all;
only the app container can reach it. Pass your API key via your shell environment or a
`.env` file (git-ignored). Note: Ollama inside Docker on a Mac runs on CPU only. For
speed, run Ollama natively and use the app container alone.

## Evaluation

```bash
python -m eval.run --retrieval --k 2                    # free, compares all 4 search modes
python -m eval.run --answers --backend ollama           # answer accuracy with a local model
python -m eval.run --answers --backend ollama --agent   # same, agent mode
python -m eval.run --answers --backend claude --agent   # Claude (uses API credits)
```

Retrieval results on the sample docs (28 answerable questions, k=2):

| mode | hit rate | MRR |
|---|---|---|
| vector | 89% | 0.86 |
| bm25 | 93% | 0.95 |
| hybrid | 96% | 0.91 |
| **hybrid_rerank** | **100%** | **0.96** |

Vector search misses exact identifiers (form `EXP-7`, `SEV-2`). BM25 misses paraphrases.
Hybrid search plus re-ranking gets both. CI fails if `hybrid_rerank` drops below 90%.

Answer accuracy with a free local model (`llama3.1:8b` via Ollama, hybrid_rerank, k=4):

| mode | accuracy | notes |
|---|---|---|
| classic RAG | 30/30 | |
| agent | 29/30 | q07: the model quoted the standard hotel limit (180 EUR) instead of the high-cost-city limit for Zurich (260 EUR) |

Answer grading is deliberately simple: the answer must contain the expected facts, or
admit it doesn't know when the docs don't cover the question. Full per-question results
are saved to `eval/results/`.

## Tests

```bash
pytest -q
```

The agent loop is tested with fake model clients, so tests need no API key and no Ollama.

## Ideas to try next

- Chunk by headings instead of fixed sizes, and measure the effect with the eval.
- Rewrite follow-up questions ("what about Fridays?") into standalone queries.
- Grade answers with an LLM judge instead of keyword matching.
- Build a harder eval: more documents, more distractors, smaller k.

Note: documents you ask about are sent to the model you choose. With Ollama they never leave your machine.
