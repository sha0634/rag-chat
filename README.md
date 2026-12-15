# Chat with your docs (RAG starter)

Upload PDFs/text, ask questions, get answers grounded in your documents with citations.

**Pipeline:** read file → split into overlapping chunks → embed (Chroma's built-in MiniLM, runs locally) → store in Chroma (`chroma_db/`) → retrieve top-k chunks for a question → Claude answers using only those chunks.

| File | What it does |
|---|---|
| `rag.py` | Chunking, ingest, retrieval, Claude call — the part to study |
| `app.py` | Streamlit chat UI |
| `ingest.py` | Bulk-ingest a folder from the command line |

## Setup

```bash
cd ~/Desktop/rag-chat
source .venv/bin/activate          # already created; else: python3 -m venv .venv && pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...  # from console.anthropic.com
```

## Run

```bash
python ingest.py            # ingests ./docs (includes a sample.md)
streamlit run app.py        # opens http://127.0.0.1:8501 (local only)
```

Try: "When are deployments allowed?" or "How fast must on-call acknowledge a page?"

## Experiments to learn from

1. Change `CHUNK_SIZE` / `CHUNK_OVERLAP` in `rag.py`, re-ingest (delete `chroma_db/` first), compare answers.
2. Vary "Chunks to retrieve" and watch the Sources panel — when does it pull irrelevant chunks?
3. Ask something not in the docs — does it correctly say it doesn't know?
4. Swap in a different embedding model (e.g. `sentence-transformers`) and compare retrieval.
5. Write 10 question/answer pairs and score accuracy automatically.

Note: your uploaded documents are sent to the Claude API as context. Don't upload confidential material.
