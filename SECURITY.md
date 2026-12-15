# Security notes

## Network exposure
- The app binds to `127.0.0.1` (see `.streamlit/config.toml`). Docker publishes it on `127.0.0.1` only.
- The Ollama container publishes no port; only the app container can reach it.
- Uploaded filenames are stripped of directories (`rag.documents.safe_filename`), which blocks `../` path traversal.
- There is no login. Don't expose this app to a network: anyone who can reach it can read your documents and spend your API credits.

## Secrets
- The API key comes from the `ANTHROPIC_API_KEY` environment variable or the hidden prompt in `run.py`. It is never written to disk.
- `.env` is git-ignored.

## Known dependency advisories (accepted)
CI runs `pip-audit` and fails on any new advisory. These have no fixed release yet and are ignored with the reasons below:

| ID | Package | Why it doesn't apply here |
|---|---|---|
| PYSEC-2026-311, -3813, -3814, -3815 | chromadb | They affect the Chroma **server** (HTTP API and multi-tenant permissions). This app uses Chroma embedded in-process (`PersistentClient`), so no Chroma server runs. |
| PYSEC-2026-4403, -4404, -4405, -4406 | orjson | Memory-safety bugs in serializing or parsing crafted JSON. orjson is a transitive dependency, and the app never passes untrusted JSON to it. Revisit when a fix is released. |

Use Python 3.10+: on Python 3.9 many dependencies can't upgrade to their patched versions (pip-audit reports 100+ advisories there).
