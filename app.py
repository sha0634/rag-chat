"""Streamlit chat UI. Run: python run.py  (or: streamlit run app.py)"""

import tempfile
from pathlib import Path

import streamlit as st

from rag import config, llm
from rag.agent import run_agent
from rag.documents import ingest, safe_filename
from rag.search import search

st.set_page_config(page_title="Chat with your docs", page_icon="📄")
st.title("📄 Chat with your docs")

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDF / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if uploads and st.button("Ingest"):
        for up in uploads:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / safe_filename(up.name)
                path.write_bytes(up.getvalue())
                n = ingest(path)
            st.success(f"{up.name}: {n} chunks")

    st.header("Settings")
    backend = st.radio("Model", llm.BACKENDS, format_func={"claude": "Claude (API)", "ollama": "Ollama (local, free)"}.get)
    if backend == "ollama":
        config.OLLAMA_MODEL = st.text_input("Ollama model", config.OLLAMA_MODEL)
    agent_mode = st.toggle("Agent mode (model decides what to search)", value=False)
    mode = st.selectbox("Search mode", config.SEARCH_MODES, index=config.SEARCH_MODES.index(config.DEFAULT_SEARCH_MODE))
    top_k = st.slider("Chunks per search", 1, 10, 4)
    if st.button("Clear chat"):
        st.session_state.history = []

st.session_state.setdefault("history", [])


def show_sources(chunks):
    with st.expander(f"Sources ({len(chunks)})"):
        for c in chunks:
            st.markdown(f"**{c.source} — chunk {c.chunk}** (score {c.score:.3f})")
            st.text(c.text[:500])


def friendly_error(e: Exception) -> str:
    name = type(e).__name__
    if name == "AuthenticationError":
        return "Claude authentication failed — start with `python run.py` or set ANTHROPIC_API_KEY."
    if backend == "ollama" and ("Connect" in name or "connection" in str(e).lower()):
        return f"Can't reach Ollama at {config.OLLAMA_HOST} — is `ollama serve` running?"
    if backend == "ollama" and "not found" in str(e).lower():
        return f"Ollama model not found — run `ollama pull {config.OLLAMA_MODEL}`."
    return f"{name}: {e}"


for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask something about your documents"):
    with st.chat_message("user"):
        st.markdown(question)
    history = list(st.session_state.history)

    with st.chat_message("assistant"):
        try:
            if agent_mode:
                with st.status("Agent searching…", expanded=True) as status:
                    result = run_agent(
                        backend, question, history, k=top_k, mode=mode,
                        on_search=lambda q, cs: st.write(f"🔎 `{q}` → {len(cs)} results"),
                    )
                    status.update(label=f"Done after {len(result.searches)} search(es)", state="complete", expanded=False)
                reply, chunks = result.answer, result.chunks
                st.markdown(reply)
            else:
                chunks = search(question, k=top_k, mode=mode)
                if not chunks:
                    reply = "No documents ingested yet — upload some in the sidebar."
                    st.markdown(reply)
                else:
                    reply = st.write_stream(llm.answer(backend, question, chunks, history))
            if chunks:
                show_sources(chunks)
        except Exception as e:  # noqa: BLE001 - UI error boundary: show any failure to the user
            reply = friendly_error(e)
            st.error(reply)

    st.session_state.history += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": reply},
    ]
