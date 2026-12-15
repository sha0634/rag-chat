"""Streamlit chat UI. Run: streamlit run app.py"""

import tempfile
from pathlib import Path

import anthropic
import streamlit as st

import rag

st.set_page_config(page_title="Chat with your docs", page_icon="📄")
st.title("📄 Chat with your docs")

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDF / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if uploads and st.button("Ingest"):
        for up in uploads:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / Path(up.name).name  # strip any path components
                path.write_bytes(up.getvalue())
                n = rag.ingest(path)
            st.success(f"{up.name}: {n} chunks")
    top_k = st.slider("Chunks to retrieve", 1, 10, 4)
    if st.button("Clear chat"):
        st.session_state.history = []

st.session_state.setdefault("history", [])

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["display"])

if question := st.chat_input("Ask something about your documents"):
    with st.chat_message("user"):
        st.markdown(question)

    chunks = rag.retrieve(question, k=top_k)
    with st.chat_message("assistant"):
        if not chunks:
            reply = "No documents ingested yet — upload some in the sidebar."
            st.markdown(reply)
        else:
            api_history = [{"role": m["role"], "content": m["display"]} for m in st.session_state.history]
            try:
                reply = st.write_stream(rag.answer(question, chunks, api_history))
            except anthropic.AuthenticationError:
                reply = "Authentication failed — start with `python run.py` or set ANTHROPIC_API_KEY."
                st.error(reply)
            except anthropic.APIError as e:
                reply = f"API error: {e}"
                st.error(reply)
            with st.expander("Sources"):
                for c in chunks:
                    st.markdown(f"**{c['source']} — chunk {c['chunk']}** (distance {c['distance']:.3f})")
                    st.text(c["text"][:500])

    st.session_state.history += [
        {"role": "user", "display": question},
        {"role": "assistant", "display": reply},
    ]
