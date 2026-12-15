"""Classic RAG answer step: retrieved chunks + question -> streamed answer.

Two backends: Claude (Anthropic API, paid) and Ollama (local model, free).
"""

from __future__ import annotations

from collections.abc import Iterator

from rag import config
from rag.search import Chunk

BACKENDS = ["claude", "ollama"]


def format_chunks(chunks: list[Chunk]) -> str:
    return "\n\n".join(
        f'<excerpt source="{c.source}" chunk="{c.chunk}">\n{c.text}\n</excerpt>' for c in chunks
    )


def _user_turn(question: str, chunks: list[Chunk]) -> str:
    return f"<context>\n{format_chunks(chunks)}\n</context>\n\nQuestion: {question}"


def answer(backend: str, question: str, chunks: list[Chunk], history: list[dict] | None = None) -> Iterator[str]:
    """Stream the answer. `history` is a list of {"role", "content": str} messages."""
    if backend == "claude":
        return _claude_answer(question, chunks, history or [])
    if backend == "ollama":
        return _ollama_answer(question, chunks, history or [])
    raise ValueError(f"unknown backend {backend!r}")


def _claude_answer(question, chunks, history) -> Iterator[str]:
    import anthropic

    client = anthropic.Anthropic()
    messages = history + [{"role": "user", "content": _user_turn(question, chunks)}]
    with client.beta.messages.stream(
        model=config.CLAUDE_MODEL,
        max_tokens=16000,
        system=config.SYSTEM_PROMPT,
        messages=messages,
        thinking={"type": "adaptive"},
        output_config={"effort": "low"},  # simple grounded Q&A
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # retry on a fallback model if a safety classifier declines
    ) as stream:
        yield from stream.text_stream
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        yield "\n\n_(The model declined to answer this request.)_"
    elif final.stop_reason == "max_tokens":
        yield "\n\n_(Answer truncated.)_"


def _ollama_answer(question, chunks, history) -> Iterator[str]:
    import ollama

    client = ollama.Client(host=config.OLLAMA_HOST)
    messages = (
        [{"role": "system", "content": config.SYSTEM_PROMPT}]
        + history
        + [{"role": "user", "content": _user_turn(question, chunks)}]
    )
    for part in client.chat(model=config.OLLAMA_MODEL, messages=messages, stream=True):
        yield part.message.content or ""
