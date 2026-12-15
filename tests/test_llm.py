"""Classic-RAG answer step with fake Claude/Ollama clients (no network)."""

from contextlib import contextmanager
from types import SimpleNamespace as NS

import anthropic
import ollama
import pytest

from rag import config, llm
from rag.search import Chunk

CHUNKS = [Chunk(id="a::0", text="Deploys run Tuesday.", source="a.md", chunk=0)]


class FakeAnthropic:
    last_request = None

    def __init__(self, pieces, stop_reason="end_turn"):
        self.pieces, self.stop_reason = pieces, stop_reason
        self.beta = NS(messages=NS(stream=self._stream))

    @contextmanager
    def _stream(self, **kwargs):
        FakeAnthropic.last_request = kwargs
        yield NS(text_stream=iter(self.pieces), get_final_message=lambda: NS(stop_reason=self.stop_reason))


def use_fake_claude(monkeypatch, pieces, stop_reason="end_turn"):
    monkeypatch.setattr(anthropic, "Anthropic", lambda: FakeAnthropic(pieces, stop_reason))


def test_claude_streams_text_and_sends_context(monkeypatch):
    use_fake_claude(monkeypatch, ["Tues", "day."])
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    out = "".join(llm.answer("claude", "When?", CHUNKS, history))

    assert out == "Tuesday."
    req = FakeAnthropic.last_request
    assert req["model"] == config.CLAUDE_MODEL
    assert req["thinking"] == {"type": "adaptive"}
    assert req["max_tokens"] == 16000
    assert req["output_config"] == {"effort": "low"}
    # refusal fallback must stay enabled
    assert req["betas"] == ["server-side-fallback-2026-07-01"]
    assert req["fallbacks"] == "default"
    assert req["system"] == config.SYSTEM_PROMPT
    assert req["messages"][:2] == history
    assert req["messages"][-1]["role"] == "user"
    last = req["messages"][-1]["content"]
    assert 'source="a.md"' in last and "Deploys run Tuesday." in last and last.endswith("Question: When?")


@pytest.mark.parametrize("stop, note", [
    ("refusal", "\n\n_(The model declined to answer this request.)_"),
    ("max_tokens", "\n\n_(Answer truncated.)_"),
])
def test_claude_flags_refusal_and_truncation(monkeypatch, stop, note):
    use_fake_claude(monkeypatch, ["partial"], stop)
    assert "".join(llm.answer("claude", "q", CHUNKS)) == "partial" + note


def test_ollama_streams_and_uses_configured_model(monkeypatch):
    calls = []

    class FakeClient:
        def __init__(self, host):
            calls.append(("host", host))

        def chat(self, **kwargs):
            calls.append(("chat", kwargs))
            return iter([NS(message=NS(content="Tue")), NS(message=NS(content=None)), NS(message=NS(content="sday"))])

    monkeypatch.setattr(ollama, "Client", FakeClient)
    assert "".join(llm.answer("ollama", "When?", CHUNKS)) == "Tuesday"
    assert calls[0] == ("host", config.OLLAMA_HOST)
    kwargs = calls[1][1]
    assert kwargs["model"] == config.OLLAMA_MODEL and kwargs["stream"] is True
    assert kwargs["messages"][0] == {"role": "system", "content": config.SYSTEM_PROMPT}
    last = kwargs["messages"][-1]
    assert set(last) == {"role", "content"} and last["role"] == "user"
    assert "Deploys run Tuesday." in last["content"] and last["content"].endswith("Question: When?")


def test_unknown_backend():
    with pytest.raises(ValueError, match="unknown backend 'gpt'"):
        llm.answer("gpt", "q", CHUNKS)
