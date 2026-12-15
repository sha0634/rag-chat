"""Live tests against real models. Skipped automatically when unavailable.

Ollama: needs `ollama serve` running with config.OLLAMA_MODEL pulled.
Claude: needs ANTHROPIC_API_KEY set (costs a few cents).
"""

import os

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from rag import config, llm
from rag.agent import run_agent
from rag.search import search


def ollama_ready() -> bool:
    try:
        tags = httpx.get(f"{config.OLLAMA_HOST}/api/tags", timeout=2).json()
        return any(m["name"] == config.OLLAMA_MODEL for m in tags.get("models", []))
    except Exception:  # noqa: BLE001 - any failure means 'not available'
        return False


needs_ollama = pytest.mark.skipif(not ollama_ready(), reason="Ollama not running or model not pulled")
needs_claude = pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set")
pytestmark = pytest.mark.live

Q = "What does error ERR-4471 mean on the thermostat?"


@needs_ollama
def test_ollama_classic(indexed):
    out = "".join(llm.answer("ollama", Q, search(Q, k=3)))
    assert "compressor" in out.lower()


@needs_ollama
def test_ollama_agent(indexed):
    result = run_agent("ollama", Q, k=3)
    assert result.searches, "agent should call search_docs at least once"
    assert "compressor" in result.answer.lower()


@needs_ollama
def test_ui_end_to_end_with_ollama(indexed):
    """Drive the real Streamlit app: pick Ollama, ask a question, check the reply and sources."""
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=180).run()
    at.radio[0].set_value("ollama").run()
    at.chat_input[0].set_value(Q).run()
    assert not at.exception
    reply = at.chat_message[-1].markdown[0].value.lower()
    assert "compressor" in reply
    assert any("Sources" in e.label for e in at.expander)


@needs_ollama
def test_ui_agent_mode_with_ollama(indexed):
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=180).run()
    at.radio[0].set_value("ollama").run()
    at.toggle[0].set_value(True).run()
    at.chat_input[0].set_value(Q).run()
    assert not at.exception
    text = " ".join(m.value for m in at.chat_message[-1].markdown).lower()
    assert "🔎" in text, "search steps should be shown"
    assert "compressor" in text


@needs_claude
def test_claude_classic(indexed):
    out = "".join(llm.answer("claude", Q, search(Q, k=3)))
    assert "compressor" in out.lower()


@needs_claude
def test_claude_agent(indexed):
    result = run_agent("claude", Q, k=3)
    assert result.searches and "compressor" in result.answer.lower()
