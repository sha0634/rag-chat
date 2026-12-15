"""Agent loop tests with fake model clients (no API calls, no Ollama needed)."""

from types import SimpleNamespace as NS

from rag.agent import MAX_STEPS, run_agent


def tool_use(id_, query):
    return NS(type="tool_use", id=id_, name="search_docs", input={"query": query})


def text(t):
    return NS(type="text", text=t)


class FakeClaude:
    """Replays scripted responses and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})  # snapshot
        return self.responses.pop(0)


def test_claude_agent_searches_then_answers(indexed):
    first = NS(stop_reason="tool_use", content=[tool_use("t1", "hotel limit Zurich"), tool_use("t2", "learning budget")])
    client = FakeClaude([
        first,
        NS(stop_reason="end_turn", content=[text("260 EUR and 1,200 EUR.")]),
    ])
    seen = []
    result = run_agent("claude", "hotel and budget?", client=client, on_search=lambda q, cs: seen.append(q))

    assert result.answer == "260 EUR and 1,200 EUR."
    assert seen == ["hotel limit Zurich", "learning budget"]
    # both tool results go back in ONE user message, matched by id
    tool_msg = client.requests[1]["messages"][-1]
    assert tool_msg["role"] == "user"
    assert [b["tool_use_id"] for b in tool_msg["content"]] == ["t1", "t2"]
    assert "expense_policy.md" in tool_msg["content"][0]["content"]
    # assistant content is passed back unchanged
    assert client.requests[1]["messages"][-2]["content"] is first.content


def test_claude_agent_reports_bad_tool_input_as_error(indexed):
    client = FakeClaude([
        NS(stop_reason="tool_use", content=[tool_use("t1", "")]),
        NS(stop_reason="end_turn", content=[text("I don't know.")]),
    ])
    run_agent("claude", "?", client=client)
    result_block = client.requests[1]["messages"][-1]["content"][0]
    assert result_block["is_error"] is True


def test_claude_agent_forces_answer_on_last_step(indexed):
    loops = [NS(stop_reason="tool_use", content=[tool_use(f"t{i}", "on-call")]) for i in range(MAX_STEPS - 1)]
    client = FakeClaude(loops + [NS(stop_reason="end_turn", content=[text("done")])])
    result = run_agent("claude", "?", client=client)
    assert result.answer == "done"
    assert client.requests[-1]["tool_choice"] == {"type": "none"}
    assert all(r["tool_choice"] == {"type": "auto"} for r in client.requests[:-1])


def test_claude_agent_handles_refusal(indexed):
    client = FakeClaude([NS(stop_reason="refusal", content=[])])
    assert "declined" in run_agent("claude", "?", client=client).answer


class FakeOllama:
    def __init__(self, messages):
        self.messages = list(messages)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})  # snapshot
        return NS(message=self.messages.pop(0))


def test_ollama_agent_loop(indexed):
    call = NS(function=NS(name="search_docs", arguments={"query": "ERR-4471"}))
    client = FakeOllama([
        NS(content="", tool_calls=[call]),
        NS(content="Compressor protection, no action needed.", tool_calls=None),
    ])
    result = run_agent("ollama", "What is ERR-4471?", client=client)
    assert result.answer.startswith("Compressor")
    assert result.searches[0][0] == "ERR-4471"
    tool_msg = client.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "ERR-4471" in tool_msg["content"]


def test_claude_agent_gives_up_if_model_keeps_calling_tools(indexed):
    client = FakeClaude([NS(stop_reason="tool_use", content=[tool_use(f"t{i}", "x")]) for i in range(MAX_STEPS)])
    assert "search limit" in run_agent("claude", "?", client=client).answer
    assert len(client.requests) == MAX_STEPS


def test_ollama_agent_withholds_tools_on_last_step_and_survives_bad_args(indexed):
    bad = NS(function=NS(name="search_docs", arguments=None))
    client = FakeOllama([NS(content="", tool_calls=[bad]) for _ in range(MAX_STEPS - 1)] + [NS(content="ok", tool_calls=None)])
    assert run_agent("ollama", "?", client=client).answer == "ok"
    assert client.calls[-1]["tools"] is None and client.calls[0]["tools"]
    assert client.calls[1]["messages"][-1]["content"].startswith("Error:")


def test_unknown_backend_agent():
    import pytest
    with pytest.raises(ValueError):
        run_agent("gpt", "?")
