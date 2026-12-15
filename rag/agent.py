"""Agentic RAG: the model decides when and what to search, via a tool call loop.

Unlike classic RAG (search once, then answer), the model can search several
times, rephrase bad queries, and split multi-part questions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from rag import config
from rag.llm import format_chunks
from rag.search import Chunk, search

MAX_STEPS = 6

TOOL_DESCRIPTION = (
    "Search the user's documents. Returns the most relevant excerpts with their "
    "source file and chunk number. Use short, specific keyword-rich queries."
)
TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "What to search for."},
    },
    "required": ["query"],
    "additionalProperties": False,
}


@dataclass
class AgentResult:
    answer: str
    searches: list[tuple[str, list[Chunk]]] = field(default_factory=list)

    @property
    def chunks(self) -> list[Chunk]:
        seen, out = set(), []
        for _, results in self.searches:
            for c in results:
                if c.id not in seen:
                    seen.add(c.id)
                    out.append(c)
        return out


OnSearch = Optional[Callable[[str, list[Chunk]], None]]


def _run_search(query, k, mode, result: AgentResult, on_search: OnSearch) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    chunks = search(query, k=k, mode=mode)
    result.searches.append((query, chunks))
    if on_search:
        on_search(query, chunks)
    return format_chunks(chunks) if chunks else "No matching excerpts found."


def run_agent(
    backend: str,
    question: str,
    history: list[dict] | None = None,
    k: int = 4,
    mode: str = config.DEFAULT_SEARCH_MODE,
    on_search: OnSearch = None,
    client=None,
) -> AgentResult:
    if backend == "claude":
        return _claude_agent(question, history or [], k, mode, on_search, client)
    if backend == "ollama":
        return _ollama_agent(question, history or [], k, mode, on_search, client)
    raise ValueError(f"unknown backend {backend!r}")


def _claude_agent(question, history, k, mode, on_search, client) -> AgentResult:
    import anthropic

    client = client or anthropic.Anthropic()
    tools = [{"name": "search_docs", "description": TOOL_DESCRIPTION, "input_schema": TOOL_SCHEMA, "strict": True}]
    messages = list(history) + [{"role": "user", "content": question}]
    result = AgentResult(answer="")

    for step in range(MAX_STEPS):
        last_step = step == MAX_STEPS - 1
        response = client.beta.messages.create(
            model=config.CLAUDE_MODEL,
            max_tokens=16000,
            system=config.AGENT_PROMPT,
            tools=tools,
            tool_choice={"type": "none"} if last_step else {"type": "auto"},  # force an answer at the end
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        # Append the full content unchanged (keeps thinking/tool blocks valid for the next turn).
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "refusal":
            result.answer = "The model declined to answer this request."
            return result
        if response.stop_reason != "tool_use":
            result.answer = "".join(b.text for b in response.content if b.type == "text")
            if response.stop_reason == "max_tokens":
                result.answer += "\n\n_(Answer truncated.)_"
            return result

        # Run every tool call and return all results in ONE user message.
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            try:
                output = _run_search(block.input.get("query"), k, mode, result, on_search)
                tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
            except Exception as e:  # noqa: BLE001 - report tool failures to the model instead of crashing
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": f"Error: {e}", "is_error": True}
                )
        messages.append({"role": "user", "content": tool_results})

    result.answer = "Stopped: reached the search limit without a final answer."
    return result


def _ollama_agent(question, history, k, mode, on_search, client) -> AgentResult:
    import ollama

    client = client or ollama.Client(host=config.OLLAMA_HOST)
    tools = [{
        "type": "function",
        "function": {"name": "search_docs", "description": TOOL_DESCRIPTION, "parameters": TOOL_SCHEMA},
    }]
    messages = [{"role": "system", "content": config.AGENT_PROMPT}] + list(history) + [{"role": "user", "content": question}]
    result = AgentResult(answer="")

    for step in range(MAX_STEPS):
        last_step = step == MAX_STEPS - 1
        response = client.chat(model=config.OLLAMA_MODEL, messages=messages, tools=None if last_step else tools)
        msg = response.message
        messages.append(msg)
        if not msg.tool_calls:
            result.answer = msg.content or ""
            return result
        for call in msg.tool_calls:
            args = call.function.arguments or {}
            try:
                output = _run_search(args.get("query"), k, mode, result, on_search)
            except Exception as e:  # noqa: BLE001 - report tool failures to the model
                output = f"Error: {e}"
            messages.append({"role": "tool", "content": output, "tool_name": call.function.name})

    result.answer = "Stopped: reached the search limit without a final answer."
    return result
