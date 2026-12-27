"""Tests for the agent graph. They use a fake LLM and a fake search, so they need no internet or keys."""
import json
import os
from unittest.mock import Mock

import pytest
import requests

os.environ["LANGSMITH_TRACING"] = "false"               # don't record test runs
os.environ.setdefault("GEMINI_API_KEY", "fake-key")     # the model object needs a key, but is never called

from langchain_core.messages import AIMessage

from src.agent import graph


def wants_search(*queries):
    """A fake LLM reply that asks for one search per query."""
    return AIMessage("", tool_calls=[
        {"name": "search_pubmed", "args": {"query": query}, "id": query} for query in queries])


@pytest.fixture
def run(monkeypatch):
    """Run the real graph with fake LLM replies. Returns the final state, the fake LLM and the fake search."""
    def _run(replies, search=None):
        llm = Mock()
        llm.invoke.side_effect = replies
        search = search or Mock(return_value={"message": "1 papers found.", "papers": [{"pmid": "1"}]})
        monkeypatch.setattr(graph, "llm_with_tools", llm)
        monkeypatch.setitem(graph.TOOLS, "search_pubmed", search)
        return graph.ask("a question"), llm, search
    return _run


def test_searches_then_answers(run):
    state, llm, search = run([wants_search("metformin"), AIMessage("answer")])
    assert [m.type for m in state["messages"]] == ["human", "ai", "tool", "ai"]
    assert state["messages"][-1].content == "answer"
    assert state["steps"] == 2
    search.assert_called_once_with(query="metformin")


def test_answers_without_searching(run):
    state, llm, search = run([AIMessage("I only cover medicine side effects.")])
    assert state["steps"] == 1
    search.assert_not_called()


def test_two_searches_in_one_step(run):
    state, llm, search = run([wants_search("sorafenib", "metformin"), AIMessage("answer")])
    results = [m for m in state["messages"] if m.type == "tool"]
    assert [m.tool_call_id for m in results] == ["sorafenib", "metformin"]
    assert state["steps"] == 2


def test_failed_search_is_reported_not_crashed(run):
    down = Mock(side_effect=requests.ConnectionError("down"))
    state, llm, search = run([wants_search("metformin"), AIMessage("The search failed.")], down)
    message = json.loads(state["messages"][2].content)["message"]
    assert "search_pubmed failed" in message
    assert "does not mean there are no side effects" in message


def test_stops_at_the_step_limit(run):
    state, llm, search = run([wants_search(f"try {i}") for i in range(50)])     # never stops asking
    assert llm.invoke.call_count == graph.MAX_STEPS
    assert search.call_count == graph.MAX_STEPS - 1
    assert state["messages"][-1].content == graph.LIMIT_MESSAGE


def test_answer_on_the_last_step_is_kept(run):
    searches = [wants_search(f"try {i}") for i in range(graph.MAX_STEPS - 1)]
    state, llm, search = run(searches + [AIMessage("answer")])
    assert state["messages"][-1].content == "answer"
