"""Tests for the memory of long chats. The LLMs are fake, so they need no internet or keys."""
import json
import os
from unittest.mock import Mock

import pytest

os.environ["LANGSMITH_TRACING"] = "false"               # don't record test runs
os.environ.setdefault("GEMINI_API_KEY", "fake-key")     # the model object needs a key, but is never called

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent import chat, graph, memory


@pytest.fixture
def llms(monkeypatch):
    """A fake planner that always answers "ok", and a fake summariser."""
    planner, summariser = Mock(), Mock()
    planner.invoke.side_effect = lambda messages: AIMessage("ok")
    summariser.invoke.side_effect = lambda prompt: AIMessage("the summary")
    monkeypatch.setattr(graph, "llm_with_tools", planner)
    monkeypatch.setattr(graph, "llm", summariser)
    return planner, summariser


def ask_many(agent, first, last):
    for i in range(first, last + 1):
        chat.ask(agent, "a", f"question {i}")


def sent(planner):
    """The user messages in the planner's latest call."""
    return [m.content for m in planner.invoke.call_args.args[0] if m.type == "human"]


def test_a_short_chat_is_sent_in_full(llms, tmp_path):
    planner, summariser = llms
    ask_many(chat.chat_agent(tmp_path / "c.sqlite"), 1, 6)
    summariser.invoke.assert_not_called()
    assert sent(planner) == [f"question {i}" for i in range(1, 7)]


def test_the_seventh_question_shortens_the_first_four(llms, tmp_path):
    planner, summariser = llms
    agent = chat.chat_agent(tmp_path / "c.sqlite")
    ask_many(agent, 1, 7)
    prompt = summariser.invoke.call_args.args[0]
    assert "question 4" in prompt and "question 5" not in prompt
    assert "the summary" in sent(planner)[0]
    assert sent(planner)[1:] == ["question 5", "question 6", "question 7"]
    saved = agent.get_state({"configurable": {"thread_id": "a"}}).values["messages"]
    assert len(saved) == 14                                     # nothing is deleted from the saved chat


def test_the_next_summary_builds_on_the_old_one_after_reopening(llms, tmp_path):
    planner, summariser = llms
    ask_many(chat.chat_agent(tmp_path / "c.sqlite"), 1, 7)
    ask_many(chat.chat_agent(tmp_path / "c.sqlite"), 8, 11)     # a new agent, as if the program was restarted
    assert summariser.invoke.call_count == 2
    prompt = summariser.invoke.call_args.args[0]
    assert "the summary" in prompt and "question 4" not in prompt and "question 5" in prompt


def test_an_empty_summary_keeps_the_chat_in_full(llms, tmp_path):
    planner, summariser = llms
    summariser.invoke.side_effect = lambda prompt: AIMessage("")
    ask_many(chat.chat_agent(tmp_path / "c.sqlite"), 1, 7)
    assert len(sent(planner)) == 7


def test_only_cited_evidence_is_kept_word_for_word_and_once():
    tool = ToolMessage(json.dumps({"drug": "metformin", "evidence": [
        {"effect": "nausea", "sentences": {"1234567": ["Nausea and rash."], "7654321": ["Nausea too."]}},
        {"effect": "rash", "sentences": {"1234567": ["Nausea and rash."]}}]}), tool_call_id="x")
    assert memory.cited_evidence([tool], "Nausea (PMID: 1234567).") == ["metformin (PMID 1234567): Nausea and rash."]


def test_messages_written_by_the_fix_node_are_not_questions():
    fix = graph.fix({"messages": [HumanMessage("q"), AIMessage("Rash (PMID: 9999999).")], "fixes": 0})["messages"][0]
    assert memory.question_starts([HumanMessage("q"), AIMessage("x"), fix]) == [0]
