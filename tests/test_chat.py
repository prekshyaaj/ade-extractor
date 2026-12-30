"""Tests for saved chats. They use a fake LLM and a temporary file, so they need no internet or keys."""
import os
from unittest.mock import Mock

import pytest

os.environ["LANGSMITH_TRACING"] = "false"               # don't record test runs
os.environ.setdefault("GEMINI_API_KEY", "fake-key")     # the model object needs a key, but is never called

from langchain_core.messages import AIMessage

from src.agent import chat, graph


@pytest.fixture
def llm(monkeypatch):
    """A fake LLM that always answers "ok"."""
    fake = Mock()
    fake.invoke.side_effect = lambda messages: AIMessage("ok")
    monkeypatch.setattr(graph, "llm_with_tools", fake)
    return fake


def questions_seen(llm):
    """The user questions the LLM was shown in its latest call."""
    return [m.content for m in llm.invoke.call_args.args[0] if m.type == "human"]


def test_a_reopened_chat_remembers_the_old_question(llm, tmp_path):
    file = tmp_path / "chats.sqlite"
    chat.ask(chat.chat_agent(file), "a", "about metformin")
    chat.ask(chat.chat_agent(file), "a", "is it common?")       # a new agent, as if the program was restarted
    assert questions_seen(llm) == ["about metformin", "is it common?"]


def test_chats_stay_separate(llm, tmp_path):
    agent = chat.chat_agent(tmp_path / "chats.sqlite")
    chat.ask(agent, "a", "about metformin")
    chat.ask(agent, "b", "about sorafenib")
    assert questions_seen(llm) == ["about sorafenib"]


def test_every_question_gets_its_own_steps(llm, tmp_path):
    agent = chat.chat_agent(tmp_path / "chats.sqlite")
    chat.ask(agent, "a", "one")
    chat.ask(agent, "a", "two")
    assert agent.get_state({"configurable": {"thread_id": "a"}}).values["steps"] == 1


def test_lists_chats_with_the_first_question_and_latest_chat_first(llm, tmp_path):
    agent = chat.chat_agent(tmp_path / "chats.sqlite")
    chat.ask(agent, "a", "about metformin")
    chat.ask(agent, "b", "about sorafenib")
    chat.ask(agent, "a", "is it common?")       # "a" is now the latest chat
    assert list(chat.list_chats(agent).items()) == [("a", "about metformin"), ("b", "about sorafenib")]


def test_the_list_is_empty_before_the_first_chat(tmp_path):
    assert chat.list_chats(chat.chat_agent(tmp_path / "chats.sqlite")) == {}
