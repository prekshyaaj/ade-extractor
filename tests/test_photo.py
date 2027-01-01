"""Tests for the confirm step. Gemini, the agent and the keyboard are all fake."""
import os
from unittest.mock import Mock

import pytest

os.environ["LANGSMITH_TRACING"] = "false"               # don't record test runs
os.environ.setdefault("GEMINI_API_KEY", "fake-key")     # the model object needs a key, but is never called

from langchain_core.messages import AIMessage

from src.agent import photo

BETADINE = photo.Medicine(brand="Betadine", active_ingredients=["povidone-iodine"])
UNREADABLE = photo.Medicine(brand="", active_ingredients=[])


@pytest.fixture
def run(monkeypatch):
    """Run the photo tool with what Gemini read and what the user typed. Returns the answer and the fake agent."""
    def _run(medicine, typed):
        agent = Mock(return_value={"messages": [AIMessage("the answer")]})
        monkeypatch.setattr(photo, "read_medicine_photo", lambda path: medicine)
        monkeypatch.setattr(photo, "ask", agent)
        monkeypatch.setattr("builtins.input", lambda prompt: typed)
        return photo.ask_about_photo("pack.jpg", "Is it safe?"), agent
    return _run


@pytest.mark.parametrize("typed", ["", "n", "No", "  "])
@pytest.mark.parametrize("medicine", [BETADINE, UNREADABLE])
def test_nothing_is_searched_unless_the_user_confirms(run, medicine, typed):
    answer, agent = run(medicine, typed)
    assert answer == "Stopped. Nothing was searched."
    agent.assert_not_called()


def test_yes_to_an_unreadable_photo_stops(run):
    answer, agent = run(UNREADABLE, "y")
    assert answer == "Stopped. Nothing was searched."
    agent.assert_not_called()


def test_yes_sends_the_brand_and_ingredients(run):
    answer, agent = run(BETADINE, "Y")
    assert answer == "the answer"
    agent.assert_called_once_with("Medicine: Betadine, povidone-iodine\nQuestion: Is it safe?")


def test_a_typed_name_replaces_the_one_from_the_photo(run):
    _, agent = run(BETADINE, "Brufen")
    agent.assert_called_once_with("Medicine: Brufen\nQuestion: Is it safe?")


def test_an_unreadable_photo_asks_for_the_name(run):
    _, agent = run(UNREADABLE, "Brufen")
    agent.assert_called_once_with("Medicine: Brufen\nQuestion: Is it safe?")
