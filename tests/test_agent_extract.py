"""Tests for the extraction tool. They need no internet and no model."""
from unittest.mock import Mock

import pytest

from src.agent import extract
from src.agent.extract import check_pairs, drug_sentences

PAPER = {
    "title": "Metformin-associated lactic acidosis.",
    "abstract": "A man took METFORMIN 500 mg b.i.d. for a year. He then developed a rash. "
                "Glucophage was stopped. Lactic acidosis is rare.",
}


def test_keeps_only_sentences_that_name_the_drug():
    assert drug_sentences(PAPER, ["metformin"]) == [
        "Metformin-associated lactic acidosis.",
        "A man took METFORMIN 500 mg b.i.d. for a year.",
    ]


def test_brand_names_count_too():
    assert "Glucophage was stopped." in drug_sentences(PAPER, ["metformin", "Glucophage"])


def test_part_of_another_word_does_not_count():
    paper = {"title": "Goldfish study.", "abstract": "Gold caused acne."}
    assert drug_sentences(paper, ["gold"]) == ["Gold caused acne."]


def test_paper_without_an_abstract():
    assert drug_sentences({"title": "Metformin rash.", "abstract": ""}, ["metformin"]) == ["Metformin rash."]


def test_check_pairs_keeps_only_real_pairs_about_our_drug():
    sentence = "Metformin caused lactic acidosis, and aspirin caused bleeding."
    good = {"drug": "metformin", "effect": "lactic acidosis"}
    pairs = [
        good,
        good,                                               # a repeat
        {"drug": "Metformin", "effect": "hair loss"},       # made up: not in the sentence
        {"drug": "aspirin", "effect": "bleeding"},          # another drug
        {"drug": "", "effect": "bleeding"},                 # no drug
        {"drug": "Metformin", "effect": "Metformin"},       # the drug is not its own side effect
    ]
    assert check_pairs(pairs, sentence, ["metformin"]) == [good]


@pytest.fixture
def fake_papers(monkeypatch):
    """Fake PubMed and fake Qwen: every paper has one sentence, and Qwen always finds one pair."""
    monkeypatch.setattr(extract, "efetch", lambda pmids: [
        {"pmid": pmid, "title": "Metformin caused lactic acidosis.", "abstract": ""} for pmid in pmids])
    monkeypatch.setattr(extract, "ask_qwen", lambda sentence: [{"drug": "Metformin", "effect": "lactic acidosis"}])


def test_every_effect_has_its_paper_and_sentence(fake_papers):
    result = extract.extract_ades(["1"], ["metformin"])
    assert result["drug"] == "metformin"
    assert result["evidence"] == [{"effect": "lactic acidosis", "n_papers": 1,
                                   "sentences": {"1": ["Metformin caused lactic acidosis."]}}]


def test_reads_at_most_5_papers_and_says_so(fake_papers):
    result = extract.extract_ades([str(i) for i in range(8)], ["metformin"])
    assert result["evidence"][0]["n_papers"] == 5
    assert "Only the first 5 papers were read" in result["message"]


def test_no_pairs_is_not_the_same_as_no_side_effects(fake_papers):
    result = extract.extract_ades(["1"], ["sorafenib"])
    assert result["evidence"] == []
    assert "does not mean there are no side effects" in result["message"]


def test_qwen_reads_the_same_sentence_only_once(monkeypatch, tmp_path):
    reply = Mock()
    reply.json.return_value = {"message": {"content": '{"pairs": [{"drug": "gold", "effect": "acne"}]}'}}
    post = Mock(return_value=reply)
    monkeypatch.setattr(extract.requests, "post", post)
    monkeypatch.setattr(extract, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(extract, "fewshot_examples", lambda: ())
    first, second = extract.ask_qwen("Gold caused acne."), extract.ask_qwen("Gold caused acne.")
    assert first == second == [{"drug": "gold", "effect": "acne"}]
    assert post.call_count == 1


def test_evidence_table_counts_papers_not_pairs():
    pairs = [
        {"pmid": "1", "effect": "rash", "sentence": "A"},
        {"pmid": "1", "effect": "Hearing loss", "sentence": "B"},
        {"pmid": "1", "effect": "hearing loss", "sentence": "C"},      # same paper, another sentence
        {"pmid": "1", "effect": "hearing loss", "sentence": "C"},      # a repeat
        {"pmid": "2", "effect": "hearing loss", "sentence": "D"},
    ]
    assert extract.evidence_table(pairs) == [
        {"effect": "hearing loss", "n_papers": 2, "sentences": {"1": ["B", "C"], "2": ["D"]}},
        {"effect": "rash", "n_papers": 1, "sentences": {"1": ["A"]}},
    ]


def test_too_few_papers_asks_for_more(fake_papers):
    few = extract.extract_ades(["1", "2"], ["metformin"])["message"]
    enough = extract.extract_ades(["1", "2", "3", "4", "5"], ["metformin"])["message"]
    assert "Only 2 papers were read" in few
    assert "papers were read" not in enough
