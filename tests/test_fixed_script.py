"""Tests for the fixed script and its scoring. They need no internet and no model."""
from scripts import eval_agent
from src.agent import fixed_script

PAPERS = [{"pmid": str(n), "title": "", "abstract": ""} for n in range(1, 21)]


def test_searches_once_and_reads_only_the_top_papers(monkeypatch):
    searches = []
    monkeypatch.setattr(fixed_script, "search_pubmed", lambda q: searches.append(q) or {"papers": PAPERS})
    row = {"effect": "rash", "n_papers": 2, "sentences": {"1": ["s"], "2": ["s"]}}
    monkeypatch.setattr(fixed_script, "read_papers", lambda pmids, names: (pmids, [row]))
    result = fixed_script.run("metformin")
    assert searches == ["metformin adverse effects"]
    assert result["pmids"] == ["1", "2", "3", "4", "5"]
    assert "- rash: 2 paper(s) (PMID: 1, 2)" in result["answer"]


def test_no_evidence_gives_a_clear_message():
    assert fixed_script.write_answer("madeupdrug", []) == fixed_script.NO_EVIDENCE


def test_label_match_needs_whole_words():
    assert eval_agent.on_label("rash", "nausea, rash and pain")
    assert not eval_agent.on_label("rash", "a crash was reported")


def test_corpus_papers_are_taken_out(monkeypatch):
    monkeypatch.setattr(eval_agent, "get_papers", lambda q, n: (PAPERS, []))
    papers, _ = eval_agent.without_corpus({"1", "2"})("metformin", 20)
    assert [p["pmid"] for p in papers][:2] == ["3", "4"]
