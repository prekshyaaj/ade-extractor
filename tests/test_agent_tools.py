"""Check the PubMed tool with saved real replies. No internet is needed."""
from pathlib import Path

import pytest
import requests

from src.agent import tools

FIXTURES = Path(__file__).parent / "fixtures"
MISSPELLED = (FIXTURES / "esearch_misspelled.json").read_bytes()    # search: azithromycn hearing loss
PAPERS = (FIXTURES / "efetch_papers.xml").read_bytes()              # three papers, abstracts cut short
FOUND = b'{"esearchresult": {"idlist": ["10690220", "42427959", "41343688"]}}'
NOTHING = b'{"esearchresult": {"idlist": []}}'


def reply(content=b"", status=200):
    response = requests.Response()
    response.status_code, response._content = status, content
    return response


@pytest.fixture
def pubmed(monkeypatch, tmp_path):
    """A fake PubMed: put replies in the list, and see what was asked and how long we waited."""
    class Fake:
        def __init__(self):
            self.replies, self.asked, self.waits = [], [], []

        def get(self, url, params, timeout):
            self.asked.append(params)
            answer = self.replies.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

    fake = Fake()
    monkeypatch.setattr(tools.requests, "get", fake.get)
    monkeypatch.setattr(tools.time, "sleep", fake.waits.append)
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)
    return fake


def test_returns_id_title_and_abstract(pubmed):
    pubmed.replies = [reply(FOUND), reply(PAPERS)]
    result = tools.search_pubmed("azithromycin AND hearing loss")
    assert result["message"] == "3 papers found."
    assert [p["pmid"] for p in result["papers"]] == ["10690220", "42427959", "41343688"]
    no_abstract, sections, book = result["papers"]
    assert no_abstract["title"] == "Azithromycin-induced hearing loss." and no_abstract["abstract"] == ""
    assert sections["abstract"].startswith("Congenital toxoplasmosis")
    assert book["title"].startswith("FASTKD2-Related")      # the <i> tag inside the title is gone


def test_misspelled_drug_gives_a_warning(pubmed):
    pubmed.replies = [reply(MISSPELLED), reply(PAPERS)]
    message = tools.search_pubmed("azithromycn hearing loss")["message"]
    assert "Warning" in message and "azithromycn" in message and "Check the spelling" in message


def test_nothing_found_says_what_to_try(pubmed):
    pubmed.replies = [reply(NOTHING)]
    result = tools.search_pubmed("zzqxofloxin")
    assert result["papers"] == [] and "try the generic name" in result["message"]
    assert len(pubmed.asked) == 1       # no IDs, so efetch is not called


def test_never_asks_for_more_than_20(pubmed):
    pubmed.replies = [reply(NOTHING)]
    tools.search_pubmed("azithromycin", max_results=50)
    assert pubmed.asked[0]["retmax"] == 20


def test_same_search_uses_the_saved_copy(pubmed):
    pubmed.replies = [reply(MISSPELLED), reply(PAPERS)]
    first = tools.search_pubmed("azithromycn hearing loss")
    assert tools.search_pubmed("azithromycn hearing loss") == first     # the warning is saved too
    assert len(pubmed.asked) == 2


@pytest.mark.parametrize("problem", [reply(status=429), reply(status=503), requests.ConnectionError()])
def test_temporary_problem_is_retried(pubmed, problem):
    pubmed.replies = [problem, reply(NOTHING)]
    assert tools.search_pubmed("azithromycin")["papers"] == []
    assert len(pubmed.asked) == 2


def test_waits_longer_each_time_then_gives_up_and_saves_nothing(pubmed, tmp_path):
    pubmed.replies = [reply(status=503) for _ in range(3)]
    with pytest.raises(requests.HTTPError):
        tools.search_pubmed("azithromycin")
    first, second = [wait for wait in pubmed.waits if wait != tools.GAP]
    assert 1 <= first <= 1.5 and 2 <= second <= 2.5
    assert list(tmp_path.iterdir()) == []


def test_wrong_request_is_not_retried(pubmed):
    pubmed.replies = [reply(status=400)]
    with pytest.raises(requests.HTTPError):
        tools.search_pubmed("azithromycin")
    assert len(pubmed.asked) == 1
