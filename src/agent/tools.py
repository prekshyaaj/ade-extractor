import hashlib
import json
import random
import time
import xml.etree.ElementTree as ET     # reads XML
from pathlib import Path

import requests

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"    #pubmed url link
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
CACHE_DIR = Path(__file__).parents[2] / "data" / "cache" / "pubmed"    # one saved file per search

GAP = 0.4           # seconds before every request, because PubMed allows about 3 a second
MAX_TRIES = 3
TEMPORARY_ERRORS = {429, 500, 502, 503, 504}    # too many requests, or PubMed is busy or down


def esearch(query, max_results=20):
    """Search PubMed. Returns the paper IDs, and any words PubMed did not know."""
    params = {
        "db": "pubmed",        # which database to search
        "term": query,      # the search words
        "retmode":  "json",   # the format of the reply
        "retmax": max_results ,   # the most IDs to return
        "sort": "relevance"    #because found tht pubmed sorts by newest paper first instead of how relevant it is    
    }

    response = get_with_retry(ESEARCH_URL, params)                    # send the search to PubMed
    result = response.json()["esearchresult"]

    # PubMed lists unknown words in one of these two places (a misspelled drug, for example)
    unknown = (result.get("errorlist") or {}).get("phrasesnotfound", [])
    unknown += (result.get("warninglist") or {}).get("quotedphrasesnotfound", [])
    return result["idlist"], [word.strip('"') for word in unknown]

    #this returns paper ids and if it dosnt find empty , if empty means maybe spelling mistake so llm tries again 


def efetch(pmids):
    """Get the title and abstract of each paper ID."""
    if not pmids:       # no IDs, so there is nothing to ask for
        return []
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),      # all the IDs in one request: "111,222,333"
        "retmode": "xml",           # efetch does not give abstracts as JSON
    }

    response = get_with_retry(EFETCH_URL, params)

    papers = []
    for paper in ET.fromstring(response.content):       # one paper at a time
        sections = paper.findall(".//Abstract/AbstractText")    # Background, Case, Conclusion...
        papers.append({
            "pmid": paper.findtext(".//PMID"),
            "title": get_text(paper.find(".//ArticleTitle")),
            "abstract": " ".join(get_text(part) for part in sections),      # "" if there is no abstract
        })
    return papers  #so for all papers i get id, title n abstract (this is citations thtll reduce hallucinations later)


def search_pubmed(query: str, max_results: int = 20):      # the LLM is told these types
    """Search PubMed for medical papers. Returns a message and the papers (ID, title, abstract)."""
    papers, unknown = get_papers(query, min(max_results, 20))   # never more than 20 papers at once

    # the LLM reads this message, so it says what to do next
    message = f"{len(papers)} papers found."
    if unknown:
        message += f" Warning: PubMed does not know these words: {', '.join(unknown)}."
    if papers and unknown:      # PubMed skipped the word and searched for the rest
        message += " The papers may not be about them. Check the spelling and search again."
    elif not papers:
        message += " Check the spelling, try the generic name, or use fewer words."
    return {"message": message, "papers": papers}


def get_papers(query, max_results):
    """The papers and unknown words for this search, from the saved copy if there is one."""
    file = cache_file(query, max_results)
    if file.exists():                       # same search as before: use the saved copy
        saved = json.loads(file.read_text(encoding="utf-8"))
        return saved["papers"], saved["unknown_words"]

    pmids, unknown = esearch(query, max_results)
    papers = efetch(pmids)

    # we only get here if both requests worked, so a failure is never saved
    file.parent.mkdir(parents=True, exist_ok=True)
    saved = {"query": query, "max_results": max_results, "unknown_words": unknown, "papers": papers}
    file.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")
    return papers, unknown


def cache_file(query, max_results):
    """The file for this search. The same search always gives the same file name."""
    key = hashlib.sha1(f"{query}|{max_results}".encode()).hexdigest()[:16]
    return CACHE_DIR / f"{key}.json"


def get_with_retry(url, params):
    """Send a request. If the problem is temporary, wait longer each time and try again."""
    for attempt in range(MAX_TRIES):
        time.sleep(GAP)
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()         # turns a bad status into an error
            return response
        except requests.RequestException as error:
            # no response at all means the internet dropped or PubMed took too long
            temporary = error.response is None or error.response.status_code in TEMPORARY_ERRORS
            if not temporary or attempt == MAX_TRIES - 1:
                raise                           # give up and show the real error
        time.sleep(2 ** attempt + random.uniform(0, 0.5))   # backoff (1s, then 2s) + jitter


def get_text(tag):  #just to convert from xml to normal text as efetch returns n processes in xml
    """All the text inside a tag, without inner tags such as <i>."""
    if tag is None:
        return ""
    return " ".join("".join(tag.itertext()).split())
