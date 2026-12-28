"""Tool 2: find drug and side-effect pairs in papers, using my Qwen model."""
import hashlib
import json
import re
from functools import cache
from pathlib import Path

import pysbd
import requests

from src.agent.tools import efetch
from src.infer import MAX_NEW_TOKENS, parse_output, read_jsonl
from src.prompt import build_messages, pick_fewshot

OLLAMA_URL = "http://localhost:11434/api/chat"      # Ollama runs on this Mac, so nothing goes online
QWEN = "qwen2.5:1.5b-instruct-q8_0"                 # 8-bit: the 4-bit version scored much lower (DEBUGGING.md, 2)
DATA = Path(__file__).parents[2] / "data"           # full path, so it works from any folder
CACHE_DIR = DATA / "cache" / "qwen"     # one saved file per sentence
MAX_PAPERS = 5      # papers per call, because Qwen needs about a second per sentence

splitter = pysbd.Segmenter(language="en", clean=False)      # knows that "5 mg." or "e.g." doesn't end a sentence


# Piece 1: split a paper into sentences, and keep the ones that name the drug
def drug_sentences(paper, drug_names):
    """The sentences in this paper's title and abstract that contain any of the drug's names."""
    sentences = [paper["title"]] + splitter.segment(paper["abstract"])     # the title often names the side effect
    names = "|".join(re.escape(name) for name in drug_names)
    pattern = re.compile(rf"\b({names})\b", re.IGNORECASE)      # whole words only, capital or small letters
    return [s.strip() for s in sentences if pattern.search(s)]


# Piece 2a: Qwen reads one sentence, with the same prompt and 5 examples as in Part 1
@cache
def fewshot_examples():
    """The 5 solved examples. @cache: the training file is read only once."""
    return pick_fewshot(read_jsonl(DATA / "processed" / "train.jsonl"))


def ask_qwen(sentence):
    """The drug and side-effect pairs that Qwen finds in one sentence, from the saved copy if there is one."""
    messages = build_messages(sentence, fewshot_examples())
    # the file name depends on the model, the prompt and the sentence, so changing any of them asks Qwen again
    key = hashlib.sha1(f"{QWEN}|{json.dumps(messages)}".encode()).hexdigest()[:16]
    file = CACHE_DIR / f"{key}.json"
    if file.exists():
        return json.loads(file.read_text(encoding="utf-8"))["pairs"]

    response = requests.post(OLLAMA_URL, timeout=60, json={
        "model": QWEN,
        "messages": messages,
        "stream": False,            # send the whole answer at once
        "options": {
            "temperature": 0,       # always pick the most likely word, as in Part 1
            "repeat_penalty": 1.0,  # don't punish repeated words, because we need exact copies
            "num_predict": MAX_NEW_TOKENS,
            "num_ctx": 2048,        # room for the prompt, the examples and the answer
        },
    })
    response.raise_for_status()
    valid, pairs, error = parse_output(response.json()["message"]["content"])
    # pairs is an empty list if Qwen's answer was not proper JSON
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"sentence": sentence, "pairs": pairs}, ensure_ascii=False), encoding="utf-8")
    return pairs


# Piece 2b: remove pairs that can't be right
def check_pairs(pairs, sentence, drug_names):
    """Keep a pair only if its words are in the sentence and it is about the drug we asked for."""
    text = sentence.lower()
    good = []
    for pair in pairs:
        drug, effect = pair["drug"].strip().lower(), pair["effect"].strip().lower()
        copied = drug and effect and drug in text and effect in text            # not made up
        right_drug = any(name.lower() in drug for name in drug_names)           # not another drug
        if copied and right_drug and effect != drug and pair not in good:       # and not a repeat
            good.append(pair)
    return good


# Piece 3: the evidence table, one row per side effect
def evidence_table(pairs):
    """Group the pairs by side effect. Effects found in the most papers come first."""
    table = {}
    for pair in pairs:
        effect = pair["effect"].strip().lower()         # "Hearing loss" and "hearing loss" are one row
        papers = table.setdefault(effect, {})           # a new row, if this effect is not there yet
        papers.setdefault(pair["pmid"], [])             # a new paper in this row
        if pair["sentence"] not in papers[pair["pmid"]]:
            papers[pair["pmid"]].append(pair["sentence"])
    rows = [{"effect": effect, "n_papers": len(papers), "sentences": papers} for effect, papers in table.items()]
    return sorted(rows, key=lambda row: row["n_papers"], reverse=True)


# Piece 4a: the pieces above joined together, used by the tool below and by the fixed script
def read_papers(pmids, drug_names):
    """Get these papers and find the drug's side effects in them. Returns the papers and the evidence table."""
    papers = efetch(pmids)
    found = []
    for paper in papers:
        for sentence in drug_sentences(paper, drug_names):
            for pair in check_pairs(ask_qwen(sentence), sentence, drug_names):
                found.append({"pmid": paper["pmid"], **pair, "sentence": sentence})
    return papers, evidence_table(found)


# Piece 4b: the tool that Gemini calls
def extract_ades(pmids: list[str], drug_names: list[str]):      # the LLM is told these types and the text below
    """Find side effects of one drug in up to 5 papers from search_pubmed. Returns an evidence table for that
    drug: each effect, how many papers name it, and the sentences with their paper IDs. In drug_names, give
    every name of this one drug: generic first, then brand and short forms. For another drug, call this tool again."""
    papers, table = read_papers(pmids[:MAX_PAPERS], drug_names)
    message = f"{len(papers)} papers read, {len(table)} possible side effects found."
    if len(pmids) > MAX_PAPERS:
        message += f" Only the first {MAX_PAPERS} papers were read. Call again for the others if you need them."
    if len(pmids) < MAX_PAPERS:     # too few papers can miss an important side effect (DEBUGGING.md, 3)
        message += (f" Only {len(papers)} papers were read. If search_pubmed found more that fit, call again with "
                    f"new ones before you answer, until {MAX_PAPERS} are read in total.")
    if table:
        message += " Some may be wrong: use one only if its sentence really says the drug caused the effect."
    else:
        message += " This does not mean there are no side effects. Try other papers or other names for the drug."
    return {"drug": drug_names[0], "message": message, "evidence": table}
