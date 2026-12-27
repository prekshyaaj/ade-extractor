"""Compare the agent with the fixed script on the 10 development drugs, using FDA labels as the answer key.

    python -m scripts.eval_agent script      # the fixed script, once per drug (it gives the same answer each time)
    python -m scripts.eval_agent agent       # the agent, 3 runs per drug
    python -m scripts.eval_agent score       # score everything that was saved

The labels are used only here. Neither system may see them.
"""
import json
import re
import sys
import time
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from pydantic import BaseModel

from scripts.prepare_data import normalize
from scripts.select_drugs import FDA_URL, clean_name
from src.agent import fixed_script, graph, tools
from src.agent.extract import QWEN
from src.agent.tools import get_with_retry

OUT = Path("results/agent/dev_untrained_qwen.json")
LABELS = Path("data/cache/fda_labels")
RUNS = 3
SECONDS_PER_RUN = 20        # the free Gemini limit is 15 calls a minute

get_papers = tools.get_papers


class Effects(BaseModel):
    effects: list[str]


def corpus_pmids():
    """Papers in ADE-Corpus. The fine-tuned Qwen may have trained on them, so no system may read them here."""
    rows = Path("data/raw/DRUG-AE.rel").read_text(encoding="utf-8").splitlines()
    negatives = Path("data/raw/ADE-NEG.txt").read_text(encoding="utf-8").splitlines()
    return {row.split("|")[0] for row in rows} | {row.split()[0] for row in negatives if row.strip()}


def without_corpus(hidden):
    """The same search, with the ADE-Corpus papers taken out."""
    def search(query, max_results):
        papers, unknown = get_papers(query, max_results)
        return [p for p in papers if p["pmid"] not in hidden], unknown
    return search


def label_text(drug):
    """The side-effects section of this drug's FDA labels, leaving out combination products."""
    file = LABELS / f"{drug}.txt"
    if not file.exists():
        params = {"search": f'openfda.generic_name:"{drug}" AND _exists_:adverse_reactions', "limit": 50}
        labels = get_with_retry(FDA_URL, params).json()["results"]
        texts = [" ".join(label["adverse_reactions"]) for label in labels
                 if {clean_name(name) for name in label["openfda"]["generic_name"]} == {drug}]
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("\n".join(texts), encoding="utf-8")
    return " ".join(file.read_text(encoding="utf-8").lower().split())


def on_label(effect, label):
    """True if the label has this effect in the same words."""
    return bool(re.search(rf"\b{re.escape(effect)}\b", label))


def effects_in(answer):
    """The side effects an agent answer names. Gemini lists them, and code checks each one is in the answer."""
    reply = graph.llm.with_structured_output(Effects).invoke(
        "List every side effect that this answer says the drug causes or is reported to cause. Copy the words exactly, "
        "one effect per item. Leave out effects it says are unproven or not caused by the drug.\n\n" + answer)
    return [e for e in reply.effects if e.lower() in answer.lower()]


def save(rows):
    """Add these rows, replacing older ones for the same system, drug and run."""
    saved = json.loads(OUT.read_text())["rows"] if OUT.exists() else []
    key = lambda r: (r["system"], r["drug"], r["run"])
    merged = {key(r): r for r in saved + rows}
    OUT.write_text(json.dumps({"planner": graph.MODEL, "extractor": QWEN, "rows": list(merged.values())},
                              indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_script(drugs):
    for drug in drugs:
        result = fixed_script.run(drug)
        save([{"system": "script", "drug": drug, "run": 1, "gemini_calls": 0,
               "papers_read": len(result["pmids"]), "effects": [row["effect"] for row in result["evidence"]],
               "answer": result["answer"]}])
        print(drug, len(result["pmids"]), "papers,", len(result["evidence"]), "effects", flush=True)


def run_agent(drugs):
    done = {(r["drug"], r["run"]) for r in json.loads(OUT.read_text())["rows"] if r["system"] == "agent"} if OUT.exists() else set()
    for drug in drugs:
        for number in range(1, RUNS + 1):
            if (drug, number) in done:      # lets a stopped run continue
                continue
            start = time.time()
            state = graph.ask(f"What side effects are reported for {drug}?")
            calls = [c for m in state["messages"] if m.type == "ai" for c in m.tool_calls]
            read = {p for c in calls if c["name"] == "extract_ades" for p in c["args"]["pmids"][:5]}
            answer = state["messages"][-1].text
            save([{"system": "agent", "drug": drug, "run": number, "gemini_calls": state["steps"],
                   "papers_read": len(read), "effects": effects_in(answer), "answer": answer,
                   "searches": [c["args"]["query"] for c in calls if c["name"] == "search_pubmed"]}])
            print(drug, number, state["steps"], "steps,", len(read), "papers", flush=True)
            time.sleep(max(0, SECONDS_PER_RUN - (time.time() - start)))


def score():
    rows = json.loads(OUT.read_text())["rows"]
    for row in rows:
        label = label_text(row["drug"])
        effects = {normalize(e) for e in row["effects"]}
        row["on_label"] = sorted(e for e in effects if on_label(e, label))
        row["not_on_label"] = sorted(effects - set(row["on_label"]))
    save(rows)
    print(f"{'system':10} {'effects':>8} {'on label':>9} {'share':>6} {'papers':>7} {'Gemini calls':>13}   (mean per drug)")
    for system in dict.fromkeys(r["system"] for r in rows):
        mine = [r for r in rows if r["system"] == system]
        good, bad = sum(len(r["on_label"]) for r in mine), sum(len(r["not_on_label"]) for r in mine)
        print(f"{system:10} {(good + bad) / len(mine):8.1f} {good / len(mine):9.1f} {good / (good + bad):6.0%} "
              f"{mean(r['papers_read'] for r in mine):7.1f} {mean(r['gemini_calls'] for r in mine):13.1f}")


def main():
    if sys.argv[1] == "score":
        return score()
    drugs = [d["drug"] for d in json.loads(Path("results/agent/drugs.json").read_text())["dev"]]
    with patch.object(tools, "get_papers", without_corpus(corpus_pmids())):
        {"script": run_script, "agent": run_agent}[sys.argv[1]](drugs)


if __name__ == "__main__":
    main()
