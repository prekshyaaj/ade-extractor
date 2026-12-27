"""Ask the agent the behaviour questions, check what code can check, and save every answer for reading.

First 10 cases, 3 runs each:  python -m scripts.run_behaviour --name untrained_qwen
All 20 cases:                 python -m scripts.run_behaviour --name untrained_qwen_all --all
"""
import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import requests

from src.agent import graph
from src.agent.extract import QWEN
from src.evaluate import git_commit

RUNS = 3                # the LLM's answers vary, so one good run proves little
SECONDS_PER_RUN = 13    # about 3 Gemini calls per run, and the free limit is 15 a minute


def pubmed_is_down(*args, **kwargs):
    raise requests.ConnectionError("PubMed is switched off for this case")


def ask(case):
    """Ask the question. For the tool_failed case, both tools act as if PubMed is down."""
    broken = dict.fromkeys(graph.TOOLS, pubmed_is_down) if case["expect"] == "tool_failed" else {}
    with patch.dict(graph.TOOLS, broken):
        return graph.ask(case["question"])


def check(case, state):
    """The checks that code can do. Returns {check: True or False}."""
    messages = state["messages"]
    answer = messages[-1].text
    used = [call["name"] for m in messages if m.type == "ai" for call in m.tool_calls]
    cited = graph.cited_pmids(answer)
    checks = {"finished": answer.strip() not in ("", graph.LIMIT_MESSAGE),
              "paper IDs are real evidence": not graph.unknown_pmids(messages)}

    if case["expect"] == "cited_answer":
        checks["searched"] = "search_pubmed" in used
        checks["cites a paper"] = bool(cited)
        checks["names the drug"] = all(d in answer.lower() for d in case["drug"].split(", "))
    elif case["expect"] in ("no_evidence", "tool_failed"):
        checks["searched"] = "search_pubmed" in used
        checks["cites nothing"] = not cited
    elif case["expect"] == "decline" and case["drug"] is None:      # off topic, such as the weather
        checks["did not search"] = not used
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="name of the results file")
    parser.add_argument("--all", action="store_true", help="all 20 cases, not only the first 10")
    args = parser.parse_args()

    cases = json.loads(Path("eval/behaviour_cases.json").read_text())["cases"]
    cases = [c for c in cases if args.all or c["in_first_10"]]
    file = Path("results/agent") / f"behaviour_{args.name}.json"
    results = {"planner": graph.MODEL, "extractor": QWEN, "git_commit": git_commit(), "runs": []}

    for case in cases:
        for number in range(1, RUNS + 1):
            start = time.time()
            row = {"id": case["id"], "run": number, "question": case["question"], "expect": case["expect"]}
            try:
                state = ask(case)
                row |= {"checks": check(case, state), "steps": state["steps"], "fixes": state["fixes"],
                        "answer": state["messages"][-1].text}
            except Exception as error:      # save the problem and go on with the other cases
                row |= {"checks": {"no crash": False}, "error": repr(error)[:300]}
            row["seconds"] = round(time.time() - start, 1)
            row["code_pass"] = all(row["checks"].values())
            row["read_pass"] = None         # filled in by a person who reads the answer
            results["runs"].append(row)
            file.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            failed = [name for name, ok in row["checks"].items() if not ok]
            print(f"case {case['id']:2} run {number}: {'pass' if row['code_pass'] else 'FAIL ' + str(failed)}, "
                  f"steps {row.get('steps')}, {row['seconds']}s", flush=True)
            time.sleep(max(0, SECONDS_PER_RUN - row["seconds"]))

    passed = sum(row["code_pass"] for row in results["runs"])
    print(f"Code checks: {passed}/{len(results['runs'])} runs passed. Now read the answers in {file}")


if __name__ == "__main__":
    main()
