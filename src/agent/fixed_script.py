"""The fixed script (a workflow): the agent's tools in the same order every time, with no LLM choosing the steps.

It is here to compare with the agent. Run it:  python -m src.agent.fixed_script metformin
"""
import sys

from src.agent.extract import MAX_PAPERS, read_papers
from src.agent.tools import search_pubmed

NO_EVIDENCE = "Not enough evidence found."


def run(drug, max_papers=MAX_PAPERS):
    """Search once, extract, count, answer. Returns the answer, the evidence and the papers that were read."""
    # Step 1: search, always with the same words
    papers = search_pubmed(f"{drug} adverse effects")["papers"]
    pmids = [paper["pmid"] for paper in papers[:max_papers]]        # the top papers, whatever they are about

    # Step 2: extract. Step 3: count, which the evidence table already does
    _, evidence = read_papers(pmids, [drug])

    # Step 4: answer by filling in a template
    return {"answer": write_answer(drug, evidence), "evidence": evidence, "pmids": pmids}


def write_answer(drug, evidence):
    """One line per side effect, with the paper count and the paper IDs. Nothing is filtered out."""
    if not evidence:
        return NO_EVIDENCE
    lines = [f"- {row['effect']}: {row['n_papers']} paper(s) (PMID: {', '.join(row['sentences'])})" for row in evidence]
    return "\n".join([f"Side effects reported for {drug}:"] + lines)


if __name__ == "__main__":
    print(run(sys.argv[1])["answer"])
