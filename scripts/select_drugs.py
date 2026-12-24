"""Pick the drugs used to build and test the agent: 10 for development, 30 for the final test.

    python -m scripts.select_drugs

The 30 test drugs are used once, at the very end. Don't look at them while building.
"""
import json
import random
import re
from datetime import date
from pathlib import Path

from src.agent.tools import ESEARCH_URL, get_with_retry

SEED = 13
N_DEV, N_TEST = 10, 30
MIN_CASE_REPORTS = 20
OUT = Path("results/agent/drugs.json")

FDA_URL = "https://api.fda.gov/drug/label.json"
FDA_PARAMS = {      # prescription drugs whose label has a side-effects section
    "search": '_exists_:adverse_reactions AND openfda.product_type:"HUMAN PRESCRIPTION DRUG"',
    "count": "openfda.generic_name.exact",
    "limit": 1000,  # the most openFDA returns: the 1,000 names with the most labels
}

COMBINATION = re.compile(r",|/|;|&|\band\b|\bwith\b|\d")     # two drugs in one, or names with numbers
# endings that don't change which drug it is: "metformin hydrochloride" -> "metformin"
ENDINGS = set("""hydrochloride dihydrochloride hcl sodium disodium dipotassium potassium calcium magnesium sulfate
    acetate chloride fumarate tartrate bitartrate mesylate phosphate maleate citrate succinate ethylsuccinate bromide
    hydrobromide besylate lactate tromethamine propionate dipropionate acetonide benzoate medoxomil dimesylate
    monohydrate dihydrate trihydrate heptahydrate hemihydrate anhydrous tablets tablet capsules capsule injection
    solution cream ointment gel er extended-release delayed-release""".split())
NOT_A_DRUG_NAME = {"sodium", "potassium", "calcium", "magnesium", "zinc", "sulfur", "ammonium", "water", "oxygen"}


def clean_name(name):
    """The plain drug name, or None if it is a combination or not a specific drug."""
    name = name.lower().strip()
    if COMBINATION.search(name):
        return None
    words = name.split()
    while len(words) > 1 and words[-1] in ENDINGS:
        words.pop()
    name = " ".join(words)
    return None if name in NOT_A_DRUG_NAME else name


def count_case_reports(drug):
    """How many PubMed case reports name this drug in the title or abstract."""
    params = {"db": "pubmed", "term": f'"{drug}"[Title/Abstract] AND "case reports"[Publication Type]',
              "retmode": "json", "retmax": 0}
    result = get_with_retry(ESEARCH_URL, params).json()["esearchresult"]
    return 0 if result.get("errorlist") else int(result["count"])


def main():
    if OUT.exists():        # picking again could move a test drug into development
        raise SystemExit(f"{OUT} already exists. The drugs are fixed, so nothing was changed.")

    labels = get_with_retry(FDA_URL, FDA_PARAMS).json()["results"]
    names = sorted({clean_name(row["term"]) for row in labels} - {None})
    random.Random(SEED).shuffle(names)

    picked, too_few = [], 0
    for name in names:      # go down the shuffled list until there are enough
        n = count_case_reports(name)
        if n >= MIN_CASE_REPORTS:
            picked.append({"drug": name, "case_reports": n})
        else:
            too_few += 1
        if len(picked) == N_DEV + N_TEST:
            break

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"seed": SEED, "picked_on": str(date.today()), "min_case_reports": MIN_CASE_REPORTS,
                               "dev": picked[:N_DEV], "test": picked[N_DEV:]}, indent=2) + "\n")
    print(f"{len(labels)} FDA names -> {len(names)} single drugs. Skipped {too_few} with too few case reports.")
    print("Development drugs:")
    for row in picked[:N_DEV]:
        print(f"  {row['drug']}: {row['case_reports']} case reports")
    print(f"{len(picked[N_DEV:])} test drugs saved, not shown.")


if __name__ == "__main__":
    main()
