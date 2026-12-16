"""Turn the raw ADE corpus files into train, validation and test files.

Steps: load -> clean -> group by sentence -> remove duplicates -> split by paper -> balance -> save
"""
import hashlib
import json
import random
import re
import string
from collections import Counter, defaultdict
from pathlib import Path

REL_FILE = "data/raw/DRUG-AE.rel"
NEG_FILE = "data/raw/ADE-NEG.txt"
OUT_DIR = Path("data/processed")
COUNTS_FILE = Path("results/data_counts.json")
SEED = 13

def clean(text):
    """Turn any run of spaces into one space."""
    return " ".join(text.split())


def normalize(text):
    """Lowercase, single spaces, no punctuation at the start or end."""
    return clean(text.lower()).strip(string.punctuation + " ")


def duplicate_key(text):
    """Two sentences with the same key are duplicates: ignore case, punctuation and digits."""
    return clean(re.sub(r"[\W\d_]+", " ", text.lower()))


def make_id(text):
    """A short fixed ID made from the sentence itself."""
    return hashlib.sha1(normalize(text).encode("utf-8")).hexdigest()[:12]


def load_positives():
    """Read sentences WITH a side effect. One line = one drug-effect pair."""
    rows = []
    with open(REL_FILE, encoding="utf-8") as f:
        for line in f:
            # order: paper ID | sentence | effect | start | end | drug | start | end
            parts = line.strip().split("|")
            rows.append({
                "pmid": parts[0],
                "text": clean(parts[1]),
                "drug": clean(parts[5]),
                "effect": clean(parts[2]),
            })
    return rows


def load_negatives():
    """Read sentences WITHOUT a side effect. Line looks like: 6460590 NEG sentence"""
    rows = []
    with open(NEG_FILE, encoding="utf-8") as f:
        for line in f:
            pmid, _, text = line.strip().split(" ", 2)
            rows.append({"pmid": pmid, "text": clean(text)})
    return rows


def group_by_sentence(rows):
    """Collect all pairs of the same sentence. Drop pairs not found in the sentence."""
    groups = defaultdict(list)
    dropped = []
    for r in rows:
        if r["drug"] in r["text"] and r["effect"] in r["text"]:
            pair = (r["drug"], r["effect"])
            key = (r["pmid"], r["text"])
            if pair not in groups[key]:
                groups[key].append(pair)
        else:
            dropped.append(r)
    return groups, dropped


def find_in_text(words, text):
    """Return the words exactly as written in the text (capitals may differ), or None."""
    if words in text:
        return words
    match = re.search(re.escape(words), text, flags=re.IGNORECASE)
    return match.group(0) if match else None


def remove_duplicates(groups, negatives):
    """Keep one copy of each sentence. If any copy has a side effect, keep that one with all pairs."""
    kept = {}
    stats = Counter()

    for (pmid, text), pairs in groups.items():
        key = duplicate_key(text)
        if key in kept:
            stats["positive_duplicates_removed"] += 1
        else:
            kept[key] = {"id": make_id(text), "pmid": pmid, "text": text, "label": 1, "pairs": []}
        row = kept[key]
        for drug, effect in pairs:
            drug, effect = find_in_text(drug, row["text"]), find_in_text(effect, row["text"])
            if drug is None or effect is None:
                stats["pairs_lost_in_merge"] += 1
                continue
            pair = {"drug": drug, "effect": effect}
            if pair not in row["pairs"]:
                row["pairs"].append(pair)

    for r in negatives:
        key = duplicate_key(r["text"])
        if key in kept:
            same_as = "positive" if kept[key]["label"] == 1 else "negative"
            stats[f"negatives_removed_same_as_{same_as}"] += 1
        else:
            kept[key] = {"id": make_id(r["text"]), "pmid": r["pmid"], "text": r["text"],
                         "label": 0, "pairs": []}

    for row in kept.values():
        row["pairs"].sort(key=lambda p: (row["text"].find(p["drug"]), row["text"].find(p["effect"])))
    return list(kept.values()), stats


def split_by_paper(rows):
    """80/10/10 split. Every paper goes to exactly one split."""
    papers = defaultdict(list)
    for row in rows:
        papers[row["pmid"]].append(row)

    # Split papers with and without side effects separately, so each split gets a similar mix.
    with_ade = sorted(p for p, rs in papers.items() if any(r["label"] for r in rs))
    without_ade = sorted(p for p, rs in papers.items() if not any(r["label"] for r in rs))

    rng = random.Random(SEED)
    splits = {"train": [], "val": [], "test": []}
    for pmids in (with_ade, without_ade):
        rng.shuffle(pmids)
        a, b = int(0.8 * len(pmids)), int(0.9 * len(pmids))
        for name, part in (("train", pmids[:a]), ("val", pmids[a:b]), ("test", pmids[b:])):
            for pmid in part:
                splits[name].extend(papers[pmid])
    return splits


def balance(train_rows):
    """Keep every positive and the same number of random negatives. Also return the unused negatives."""
    rng = random.Random(SEED)
    pos = [r for r in train_rows if r["label"] == 1]
    neg = [r for r in train_rows if r["label"] == 0]
    rng.shuffle(neg)
    balanced = pos + neg[:len(pos)]
    rng.shuffle(balanced)
    return balanced, neg[len(pos):]


def check_no_leakage(splits):
    """Stop with an error if a paper or a sentence is in two splits."""
    for field in ("pmid", "text"):
        seen = {}
        for name, rows in splits.items():
            for row in rows:
                value = duplicate_key(row["text"]) if field == "text" else row["pmid"]
                if seen.setdefault(value, name) != name:
                    raise ValueError(f"Leakage: {field} {value!r} is in {seen[value]} and {name}")


def save_jsonl(rows, path):
    """One JSON object per line."""
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def count(rows):
    pos = sum(r["label"] for r in rows)
    return {"sentences": len(rows), "positive": pos, "negative": len(rows) - pos,
            "pairs": sum(len(r["pairs"]) for r in rows), "papers": len({r["pmid"] for r in rows})}


def main():
    positives = load_positives()
    negatives = load_negatives()
    groups, dropped = group_by_sentence(positives)
    rows, stats = remove_duplicates(groups, negatives)
    splits = split_by_paper(rows)
    check_no_leakage(splits)

    counts = {
        "raw": {"pair_lines": len(positives), "negative_lines": len(negatives)},
        "dropped_pairs": len(dropped),
        "duplicates": dict(stats),
        "after_dedup": count(rows),
        "train_before_balancing": count(splits["train"]),
    }
    splits["train"], unused = balance(splits["train"])
    counts.update({name: count(split) for name, split in splits.items()})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        save_jsonl(split, OUT_DIR / f"{name}.jsonl")
    # Not used in the main run. Needed only if we later try more negatives (neg_ratio 2.0).
    save_jsonl(unused, OUT_DIR / "train_unused_negatives.jsonl")
    COUNTS_FILE.write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
