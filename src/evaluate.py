"""Score a model's answers against the experts' answers.

Score one system:    python -m src.evaluate --gold data/processed/val.jsonl --pred results/preds/X_val.jsonl --out results/metrics/X_val.json
Compare two systems: python -m src.evaluate compare --gold data/processed/val.jsonl --a A.jsonl --b B.jsonl
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from scripts.prepare_data import normalize

N_RESAMPLES = 1000
SEED = 13


def unique_pairs(pairs):
    """Normalize every (drug, effect) pair and remove repeats, keeping the order."""
    return list(dict.fromkeys((normalize(p["drug"]), normalize(p["effect"])) for p in pairs))


def share_a_word(a, b):
    """True if both strings have a word in common, ignoring words like 'of' and 'the'."""
    return bool((set(a.split()) & set(b.split())) - ENGLISH_STOP_WORDS)


def count_strict(gold, pred):
    """Pairs where drug and effect are both exactly the same."""
    return len(set(gold) & set(pred))


def count_relaxed(gold, pred):
    """Exact matches first. Then match leftover pairs if drug and effect each share a word."""
    exact = set(gold) & set(pred)
    left = [p for p in pred if p not in exact]
    matches = len(exact)
    for g in gold:
        if g in exact:
            continue
        for p in left:
            if share_a_word(g[0], p[0]) and share_a_word(g[1], p[1]):
                left.remove(p)      # each prediction can be used only once
                matches += 1
                break
    return matches


def precision_recall_f1(correct, n_pred, n_gold):
    precision = correct / n_pred if n_pred else 0.0
    recall = correct / n_gold if n_gold else 0.0
    f1 = 2 * correct / (n_pred + n_gold) if n_pred + n_gold else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def align(gold_rows, pred_rows):
    """Put predictions in the same order as the gold rows. Every sentence needs exactly one."""
    by_id = {p["id"]: p for p in pred_rows}
    if len(by_id) != len(pred_rows) or set(by_id) != {g["id"] for g in gold_rows}:
        raise ValueError("Predictions must have exactly one row for every gold sentence")
    return [by_id[g["id"]] for g in gold_rows]


def predicted_pairs(pred_row):
    """An invalid output counts as predicting nothing."""
    return unique_pairs(pred_row["pairs"]) if pred_row["valid"] else []


def strict_counts(gold_rows, pred_rows):
    """One row per sentence: [correct pairs, predicted pairs, gold pairs]."""
    counts = []
    for g, p in zip(gold_rows, align(gold_rows, pred_rows)):
        gold, pred = unique_pairs(g["pairs"]), predicted_pairs(p)
        counts.append([count_strict(gold, pred), len(pred), len(gold)])
    return np.array(counts)


def bootstrap_f1(counts):
    """F1 on 1,000 random re-draws of the sentences. The same seed gives the same draws."""
    rng = np.random.default_rng(SEED)
    scores = []
    for _ in range(N_RESAMPLES):
        picked = rng.integers(0, len(counts), len(counts))
        scores.append(precision_recall_f1(*counts[picked].sum(axis=0).tolist())["f1"])
    return np.array(scores)


def interval(scores):
    """The middle 95% of the scores."""
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def evaluate(gold_rows, pred_rows):
    """Every accuracy metric for one system."""
    strict = strict_counts(gold_rows, pred_rows)
    correct, n_pred, n_gold = strict.sum(axis=0).tolist()

    relaxed = valid = negatives = false_alarms = made_up = 0
    for g, p in zip(gold_rows, align(gold_rows, pred_rows)):
        gold, pred = unique_pairs(g["pairs"]), predicted_pairs(p)
        relaxed += count_relaxed(gold, pred)
        valid += p["valid"]
        if g["label"] == 0:
            negatives += 1
            false_alarms += len(pred) > 0
        sentence = normalize(g["text"])
        made_up += sum(not words or words not in sentence for pair in pred for words in pair)

    low, high = interval(bootstrap_f1(strict))
    return {
        "n": len(gold_rows),
        "strict": precision_recall_f1(correct, n_pred, n_gold),
        "ci_low": low,
        "ci_high": high,
        "relaxed": precision_recall_f1(relaxed, n_pred, n_gold),
        "json_validity": valid / len(gold_rows),
        "false_positive_rate": false_alarms / negatives if negatives else None,
        "hallucination_rate": made_up / (2 * n_pred) if n_pred else 0.0,
    }


def compare(gold_rows, a_rows, b_rows):
    """Is A better than B? Both are scored on the same re-drawn sentences each time."""
    a, b = strict_counts(gold_rows, a_rows), strict_counts(gold_rows, b_rows)
    low, high = interval(bootstrap_f1(a) - bootstrap_f1(b))
    f1_a = precision_recall_f1(*a.sum(axis=0).tolist())["f1"]
    f1_b = precision_recall_f1(*b.sum(axis=0).tolist())["f1"]
    return {"f1_a": f1_a, "f1_b": f1_b, "difference": f1_a - f1_b,
            "ci_low": low, "ci_high": high, "a_beats_b": low > 0}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def git_commit():
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or None


def main(args):
    if args[:1] == ["compare"]:
        parser = argparse.ArgumentParser(prog="src.evaluate compare")
        for name in ("--gold", "--a", "--b"):
            parser.add_argument(name, required=True)
        opts = parser.parse_args(args[1:])
        result = compare(read_jsonl(opts.gold), read_jsonl(opts.a), read_jsonl(opts.b))
    else:
        parser = argparse.ArgumentParser(prog="src.evaluate")
        for name in ("--gold", "--pred", "--out"):
            parser.add_argument(name, required=True)
        parser.add_argument("--config", help="config file used for this run, saved with the scores")
        opts = parser.parse_args(args)
        result = evaluate(read_jsonl(opts.gold), read_jsonl(opts.pred))
        result.update({"config": opts.config, "git_commit": git_commit()})
        Path(opts.out).parent.mkdir(parents=True, exist_ok=True)
        Path(opts.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
