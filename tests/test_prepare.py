"""Checks on the real processed files. Run scripts/prepare_data.py first."""
import json
from itertools import combinations

import pytest

from scripts.prepare_data import OUT_DIR, duplicate_key, group_by_sentence, remove_duplicates

NAMES = ["train", "val", "test"]


@pytest.fixture(scope="module")
def splits():
    return {n: [json.loads(line) for line in open(OUT_DIR / f"{n}.jsonl", encoding="utf-8")]
            for n in NAMES}


def test_no_paper_in_two_splits(splits):
    for a, b in combinations(NAMES, 2):
        assert not {r["pmid"] for r in splits[a]} & {r["pmid"] for r in splits[b]}


def test_no_sentence_in_two_splits(splits):
    for a, b in combinations(NAMES, 2):
        assert not {duplicate_key(r["text"]) for r in splits[a]} & {duplicate_key(r["text"]) for r in splits[b]}


def test_ids_are_unique(splits):
    ids = [r["id"] for n in NAMES for r in splits[n]]
    assert len(ids) == len(set(ids))


def test_train_is_balanced(splits):
    labels = [r["label"] for r in splits["train"]]
    assert labels.count(1) == labels.count(0) > 0


def test_val_and_test_have_a_similar_mix(splits):
    share = {n: sum(r["label"] for r in splits[n]) / len(splits[n]) for n in ["val", "test"]}
    assert all(0.15 < s < 0.27 for s in share.values()), share


def test_every_answer_is_in_its_sentence(splits):
    for n in NAMES:
        for r in splits[n]:
            assert (r["label"] == 1) == (len(r["pairs"]) > 0)
            for p in r["pairs"]:
                assert p["drug"] in r["text"] and p["effect"] in r["text"]


def test_two_pairs_of_one_sentence_are_grouped_and_a_negative_copy_is_removed():
    text = "Lichen planus and acne provoked by gold."
    rows = [{"pmid": "71813", "text": text, "drug": "gold", "effect": e} for e in ["acne", "Lichen planus"]]
    groups, dropped = group_by_sentence(rows)
    out, stats = remove_duplicates(groups, [{"pmid": "71813", "text": text.upper()}])
    assert dropped == [] and len(out) == 1
    assert [p["effect"] for p in out[0]["pairs"]] == ["Lichen planus", "acne"]
    assert stats["negatives_removed_same_as_positive"] == 1
