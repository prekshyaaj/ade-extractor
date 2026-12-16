"""Check the scorer on real corpus sentences where the right score is worked out by hand."""
import pytest

from src.evaluate import compare, count_relaxed, evaluate


def pair(drug, effect):
    return {"drug": drug, "effect": effect}


GOLD = [
    {"id": "1", "label": 1, "text": "Lichen planus and acne provoked by gold.",
     "pairs": [pair("gold", "Lichen planus"), pair("gold", "acne")]},
    {"id": "2", "label": 1, "text": "Intravenous azithromycin-induced ototoxicity.",
     "pairs": [pair("azithromycin", "ototoxicity")]},
    {"id": "3", "label": 0, "pairs": [],
     "text": '"Retinoic acid syndrome" was prevented with short-time treatment of high dose '
             '(4 x 1.5 g/m2) cytarabine.'},
]


def predict(*answers):
    """One answer per sentence. None means the model's output was not valid JSON."""
    return [{"id": g["id"], "valid": a is not None, "pairs": a or []} for g, a in zip(GOLD, answers)]


PERFECT = predict(GOLD[0]["pairs"], GOLD[1]["pairs"], [])
EMPTY = predict([], [], [])


def test_perfect():
    m = evaluate(GOLD, PERFECT)
    assert m["strict"] == m["relaxed"] == {"precision": 1, "recall": 1, "f1": 1}
    assert m["json_validity"] == 1 and m["false_positive_rate"] == 0 and m["hallucination_rate"] == 0


def test_empty():
    m = evaluate(GOLD, EMPTY)
    assert m["strict"] == {"precision": 0, "recall": 0, "f1": 0}
    assert m["json_validity"] == 1


def test_partly_right():
    # 2 pairs given, 1 correct, 3 real pairs
    m = evaluate(GOLD, predict([pair("gold", "acne"), pair("gold", "planus")], [], []))
    assert m["strict"]["precision"] == pytest.approx(1 / 2)
    assert m["strict"]["recall"] == pytest.approx(1 / 3)
    assert m["strict"]["f1"] == pytest.approx(2 / 5)
    assert m["relaxed"]["recall"] == pytest.approx(2 / 3)      # "planus" is half right


def test_invalid_json_counts_as_no_pairs():
    m = evaluate(GOLD, predict(GOLD[0]["pairs"], None, []))
    assert m["json_validity"] == pytest.approx(2 / 3)
    assert m["strict"]["recall"] == pytest.approx(2 / 3)


def test_hallucination():
    # 1 of the 2 predicted strings ("headache") is not in the sentence
    m = evaluate(GOLD, predict([], [pair("azithromycin", "headache")], []))
    assert m["hallucination_rate"] == 0.5


def test_capitals_punctuation_and_repeats_do_not_matter():
    m = evaluate(GOLD, predict(GOLD[0]["pairs"], [pair("Azithromycin", "ototoxicity."),
                                                  pair("azithromycin", "ototoxicity")], []))
    assert m["strict"]["f1"] == 1


def test_false_positive_rate():
    m = evaluate(GOLD, predict([], [], [pair("cytarabine", "Retinoic acid syndrome")]))
    assert m["false_positive_rate"] == 1


def test_sharing_only_a_stopword_is_not_a_match():
    assert count_relaxed([("gold", "loss of hearing")], [("gold", "pain of joints")]) == 0


def test_one_prediction_can_match_only_one_gold_pair():
    gold = [("gold", "severe acne"), ("gold", "mild acne")]
    assert count_relaxed(gold, [("gold", "acne")]) == 1


def test_first_gold_pair_takes_the_first_matching_prediction():
    gold = [("gold", "acne rash"), ("gold", "acne fever")]
    # "acne" goes to the first gold pair, so "rash" has nothing left to match
    assert count_relaxed(gold, [("gold", "acne"), ("gold", "rash")]) == 1


def test_exact_matches_are_never_lost_in_relaxed():
    gold = [("gold", "acne rash"), ("gold", "rash")]
    assert count_relaxed(gold, [("gold", "rash"), ("gold", "acne")]) == 2


def test_bootstrap_is_repeatable():
    pred = predict(GOLD[0]["pairs"], [], [])
    a, b = evaluate(GOLD, pred), evaluate(GOLD, pred)
    assert (a["ci_low"], a["ci_high"]) == (b["ci_low"], b["ci_high"])
    assert a["ci_low"] <= a["strict"]["f1"] <= a["ci_high"]


def test_compare():
    same = compare(GOLD, PERFECT, PERFECT)
    assert same["difference"] == same["ci_low"] == same["ci_high"] == 0 and not same["a_beats_b"]
    gold = [dict(g, id=f"{g['id']}-{i}") for i in range(20) for g in GOLD]
    perfect = [dict(p, id=f"{p['id']}-{i}") for i in range(20) for p in PERFECT]
    empty = [dict(p, id=f"{p['id']}-{i}") for i in range(20) for p in EMPTY]
    assert compare(gold, perfect, empty)["a_beats_b"]
    assert not compare(gold, empty, perfect)["a_beats_b"]


def test_missing_prediction_is_an_error():
    with pytest.raises(ValueError):
        evaluate(GOLD, PERFECT[:2])
