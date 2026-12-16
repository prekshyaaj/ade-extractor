"""Check the prompt builder and the JSON parser. No model is needed."""
import json

import pytest

from src.infer import make_prediction, parse_output
from src.prompt import SYSTEM_PROMPT, build_messages, target_string

PAIRS = [{"drug": "azithromycin", "effect": "ototoxicity"}]
GOOD = '{"pairs": [{"drug": "azithromycin", "effect": "ototoxicity"}]}'


@pytest.mark.parametrize("raw", [
    GOOD,
    f"```json\n{GOOD}\n```",
    f"Sure! Here is the answer: {GOOD} Hope this helps.",
    '{"pairs": [{"drug": "azithromycin", "effect": "ototoxicity", "severity": "high"}]}',
])
def test_readable_outputs(raw):
    assert parse_output(raw) == (True, PAIRS, None)


def test_no_side_effect_is_valid():
    assert parse_output('{"pairs": []}') == (True, [], None)


@pytest.mark.parametrize("raw", [
    "",
    "There is no adverse drug event.",
    '{"drug": "azithromycin"}',
    '{"pairs": "azithromycin"}',
    '{"pairs": ["azithromycin"]}',
    '{"pairs": [{"drug": "azithromycin"}]}',
    '{"pairs": [{"drug": "azithromycin", "effect": null}]}',
    GOOD[:-5],
])
def test_unreadable_outputs(raw):
    valid, pairs, error = parse_output(raw)
    assert not valid and pairs == [] and error


def test_prediction_keeps_the_raw_text():
    assert make_prediction("1", "oops") == {
        "id": "1", "raw_output": "oops", "valid": False, "pairs": [], "error": "no JSON object found"}


def test_target_string_can_be_read_back():
    assert target_string(PAIRS) == GOOD
    assert json.loads(target_string([])) == {"pairs": []}


def test_messages():
    text = "Intravenous azithromycin-induced ototoxicity."
    assert build_messages(text) == [{"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": text}]
    example = {"text": "Acne provoked by gold seems not to have been described elsewhere.",
               "pairs": [{"drug": "gold", "effect": "Acne"}]}
    assert [m["role"] for m in build_messages(text, [example])] == ["system", "user", "assistant", "user"]
