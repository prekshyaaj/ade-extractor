import pytest
from transformers import AutoTokenizer

from src.dataset import IGNORE, collate, make_dataset, make_example
from src.prompt import build_prompt, target_string

ROW = {"id": "a", "text": "Acne after gold therapy.", "pairs": [{"drug": "gold", "effect": "Acne"}]}
EMPTY = {"id": "b", "text": "The patient recovered.", "pairs": []}


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")


@pytest.mark.parametrize("row", [ROW, EMPTY])
def test_only_the_answer_is_marked(tokenizer, row):
    e = make_example(tokenizer, row)
    marked = [t for t in e["labels"] if t != IGNORE]
    assert tokenizer.decode(marked) == target_string(row["pairs"]) + "<|im_end|>"
    assert e["input_ids"][-len(marked):] == marked      # the labels line up with the input
    assert set(e["labels"][:-len(marked)]) == {IGNORE}


def test_training_prompt_is_the_same_as_the_one_used_later(tokenizer):
    text = tokenizer.decode(make_example(tokenizer, ROW)["input_ids"])
    assert text == build_prompt(tokenizer, ROW["text"]) + target_string(ROW["pairs"]) + "<|im_end|>"


def test_long_examples_are_dropped_not_cut(tokenizer):
    n = len(make_example(tokenizer, ROW)["input_ids"])
    long_row = {**ROW, "text": "word " * 100}
    assert [len(e["input_ids"]) for e in make_dataset(tokenizer, [ROW, long_row], max_tokens=n)] == [n]


def test_padding_goes_on_the_right_and_is_not_marked():
    batch = collate([{"input_ids": [1, 2, 3], "labels": [IGNORE, 2, 3]},
                     {"input_ids": [4], "labels": [4]}], pad_id=0)
    assert batch["input_ids"].tolist() == [[1, 2, 3], [4, 0, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"].tolist() == [[IGNORE, 2, 3], [4, IGNORE, IGNORE]]
