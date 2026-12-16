"""Turn the training sentences into the numbers that Qwen trains on.

Each example is the question followed by the correct answer. The labels hide the
question with -100, so Qwen is marked only on the answer.

See one example:  python -m src.dataset
"""
import torch

from src.infer import read_jsonl
from src.prompt import build_prompt, target_string

MAX_TOKENS = 384
IGNORE = -100       # PyTorch's loss skips every label with this value


# Step 1: one sentence -> token numbers and labels
def make_example(tokenizer, row):
    """Question + correct answer. Zero-shot prompt, the same one the trained model gets later."""
    prompt = tokenizer(build_prompt(tokenizer, row["text"]), add_special_tokens=False)["input_ids"]
    # <|im_end|> is part of the answer, so the model also learns when to stop
    answer = tokenizer(target_string(row["pairs"]) + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return {"input_ids": prompt + answer, "labels": [IGNORE] * len(prompt) + answer}


# Step 2: do this for every sentence, and leave out the very long ones
def make_dataset(tokenizer, rows, max_tokens=MAX_TOKENS):
    """Long examples are dropped, never cut, because a cut answer would be broken JSON."""
    examples = [make_example(tokenizer, r) for r in rows]
    kept = [e for e in examples if len(e["input_ids"]) <= max_tokens]
    print(f"{len(kept)} examples, {len(examples) - len(kept)} dropped for being over {max_tokens} tokens")
    return kept


# Step 3: put a few examples together into one batch
def collate(examples, pad_id):
    """Fill the shorter examples on the right until they are all the same length."""
    longest = max(len(e["input_ids"]) for e in examples)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for e in examples:
        n, gap = len(e["input_ids"]), longest - len(e["input_ids"])
        batch["input_ids"].append(e["input_ids"] + [pad_id] * gap)
        batch["attention_mask"].append([1] * n + [0] * gap)         # 0 = not a real token, do not look
        batch["labels"].append(e["labels"] + [IGNORE] * gap)        # padding is not marked either
    return {name: torch.tensor(values) for name, values in batch.items()}


if __name__ == "__main__":
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    rows = read_jsonl("data/processed/train.jsonl")
    dataset = make_dataset(tokenizer, rows)
    example = next(make_example(tokenizer, r) for r in rows if r["label"] == 1)
    answer = [t for t in example["labels"] if t != IGNORE]
    print("\nWhat Qwen reads:\n" + tokenizer.decode(example["input_ids"]))
    print("\nWhat Qwen is marked on:\n" + tokenizer.decode(answer))
    print(f"\n{len(example['labels']) - len(answer)} tokens hidden, {len(answer)} marked")
