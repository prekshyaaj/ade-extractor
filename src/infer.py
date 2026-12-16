"""Run a model on sentences and turn its text answers into drug-effect pairs.

Quick try on 5 validation sentences:
    python -m src.infer --model Qwen/Qwen2.5-0.5B-Instruct --limit 5
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.prompt import build_prompt, pick_fewshot

MAX_NEW_TOKENS = 256    # the longest expert answer in validation is 164 tokens
BATCH_SIZE = 16


# Step 1: get Qwen ready
def load_model(name, four_bit=False, gpu=0):
    """Load the tokenizer and model on the best device available.

    four_bit stores the weights in less space, so a big model fits on one Kaggle GPU (needs an NVIDIA GPU).
    """
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu" 
    #since i hv kaggle so there ill run on nvdia gpu so itll choose cuda else mps on my mac
    dtype = torch.float32 if device == "cpu" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "left"     # so every prompt ends right where the answer starts
    if four_bit:
        small = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float16, quantization_config=small, device_map={"": gpu}).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
    return tokenizer, model


# Step 2a: go through the sentences, one batch at a time
def predict(tokenizer, model, rows, examples=(), batch_size=BATCH_SIZE):
    """Answer every sentence, one batch at a time."""
    predictions = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        outputs = generate(tokenizer, model, [build_prompt(tokenizer, r["text"], examples) for r in batch])
        predictions += [make_prediction(r["id"], raw) for r, raw in zip(batch, outputs)]
    return predictions


# Step 2b: Qwen writes its answers (2a is build_prompt, in prompt.py)
@torch.no_grad()
def generate(tokenizer, model, prompts):
    """Greedy answers for one batch of prompts."""
    batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    output = model.generate(
        **batch,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,            # greedy: always take the most likely next token
        temperature=None, top_p=None, top_k=None,
        repetition_penalty=1.0,     # Qwen's default punishes repeating words, but we need exact copies
        eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
        pad_token_id=tokenizer.pad_token_id,
    )
    answers = output[:, batch["input_ids"].shape[1]:]       # cut off the prompt
    return tokenizer.batch_decode(answers, skip_special_tokens=True)


# Step 2c: save one result
def make_prediction(row_id, raw):
    """One prediction row, in the format that evaluate.py reads."""
    valid, pairs, error = parse_output(raw)
    return {"id": row_id, "raw_output": raw, "valid": valid, "pairs": pairs, "error": error}


# Step 2c (used by make_prediction): read the JSON in the answer
def parse_output(raw):
    """Find the JSON in the model's text. Returns (valid, pairs, error)."""
    start, end = raw.find("{"), raw.rfind("}")      # also skips ``` fences and extra words
    if start == -1 or end < start:
        return False, [], "no JSON object found"
    try:
        data = json.loads(raw[start:end + 1])
    except ValueError as e:
        return False, [], f"bad JSON: {e}"

    pairs = data.get("pairs")
    if not isinstance(pairs, list):
        return False, [], "'pairs' is missing or is not a list"
    for p in pairs:
        if not (isinstance(p, dict) and isinstance(p.get("drug"), str) and isinstance(p.get("effect"), str)):
            return False, [], "a pair does not have text for both drug and effect"
    return True, [{"drug": p["drug"], "effect": p["effect"]} for p in pairs], None


# Helper: read a data file
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--fewshot", action="store_true", help="put 5 solved examples in the prompt")
    opts = parser.parse_args()

    rows = read_jsonl("data/processed/val.jsonl")[:opts.limit]
    examples = pick_fewshot(read_jsonl("data/processed/train.jsonl")) if opts.fewshot else ()
    tokenizer, model = load_model(opts.model)
    for row, pred in zip(rows, predict(tokenizer, model, rows, examples)):
        print("\nSentence:", row["text"])
        print("Experts: ", row["pairs"])
        print("Qwen:    ", pred["pairs"] if pred["valid"] else f"INVALID ({pred['error']}): {pred['raw_output']}")
