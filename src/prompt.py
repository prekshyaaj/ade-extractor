"""Build the message that the model receives for each sentence."""
import json
import random
from pathlib import Path

SYSTEM_PROMPT = (
    'Extract every adverse drug event from the sentence. Return only JSON of the form '
    '{"pairs": [{"drug": "...", "effect": "..."}]}. Copy drug and effect text exactly from the '
    'sentence. If there is no adverse drug event, return {"pairs": []}.'
)
FEWSHOT_IDS_FILE = Path("results/fewshot_ids.json")
SEED = 13


def target_string(pairs):
    """The exact JSON text we want the model to write for these pairs."""
    """
    In:   drug = gold, effect = acne
    Out:  {"pairs": [{"drug": "gold", "effect": "acne"}]}   we want in this format
    """
    pairs = [{"drug": p["drug"], "effect": p["effect"]} for p in pairs]
    return json.dumps({"pairs": pairs}, ensure_ascii=False, separators=(", ", ": "))


def pick_fewshot(train_rows):
    """Pick 5 solved examples from the training data for fewshot: 3 with a side effect, 2 without."""
    rng = random.Random(SEED)
    rows = sorted(train_rows, key=lambda r: r["id"])
    examples = rng.sample([r for r in rows if r["label"] == 1], 3)
    examples += rng.sample([r for r in rows if r["label"] == 0], 2)
    rng.shuffle(examples)
    return examples


def save_fewshot_ids(examples):
    """Record which examples were used, so the result can be reproduced."""
    FEWSHOT_IDS_FILE.write_text(json.dumps([r["id"] for r in examples], indent=2) + "\n")

#this build_messages builds the final msg 
def build_messages(text, examples=()):
    """Instructions, then any solved examples, then the real sentence. If No examples = zero-shot, if we have examples : few shot"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in examples:
        messages.append({"role": "user", "content": ex["text"]})
        messages.append({"role": "assistant", "content": target_string(ex["pairs"])})
    messages.append({"role": "user", "content": text})
    return messages

#this changes the msg to qwen format
def build_prompt(tokenizer, text, examples=()):
    """Turn the messages into Qwen's chat format, ending where the model should start writing."""
    return tokenizer.apply_chat_template(
        build_messages(text, examples), tokenize=False, add_generation_prompt=True)
