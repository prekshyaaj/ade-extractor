"""Run one system on the validation or test sentences, save its answers, and score them.

System 1 = untrained Qwen 1.5B, zero-shot
System 2 = untrained Qwen 1.5B, few-shot (5 solved examples in the prompt)
System 3 = untrained Qwen 14B, few-shot with the same 5 examples (4-bit, one copy on each GPU)

Full run:   python -m scripts.run_system --system 1 --split val
Quick try:  python -m scripts.run_system --system 1 --split val --limit 20
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from src.evaluate import evaluate, git_commit
from src.infer import BATCH_SIZE, MAX_NEW_TOKENS, load_model, predict, read_jsonl
from src.prompt import pick_fewshot, save_fewshot_ids

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEMS = {
    1: {"name": "base_zeroshot", "model": BASE_MODEL, "fewshot": False},
    2: {"name": "base_fewshot", "model": BASE_MODEL, "fewshot": True},
    3: {"name": "qwen14b_fewshot", "model": "Qwen/Qwen2.5-14B-Instruct", "fewshot": True, "four_bit": True},
}


def load_copies(config):
    """Usually one copy of the model. The big 4-bit model gets one copy on each GPU, to save time."""
    if config.get("four_bit"):
        return [load_model(config["model"], four_bit=True, gpu=g) for g in range(torch.cuda.device_count())]
    return [load_model(config["model"])]


def predict_on_copies(copies, rows, examples):
    """Each copy answers its own batch at the same time. Answers stay in the order of the rows."""
    batches = [rows[i:i + BATCH_SIZE] for i in range(0, len(rows), BATCH_SIZE)]
    with ThreadPoolExecutor(len(copies)) as pool:
        answers = pool.map(lambda copy, batch: predict(*copy, batch, examples), copies, batches)
        return [p for batch in answers for p in batch]


def main():
    # Step 1: read which system to run
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", type=int, required=True, choices=sorted(SYSTEMS))
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--limit", type=int, help="quick try on only the first N sentences")
    parser.add_argument("--model", help="quick try with another model, such as Qwen 0.5B")
    args = parser.parse_args()
    config = dict(SYSTEMS[args.system])

    # Quick tries get a different file name, so they never replace real results
    name = f"system{args.system}_{config['name']}_{args.split}"
    if args.model:
        config["model"] = args.model
        name += "_" + args.model.split("/")[-1]
    if args.limit:
        name += f"_first{args.limit}"

    # Step 2: load the sentences, and the solved examples if this is few-shot
    rows = read_jsonl(f"data/processed/{args.split}.jsonl")[:args.limit]
    examples = ()
    if config["fewshot"]:
        examples = pick_fewshot(read_jsonl("data/processed/train.jsonl"))
        save_fewshot_ids(examples)

    # Step 3: run the model, saving answers as they come
    if config.get("four_bit") and not torch.cuda.is_available():
        raise SystemExit("System 3 needs an NVIDIA GPU: run it on Kaggle with the GPU turned on")
    copies = load_copies(config)
    devices = ", ".join(str(model.device) for _, model in copies)
    print(f"Running {name} on {len(rows)} sentences ({devices})", flush=True)
    pred_file = Path("results/preds") / f"{name}.jsonl"
    pred_file.parent.mkdir(parents=True, exist_ok=True)
    predictions, start = [], time.time()
    with open(pred_file, "w", encoding="utf-8") as f:
        step = BATCH_SIZE * len(copies)
        for i in range(0, len(rows), step):
            batch = predict_on_copies(copies, rows[i:i + step], examples)
            predictions += batch
            for p in batch:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
            f.flush()
            if i // step % 10 == 0:
                print(f"  {len(predictions)}/{len(rows)} done, {time.time() - start:.0f}s", flush=True)

    # Step 4: score the answers and save the scores
    metrics = evaluate(rows, predictions)
    metrics["config"] = {**config, "max_new_tokens": MAX_NEW_TOKENS, "batch_size": BATCH_SIZE, "gpu_copies": len(copies)}
    metrics["run_seconds"] = round(time.time() - start)
    metrics["git_commit"] = git_commit()
    metrics_file = Path("results/metrics") / f"{name}.json"
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
