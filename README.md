# ADE Extractor

Fine-tuning a small open LLM (Qwen2.5-1.5B) to extract adverse drug events from medical text.

**Status:** in progress. No results yet.

Input: one sentence from a medical case report.

> Intravenous azithromycin-induced ototoxicity.

Output:

```json
{"pairs": [{"drug": "azithromycin", "effect": "ototoxicity"}]}
```

## Plan

1. Prepare expert-labeled data, split by paper to avoid leakage
2. Score prompted baselines
3. Fine-tune with a hand-written PyTorch training loop (QLoRA)
4. Compare systems with confidence intervals, and analyze errors
5. Export the model to run locally in Ollama
6. Build a small agent that searches PubMed and reads the results with the model

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
bash scripts/download_data.sh
```

## Data

ADE-Corpus-V2 (Gurulingappa et al., 2012): sentences from PubMed case reports, labeled by experts. The data is downloaded by the script and is not stored in this repository.

Research project, not medical advice.
