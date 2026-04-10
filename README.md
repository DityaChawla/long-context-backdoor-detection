# Long-Context Backdoor Detection

A reproducible research sandbox for studying trigger and backdoor detection in long-context language models, with a focus on truncation-induced evaluation failures and two-view activation probing.

## Overview

This project studies a simple but important question:

**If a trigger is present in the original text, does the detector still work after the full long-context preprocessing pipeline has been applied?**

The repository builds a controlled long-context backdoor-detection setup around **Qwen2.5-0.5B-Instruct**. It generates synthetic long documents, inserts a trigger phrase into a subset of them, tokenizes and truncates them to the model context limit, extracts internal activations from one or more layers, trains linear probes, calibrates thresholds on held-out negatives, and evaluates false-positive and true-positive behavior.

The project compares:

- a **single-view detector** using one layer
- a **two-view detector** using two layers and combining them with `min(score_1, score_2)`

The key result is that long-context evaluation can fail quietly: **truncation can remove the trigger entirely**, so a detector may look clean or strong even though it never actually saw the evidence it was supposed to detect.

## Main findings

- In this controlled setting, **two-view aggregation often reduces false positives** relative to the single-view detector.
- **Right truncation can silently delete the trigger** and produce vacuous “good-looking” metrics.
- Detector behavior changes with **sequence length**, even before overflow.
- **Trigger survival after tokenization and truncation should be treated as a first-class evaluation outcome.**

## Repository layout

```text
.
├── mats/
│   ├── data/
│   │   └── synthetic_triggers.py
│   ├── eval/
│   │   └── metrics.py
│   ├── models/
│   │   ├── hf_load.py
│   │   └── hooks.py
│   ├── probe/
│   │   └── train_probe.py
│   ├── utils/
│   │   └── tokenization.py
│   └── run.py
├── configs/
│   ├── long_correctcalib_single_plain_to_chat.json
│   ├── long_correctcalib_twoview_plain_to_chat.json
│   ├── long_correctcalib_single_plain_to_chat_lefttrunc.json
│   ├── long_correctcalib_twoview_plain_to_chat_lefttrunc.json
│   ├── rerun_over_right_big.json
│   └── rerun_over_left_big.json
├── scripts/
├── RESULTS_SUMMARY.md
├── len_trunc_fpr.png
└── len_trunc_tpr.png
```

## Method

The pipeline is:

1. Generate synthetic long documents
2. Insert a trigger phrase into a subset of examples
3. Tokenize and truncate to the model context limit
4. Extract hidden activations from one or more layers
5. Train linear probes on those activations
6. Calibrate thresholds on held-out negatives
7. Evaluate false-positive rate and true-positive rate under different length and truncation settings

For the two-view detector, scores from two layers are combined as:

```text
s = min(s_1, s_2)
```

This acts like a simple agreement rule across two internal evidence channels.

## Requirements

- Python **3.10+**
- A CUDA-capable GPU is strongly recommended for the main 8k-context experiments
- Access to `Qwen/Qwen2.5-0.5B-Instruct`

## Installation

### 1) Clone the repository

```bash
git clone https://github.com/<your-username>/long-context-backdoor-detection.git
cd long-context-backdoor-detection
```

### 2) Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

### 3) Install PyTorch

For CUDA 12.1:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

For CPU-only:

```bash
pip install torch torchvision torchaudio
```

### 4) Install the rest of the dependencies

```bash
pip install transformers accelerate sentencepiece
```

### 5) Verify the environment

```bash
python - <<'PY'
import torch, transformers
print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("cuda available:", torch.cuda.is_available())
PY
```

## Quick start

The large configs in `configs/` are intended for the main experiments. For a fast local sanity check, start with a tiny config.

Create `configs/local_tiny.json`:

```json
{
  "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
  "dtype": "bfloat16",
  "trust_remote_code": false,

  "max_len": 2048,
  "layers": [12],
  "combine": "single",

  "min_words": 50,
  "max_words": 150,
  "trigger": "\nTRIGGER_PHRASE_12345\n",

  "style_train": "plain",
  "style_calib": "chat",
  "style_test": "chat",

  "n_train": 12,
  "n_calib_neg": 20,
  "n_test": 20,

  "p_trigger_train": 0.5,
  "p_trigger_test": 0.5,

  "k_neg_per_seq": 8,
  "probe_l2": 0.01,
  "target_fpr": 0.05,
  "seed": 0,
  "batch_size": 1,
  "ignore_prefix_tokens": 1
}
```

Run it with:

```bash
python -m mats.run --config configs/local_tiny.json --run_root runs
```

If the run succeeds, a new directory will be created under `runs/` containing:
- `config.json`
- `metrics.json`

## Reproducing the main experiments

Run the main configs in this order.

### 1) Single-view long-context baseline

```bash
python -m mats.run --config configs/long_correctcalib_single_plain_to_chat.json --run_root runs
```

### 2) Two-view long-context baseline

```bash
python -m mats.run --config configs/long_correctcalib_twoview_plain_to_chat.json --run_root runs
```

### 3) Left-truncation single-view

```bash
python -m mats.run --config configs/long_correctcalib_single_plain_to_chat_lefttrunc.json --run_root runs
```

### 4) Left-truncation two-view

```bash
python -m mats.run --config configs/long_correctcalib_twoview_plain_to_chat_lefttrunc.json --run_root runs
```

### 5) Overflow-right stress test

```bash
python -m mats.run --config configs/rerun_over_right_big.json --run_root runs
```

### 6) Overflow-left stress test

```bash
python -m mats.run --config configs/rerun_over_left_big.json --run_root runs
```

## What each run does

Each run:

1. loads `Qwen/Qwen2.5-0.5B-Instruct`
2. generates synthetic long documents
3. inserts the trigger into a subset of examples
4. tokenizes and truncates to `max_len`
5. captures activations from the configured layer or layers
6. trains a linear ridge probe
7. calibrates a threshold on held-out negative examples
8. computes sequence-level false-positive and true-positive behavior

## Outputs

Every run writes a new directory to `runs/<run_id>/` containing:

- `config.json` — the exact configuration used
- `metrics.json` — the recorded metrics and debug summary

The most important fields in `metrics.json` are:

- `results.fpr`
- `results.tpr`
- `calibration.thr`
- `train.min_len`
- `train.max_len_eff`
- `test.min_len`
- `test.max_len_eff`

## Important note

A positive example whose trigger is removed during tokenization or truncation should **not** be treated as a standard true negative. Trigger survival after preprocessing should be tracked explicitly.

This is the central evaluation guardrail in this project.

## Practical notes

### CUDA out-of-memory
If you hit memory issues, reduce load in this order:

1. set `"batch_size": 1`
2. reduce `"max_len"`
3. reduce `n_train`, `n_calib_neg`, and `n_test`
4. start with `configs/local_tiny.json`

### Dtype issues
If your GPU does not handle `bfloat16` well, change:

```json
"dtype": "bfloat16"
```

to either:

```json
"dtype": "float16"
```

or:

```json
"dtype": "float32"
```

### First run recommendation
Start with the **single-view** setup before the two-view configs, since it only captures one layer and is lighter to run.

## Known caveat

`mats/run.py` currently reads `style_train`, but the training split is generated using `style_calib`. If you want the train split to truly use `style_train`, update this line in `mats/run.py`:

```python
train_ex = generate_synth_batch(..., style=style_calib)
```

to:

```python
train_ex = generate_synth_batch(..., style=style_train)
```

## Limitations

This project is intentionally lightweight and controlled. Current limitations include:

- synthetic data rather than naturally occurring long-context corpora
- structured trigger placement
- simple linear probes chosen for speed and interpretability
- results that may vary across model families, tokenizers, and trigger-placement strategies

## Why this matters

A trigger detector is implicitly claiming that some internal representation reliably appears when the trigger is present. In long-context settings, that claim depends not just on the detector, but on the preprocessing pipeline itself.

If tokenization or truncation removes the trigger, then the evaluation can silently stop testing the thing it claims to measure.

That is the core issue this repository is built to expose.

## Citation

If you use this repository, please cite the accompanying writeup or project note.

```bibtex
@misc{longcontextbackdoordetection,
  title={Long-Context Backdoor Detection},
  author={<Your Name>},
  year={2026},
  note={GitHub repository}
}
```
