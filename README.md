# Taglish NLU — Code-Switched Intent & Slot Tagging

Thesis training pipeline and simulation demos for joint intent classification and slot extraction on Taglish (Tagalog–English code-switched) e-commerce queries.

## Repo layout

```
thesis/
├── training/          Training pipeline (preprocess → DAPT → TAPT → fine-tune → evaluate)
│   ├── run_all.py
│   ├── requirements.txt
│   ├── data/
│   │   └── LazadaQA-Taglish-7k.csv      (raw dataset, bundled)
│   ├── results/                          (reference metrics + confusion matrices)
│   └── src/
│       ├── config.py, dataset.py, model.py, preprocess_data.py
│       ├── pretraining/                  (DAPT, TAPT)
│       ├── finetuning/                   (full FT, PEFT = LoRA + BitFit)
│       └── evaluation/
└── simulation/        Inference demos that load trained checkpoints
    ├── app.py             Streamlit panel demo
    ├── simulate.py        Flask interactive web UI
    └── defense_sim.py     Pipeline walkthrough, attention heatmaps, training curves
```

## Setup

```bash
pip install -r training/requirements.txt
```

Requires Python ≥3.10, PyTorch ≥2.0, and a CUDA GPU for training. CPU works for the simulation demos once checkpoints exist.

## Running the training pipeline

End-to-end:

```bash
cd training
python run_all.py
```

Stage by stage (run from `training/`):

| Stage | Command |
|---|---|
| Preprocess | `python -m src.preprocess_data` |
| DAPT | `python -m src.pretraining.dapt` |
| TAPT | `python -m src.pretraining.tapt` |
| Fine-tune | `python -m src.finetuning.train` |
| PEFT (LoRA + BitFit) | `python -m src.finetuning.train_peft` |
| Evaluate | `python -m src.evaluation.evaluate` |

Outputs:
- `training/data/processed/` — JSON splits (gitignored, deterministic from `SPLIT_SEED=42`)
- `training/data/checkpoints/` — model weights (gitignored, ~tens of GB)
- `training/results/` — aggregated metrics, per-variant predictions, confusion matrices

## Running the simulation demos

After at least one training variant has produced a checkpoint:

```bash
cd simulation

# Streamlit panel demo
streamlit run app.py

# Flask interactive web UI
python simulate.py --variant mbert_peft --seed 42

# Pipeline walkthrough / heatmaps / training curves
python defense_sim.py --mode 0
```

The simulation scripts add `training/` to `sys.path` automatically, so they import `src.config`, `src.model`, etc. directly.

## Reproducibility

- `SPLIT_SEED = 42` — deterministic train/val/test splits
- `TRAINING_SEEDS = [13, 21, 42, 87, 100, 7, 33, 56, 71, 99]` — 10 seeds per variant
- Hyperparameters and intent/slot tag mappings live in `training/src/config.py`

## Model variants

| Variant | Description |
|---|---|
| `mbert_ft` | Baseline mBERT fine-tune |
| `mbert_dapt_tapt` | mBERT + Domain-Adaptive + Task-Adaptive Pre-training |
| `mbert_peft` | mBERT + DAPT + TAPT + LoRA + BitFit |
| `xlmr_ft` | XLM-R baseline |
| `mt5_ft` | mT5 baseline |
