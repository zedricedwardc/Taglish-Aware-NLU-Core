"""
Orchestrator: run the complete training pipeline.

Executes all 5 model variants × 10 seeds:
  1. Preprocess data
  2. DAPT (one-time for mBERT)
  3. TAPT (from DAPT checkpoint → DAPT+TAPT)
  4. Supervised fine-tuning (mbert_ft, mbert_dapt_tapt, xlmr_ft, mt5_ft)
  5. PEFT (mbert_peft: combined LoRA + BitFit on DAPT+TAPT)
  6. Evaluation & analysis
"""

import os
import sys
import time
import json
from pathlib import Path

from src.config import (
    MBERT_MODEL_NAME, XLMR_MODEL_NAME, MT5_MODEL_NAME,
    TRAINING_SEEDS, CHECKPOINTS_DIR, RESULTS_DIR,
)


def run_all():
    start_time = time.time()

    print("=" * 60)
    print("TAGLISH NLU TRAINING PIPELINE")
    print("=" * 60)
    print(f"  Seeds: {TRAINING_SEEDS}")
    print(f"  Variants: 5 model variants")
    print()

    # ─── Step 1: Preprocess ───
    print("\n" + "─" * 60)
    print("STEP 1: DATA PREPROCESSING")
    print("─" * 60)
    from src.preprocess_data import preprocess
    preprocess()

    # ─── Step 2: DAPT (one-time) ───
    print("\n" + "─" * 60)
    print("STEP 2: DOMAIN-ADAPTIVE PRE-TRAINING (DAPT)")
    print("─" * 60)
    from src.pretraining.dapt import run_dapt
    dapt_checkpoint = run_dapt(model_name=MBERT_MODEL_NAME)
    print(f"  DAPT checkpoint: {dapt_checkpoint}")

    # ─── Step 3: TAPT (from DAPT → DAPT+TAPT) ───
    print("\n" + "─" * 60)
    print("STEP 3: TASK-ADAPTIVE PRE-TRAINING (DAPT → DAPT+TAPT)")
    print("─" * 60)
    from src.pretraining.tapt import run_tapt

    dapt_tapt_checkpoint = run_tapt(
        model_name_or_path=dapt_checkpoint,
        label="dapt_tapt",
    )
    print(f"  DAPT+TAPT checkpoint: {dapt_tapt_checkpoint}")

    # ─── Step 4: Supervised Fine-Tuning ───
    print("\n" + "─" * 60)
    print("STEP 4: SUPERVISED FINE-TUNING")
    print("─" * 60)
    from src.finetuning.train import train_model

    for seed in TRAINING_SEEDS:
        print(f"\n{'─'*40}")
        print(f"  SEED: {seed}")
        print(f"{'─'*40}")

        # 1. mBERT-FT (baseline)
        print("\n  [4a] mBERT-FT (baseline)...")
        train_model(variant="mbert_ft", seed=seed)

        # 2. mBERT-DAPT+TAPT
        print("\n  [4b] mBERT-DAPT+TAPT...")
        train_model(
            variant="mbert_dapt_tapt", seed=seed,
            encoder_checkpoint=dapt_tapt_checkpoint,
        )

        # 3. XLM-R baseline
        print("\n  [4c] XLM-R (baseline)...")
        train_model(variant="xlmr_ft", seed=seed)

        # 4. mT5 baseline
        print("\n  [4d] mT5 (baseline)...")
        train_model(variant="mt5_ft", seed=seed)

    # ─── Step 5: PEFT Fine-Tuning (LoRA + BitFit combined) ───
    print("\n" + "─" * 60)
    print("STEP 5: PEFT FINE-TUNING (LoRA + BitFit on DAPT+TAPT)")
    print("─" * 60)
    from src.finetuning.train_peft import train_peft

    for seed in TRAINING_SEEDS:
        print(f"\n  [5] mBERT-PEFT (seed={seed})...")
        train_peft(variant="mbert_peft", seed=seed,
                   encoder_checkpoint=dapt_tapt_checkpoint)

    # ─── Step 6: Evaluation ───
    print("\n" + "─" * 60)
    print("STEP 6: EVALUATION AND ANALYSIS")
    print("─" * 60)
    from src.evaluation.evaluate import run_evaluation
    run_evaluation()

    # ─── Summary ───
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Total time: {total_time/3600:.1f} hours ({total_time:.0f} seconds)")
    print(f"  Results: {RESULTS_DIR}")
    print(f"  Checkpoints: {CHECKPOINTS_DIR}")


if __name__ == "__main__":
    run_all()
