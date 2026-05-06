"""
Domain-Adaptive Pre-Training (DAPT).

Continues pre-training mBERT with masked language modeling (MLM)
on the full Taglish e-commerce corpus (questions + answers).

Thesis specs:
  - Max seq length: 128
  - Masking probability: 0.15
  - Batch size: 32
  - Learning rate: 5e-5
  - Epochs: 3
  - Weight decay: 0.01
  - Gradient clipping: 1.0
  - Checkpoint: best validation MLM loss
"""

import os
import time
import json
import torch
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from transformers import AutoModelForMaskedLM, get_linear_schedule_with_warmup

from src.config import (
    MBERT_MODEL_NAME, PROCESSED_DIR, CHECKPOINTS_DIR,
    MLM_BATCH_SIZE, MLM_LEARNING_RATE, MLM_EPOCHS,
    MLM_WEIGHT_DECAY, MLM_GRADIENT_CLIP, MLM_MASKING_PROB,
    WARMUP_RATIO, SPLIT_SEED,
)
from src.dataset import MLMDataset, MLMCollator


def run_dapt(
    model_name: str = MBERT_MODEL_NAME,
    corpus_path: str = None,
    output_dir: str = None,
    seed: int = SPLIT_SEED,
):
    """Run DAPT (domain-adaptive MLM pretraining)."""

    if corpus_path is None:
        corpus_path = str(PROCESSED_DIR / "dapt_corpus.txt")
    if output_dir is None:
        output_dir = str(CHECKPOINTS_DIR / "dapt")

    os.makedirs(output_dir, exist_ok=True)

    # Set seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"DOMAIN-ADAPTIVE PRE-TRAINING (DAPT)")
    print(f"{'='*60}")
    print(f"  Model: {model_name}")
    print(f"  Device: {device}")
    print(f"  Corpus: {corpus_path}")

    # Load model
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct_trainable = 100.0 * trainable_params / total_params if total_params > 0 else 0.0
    print(f"  Params: {total_params:,} total, {trainable_params:,} trainable ({pct_trainable:.2f}%)")

    # GPU memory tracking
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

    # Load dataset
    dataset = MLMDataset(corpus_path, model_name)
    print(f"  Corpus size: {len(dataset)} sentences")

    # Split 95/5 for train/val
    val_size = max(1, int(0.05 * len(dataset)))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )

    # Data collator with masking
    collator = MLMCollator(model_name, mlm_probability=MLM_MASKING_PROB)

    train_loader = DataLoader(
        train_dataset, batch_size=MLM_BATCH_SIZE, shuffle=True,
        collate_fn=collator, num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=MLM_BATCH_SIZE, shuffle=False,
        collate_fn=collator, num_workers=0,
    )

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=MLM_LEARNING_RATE,
        weight_decay=MLM_WEIGHT_DECAY,
    )

    # Scheduler
    total_steps = len(train_loader) * MLM_EPOCHS
    warmup_steps = int(WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )

    # Training loop
    best_val_loss = float("inf")
    total_update_steps = 0
    print(f"\n  Training for {MLM_EPOCHS} epochs ({total_steps} steps)...")

    start_time = time.time()

    for epoch in range(MLM_EPOCHS):
        model.train()
        total_train_loss = 0
        num_batches = 0

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )

            loss = outputs.loss
            total_train_loss += loss.item()
            num_batches += 1

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MLM_GRADIENT_CLIP)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_update_steps += 1

        avg_train_loss = total_train_loss / num_batches

        # Validation
        model.eval()
        total_val_loss = 0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                total_val_loss += outputs.loss.item()
                val_batches += 1

        avg_val_loss = total_val_loss / max(val_batches, 1)

        print(f"  Epoch {epoch+1}/{MLM_EPOCHS} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # Save best checkpoint
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = os.path.join(output_dir, "best_model")
            model.save_pretrained(save_path)
            print(f"    ✅ Best model saved (val_loss={best_val_loss:.4f})")

    # Save final checkpoint
    final_path = os.path.join(output_dir, "final_model")
    model.save_pretrained(final_path)

    # Compute efficiency metrics
    training_time = time.time() - start_time
    training_time_hours = training_time / 3600.0
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_hours = n_gpus * training_time_hours
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        if torch.cuda.is_available() else 0.0
    )

    print(f"\n  DAPT complete. Best val loss: {best_val_loss:.4f}")
    print(f"  Checkpoints: {output_dir}")
    print(f"  \u2699\ufe0f  EFFICIENCY:")
    print(f"    Training time: {training_time:.1f}s ({training_time_hours:.3f}h)")
    print(f"    Update steps:  {total_update_steps}")
    print(f"    Peak VRAM:     {peak_vram_gb:.2f} GB")
    print(f"    GPU-hours:     {gpu_hours:.3f}")

    # Save efficiency log
    efficiency_log = {
        "stage": "DAPT",
        "model_name": model_name,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "pct_trainable": round(pct_trainable, 2),
        "training_time_seconds": round(training_time, 2),
        "training_time_hours": round(training_time_hours, 4),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "gpu_hours": round(gpu_hours, 4),
        "update_steps": total_update_steps,
        "n_gpus": n_gpus,
        "best_val_loss": round(best_val_loss, 4),
        "batch_size": MLM_BATCH_SIZE,
    }
    log_path = os.path.join(output_dir, "efficiency_log.json")
    with open(log_path, "w") as f:
        json.dump(efficiency_log, f, indent=2)
    print(f"  Efficiency log saved: {log_path}")

    return os.path.join(output_dir, "best_model")


if __name__ == "__main__":
    run_dapt()
