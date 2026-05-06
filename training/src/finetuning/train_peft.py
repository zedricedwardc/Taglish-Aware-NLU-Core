import os
import json
import time
import copy
import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType

from src.config import (
    MBERT_MODEL_NAME, PROCESSED_DIR, CHECKPOINTS_DIR, RESULTS_DIR,
    FT_BATCH_SIZE, FT_WEIGHT_DECAY,
    PEFT_LEARNING_RATE, PEFT_EPOCHS, PEFT_EARLY_STOPPING_PATIENCE,
    WARMUP_RATIO,
    LORA_RANK, LORA_ALPHA, LORA_DROPOUT, LORA_TARGET_MODULES,
    ID_TO_INTENT, ID_TO_BIO_TAG, INTENT_LABELS,
)
from collections import Counter
from src.dataset import NLUDataset, nlu_collate_fn
from src.model import JointNLUModel
from src.finetuning.train import compute_metrics


def apply_lora_bitfit(model):
    """
    Apply combined LoRA + BitFit to the model.

    1. Freeze all encoder parameters
    2. Apply LoRA adapters to attention Q/V projections
    3. Unfreeze all bias terms in the encoder (BitFit)
    4. Keep task heads trainable
    """
    # Freeze all encoder parameters first
    for param in model.encoder.parameters():
        param.requires_grad = False

    # Apply LoRA to the encoder
    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
    )
    model.encoder = get_peft_model(model.encoder, lora_config)

    # BitFit: also unfreeze bias terms in the encoder
    for name, param in model.encoder.named_parameters():
        if "bias" in name:
            param.requires_grad = True

    # Ensure task heads remain trainable
    for param in model.intent_classifier.parameters():
        param.requires_grad = True
    for param in model.slot_classifier.parameters():
        param.requires_grad = True

    model.encoder.print_trainable_parameters()
    return model


def train_peft(
    variant: str,
    seed: int,
    encoder_checkpoint: str = None,
):
    """
    Train with combined PEFT (LoRA + BitFit).

    Args:
        variant: Variant name (e.g., "mbert_peft")
        seed: Training random seed
        encoder_checkpoint: Path to DAPT+TAPT checkpoint
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"PEFT FINE-TUNING: {variant} (LoRA+BitFit, seed={seed})")
    print(f"{'='*60}")
    print(f"  Encoder checkpoint: {encoder_checkpoint or 'None (base mBERT)'}")
    print(f"  Device: {device}")

    # Load data (always use base mBERT tokenizer even when loading from checkpoint)
    train_dataset = NLUDataset(str(PROCESSED_DIR / "train.json"), MBERT_MODEL_NAME)
    val_dataset = NLUDataset(str(PROCESSED_DIR / "val.json"), MBERT_MODEL_NAME)
    test_dataset = NLUDataset(str(PROCESSED_DIR / "test.json"), MBERT_MODEL_NAME)

    # Compute inverse-frequency class weights for intent loss
    intent_counts = Counter(item['intent_id'] for item in train_dataset.data)
    total_samples = sum(intent_counts.values())
    num_classes = len(INTENT_LABELS)
    weights = [total_samples / (num_classes * intent_counts.get(i, 1)) for i in range(num_classes)]
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    print(f"  Class weights: {dict(zip(INTENT_LABELS, [f'{w:.2f}' for w in weights]))}")

    # Load model (from DAPT+TAPT checkpoint or base mBERT)
    if encoder_checkpoint and os.path.isdir(encoder_checkpoint):
        print(f"  Loading encoder from: {encoder_checkpoint}")
        model = JointNLUModel(model_name=encoder_checkpoint, intent_class_weights=class_weights)
    else:
        model = JointNLUModel(model_name=MBERT_MODEL_NAME, intent_class_weights=class_weights)

    # Apply combined LoRA + BitFit
    model = apply_lora_bitfit(model)
    model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct_trainable = 100.0 * trainable_params / total_params if total_params > 0 else 0.0
    model_size_mb = total_params * 4 / (1024 ** 2)
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable params: {trainable_params:,} ({pct_trainable:.2f}%)")
    print(f"  Model size: {model_size_mb:.1f} MB")

    # GPU memory tracking
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

    train_loader = DataLoader(
        train_dataset, batch_size=FT_BATCH_SIZE, shuffle=True,
        collate_fn=nlu_collate_fn, num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=FT_BATCH_SIZE, shuffle=False,
        collate_fn=nlu_collate_fn, num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=FT_BATCH_SIZE, shuffle=False,
        collate_fn=nlu_collate_fn, num_workers=0,
    )

    # Optimizer (only trainable parameters)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=PEFT_LEARNING_RATE,
        weight_decay=FT_WEIGHT_DECAY,
    )

    total_steps = len(train_loader) * PEFT_EPOCHS
    warmup_steps = int(WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )

    # Training loop (same as train.py)
    best_combined_f1 = -1.0
    best_model_state = None
    patience_counter = 0
    history = []
    total_update_steps = 0
    start_time = time.time()

    for epoch in range(PEFT_EPOCHS):
        model.train()
        total_loss = 0
        num_batches = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            intent_labels = batch["intent_label"].to(device)
            slot_labels = batch["slot_labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                intent_label=intent_labels,
                slot_labels=slot_labels,
            )

            loss = outputs["loss"]
            total_loss += loss.item()
            num_batches += 1

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, model.parameters()), 1.0
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_update_steps += 1

        avg_train_loss = total_loss / num_batches

        # Validate
        model.eval()
        all_intent_preds = []
        all_intent_labels = []
        all_slot_preds = []
        all_slot_labels = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                token_type_ids = batch["token_type_ids"].to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )

                intent_preds = torch.argmax(outputs["intent_logits"], dim=-1)
                slot_preds = torch.argmax(outputs["slot_logits"], dim=-1)

                all_intent_preds.extend(intent_preds.cpu().numpy())
                all_intent_labels.extend(batch["intent_label"].numpy())
                all_slot_preds.extend(slot_preds.cpu().numpy().tolist())
                all_slot_labels.extend(batch["slot_labels"].numpy().tolist())

        val_metrics = compute_metrics(
            all_intent_preds, all_intent_labels,
            all_slot_preds, all_slot_labels,
        )
        combined_f1 = (val_metrics["intent_macro_f1"] + val_metrics["slot_entity_f1"]) / 2

        history.append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            **val_metrics,
            "combined_f1": combined_f1,
        })

        print(f"  Epoch {epoch+1}/{PEFT_EPOCHS} | Loss: {avg_train_loss:.4f} | "
              f"Intent-F1: {val_metrics['intent_macro_f1']:.4f} | "
              f"Slot-F1: {val_metrics['slot_entity_f1']:.4f}")

        if combined_f1 > best_combined_f1:
            best_combined_f1 = combined_f1
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
            print(f"    ✅ New best model")
        else:
            patience_counter += 1
            if patience_counter >= PEFT_EARLY_STOPPING_PATIENCE:
                print(f"    ⏹️  Early stopping after {epoch+1} epochs")
                break

    training_time = time.time() - start_time
    training_time_hours = training_time / 3600.0
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_hours = n_gpus * training_time_hours
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        if torch.cuda.is_available() else 0.0
    )

    # Test evaluation
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    model.eval()
    all_intent_preds = []
    all_intent_labels = []
    all_slot_preds = []
    all_slot_labels = []
    all_cs_levels = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

            intent_preds = torch.argmax(outputs["intent_logits"], dim=-1)
            slot_preds = torch.argmax(outputs["slot_logits"], dim=-1)

            all_intent_preds.extend(intent_preds.cpu().numpy())
            all_intent_labels.extend(batch["intent_label"].numpy())
            all_slot_preds.extend(slot_preds.cpu().numpy().tolist())
            all_slot_labels.extend(batch["slot_labels"].numpy().tolist())
            all_cs_levels.extend(batch["cs_level"])

    test_metrics = compute_metrics(
        all_intent_preds, all_intent_labels,
        all_slot_preds, all_slot_labels,
    )

    print(f"\n  📊 TEST RESULTS ({variant}):")
    print(f"    Intent Accuracy:     {test_metrics['intent_accuracy']:.4f}")
    print(f"    Intent Macro-F1:     {test_metrics['intent_macro_f1']:.4f}")
    print(f"    Intent Macro-Prec:   {test_metrics['intent_macro_precision']:.4f}")
    print(f"    Intent Macro-Recall: {test_metrics['intent_macro_recall']:.4f}")
    print(f"    Slot Entity-F1:      {test_metrics['slot_entity_f1']:.4f}")
    print(f"    Slot Entity-Prec:    {test_metrics['slot_entity_precision']:.4f}")
    print(f"    Slot Entity-Recall:  {test_metrics['slot_entity_recall']:.4f}")
    print(f"    Slot Token-F1:       {test_metrics['slot_token_f1']:.4f}")
    print(f"  ⚙️  EFFICIENCY:")
    print(f"    Training time:       {training_time:.1f}s ({training_time_hours:.3f}h)")
    print(f"    Update steps:        {total_update_steps}")
    print(f"    Peak VRAM:           {peak_vram_gb:.2f} GB")
    print(f"    GPU-hours:           {gpu_hours:.3f}")
    print(f"    Model size:          {model_size_mb:.1f} MB")

    # Save results
    output_dir = RESULTS_DIR / variant
    output_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "variant": variant,
        "seed": seed,
        "peft_type": "lora+bitfit",
        "test_metrics": test_metrics,
        "training_time_seconds": training_time,
        "training_time_hours": training_time_hours,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "pct_trainable": round(pct_trainable, 2),
        "model_size_mb": round(model_size_mb, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "gpu_hours": round(gpu_hours, 4),
        "update_steps": total_update_steps,
        "n_gpus": n_gpus,
        "history": history,
        "all_intent_preds": [int(x) for x in all_intent_preds],
        "all_intent_labels": [int(x) for x in all_intent_labels],
        "all_cs_levels": all_cs_levels,
    }

    result_path = output_dir / f"seed_{seed}.json"
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default=None, help="Path to DAPT+TAPT checkpoint")
    args = parser.parse_args()

    train_peft(variant="mbert_peft", seed=args.seed,
               encoder_checkpoint=args.checkpoint)
