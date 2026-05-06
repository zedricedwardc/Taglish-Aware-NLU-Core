import os
import json
import time
import copy
import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from seqeval.metrics import (
    f1_score as seq_f1_score,
    precision_score as seq_precision_score,
    recall_score as seq_recall_score,
)
from seqeval.scheme import IOB2

from src.config import (
    MBERT_MODEL_NAME, XLMR_MODEL_NAME, MT5_MODEL_NAME,
    PROCESSED_DIR, CHECKPOINTS_DIR, RESULTS_DIR,
    FT_BATCH_SIZE, FT_LEARNING_RATE, FT_EPOCHS,
    FT_WEIGHT_DECAY, FT_EARLY_STOPPING_PATIENCE,
    WARMUP_RATIO, ID_TO_INTENT, ID_TO_BIO_TAG,
    BIO_TAGS, INTENT_LABELS,
)
from collections import Counter
from src.dataset import NLUDataset, nlu_collate_fn
from src.model import JointNLUModel


def get_model_name(variant: str) -> str:
    """Get the HuggingFace model name for a variant."""
    if variant.startswith("xlmr"):
        return XLMR_MODEL_NAME
    elif variant.startswith("mt5"):
        return MT5_MODEL_NAME
    else:
        return MBERT_MODEL_NAME


def compute_metrics(intent_preds, intent_labels, slot_preds, slot_labels):
    # ── Intent metrics ──
    intent_acc = accuracy_score(intent_labels, intent_preds)
    intent_f1 = f1_score(intent_labels, intent_preds, average="macro", zero_division=0)
    intent_precision = precision_score(intent_labels, intent_preds, average="macro", zero_division=0)
    intent_recall = recall_score(intent_labels, intent_preds, average="macro", zero_division=0)

    # ── Slot metrics ──
    # Convert IDs back to tag strings, skipping -100
    pred_tags = []
    true_tags = []
    # Also collect flat token-level IDs for token-level F1
    flat_pred_ids = []
    flat_true_ids = []
    for pred_seq, true_seq in zip(slot_preds, slot_labels):
        pred_sent = []
        true_sent = []
        for p, t in zip(pred_seq, true_seq):
            if t == -100:
                continue
            pred_sent.append(ID_TO_BIO_TAG.get(p, "O"))
            true_sent.append(ID_TO_BIO_TAG.get(t, "O"))
            flat_pred_ids.append(p)
            flat_true_ids.append(t)
        if pred_sent:  # skip empty sequences
            pred_tags.append(pred_sent)
            true_tags.append(true_sent)

    # Entity-level metrics via seqeval (strict BIO matching)
    try:
        slot_entity_f1 = seq_f1_score(true_tags, pred_tags, mode="strict", scheme=IOB2, zero_division=0)
        slot_entity_precision = seq_precision_score(true_tags, pred_tags, mode="strict", scheme=IOB2, zero_division=0)
        slot_entity_recall = seq_recall_score(true_tags, pred_tags, mode="strict", scheme=IOB2, zero_division=0)
    except Exception:
        slot_entity_f1 = seq_f1_score(true_tags, pred_tags, zero_division=0)
        slot_entity_precision = seq_precision_score(true_tags, pred_tags, zero_division=0)
        slot_entity_recall = seq_recall_score(true_tags, pred_tags, zero_division=0)

    # Token-level F1 (flat, macro-averaged across BIO tag classes)
    slot_token_f1 = f1_score(flat_true_ids, flat_pred_ids, average="macro", zero_division=0) if flat_true_ids else 0.0

    return {
        "intent_accuracy": intent_acc,
        "intent_macro_f1": intent_f1,
        "intent_macro_precision": intent_precision,
        "intent_macro_recall": intent_recall,
        "slot_entity_f1": slot_entity_f1,
        "slot_entity_precision": slot_entity_precision,
        "slot_entity_recall": slot_entity_recall,
        "slot_token_f1": slot_token_f1,
    }


def train_model(
    variant: str,
    seed: int,
    encoder_checkpoint: str = None,
    freeze_encoder: bool = False,
):
    """
    Train the joint NLU model for a given variant and seed.

    Args:
        variant: Model variant name (e.g., "mbert_ft", "mbert_dapt")
        seed: Training random seed
        encoder_checkpoint: Path to pre-trained encoder (DAPT/TAPT)
        freeze_encoder: If True, freeze encoder weights (for PEFT)

    Returns:
        Dict with metrics on the test set
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = get_model_name(variant)

    print(f"\n{'='*60}")
    print(f"SUPERVISED FINE-TUNING: {variant} (seed={seed})")
    print(f"{'='*60}")
    print(f"  Model: {model_name}")
    print(f"  Encoder checkpoint: {encoder_checkpoint or 'None (from scratch)'}")
    print(f"  Device: {device}")

    # ── Load data ──
    tokenizer_name = model_name
    if encoder_checkpoint and os.path.isdir(encoder_checkpoint):
        tokenizer_name = get_model_name(variant)  # use base tokenizer

    train_dataset = NLUDataset(str(PROCESSED_DIR / "train.json"), tokenizer_name)
    val_dataset = NLUDataset(str(PROCESSED_DIR / "val.json"), tokenizer_name)
    test_dataset = NLUDataset(str(PROCESSED_DIR / "test.json"), tokenizer_name)

    # ── Compute inverse-frequency class weights for intent loss ──
    intent_counts = Counter(item['intent_id'] for item in train_dataset.data)
    total_samples = sum(intent_counts.values())
    num_classes = len(INTENT_LABELS)
    weights = [total_samples / (num_classes * intent_counts.get(i, 1)) for i in range(num_classes)]
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    print(f"  Class weights: {dict(zip(INTENT_LABELS, [f'{w:.2f}' for w in weights]))}")

    # ── Load model ──
    if encoder_checkpoint and os.path.isdir(encoder_checkpoint):
        print(f"  Loading encoder from: {encoder_checkpoint}")
        model = JointNLUModel(model_name=encoder_checkpoint, intent_class_weights=class_weights)
    else:
        model = JointNLUModel(model_name=model_name, intent_class_weights=class_weights)

    model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct_trainable = 100.0 * trainable_params / total_params if total_params > 0 else 0.0
    model_size_mb = total_params * 4 / (1024 ** 2)  # float32 = 4 bytes per param
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable params: {trainable_params:,} ({pct_trainable:.2f}%)")
    print(f"  Model size: {model_size_mb:.1f} MB")

    # ── GPU memory tracking ──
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

    print(f"  Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

    # ── Optimizer ──
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=FT_LEARNING_RATE,
        weight_decay=FT_WEIGHT_DECAY,
    )

    total_steps = len(train_loader) * FT_EPOCHS
    warmup_steps = int(WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )

    # ── Training loop with early stopping ──
    best_combined_f1 = -1.0
    best_model_state = None
    patience_counter = 0
    history = []
    total_update_steps = 0

    start_time = time.time()

    for epoch in range(FT_EPOCHS):
        # ── Train ──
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_update_steps += 1

        avg_train_loss = total_loss / num_batches

        # ── Validate ──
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
                intent_labels_batch = batch["intent_label"].to(device)
                slot_labels_batch = batch["slot_labels"].to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )

                intent_preds = torch.argmax(outputs["intent_logits"], dim=-1)
                slot_preds = torch.argmax(outputs["slot_logits"], dim=-1)

                all_intent_preds.extend(intent_preds.cpu().numpy())
                all_intent_labels.extend(intent_labels_batch.cpu().numpy())
                all_slot_preds.extend(slot_preds.cpu().numpy().tolist())
                all_slot_labels.extend(slot_labels_batch.cpu().numpy().tolist())

        val_metrics = compute_metrics(
            all_intent_preds, all_intent_labels,
            all_slot_preds, all_slot_labels,
        )

        # Combined F1 for early stopping
        combined_f1 = (val_metrics["intent_macro_f1"] + val_metrics["slot_entity_f1"]) / 2

        history.append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            **val_metrics,
            "combined_f1": combined_f1,
        })

        print(f"  Epoch {epoch+1}/{FT_EPOCHS} | Loss: {avg_train_loss:.4f} | "
              f"Intent-F1: {val_metrics['intent_macro_f1']:.4f} | "
              f"Slot-F1: {val_metrics['slot_entity_f1']:.4f} | "
              f"Combined: {combined_f1:.4f}")

        # Early stopping check
        if combined_f1 > best_combined_f1:
            best_combined_f1 = combined_f1
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
            print(f"    ✅ New best model (combined_f1={combined_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= FT_EARLY_STOPPING_PATIENCE:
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

    # ── Load best model and evaluate on test set ──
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
            intent_labels_batch = batch["intent_label"].to(device)
            slot_labels_batch = batch["slot_labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

            intent_preds = torch.argmax(outputs["intent_logits"], dim=-1)
            slot_preds = torch.argmax(outputs["slot_logits"], dim=-1)

            all_intent_preds.extend(intent_preds.cpu().numpy())
            all_intent_labels.extend(intent_labels_batch.cpu().numpy())
            all_slot_preds.extend(slot_preds.cpu().numpy().tolist())
            all_slot_labels.extend(slot_labels_batch.cpu().numpy().tolist())
            all_cs_levels.extend(batch["cs_level"])

    test_metrics = compute_metrics(
        all_intent_preds, all_intent_labels,
        all_slot_preds, all_slot_labels,
    )

    print(f"\n  📊 TEST RESULTS:")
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

    # ── Save results ──
    output_dir = RESULTS_DIR / variant
    output_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "variant": variant,
        "seed": seed,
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
    print(f"  Results saved: {result_path}")

    # Save model checkpoint
    ckpt_dir = CHECKPOINTS_DIR / variant / f"seed_{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_model_state, ckpt_dir / "best_model.pt")

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="mbert_ft")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default=None, help="Path to DAPT/TAPT checkpoint")
    args = parser.parse_args()

    train_model(
        variant=args.variant,
        seed=args.seed,
        encoder_checkpoint=args.checkpoint,
    )
