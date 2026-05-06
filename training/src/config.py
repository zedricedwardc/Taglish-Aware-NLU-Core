"""
Configuration for Taglish NLU Training Pipeline.
All hyperparameters, paths, and mappings from the thesis methodology.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).parent              # training/src/
PROJECT_ROOT = BASE_DIR.parent                # training/
DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV = DATA_DIR / "LazadaQA-Taglish-7k.csv"
PROCESSED_DIR = DATA_DIR / "processed"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

# ─────────────────────────────────────────────
# Model identifiers
# ─────────────────────────────────────────────
MBERT_MODEL_NAME = "bert-base-multilingual-cased"
XLMR_MODEL_NAME = "xlm-roberta-base"
MT5_MODEL_NAME = "google/mt5-base"

# ─────────────────────────────────────────────
# Intent Tag Mapping (45 → 6 intent categories)
# Tags not in this mapping are EXCLUDED from
# intent training but kept for DAPT/TAPT corpus.
# ─────────────────────────────────────────────
INTENT_TAG_MAPPING = {
    # DELIVERY_STATUS
    "delivery inquiry": "DELIVERY_STATUS",
    "delivery complaint": "DELIVERY_STATUS",

    # REFUND_REQUEST
    "return / exchange / refund": "REFUND_REQUEST",

    # PRODUCT_INQUIRY
    "specification inquiry": "PRODUCT_INQUIRY",
    "price inquiry": "PRODUCT_INQUIRY",
    "availability inquiry": "PRODUCT_INQUIRY",
    "price complaint": "PRODUCT_INQUIRY",
    "product complaint": "PRODUCT_INQUIRY",
    "product recommendation request": "PRODUCT_INQUIRY",
    "promo inquiry": "PRODUCT_INQUIRY",
    "warranty inquiry": "PRODUCT_INQUIRY",

    # CANCEL_ORDER
    "order cancellation": "CANCEL_ORDER",

    # ORDER_MODIFICATION
    "request": "ORDER_MODIFICATION",

    # REPLACEMENT_REQUEST
    # (mapped from product complaint + return context)
}

INTENT_LABELS = [
    "DELIVERY_STATUS",
    "REFUND_REQUEST",
    "PRODUCT_INQUIRY",
    "CANCEL_ORDER",
    "ORDER_MODIFICATION",
    "REPLACEMENT_REQUEST",
]

# Tags to EXCLUDE from intent classification
# (kept for DAPT/TAPT unlabeled corpus)
EXCLUDED_TAGS = {
    "opening", "thanking", "backchannel", "expression",
    "agreement / accept / yes-answer", "other", "follow-up",
    "clarification", "closing", "purchase", "service complaint",
    "contact details inquiry", "inquiry (others)", "process inquiry",
    "payment method inquiry",
}

# ─────────────────────────────────────────────
# Slot types (BIO tagging)
# ─────────────────────────────────────────────
SLOT_TYPES = [
    "PRODUCT",
    "ORDER_ID",
    "COLOR",
    "SIZE",
    "QUANTITY",
    "DELIVERY_DATE",
    "PAYMENT_METHOD",
]

# Build BIO tag vocabulary: O + B-/I- for each slot
BIO_TAGS = ["O"]
for slot in SLOT_TYPES:
    BIO_TAGS.append(f"B-{slot}")
    BIO_TAGS.append(f"I-{slot}")
BIO_TAG_TO_ID = {tag: i for i, tag in enumerate(BIO_TAGS)}
ID_TO_BIO_TAG = {i: tag for tag, i in BIO_TAG_TO_ID.items()}

INTENT_TO_ID = {label: i for i, label in enumerate(INTENT_LABELS)}
ID_TO_INTENT = {i: label for label, i in INTENT_TO_ID.items()}

# ─────────────────────────────────────────────
# Code-Switching Level Bins
# ─────────────────────────────────────────────
CS_LEVELS = {
    "low":       (0.0, 0.25),   # 0–25% English tokens
    "medium":    (0.25, 0.50),  # 25–50%
    "high":      (0.50, 0.75),  # 50–75%
    "very_high": (0.75, 1.01),  # 75–100%
}

# ─────────────────────────────────────────────
# DAPT / TAPT Hyperparameters (MLM)
# ─────────────────────────────────────────────
MLM_MAX_SEQ_LENGTH = 128
MLM_MASKING_PROB = 0.15
MLM_BATCH_SIZE = 32
MLM_LEARNING_RATE = 5e-5
MLM_EPOCHS = 3
MLM_WEIGHT_DECAY = 0.01
MLM_GRADIENT_CLIP = 1.0

# ─────────────────────────────────────────────
# Supervised Fine-Tuning Hyperparameters
# ─────────────────────────────────────────────
FT_MAX_SEQ_LENGTH = 128
FT_BATCH_SIZE = 16
FT_LEARNING_RATE = 2e-5
FT_EPOCHS = 5
FT_WEIGHT_DECAY = 0.01
FT_EARLY_STOPPING_PATIENCE = 2

# ─────────────────────────────────────────────
# PEFT — LoRA
# ─────────────────────────────────────────────
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["query", "key", "value", "dense"]  # all attention projections + FFN

# ─────────────────────────────────────────────
# PEFT — BitFit
# Only bias terms + task heads are trainable
# ─────────────────────────────────────────────
BITFIT_TRAINABLE = "bias"

# ─────────────────────────────────────────────
# PEFT Training Hyperparameters
# (PEFT needs higher LR and more epochs than full FT)
# ─────────────────────────────────────────────
PEFT_LEARNING_RATE = 3e-4   # standard for LoRA (vs 2e-5 for full FT)
PEFT_EPOCHS = 10            # more epochs since fewer params converge slower
PEFT_EARLY_STOPPING_PATIENCE = 3  # more patience for PEFT

# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────
SPLIT_SEED = 42
TRAINING_SEEDS = [13, 21, 42, 87, 100, 7, 33, 56, 71, 99]

# Data split ratios
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# ─────────────────────────────────────────────
# Joint Loss Weights (λ₁, λ₂, λ₃)
# ─────────────────────────────────────────────
LAMBDA_INTENT = 1.0
LAMBDA_SLOT = 1.0
LAMBDA_CS = 0.1  # code-switching consistency term

# ─────────────────────────────────────────────
# Warmup
# ─────────────────────────────────────────────
WARMUP_RATIO = 0.1

# ─────────────────────────────────────────────
# Model Variants
# ─────────────────────────────────────────────
MODEL_VARIANTS = [
    "mbert_ft",           # mBERT baseline fine-tuning
    "mbert_dapt_tapt",    # mBERT + DAPT + TAPT → fine-tune
    "mbert_peft",         # mBERT + DAPT + TAPT + LoRA + BitFit
    "xlmr_ft",            # XLM-R baseline fine-tuning
    "mt5_ft",             # mT5 baseline fine-tuning
]
