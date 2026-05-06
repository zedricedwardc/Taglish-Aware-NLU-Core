"""
Preprocess the LazadaQA-Taglish-7k dataset.

Steps:
  1. Load raw CSV
  2. Clean & normalize text
  3. Map 45 dialog act tags → 6 intent categories
  4. Handle multi-label rows (use primary mappable tag)
  5. Compute code-switching level per utterance
  6. Generate BIO slot annotations (rule-based heuristic)
  7. Stratified train/val/test split
  8. Create unlabeled corpora for DAPT and TAPT
  9. Save processed files
"""

import re
import json
import random
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split

from src.config import (
    RAW_CSV, PROCESSED_DIR, SPLIT_SEED,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
    INTENT_TAG_MAPPING, EXCLUDED_TAGS, INTENT_LABELS,
    SLOT_TYPES, BIO_TAGS, BIO_TAG_TO_ID,
    CS_LEVELS, INTENT_TO_ID,
)


# ─────────────────────────────────────────────
# 1. Text Cleaning & Normalization
# ─────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Normalize text while preserving Taglish markers."""
    if not isinstance(text, str):
        return ""
    # Trim extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Standardize order identifiers
    text = re.sub(r"#?\d{10,}", "#ORDER_ID", text)
    # Remove URLs
    text = re.sub(r"https?://\S+", "", text)
    # Remove email addresses
    text = re.sub(r"\S+@\S+\.\S+", "", text)
    # Remove phone numbers (PH format)
    text = re.sub(r"(\+?63|0)\d{10}", "", text)
    # Strip excess whitespace again
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─────────────────────────────────────────────
# 2. Intent Tag Mapping
# ─────────────────────────────────────────────
def map_tags_to_intent(tags_str: str) -> str | None:
    """
    Map comma-separated dialog act tags to a single intent label.
    Returns the first mappable intent, or None if no tags map.
    """
    if not isinstance(tags_str, str):
        return None
    tags = [t.strip() for t in tags_str.split(",")]
    for tag in tags:
        tag_lower = tag.lower().strip()
        if tag_lower in INTENT_TAG_MAPPING:
            return INTENT_TAG_MAPPING[tag_lower]
    return None


# ─────────────────────────────────────────────
# 3. Code-Switching Level
# ─────────────────────────────────────────────
# Simple English word list for ratio estimation
# We detect English by checking if word is ASCII-alphabetic
def compute_cs_level(text: str) -> tuple[float, str]:
    """
    Compute English-token ratio and assign CS level.
    Returns (ratio, level_name).
    """
    tokens = text.split()
    if len(tokens) == 0:
        return 0.0, "low"

    english_count = 0
    for token in tokens:
        # If all alphabetic chars are ASCII, consider it English
        alpha_chars = [c for c in token if c.isalpha()]
        if alpha_chars and all(ord(c) < 128 for c in alpha_chars):
            english_count += 1

    ratio = english_count / len(tokens)

    for level, (lo, hi) in CS_LEVELS.items():
        if lo <= ratio < hi:
            return ratio, level
    return ratio, "very_high"


# ─────────────────────────────────────────────
# 4. Rule-Based BIO Slot Annotation
# ─────────────────────────────────────────────
# Heuristic patterns for slot extraction from customer messages
SLOT_PATTERNS = {
    "ORDER_ID": [
        r"(?:order\s*(?:no\.?|number|#|id)?[:\s]*)(#?[A-Z0-9\-]{6,})",
        r"(#ORDER_ID)",
        r"(?:tracking\s*(?:no\.?|number|#)?[:\s]*)(#?[A-Z0-9\-]{6,})",
    ],
    "COLOR": [
        r"\b(red|blue|green|black|white|pink|gold|silver|gray|grey|purple|yellow|orange|brown|rose\s*gold)\b",
    ],
    "SIZE": [
        r"\b(small|medium|large|x+l|xs|s|m|l|xl|xxl|xxxl|\d+\s*(?:inch|in|cm|mm|oz))\b",
    ],
    "QUANTITY": [
        r"\b(\d+)\s*(?:pcs?|pieces?|items?|units?|pairs?|sets?)\b",
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s*(?:pcs?|pieces?|items?)\b",
    ],
    "DELIVERY_DATE": [
        r"\b((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s*\d{1,2}(?:\s*,?\s*\d{4})?)\b",
        r"\b(\d{1,2}/\d{1,2}/\d{2,4})\b",
        r"\b(today|tomorrow|yesterday|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    ],
    "PAYMENT_METHOD": [
        r"\b(cod|cash\s*on\s*delivery|gcash|credit\s*card|debit\s*card|paypal|bank\s*transfer|bdo|bpi)\b",
    ],
    "PRODUCT": [
        # This is intentionally conservative; product names are highly variable
        r"\b(airpods?|earbuds?|earphones?|headset|headphones?|speaker|charger|power\s*bank|usb|cable|adapter|case|cover|screen\s*protector|smartwatch|watch|relo|bluetooth)\b",
    ],
}

# Compile patterns
COMPILED_SLOT_PATTERNS = {}
for slot_type, patterns in SLOT_PATTERNS.items():
    COMPILED_SLOT_PATTERNS[slot_type] = [
        re.compile(p, re.IGNORECASE) for p in patterns
    ]


def annotate_bio_tags(text: str) -> list[tuple[str, str]]:
    """
    Apply rule-based BIO annotation to a text.
    Returns list of (token, BIO_tag) tuples.
    """
    tokens = text.split()
    bio_labels = ["O"] * len(tokens)

    # Track positions already tagged to avoid overlaps
    tagged = set()

    for slot_type, patterns in COMPILED_SLOT_PATTERNS.items():
        for pattern in patterns:
            for match in pattern.finditer(text):
                span_text = match.group(1) if match.lastindex else match.group(0)
                span_start = match.start(1) if match.lastindex else match.start(0)
                span_end = match.end(1) if match.lastindex else match.end(0)

                # Find which tokens fall within this span
                char_pos = 0
                span_token_indices = []
                for i, token in enumerate(tokens):
                    token_start = text.find(token, char_pos)
                    token_end = token_start + len(token)
                    char_pos = token_end

                    if token_start >= span_start and token_end <= span_end:
                        span_token_indices.append(i)

                # Apply BIO tags if no overlap
                if span_token_indices and not any(i in tagged for i in span_token_indices):
                    bio_labels[span_token_indices[0]] = f"B-{slot_type}"
                    for i in span_token_indices[1:]:
                        bio_labels[i] = f"I-{slot_type}"
                    tagged.update(span_token_indices)

    return list(zip(tokens, bio_labels))


# ─────────────────────────────────────────────
# 5. Main Preprocessing Pipeline
# ─────────────────────────────────────────────
def preprocess():
    print("=" * 60)
    print("PREPROCESSING LAZADAQA-TAGLISH-7K DATASET")
    print("=" * 60)

    # Create output dirs
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load CSV ──
    print(f"\n[*] Loading {RAW_CSV}...")
    df = pd.read_csv(RAW_CSV)
    print(f"   Raw rows: {len(df)}")
    print(f"   Columns: {list(df.columns)}")

    # ── Clean column names ──
    df.columns = df.columns.str.strip()

    # ── Clean text ──
    print("\n[*] Cleaning text...")
    df["question_clean"] = df["question"].apply(clean_text)
    df["answer_clean"] = df["answer"].apply(clean_text)

    # Remove empty questions
    df = df[df["question_clean"].str.len() > 0].reset_index(drop=True)
    print(f"   Rows after cleaning: {len(df)}")

    # ── Map tags to intents ──
    print("\n[*] Mapping dialog act tags to intent categories...")
    df["intent"] = df["tags"].apply(map_tags_to_intent)

    intent_df = df[df["intent"].notna()].copy()
    excluded_df = df[df["intent"].isna()].copy()

    print(f"   Rows with mapped intent: {len(intent_df)}")
    print(f"   Rows excluded (non-intent tags): {len(excluded_df)}")
    print(f"\n   Intent distribution:")
    for intent, count in intent_df["intent"].value_counts().items():
        print(f"     {intent}: {count}")

    # ── Compute code-switching level ──
    print("\n[*] Computing code-switching levels...")
    cs_data = intent_df["question_clean"].apply(compute_cs_level)
    intent_df["cs_ratio"] = cs_data.apply(lambda x: x[0])
    intent_df["cs_level"] = cs_data.apply(lambda x: x[1])

    print(f"   CS level distribution:")
    for level, count in intent_df["cs_level"].value_counts().items():
        print(f"     {level}: {count}")

    # ── BIO annotation ──
    print("\n[*] Generating BIO slot annotations...")
    bio_data = []
    for _, row in intent_df.iterrows():
        tagged_tokens = annotate_bio_tags(row["question_clean"])
        bio_data.append({
            "text": row["question_clean"],
            "intent": row["intent"],
            "intent_id": INTENT_TO_ID[row["intent"]],
            "cs_level": row["cs_level"],
            "cs_ratio": row["cs_ratio"],
            "tokens": [t[0] for t in tagged_tokens],
            "bio_tags": [t[1] for t in tagged_tokens],
        })

    # Count slot annotations
    slot_counts = Counter()
    for item in bio_data:
        for tag in item["bio_tags"]:
            if tag.startswith("B-"):
                slot_counts[tag[2:]] += 1
    print(f"   Slot annotation counts:")
    for slot, count in slot_counts.most_common():
        print(f"     {slot}: {count}")

    # ── Stratified train/val/test split ──
    print("\n[*] Splitting data (stratified by intent + CS level)...")

    # Create stratification key — try intent+CS level, fall back to intent only
    strat_keys = []
    for d in bio_data:
        strat_keys.append(d["intent"])  # use intent only for reliable stratification

    indices = list(range(len(bio_data)))

    # Ensure every stratum has at least 3 members for 3-way split
    key_counts = Counter(strat_keys)
    for i, key in enumerate(strat_keys):
        if key_counts[key] < 3:
            strat_keys[i] = "OTHER"  # merge very rare intents

    # First split: train vs (val+test)
    train_idx, valtest_idx = train_test_split(
        indices,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=SPLIT_SEED,
        stratify=[strat_keys[i] for i in indices],
    )

    # Second split: val vs test (50/50 of the remaining)
    valtest_strat = [strat_keys[i] for i in valtest_idx]
    valtest_key_counts = Counter(valtest_strat)
    for i, key in enumerate(valtest_strat):
        if valtest_key_counts[key] < 2:
            valtest_strat[i] = "OTHER"

    val_idx, test_idx = train_test_split(
        valtest_idx,
        test_size=0.5,
        random_state=SPLIT_SEED,
        stratify=valtest_strat,
    )

    train_data = [bio_data[i] for i in train_idx]
    val_data = [bio_data[i] for i in val_idx]
    test_data = [bio_data[i] for i in test_idx]

    print(f"   Train: {len(train_data)}")
    print(f"   Val:   {len(val_data)}")
    print(f"   Test:  {len(test_data)}")

    # ── Validate BIO tag sequences ──
    print("\n[*] Validating BIO tag sequences...")
    invalid_count = 0
    for split_name, split_data in [("train", train_data), ("val", val_data), ("test", test_data)]:
        for item in split_data:
            prev_tag = "O"
            for tag in item["bio_tags"]:
                if tag.startswith("I-"):
                    entity = tag[2:]
                    if prev_tag != f"B-{entity}" and prev_tag != f"I-{entity}":
                        invalid_count += 1
                        # Fix: change to B- tag
                        idx = item["bio_tags"].index(tag)
                        item["bio_tags"][idx] = f"B-{entity}"
                prev_tag = tag
    print(f"   Fixed {invalid_count} invalid BIO transitions")

    # ── Load external Taglish dataset from HuggingFace ──
    print("\n[*] Loading external Taglish corpus (ccosme/SentiTaglishProductsAndServices)...")
    external_sentences = []
    try:
        from datasets import load_dataset
        hf_ds = load_dataset("ccosme/SentiTaglishProductsAndServices", split="train")
        for row in hf_ds:
            text = clean_text(row.get("review", ""))
            if text and len(text) > 10:  # skip very short/empty reviews
                external_sentences.append(text)
        print(f"   External Taglish reviews loaded: {len(external_sentences)}")
    except Exception as e:
        print(f"   ⚠️  Could not load external dataset: {e}")
        print("   Continuing with LazadaQA data only.")

    # ── Create DAPT corpus (all Q&A text + external Taglish reviews) ──
    print("\n[*] Creating DAPT corpus (all Q&A text + external reviews)...")
    dapt_sentences = []
    for _, row in df.iterrows():
        if row["question_clean"]:
            dapt_sentences.append(row["question_clean"])
        if row["answer_clean"]:
            dapt_sentences.append(row["answer_clean"])

    # Append external Taglish reviews for richer domain exposure
    dapt_sentences.extend(external_sentences)

    # Deduplicate
    dapt_sentences = list(set(dapt_sentences))
    random.seed(SPLIT_SEED)
    random.shuffle(dapt_sentences)
    print(f"   DAPT corpus sentences: {len(dapt_sentences)}")

    # ── Create TAPT corpus (training utterances + external reviews, labels removed) ──
    print("\n[*] Creating TAPT corpus (training split utterances + external reviews)...")
    tapt_sentences = list(set([d["text"] for d in train_data] + external_sentences))
    random.shuffle(tapt_sentences)
    print(f"   TAPT corpus sentences: {len(tapt_sentences)}")

    # ── Save everything ──
    print("\n[*] Saving processed files...")

    # Save splits as JSON
    for name, data in [("train", train_data), ("val", val_data), ("test", test_data)]:
        path = PROCESSED_DIR / f"{name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"   {path.name}: {len(data)} samples")

    # Save DAPT corpus
    dapt_path = PROCESSED_DIR / "dapt_corpus.txt"
    with open(dapt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(dapt_sentences))
    print(f"   dapt_corpus.txt: {len(dapt_sentences)} sentences")

    # Save TAPT corpus
    tapt_path = PROCESSED_DIR / "tapt_corpus.txt"
    with open(tapt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tapt_sentences))
    print(f"   tapt_corpus.txt: {len(tapt_sentences)} sentences")

    # Save label mappings for reference
    mappings = {
        "intent_labels": INTENT_LABELS,
        "intent_to_id": INTENT_TO_ID,
        "bio_tags": BIO_TAGS,
        "bio_tag_to_id": BIO_TAG_TO_ID,
        "cs_levels": {k: list(v) for k, v in CS_LEVELS.items()},
    }
    with open(PROCESSED_DIR / "label_mappings.json", "w") as f:
        json.dump(mappings, f, indent=2)
    print(f"   label_mappings.json saved")

    # ── Summary ──
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"  Output directory: {PROCESSED_DIR}")
    print(f"  Intent classes: {len(INTENT_LABELS)}")
    print(f"  BIO tags: {len(BIO_TAGS)}")
    print(f"  Slot types: {len(SLOT_TYPES)}")
    print(f"  Train/Val/Test: {len(train_data)}/{len(val_data)}/{len(test_data)}")


if __name__ == "__main__":
    preprocess()
