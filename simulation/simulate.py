"""
Interactive Model Simulation Server.

Loads a trained JointNLU checkpoint and serves an interactive web UI
for real-time intent classification and slot extraction on Taglish
e-commerce queries.

Usage:
    python simulate.py                          # uses mbert_ft seed_42 by default
    python simulate.py --variant mbert_peft     # use PEFT variant
    python simulate.py --variant mbert_dapt_tapt --seed 13
"""

import os
import sys
import json
import argparse
import torch
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string
from transformers import AutoTokenizer

# Add training dir to path so we can import the src.* package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))

from src.config import (
    MBERT_MODEL_NAME, XLMR_MODEL_NAME, MT5_MODEL_NAME,
    CHECKPOINTS_DIR, PROCESSED_DIR,
    INTENT_LABELS, ID_TO_INTENT, ID_TO_BIO_TAG, BIO_TAGS,
    FT_MAX_SEQ_LENGTH,
)
from src.model import JointNLUModel

# ─────────────────────────────────────────────
# Model Loading
# ─────────────────────────────────────────────

def get_model_name_for_variant(variant: str) -> str:
    """Return the HuggingFace model identifier for a variant."""
    if "xlmr" in variant:
        return XLMR_MODEL_NAME
    elif "mt5" in variant:
        return MT5_MODEL_NAME
    else:
        return MBERT_MODEL_NAME


def load_model(variant: str, seed: int):
    """Load a trained JointNLU model from checkpoint."""
    model_name = get_model_name_for_variant(variant)
    checkpoint_path = CHECKPOINTS_DIR / variant / f"seed_{seed}" / "best_model.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            f"Available variants: {[d.name for d in CHECKPOINTS_DIR.iterdir() if d.is_dir()]}"
        )

    print(f"Loading model: {variant} (seed={seed})")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Base model: {model_name}")

    # Build model with fresh weights
    model = JointNLUModel(model_name=model_name)

    # Load trained state dict
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}")
    print(f"  Ready for inference [OK]")

    return model, tokenizer


def run_inference(model, tokenizer, text: str, max_length: int = FT_MAX_SEQ_LENGTH):
    """
    Run inference on a raw text string.

    Returns:
        dict with intent, confidence, slots, and token details.
    """
    # Tokenize (treat as a single sentence)
    tokens = text.split()
    encoding = tokenizer(
        tokens,
        is_split_into_words=True,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    word_ids = encoding.word_ids(batch_index=0)

    with torch.no_grad():
        outputs = model(
            input_ids=encoding["input_ids"],
            attention_mask=encoding["attention_mask"],
            token_type_ids=encoding.get("token_type_ids", None),
        )

    # Intent prediction
    intent_logits = outputs["intent_logits"][0]
    intent_probs = torch.softmax(intent_logits, dim=-1)
    intent_id = torch.argmax(intent_probs).item()
    intent_label = ID_TO_INTENT[intent_id]
    intent_confidence = intent_probs[intent_id].item()

    # All intent probabilities
    intent_breakdown = {
        ID_TO_INTENT[i]: round(intent_probs[i].item(), 4)
        for i in range(len(INTENT_LABELS))
    }

    # Slot predictions (per-token)
    slot_logits = outputs["slot_logits"][0]
    slot_preds = torch.argmax(slot_logits, dim=-1).tolist()

    # Map back to original words
    token_details = []
    slot_entities = []
    current_entity = None

    prev_word_id = None
    for idx, word_id in enumerate(word_ids):
        if word_id is None:
            prev_word_id = word_id
            continue
        if word_id == prev_word_id:
            continue  # skip subword continuations

        tag = ID_TO_BIO_TAG.get(slot_preds[idx], "O")
        word = tokens[word_id] if word_id < len(tokens) else "[UNK]"

        token_details.append({
            "token": word,
            "tag": tag,
            "word_id": word_id,
        })

        prev_word_id = word_id

        # Entity extraction
        if tag.startswith("B-"):
            if current_entity:
                slot_entities.append(current_entity)
            current_entity = {
                "type": tag[2:],
                "value": word,
                "start_word": word_id,
            }
        elif tag.startswith("I-") and current_entity and tag[2:] == current_entity["type"]:
            current_entity["value"] += " " + word
        else:
            if current_entity:
                slot_entities.append(current_entity)
                current_entity = None

    if current_entity:
        slot_entities.append(current_entity)

    return {
        "text": text,
        "intent": intent_label,
        "intent_confidence": round(intent_confidence, 4),
        "intent_breakdown": intent_breakdown,
        "tokens": token_details,
        "entities": slot_entities,
    }


# ─────────────────────────────────────────────
# Sample Queries
# ─────────────────────────────────────────────

SAMPLE_QUERIES = [
    "Nasaan na yung order ko? Ang tagal na eh",
    "Pwede po bang i-cancel yung order ko na blue na shirt?",
    "Gusto ko po mag-refund kasi mali yung size na dumating",
    "Magkano po yung red na headphones? Available pa ba?",
    "Hi, pwede po bang palitan yung order ko from medium to large?",
    "Kelan po darating yung delivery ko? Order ID 12345",
    "May warranty po ba to? Need ko po ng 2 pcs",
    "Paki-cancel na lang po yung order for the black shoes",
    "I want to return this item kasi defective yung natanggap ko",
    "How much po yung blue variant? Tatlo po sana kukunin ko",
    "Pa-track naman po ng parcel ko, ang tagal na di pa nadeliver",
    "Available pa po ba yung Galaxy S24? Magkano po?",
]


# ─────────────────────────────────────────────
# HTML Template
# ─────────────────────────────────────────────

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Taglish NLU — Model Simulation</title>
    <meta name="description" content="Interactive simulation of the Joint Intent Classification and Slot Extraction model for Taglish e-commerce queries.">
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #0a0e1a;
            --bg-secondary: #111827;
            --bg-card: #1a1f35;
            --bg-card-hover: #222842;
            --bg-input: #0d1220;
            --border: rgba(99, 102, 241, 0.15);
            --border-focus: rgba(99, 102, 241, 0.5);
            --text-primary: #f1f5f9;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --accent-1: #818cf8;
            --accent-2: #6366f1;
            --accent-3: #4f46e5;
            --gradient-1: linear-gradient(135deg, #6366f1, #8b5cf6, #a78bfa);
            --gradient-2: linear-gradient(135deg, #818cf8 0%, #6366f1 50%, #4f46e5 100%);
            --gradient-glow: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(139,92,246,0.08));
            --shadow-xl: 0 25px 50px -12px rgba(0,0,0,0.5);
            --shadow-glow: 0 0 40px rgba(99,102,241,0.15);
            --radius: 16px;
            --radius-sm: 10px;
            --radius-xs: 6px;

            /* Intent colors */
            --intent-delivery: #3b82f6;
            --intent-refund: #ef4444;
            --intent-product: #10b981;
            --intent-cancel: #f59e0b;
            --intent-modify: #8b5cf6;
            --intent-replace: #ec4899;

            /* Slot colors */
            --slot-product: #3b82f6;
            --slot-order: #f59e0b;
            --slot-color: #ec4899;
            --slot-size: #8b5cf6;
            --slot-quantity: #10b981;
            --slot-date: #06b6d4;
            --slot-payment: #f97316;
        }

        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            overflow-x: hidden;
        }

        /* Ambient background */
        body::before {
            content: '';
            position: fixed;
            top: -50%;
            left: -50%;
            width: 200%;
            height: 200%;
            background: radial-gradient(ellipse at 30% 20%, rgba(99,102,241,0.08) 0%, transparent 50%),
                        radial-gradient(ellipse at 70% 80%, rgba(139,92,246,0.06) 0%, transparent 50%),
                        radial-gradient(ellipse at 50% 50%, rgba(79,70,229,0.04) 0%, transparent 70%);
            z-index: 0;
            pointer-events: none;
            animation: ambientDrift 20s ease-in-out infinite;
        }

        @keyframes ambientDrift {
            0%, 100% { transform: translate(0, 0) rotate(0deg); }
            33% { transform: translate(2%, -1%) rotate(1deg); }
            66% { transform: translate(-1%, 2%) rotate(-1deg); }
        }

        .container {
            position: relative;
            z-index: 1;
            max-width: 1200px;
            margin: 0 auto;
            padding: 40px 24px;
        }

        /* Header */
        .header {
            text-align: center;
            margin-bottom: 48px;
        }

        .header-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 6px 16px;
            border-radius: 999px;
            background: var(--gradient-glow);
            border: 1px solid var(--border);
            font-size: 13px;
            font-weight: 500;
            color: var(--accent-1);
            margin-bottom: 20px;
            backdrop-filter: blur(12px);
        }

        .header-badge .dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #22c55e;
            animation: pulse 2s ease-in-out infinite;
        }

        @keyframes pulse {
            0%, 100% { opacity: 1; box-shadow: 0 0 0 0 rgba(34,197,94,0.4); }
            50% { opacity: 0.8; box-shadow: 0 0 0 6px rgba(34,197,94,0); }
        }

        h1 {
            font-size: 42px;
            font-weight: 800;
            background: var(--gradient-1);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            letter-spacing: -1px;
            line-height: 1.1;
            margin-bottom: 12px;
        }

        .subtitle {
            font-size: 17px;
            color: var(--text-secondary);
            font-weight: 400;
            line-height: 1.5;
        }

        .model-info {
            display: flex;
            justify-content: center;
            gap: 24px;
            margin-top: 20px;
            flex-wrap: wrap;
        }

        .model-info-item {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 13px;
            color: var(--text-muted);
        }

        .model-info-item .label { font-weight: 500; color: var(--text-secondary); }
        .model-info-item .value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            padding: 2px 8px;
            background: rgba(99,102,241,0.1);
            border-radius: 4px;
            color: var(--accent-1);
        }

        /* Input Area */
        .input-section {
            background: var(--bg-card);
            border-radius: var(--radius);
            border: 1px solid var(--border);
            padding: 32px;
            margin-bottom: 32px;
            box-shadow: var(--shadow-glow);
            transition: border-color 0.3s;
        }

        .input-section:focus-within {
            border-color: var(--border-focus);
        }

        .input-label {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 14px;
            font-weight: 600;
            color: var(--text-secondary);
            margin-bottom: 14px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .input-wrapper {
            display: flex;
            gap: 12px;
            align-items: stretch;
        }

        #queryInput {
            flex: 1;
            background: var(--bg-input);
            border: 1px solid var(--border);
            border-radius: var(--radius-sm);
            padding: 16px 20px;
            font-size: 16px;
            font-family: 'Inter', sans-serif;
            color: var(--text-primary);
            outline: none;
            transition: all 0.3s;
        }

        #queryInput:focus {
            border-color: var(--accent-2);
            box-shadow: 0 0 0 3px rgba(99,102,241,0.15);
        }

        #queryInput::placeholder { color: var(--text-muted); }

        .btn-primary {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 16px 28px;
            background: var(--gradient-2);
            border: none;
            border-radius: var(--radius-sm);
            color: white;
            font-size: 15px;
            font-weight: 600;
            font-family: 'Inter', sans-serif;
            cursor: pointer;
            transition: all 0.3s;
            white-space: nowrap;
        }

        .btn-primary:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 25px rgba(99,102,241,0.35);
        }

        .btn-primary:active { transform: translateY(0); }

        .btn-primary:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }

        .btn-primary .spinner {
            width: 18px;
            height: 18px;
            border: 2px solid rgba(255,255,255,0.3);
            border-top-color: white;
            border-radius: 50%;
            animation: spin 0.6s linear infinite;
            display: none;
        }

        .btn-primary.loading .spinner { display: block; }
        .btn-primary.loading .btn-text { display: none; }

        @keyframes spin { to { transform: rotate(360deg); } }

        /* Sample queries */
        .samples-section {
            margin-top: 16px;
        }

        .samples-label {
            font-size: 12px;
            font-weight: 500;
            color: var(--text-muted);
            margin-bottom: 10px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .samples-grid {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }

        .sample-chip {
            padding: 6px 14px;
            background: rgba(99,102,241,0.06);
            border: 1px solid rgba(99,102,241,0.12);
            border-radius: 999px;
            font-size: 13px;
            color: var(--text-secondary);
            cursor: pointer;
            transition: all 0.2s;
            white-space: nowrap;
            max-width: 300px;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .sample-chip:hover {
            background: rgba(99,102,241,0.12);
            border-color: rgba(99,102,241,0.25);
            color: var(--text-primary);
            transform: translateY(-1px);
        }

        /* Results */
        .results-container {
            display: none;
            animation: fadeUp 0.5s ease-out;
        }

        .results-container.visible { display: block; }

        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(16px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .results-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
            margin-bottom: 24px;
        }

        @media (max-width: 768px) {
            .results-grid { grid-template-columns: 1fr; }
            h1 { font-size: 30px; }
        }

        .result-card {
            background: var(--bg-card);
            border-radius: var(--radius);
            border: 1px solid var(--border);
            padding: 28px;
            transition: all 0.3s;
        }

        .result-card:hover {
            border-color: rgba(99,102,241,0.25);
            box-shadow: var(--shadow-glow);
        }

        .result-card.full-width {
            grid-column: 1 / -1;
        }

        .card-header {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 20px;
        }

        .card-icon {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 18px;
        }

        .card-title {
            font-size: 14px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: var(--text-secondary);
        }

        /* Intent Result */
        .intent-result {
            display: flex;
            align-items: center;
            gap: 16px;
            margin-bottom: 20px;
        }

        .intent-badge {
            padding: 10px 20px;
            border-radius: var(--radius-sm);
            font-size: 16px;
            font-weight: 700;
            font-family: 'JetBrains Mono', monospace;
            letter-spacing: 0.5px;
        }

        .confidence-ring {
            width: 60px;
            height: 60px;
            position: relative;
        }

        .confidence-ring svg { width: 100%; height: 100%; transform: rotate(-90deg); }

        .confidence-ring .bg { stroke: rgba(255,255,255,0.06); fill: none; stroke-width: 4; }
        .confidence-ring .fg { fill: none; stroke-width: 4; stroke-linecap: round; transition: stroke-dashoffset 1s ease-out; }

        .confidence-ring .label {
            position: absolute;
            inset: 0;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 14px;
            font-weight: 700;
            font-family: 'JetBrains Mono', monospace;
        }

        /* Probability bars */
        .prob-bars { display: flex; flex-direction: column; gap: 10px; }

        .prob-row {
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .prob-label {
            width: 160px;
            font-size: 12px;
            font-family: 'JetBrains Mono', monospace;
            color: var(--text-secondary);
            white-space: nowrap;
            text-align: right;
        }

        .prob-bar-container {
            flex: 1;
            height: 8px;
            background: rgba(255,255,255,0.04);
            border-radius: 999px;
            overflow: hidden;
        }

        .prob-bar {
            height: 100%;
            border-radius: 999px;
            transition: width 0.8s cubic-bezier(0.4, 0, 0.2, 1);
            min-width: 2px;
        }

        .prob-value {
            width: 55px;
            font-size: 12px;
            font-family: 'JetBrains Mono', monospace;
            color: var(--text-muted);
            text-align: right;
        }

        .prob-row.active .prob-label { color: var(--text-primary); font-weight: 600; }
        .prob-row.active .prob-value { color: var(--accent-1); font-weight: 600; }

        /* Entity Tags */
        .entities-container {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }

        .entity-tag {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 8px 16px;
            border-radius: var(--radius-xs);
            font-size: 14px;
            font-weight: 500;
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.08);
        }

        .entity-type {
            font-size: 10px;
            font-weight: 700;
            padding: 2px 6px;
            border-radius: 4px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .no-entities {
            color: var(--text-muted);
            font-style: italic;
            font-size: 14px;
        }

        /* Token sequence */
        .token-sequence {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            padding: 20px;
            background: rgba(0,0,0,0.2);
            border-radius: var(--radius-sm);
            border: 1px solid rgba(255,255,255,0.04);
        }

        .token-chip {
            display: inline-flex;
            flex-direction: column;
            align-items: center;
            gap: 4px;
            padding: 8px 12px;
            border-radius: var(--radius-xs);
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.06);
            transition: all 0.2s;
        }

        .token-chip:hover {
            background: rgba(255,255,255,0.08);
            transform: translateY(-2px);
        }

        .token-chip.tagged {
            border-color: rgba(99,102,241,0.3);
        }

        .token-word {
            font-size: 14px;
            font-weight: 500;
            color: var(--text-primary);
        }

        .token-tag {
            font-size: 10px;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 600;
            padding: 1px 6px;
            border-radius: 3px;
        }

        .tag-O { color: var(--text-muted); }

        /* Intent colors */
        .intent-DELIVERY_STATUS { background: rgba(59,130,246,0.15); color: var(--intent-delivery); border-color: rgba(59,130,246,0.3); }
        .intent-REFUND_REQUEST { background: rgba(239,68,68,0.15); color: var(--intent-refund); border-color: rgba(239,68,68,0.3); }
        .intent-PRODUCT_INQUIRY { background: rgba(16,185,129,0.15); color: var(--intent-product); border-color: rgba(16,185,129,0.3); }
        .intent-CANCEL_ORDER { background: rgba(245,158,11,0.15); color: var(--intent-cancel); border-color: rgba(245,158,11,0.3); }
        .intent-ORDER_MODIFICATION { background: rgba(139,92,246,0.15); color: var(--intent-modify); border-color: rgba(139,92,246,0.3); }
        .intent-REPLACEMENT_REQUEST { background: rgba(236,72,153,0.15); color: var(--intent-replace); border-color: rgba(236,72,153,0.3); }

        /* Slot tag colors */
        .slot-PRODUCT { background: rgba(59,130,246,0.2); color: #60a5fa; }
        .slot-ORDER_ID { background: rgba(245,158,11,0.2); color: #fbbf24; }
        .slot-COLOR { background: rgba(236,72,153,0.2); color: #f472b6; }
        .slot-SIZE { background: rgba(139,92,246,0.2); color: #a78bfa; }
        .slot-QUANTITY { background: rgba(16,185,129,0.2); color: #34d399; }
        .slot-DELIVERY_DATE { background: rgba(6,182,212,0.2); color: #22d3ee; }
        .slot-PAYMENT_METHOD { background: rgba(249,115,22,0.2); color: #fb923c; }

        .entity-PRODUCT .entity-type { background: rgba(59,130,246,0.25); color: #60a5fa; }
        .entity-ORDER_ID .entity-type { background: rgba(245,158,11,0.25); color: #fbbf24; }
        .entity-COLOR .entity-type { background: rgba(236,72,153,0.25); color: #f472b6; }
        .entity-SIZE .entity-type { background: rgba(139,92,246,0.25); color: #a78bfa; }
        .entity-QUANTITY .entity-type { background: rgba(16,185,129,0.25); color: #34d399; }
        .entity-DELIVERY_DATE .entity-type { background: rgba(6,182,212,0.25); color: #22d3ee; }
        .entity-PAYMENT_METHOD .entity-type { background: rgba(249,115,22,0.25); color: #fb923c; }

        /* Footer */
        .footer {
            text-align: center;
            margin-top: 48px;
            padding: 24px;
            color: var(--text-muted);
            font-size: 13px;
        }

        .footer a { color: var(--accent-1); text-decoration: none; }
    </style>
</head>
<body>
    <div class="container">
        <!-- Header -->
        <header class="header">
            <div class="header-badge">
                <span class="dot"></span>
                Model Loaded
            </div>
            <h1>Taglish NLU Simulation</h1>
            <p class="subtitle">Joint Intent Classification & Slot Extraction for code-switched Filipino-English e-commerce queries</p>
            <div class="model-info">
                <div class="model-info-item">
                    <span class="label">Variant</span>
                    <span class="value" id="variantInfo">{{ variant }}</span>
                </div>
                <div class="model-info-item">
                    <span class="label">Seed</span>
                    <span class="value" id="seedInfo">{{ seed }}</span>
                </div>
                <div class="model-info-item">
                    <span class="label">Intents</span>
                    <span class="value">{{ num_intents }}</span>
                </div>
                <div class="model-info-item">
                    <span class="label">Slot Types</span>
                    <span class="value">{{ num_slots }}</span>
                </div>
            </div>
        </header>

        <!-- Input -->
        <section class="input-section" id="inputSection">
            <div class="input-label">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
                Enter a Taglish query
            </div>
            <div class="input-wrapper">
                <input type="text" id="queryInput" placeholder="e.g., Nasaan na yung order ko? Ang tagal na eh..." autocomplete="off">
                <button class="btn-primary" id="runBtn" onclick="runSimulation()">
                    <span class="btn-text">⚡ Analyze</span>
                    <span class="spinner"></span>
                </button>
            </div>
            <div class="samples-section">
                <div class="samples-label">Try a sample query</div>
                <div class="samples-grid" id="samplesGrid"></div>
            </div>
        </section>

        <!-- Results -->
        <div class="results-container" id="resultsContainer">
            <div class="results-grid">
                <!-- Intent Card -->
                <div class="result-card">
                    <div class="card-header">
                        <div class="card-icon" style="background: rgba(99,102,241,0.15);">🎯</div>
                        <span class="card-title">Predicted Intent</span>
                    </div>
                    <div class="intent-result">
                        <div class="intent-badge" id="intentBadge">—</div>
                        <div class="confidence-ring" id="confidenceRing">
                            <svg viewBox="0 0 40 40">
                                <circle class="bg" cx="20" cy="20" r="17"/>
                                <circle class="fg" id="confArc" cx="20" cy="20" r="17"
                                    stroke-dasharray="106.8" stroke-dashoffset="106.8"/>
                            </svg>
                            <span class="label" id="confLabel">—</span>
                        </div>
                    </div>
                    <div class="prob-bars" id="probBars"></div>
                </div>

                <!-- Entities Card -->
                <div class="result-card">
                    <div class="card-header">
                        <div class="card-icon" style="background: rgba(16,185,129,0.15);">🏷️</div>
                        <span class="card-title">Extracted Entities</span>
                    </div>
                    <div class="entities-container" id="entitiesContainer">
                        <span class="no-entities">No entities detected</span>
                    </div>
                </div>

                <!-- Token Sequence Card -->
                <div class="result-card full-width">
                    <div class="card-header">
                        <div class="card-icon" style="background: rgba(245,158,11,0.15);">🔤</div>
                        <span class="card-title">Token-Level BIO Tags</span>
                    </div>
                    <div class="token-sequence" id="tokenSequence">
                        <span class="no-entities">Run analysis to see token tags</span>
                    </div>
                </div>
            </div>
        </div>

        <footer class="footer">
            Taglish NLU Model Simulation &mdash; Joint Intent + Slot Extraction &mdash; Thesis Project
        </footer>
    </div>

    <script>
        const INTENT_COLORS = {
            'DELIVERY_STATUS': '#3b82f6',
            'REFUND_REQUEST': '#ef4444',
            'PRODUCT_INQUIRY': '#10b981',
            'CANCEL_ORDER': '#f59e0b',
            'ORDER_MODIFICATION': '#8b5cf6',
            'REPLACEMENT_REQUEST': '#ec4899',
        };

        const SAMPLES = {{ samples | tojson }};

        // Populate sample chips
        const samplesGrid = document.getElementById('samplesGrid');
        SAMPLES.forEach(q => {
            const chip = document.createElement('div');
            chip.className = 'sample-chip';
            chip.textContent = q;
            chip.title = q;
            chip.onclick = () => {
                document.getElementById('queryInput').value = q;
                runSimulation();
            };
            samplesGrid.appendChild(chip);
        });

        // Enter key
        document.getElementById('queryInput').addEventListener('keydown', e => {
            if (e.key === 'Enter') runSimulation();
        });

        async function runSimulation() {
            const input = document.getElementById('queryInput').value.trim();
            if (!input) return;

            const btn = document.getElementById('runBtn');
            btn.classList.add('loading');
            btn.disabled = true;

            try {
                const resp = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text: input }),
                });
                const data = await resp.json();
                if (data.error) {
                    alert('Error: ' + data.error);
                    return;
                }
                renderResults(data);
            } catch (err) {
                alert('Error: ' + err.message);
            } finally {
                btn.classList.remove('loading');
                btn.disabled = false;
            }
        }

        function renderResults(data) {
            const container = document.getElementById('resultsContainer');
            container.classList.add('visible');

            // Intent badge
            const badge = document.getElementById('intentBadge');
            badge.textContent = data.intent;
            badge.className = 'intent-badge intent-' + data.intent;

            // Confidence ring
            const conf = data.intent_confidence;
            const circumference = 2 * Math.PI * 17; // ~106.8
            const offset = circumference * (1 - conf);
            const arc = document.getElementById('confArc');
            arc.style.stroke = INTENT_COLORS[data.intent] || '#818cf8';
            arc.style.strokeDashoffset = offset;
            document.getElementById('confLabel').textContent = Math.round(conf * 100) + '%';

            // Probability bars
            const probBars = document.getElementById('probBars');
            probBars.innerHTML = '';
            const sorted = Object.entries(data.intent_breakdown).sort((a, b) => b[1] - a[1]);
            sorted.forEach(([intent, prob]) => {
                const isActive = intent === data.intent;
                const color = INTENT_COLORS[intent] || '#818cf8';
                const pct = (prob * 100).toFixed(1);
                probBars.innerHTML += `
                    <div class="prob-row ${isActive ? 'active' : ''}">
                        <span class="prob-label">${intent}</span>
                        <div class="prob-bar-container">
                            <div class="prob-bar" style="width: ${pct}%; background: ${color};"></div>
                        </div>
                        <span class="prob-value">${pct}%</span>
                    </div>
                `;
            });

            // Entities
            const entitiesContainer = document.getElementById('entitiesContainer');
            if (data.entities.length === 0) {
                entitiesContainer.innerHTML = '<span class="no-entities">No named entities detected in this query</span>';
            } else {
                entitiesContainer.innerHTML = data.entities.map(e => `
                    <div class="entity-tag entity-${e.type}">
                        <span class="entity-type">${e.type}</span>
                        <span>${e.value}</span>
                    </div>
                `).join('');
            }

            // Token sequence
            const tokenSeq = document.getElementById('tokenSequence');
            tokenSeq.innerHTML = data.tokens.map(t => {
                const tag = t.tag;
                const isTagged = tag !== 'O';
                const slotType = isTagged ? tag.substring(2) : '';
                const tagClass = isTagged ? `slot-${slotType}` : 'tag-O';
                return `
                    <div class="token-chip ${isTagged ? 'tagged' : ''}">
                        <span class="token-word">${t.token}</span>
                        <span class="token-tag ${tagClass}">${tag}</span>
                    </div>
                `;
            }).join('');

            // Smooth scroll to results
            container.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
    </script>
</body>
</html>"""


# ─────────────────────────────────────────────
# Flask App
# ─────────────────────────────────────────────

app = Flask(__name__)
model = None
tokenizer = None
current_variant = ""
current_seed = 0


@app.route("/")
def index():
    return render_template_string(
        HTML_TEMPLATE,
        variant=current_variant,
        seed=current_seed,
        num_intents=len(INTENT_LABELS),
        num_slots=7,
        samples=SAMPLE_QUERIES,
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        text = data.get("text", "").strip()
        if not text:
            return jsonify({"error": "Empty input"})

        result = run_inference(model, tokenizer, text)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)})


def main():
    global model, tokenizer, current_variant, current_seed

    parser = argparse.ArgumentParser(description="Interactive Taglish NLU Model Simulation")
    parser.add_argument("--variant", default="mbert_ft", choices=[
        "mbert_ft", "mbert_dapt_tapt", "mbert_peft", "xlmr_ft", "mt5_ft",
    ], help="Model variant to load")
    parser.add_argument("--seed", type=int, default=42, help="Training seed")
    parser.add_argument("--port", type=int, default=5000, help="Server port")
    parser.add_argument("--host", default="127.0.0.1", help="Server host")
    args = parser.parse_args()

    current_variant = args.variant
    current_seed = args.seed

    # Load model
    model, tokenizer = load_model(args.variant, args.seed)

    print(f"\nStarting simulation server at http://{args.host}:{args.port}")
    print(f"   Press Ctrl+C to stop\n")

    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
