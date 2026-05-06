"""
Thesis Defense — Extended Simulation (Modes 2–4)
=================================================
Mode 1 (Live Web Demo) is already in simulate.py → run:  python simulate.py

This file adds:
  Mode 2 — Pipeline Walkthrough   (console trace of one query end-to-end)
  Mode 3 — Attention Heatmap      (PNG: last-layer self-attention for one query)
         — t-SNE Embeddings       (PNG: [CLS] vectors for the full test set)
  Mode 4 — Training Curves        (PNG: loss/F1 per epoch, all variants, mean±std)
         — Final Test Bar Chart   (PNG: Intent-F1 + Slot-F1 bars with error bars)

Usage:
  python defense_sim.py                  # interactive menu
  python defense_sim.py --mode 2
  python defense_sim.py --mode 3 --variant xlmr_ft --seed 42
  python defense_sim.py --mode 4
  python defense_sim.py --mode 0         # run all (2-4) at once
"""

import os, sys, json, argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
from src.config import (
    MBERT_MODEL_NAME, XLMR_MODEL_NAME, MT5_MODEL_NAME,
    PROCESSED_DIR, CHECKPOINTS_DIR, RESULTS_DIR,
    INTENT_LABELS, BIO_TAGS,
    ID_TO_INTENT, ID_TO_BIO_TAG, BIO_TAG_TO_ID,
    FT_MAX_SEQ_LENGTH,
)
from src.model import JointNLUModel
from src.preprocess_data import clean_text, annotate_bio_tags, compute_cs_level

# ── Constants ──────────────────────────────────────────────────────

VARIANT_MODEL = {
    "mbert_ft":         MBERT_MODEL_NAME,
    "mbert_dapt_tapt":  MBERT_MODEL_NAME,
    "mbert_peft":       MBERT_MODEL_NAME,
    "xlmr_ft":          XLMR_MODEL_NAME,
    "mt5_ft":           MT5_MODEL_NAME,
}

VARIANT_COLORS = {
    "mbert_ft":         "#4C72B0",
    "mbert_dapt_tapt":  "#DD8452",
    "mbert_peft":       "#55A868",
    "xlmr_ft":          "#C44E52",
    "mt5_ft":           "#8172B2",
}

DEMO_QUERIES = [
    "Kelan darating yung order ko? Order no. 1234567890123",
    "Pwede bang i-cancel ang order ko na blue large headset?",
    "Magkano yung airpods? May promo ba ngayon?",
    "Gusto ko i-refund yung 2 pcs na item na natanggap ko kahapon",
    "COD ba yung payment? Kelan ko matatanggap?",
]

OUTPUT_DIR = Path(__file__).parent / "simulation_output"
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════════
# SHARED HELPERS
# ══════════════════════════════════════════════════════════════════

def _load_model(variant: str, seed: int = 42):
    """Load JointNLUModel + tokenizer. Returns (model, tokenizer) or (None, None)."""
    ckpt = CHECKPOINTS_DIR / variant / f"seed_{seed}" / "best_model.pt"
    if not ckpt.exists():
        print(f"  [!] Checkpoint not found: {ckpt}")
        return None, None

    model_name = VARIANT_MODEL[variant]
    print(f"  Loading {variant}/seed_{seed} ...", end=" ", flush=True)

    if variant == "mbert_peft":
        try:
            from train_peft import apply_lora_bitfit
            model = JointNLUModel(model_name=model_name)
            model = apply_lora_bitfit(model)
        except Exception as e:
            print(f"PEFT setup failed: {e}")
            return None, None
    else:
        model = JointNLUModel(model_name=model_name)

    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state, strict=False)
    model.to(DEVICE).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print("ready.")
    return model, tokenizer


def _tokenize(text: str, tokenizer) -> dict:
    """Clean → split → tokenize → return encoding + alignment info."""
    cleaned = clean_text(text)
    words   = cleaned.split()
    enc     = tokenizer(
        words,
        is_split_into_words=True,
        max_length=FT_MAX_SEQ_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    return {
        "encoding":       enc,
        "word_ids":       enc.word_ids(batch_index=0),
        "subword_tokens": tokenizer.convert_ids_to_tokens(enc["input_ids"][0]),
        "words":          words,
        "cleaned":        cleaned,
    }


def _infer(model, enc_dict: dict) -> dict:
    """Run forward pass; return logits + predictions."""
    enc            = enc_dict["encoding"]
    input_ids      = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)
    token_type_ids = enc.get("token_type_ids", torch.zeros_like(input_ids)).to(DEVICE)

    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

    intent_logits = out["intent_logits"][0].cpu()
    slot_logits   = out["slot_logits"][0].cpu()
    intent_probs  = torch.softmax(intent_logits, dim=-1).numpy()
    intent_pred   = int(torch.argmax(intent_logits))
    slot_preds    = torch.argmax(slot_logits, dim=-1).numpy()

    return {
        "intent_pred":   intent_pred,
        "intent_label":  ID_TO_INTENT[intent_pred],
        "intent_probs":  intent_probs,
        "intent_logits": intent_logits.numpy(),
        "slot_preds":    slot_preds,
        "slot_logits":   slot_logits.numpy(),
    }


def _word_slot_pairs(enc_dict, slot_preds):
    """Return [(word, BIO_tag), ...] aligned to original words (skip subwords)."""
    seen, pairs = set(), []
    for pos, wid in enumerate(enc_dict["word_ids"]):
        if wid is None or wid in seen:
            continue
        seen.add(wid)
        if wid < len(enc_dict["words"]):
            word = enc_dict["words"][wid]
            tag  = ID_TO_BIO_TAG.get(int(slot_preds[pos]), "O")
            pairs.append((word, tag))
    return pairs


# ══════════════════════════════════════════════════════════════════
# MODE 2 — PIPELINE WALKTHROUGH
# ══════════════════════════════════════════════════════════════════

def mode_pipeline(query: str, variant: str = "mbert_dapt_tapt", seed: int = 42):
    print("\n" + "═"*64)
    print("  MODE 2 — PIPELINE WALKTHROUGH")
    print("═"*64)
    print(f"  Query  : \"{query}\"")
    print(f"  Model  : {variant}  seed={seed}\n")

    # ── Step 1: Text cleaning ─────────────────────────────────────
    print("  ┌─ STEP 1 │ TEXT CLEANING ─────────────────────────────────")
    cleaned = clean_text(query)
    cs_ratio, cs_level = compute_cs_level(cleaned)
    print(f"  │  Raw    : {query}")
    print(f"  │  Cleaned: {cleaned}")
    print(f"  │  CS ratio: {cs_ratio:.2f}  ({cs_level})")

    # ── Step 2: Rule-based BIO annotation ────────────────────────
    print(f"  ├─ STEP 2 │ RULE-BASED BIO ANNOTATION ──────────────────────")
    bio_pairs = annotate_bio_tags(cleaned)
    for word, tag in bio_pairs:
        indicator = f"  ←  {tag}" if tag != "O" else ""
        print(f"  │    {word:25s}{indicator}")

    # ── Step 3: Subword tokenization ──────────────────────────────
    print(f"  ├─ STEP 3 │ SUBWORD TOKENIZATION ───────────────────────────")
    model_name = VARIANT_MODEL[variant]
    tokenizer  = AutoTokenizer.from_pretrained(model_name)
    enc_dict   = _tokenize(query, tokenizer)
    visible_sw = [t for t in enc_dict["subword_tokens"]
                  if t not in {"[PAD]", "<pad>", "[SEP]", "</s>"}]
    print(f"  │  Words    : {enc_dict['words']}")
    print(f"  │  Subwords : {visible_sw}")
    nonpad_wids = [w for w in enc_dict["word_ids"] if w is not None]
    print(f"  │  word_ids : {nonpad_wids}")
    print(f"  │  Padding  : max_length = {FT_MAX_SEQ_LENGTH}")

    # ── Step 4: Encoder ───────────────────────────────────────────
    print(f"  ├─ STEP 4 │ ENCODER FORWARD PASS ────────────────────────────")
    model, _ = _load_model(variant, seed)
    if model is None:
        print("  │  [checkpoint missing] skipping steps 4-7")
        return

    enc  = enc_dict["encoding"]
    ids  = enc["input_ids"].to(DEVICE)
    mask = enc["attention_mask"].to(DEVICE)
    ttids = enc.get("token_type_ids", torch.zeros_like(ids)).to(DEVICE)

    with torch.no_grad():
        enc_out = model.encoder(input_ids=ids, attention_mask=mask,
                                token_type_ids=ttids)
    H   = enc_out.last_hidden_state
    cls = H[:, 0, :]

    print(f"  │  Input shape       : {tuple(ids.shape)}  (batch=1, seq=128)")
    print(f"  │  Encoder output H  : {tuple(H.shape)}    (batch, seq_len, d={H.shape[-1]})")
    print(f"  │  CLS vector H[0]   : {tuple(cls.shape)}  → intent classification")
    print(f"  │  All tokens H[1:n] : used for slot extraction")
    print(f"  │  CLS mean / std    : {cls.mean().item():.4f} / {cls.std().item():.4f}")

    # ── Step 5: Intent head ───────────────────────────────────────
    print(f"  ├─ STEP 5 │ INTENT HEAD  [CLS → 6 classes] ──────────────────")
    d = H.shape[-1]
    with torch.no_grad():
        cls_d    = model.dropout(cls)
        i_logits = model.intent_classifier(cls_d)
    i_probs = torch.softmax(i_logits, dim=-1)[0].detach().cpu().numpy()
    i_pred  = int(torch.argmax(i_logits))
    print(f"  │  Formula: Linear({d}→{d}) → Tanh → Linear({d}→6)")
    print(f"  │  Logits : {i_logits[0].detach().cpu().numpy().round(3)}")
    print(f"  │  Softmax: {i_probs.round(3)}")
    print(f"  │  ✓ Predicted intent: {ID_TO_INTENT[i_pred]}  ({i_probs[i_pred]*100:.1f}% confidence)")

    # ── Step 6: Slot head ─────────────────────────────────────────
    print(f"  ├─ STEP 6 │ SLOT HEAD  [each token → 15 BIO classes] ─────────")
    with torch.no_grad():
        s_out    = model.dropout(H)
        s_logits = model.slot_classifier(s_out)
    s_preds = torch.argmax(s_logits, dim=-1)[0].detach().cpu().numpy()
    print(f"  │  Formula: Linear({d}→{d}) → Tanh → Linear({d}→15)")
    print(f"  │  Slot logits shape : {tuple(s_logits.shape)}")
    pairs = _word_slot_pairs(enc_dict, s_preds)
    for word, tag in pairs:
        marker = f" ← {tag}" if tag != "O" else ""
        print(f"  │      {word:22s}{marker}")

    # ── Step 7: Joint loss ────────────────────────────────────────
    print(f"  └─ STEP 7 │ JOINT LOSS (training only) ──────────────────────")
    cs_reg = 0.1 * float((i_logits.detach()**2).mean())
    print(f"       L = 1.0 × CrossEntropy(intent) + 1.0 × CrossEntropy(slots) + 0.1 × mean(intent_logits²)")
    print(f"       CS regularization term: {cs_reg:.6f}")
    print(f"       Early-stop metric: (Intent_MacroF1 + Slot_EntityF1) / 2\n")


# ══════════════════════════════════════════════════════════════════
# MODE 3a — ATTENTION HEATMAP
# ══════════════════════════════════════════════════════════════════

def mode_attention(query: str, variant: str = "mbert_dapt_tapt", seed: int = 42):
    print("\n" + "═"*64)
    print("  MODE 3a — SELF-ATTENTION HEATMAP")
    print("═"*64)

    model, tokenizer = _load_model(variant, seed)
    if model is None:
        return

    # Force eager attention so output_attentions=True works (transformers 5.x uses sdpa by default)
    try:
        model.encoder = model.encoder.__class__.from_pretrained(
            VARIANT_MODEL[variant],
            attn_implementation="eager",
        )
        ckpt = CHECKPOINTS_DIR / variant / f"seed_{seed}" / "best_model.pt"
        state = torch.load(ckpt, map_location="cpu")
        # load only encoder weights
        enc_state = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
        if enc_state:
            model.encoder.load_state_dict(enc_state, strict=False)
        model.encoder.to(DEVICE).eval()
    except Exception as e:
        print(f"  [!] Could not reload with eager attention: {e}")

    enc_dict = _tokenize(query, tokenizer)
    enc      = enc_dict["encoding"]
    ids      = enc["input_ids"].to(DEVICE)
    mask     = enc["attention_mask"].to(DEVICE)
    ttids    = enc.get("token_type_ids", torch.zeros_like(ids)).to(DEVICE)

    with torch.no_grad():
        enc_out = model.encoder(
            input_ids=ids,
            attention_mask=mask,
            token_type_ids=ttids,
            output_attentions=True,
        )

    # Last layer: (batch=1, heads, seq, seq) → average over heads
    last_attn = enc_out.attentions[-1][0].mean(dim=0).cpu().numpy()

    # Trim to actual (non-PAD) length
    seq_len   = int(mask.sum().item())
    last_attn = last_attn[:seq_len, :seq_len]
    labels    = enc_dict["subword_tokens"][:seq_len]

    fig_size  = max(8, seq_len * 0.42)
    fig, ax   = plt.subplots(figsize=(fig_size, fig_size * 0.85))

    sns.heatmap(
        last_attn,
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        cmap="Blues",
        linewidths=0.3,
        linecolor="#e5e7eb",
        cbar_kws={"label": "Attention weight", "shrink": 0.8},
        square=True,
    )
    ax.set_title(
        f"Self-Attention — Last Layer (avg over heads)\n"
        f"{variant}  |  seed={seed}\n"
        f"\"{query[:70]}\"",
        fontsize=10, pad=12,
    )
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", rotation=0,  labelsize=8)
    plt.tight_layout()

    out = OUTPUT_DIR / f"attn_{variant}_s{seed}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {out}")


# ══════════════════════════════════════════════════════════════════
# MODE 3b — t-SNE INTENT EMBEDDINGS
# ══════════════════════════════════════════════════════════════════

def mode_embeddings(variant: str = "mbert_dapt_tapt", seed: int = 42):
    print("\n" + "═"*64)
    print("  MODE 3b — t-SNE INTENT EMBEDDINGS")
    print("═"*64)

    from sklearn.manifold import TSNE

    model, tokenizer = _load_model(variant, seed)
    if model is None:
        return

    test_path = PROCESSED_DIR / "test.json"
    with open(test_path, encoding="utf-8") as f:
        test_data = json.load(f)

    print(f"  Extracting [CLS] vectors for {len(test_data)} test samples ...", flush=True)
    cls_vecs, intent_ids, cs_levels = [], [], []
    batch_size = 32

    for start in range(0, len(test_data), batch_size):
        batch  = test_data[start:start + batch_size]
        tokens = [item["tokens"] for item in batch]
        enc    = tokenizer(
            tokens,
            is_split_into_words=True,
            max_length=FT_MAX_SEQ_LENGTH,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        ids      = enc["input_ids"].to(DEVICE)
        mask     = enc["attention_mask"].to(DEVICE)
        ttids    = enc.get("token_type_ids", torch.zeros_like(ids)).to(DEVICE)

        with torch.no_grad():
            out = model.encoder(input_ids=ids, attention_mask=mask, token_type_ids=ttids)
        cls  = out.last_hidden_state[:, 0, :].cpu().numpy()
        cls_vecs.append(cls)
        intent_ids.extend(item["intent_id"] for item in batch)
        cs_levels.extend(item["cs_level"]   for item in batch)
        if start % 128 == 0:
            print(f"    {min(start+batch_size, len(test_data))}/{len(test_data)}", flush=True)

    cls_vecs   = np.vstack(cls_vecs)
    intent_ids = np.array(intent_ids)

    print(f"  Running t-SNE ({cls_vecs.shape}) ...", flush=True)
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    emb  = tsne.fit_transform(cls_vecs)

    # ── Plot 1: coloured by intent label ──────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"[CLS] Embedding Space — {variant}  (seed={seed})", fontsize=13)

    palette = plt.cm.get_cmap("tab10", len(INTENT_LABELS))
    ax = axes[0]
    for i, label in enumerate(INTENT_LABELS):
        m = (intent_ids == i)
        ax.scatter(emb[m, 0], emb[m, 1], label=label, color=palette(i),
                   alpha=0.65, s=18, linewidths=0)
    ax.set_title("By Intent Label")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(fontsize=8, markerscale=2)
    ax.grid(alpha=0.2)

    # ── Plot 2: coloured by code-switching level ───────────────────
    cs_order  = ["low", "medium", "high", "very_high"]
    cs_colors = {"low": "#4ade80", "medium": "#facc15",
                 "high": "#fb923c", "very_high": "#f87171"}
    ax = axes[1]
    for lvl in cs_order:
        m = np.array([c == lvl for c in cs_levels])
        ax.scatter(emb[m, 0], emb[m, 1], label=lvl, color=cs_colors[lvl],
                   alpha=0.65, s=18, linewidths=0)
    ax.set_title("By Code-Switching Level")
    ax.set_xlabel("t-SNE 1")
    ax.legend(fontsize=9, markerscale=2)
    ax.grid(alpha=0.2)

    plt.tight_layout()
    out = OUTPUT_DIR / f"tsne_{variant}_s{seed}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {out}")


# ══════════════════════════════════════════════════════════════════
# MODE 4 — TRAINING CURVES + FINAL BAR CHART
# ══════════════════════════════════════════════════════════════════

def mode_training_curves():
    print("\n" + "═"*64)
    print("  MODE 4 — TRAINING CURVES + TEST PERFORMANCE")
    print("═"*64)

    VARIANTS_ORDER = ["mbert_ft", "mbert_dapt_tapt", "mbert_peft", "xlmr_ft", "mt5_ft"]

    # ── Collect histories per variant ────────────────────────────
    histories  = defaultdict(list)
    test_if1   = defaultdict(list)   # intent macro-F1
    test_sf1   = defaultdict(list)   # slot entity-F1

    for f in sorted(RESULTS_DIR.glob("**/seed_*.json")):
        variant = f.parent.name
        with open(f) as fp:
            d = json.load(fp)
        if "history" in d:
            histories[variant].append(d["history"])
        m = d.get("test_metrics", {})
        test_if1[variant].append(m.get("intent_macro_f1", 0))
        test_sf1[variant].append(m.get("slot_entity_f1",  0))

    # ── Figure 1: Training curves (4 subplots) ────────────────────
    metric_pairs = [
        ("train_loss",      "Train Loss"),
        ("combined_f1",     "Combined F1  (intent+slot)/2"),
        ("intent_macro_f1", "Intent Macro-F1"),
        ("slot_entity_f1",  "Slot Entity-F1"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Training Dynamics — All Variants (mean ± std, 10 seeds)", fontsize=13)

    for ax, (key, title) in zip(axes.flatten(), metric_pairs):
        for variant in VARIANTS_ORDER:
            if variant not in histories:
                continue
            hs  = histories[variant]
            min_len = min(len(h) for h in hs)
            if min_len == 0:
                continue
            vals   = np.array([[ep[key] for ep in h[:min_len]] for h in hs])
            mean   = vals.mean(axis=0)
            std    = vals.std(axis=0)
            epochs = np.arange(1, min_len + 1)
            color  = VARIANT_COLORS.get(variant, "gray")
            ax.plot(epochs, mean, label=variant, color=color, lw=2, marker="o", ms=4)
            ax.fill_between(epochs, mean - std, mean + std, alpha=0.12, color=color)

        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)

    plt.tight_layout()
    out1 = OUTPUT_DIR / "training_curves.png"
    plt.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {out1}")

    # ── Figure 2: Final test bars ─────────────────────────────────
    variants  = [v for v in VARIANTS_ORDER if v in test_if1]
    if1_mean  = [np.mean(test_if1[v]) for v in variants]
    if1_std   = [np.std(test_if1[v])  for v in variants]
    sf1_mean  = [np.mean(test_sf1[v]) for v in variants]
    sf1_std   = [np.std(test_sf1[v])  for v in variants]
    colors    = [VARIANT_COLORS.get(v, "gray") for v in variants]

    x, w = np.arange(len(variants)), 0.55
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Final Test Performance — Mean ± Std (10 seeds)", fontsize=13)

    for ax, means, stds, ylabel in [
        (ax1, if1_mean, if1_std, "Intent Macro-F1"),
        (ax2, sf1_mean, sf1_std, "Slot Entity-F1"),
    ]:
        bars = ax.bar(x, means, width=w, color=colors, edgecolor="black", linewidth=0.7)
        ax.errorbar(x, means, yerr=stds, fmt="none", color="black", capsize=6, lw=1.5)
        ax.set_xticks(x)
        ax.set_xticklabels(variants, rotation=18, ha="right", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        for bar, mean, std in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + std + 0.01,
                f"{mean:.3f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            )

    plt.tight_layout()
    out2 = OUTPUT_DIR / "test_performance.png"
    plt.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {out2}")

    # ── Figure 3: Parameter efficiency (trainable % vs Slot-F1) ──
    fig, ax = plt.subplots(figsize=(8, 5))
    for variant in variants:
        # Get trainable % from any seed result
        f_any = next(RESULTS_DIR.glob(f"{variant}/seed_*.json"))
        with open(f_any) as fp:
            d = json.load(fp)
        pct   = d.get("pct_trainable", 100.0)
        sf1   = np.mean(test_sf1[variant])
        color = VARIANT_COLORS.get(variant, "gray")
        ax.scatter(pct, sf1, color=color, s=120, zorder=3, label=variant)
        ax.annotate(variant, (pct, sf1), textcoords="offset points",
                    xytext=(8, 4), fontsize=8.5, color=color)

    ax.set_xlabel("Trainable Parameters (%)")
    ax.set_ylabel("Slot Entity-F1")
    ax.set_title("Parameter Efficiency vs. Slot F1")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out3 = OUTPUT_DIR / "param_efficiency.png"
    plt.savefig(out3, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {out3}")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Defense Simulation (Modes 2-4)")
    parser.add_argument("--mode", type=int, choices=[0, 2, 3, 4],
                        help="2=Pipeline  3=Attention/tSNE  4=Curves  0=All")
    parser.add_argument("--variant", default="mbert_dapt_tapt",
                        choices=list(VARIANT_MODEL.keys()))
    parser.add_argument("--seed",  type=int, default=42)
    parser.add_argument("--query", default=DEMO_QUERIES[0])
    args = parser.parse_args()

    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║   TAGLISH NLU — THESIS DEFENSE SIMULATION                ║")
    print("║   Mode 1 (Live Web Demo) → python simulate.py             ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print(f"║   Device  : {str(DEVICE):<47} ║")
    print(f"║   Output  : {str(OUTPUT_DIR):<47} ║")
    print("╚══════════════════════════════════════════════════════════╝\n")

    if args.mode is None:
        print("  Available modes:")
        print("    2 — Pipeline Walkthrough  (step-by-step trace of one query)")
        print("    3 — Attention Heatmap + t-SNE Embeddings  (saves PNG)")
        print("    4 — Training Curves + Test Bars + Efficiency Plot (saves PNG)")
        print("    0 — Run ALL (2 + 3 + 4)\n")
        args.mode = int(input("  Enter mode [0/2/3/4]: ").strip())

    if args.mode in (2, 0):
        mode_pipeline(args.query, args.variant, args.seed)

    if args.mode in (3, 0):
        mode_attention(args.query, args.variant, args.seed)
        mode_embeddings(args.variant, args.seed)

    if args.mode in (4, 0):
        mode_training_curves()

    print(f"\n  All outputs → {OUTPUT_DIR}\n")


if __name__ == "__main__":
    main()
