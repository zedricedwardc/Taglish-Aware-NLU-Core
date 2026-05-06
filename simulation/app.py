
import sys, json, time
import torch
import streamlit as st
from pathlib import Path

# Explicit module path — avoids transformers 5.x lazy-import issues
from transformers.models.auto.tokenization_auto import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
from src.config import (
    MBERT_MODEL_NAME, XLMR_MODEL_NAME, MT5_MODEL_NAME,
    CHECKPOINTS_DIR, PROCESSED_DIR, RESULTS_DIR,
    INTENT_LABELS, ID_TO_INTENT, ID_TO_BIO_TAG,
    FT_MAX_SEQ_LENGTH,
)
from src.model import JointNLUModel
from src.preprocess_data import clean_text, annotate_bio_tags, compute_cs_level

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Taglish NLU — Panel Demo",
    page_icon="🇵🇭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Constants ─────────────────────────────────────────────────────
VARIANT_MODEL = {
    "mbert_ft":        MBERT_MODEL_NAME,
    "mbert_dapt_tapt": MBERT_MODEL_NAME,
    "mbert_peft":      MBERT_MODEL_NAME,
    "xlmr_ft":         XLMR_MODEL_NAME,
    "mt5_ft":          MT5_MODEL_NAME,
}

VARIANT_LABEL = {
    "mbert_ft":        "mBERT Baseline",
    "mbert_dapt_tapt": "mBERT + DAPT/TAPT",
    "mbert_peft":      "mBERT + PEFT (LoRA+BitFit)",
    "xlmr_ft":         "XLM-RoBERTa Baseline",
    "mt5_ft":          "mT5 Baseline",
}

VARIANT_COLORS = {
    "mbert_ft":        "#4C72B0",
    "mbert_dapt_tapt": "#DD8452",
    "mbert_peft":      "#55A868",
    "xlmr_ft":         "#C44E52",
    "mt5_ft":          "#8172B2",
}

INTENT_COLORS = {
    "DELIVERY_STATUS":    "#3b82f6",
    "REFUND_REQUEST":     "#ef4444",
    "PRODUCT_INQUIRY":    "#10b981",
    "CANCEL_ORDER":       "#f59e0b",
    "ORDER_MODIFICATION": "#8b5cf6",
    "REPLACEMENT_REQUEST":"#ec4899",
}

SLOT_COLORS = {
    "PRODUCT":        "#3b82f6",
    "ORDER_ID":       "#f59e0b",
    "COLOR":          "#ec4899",
    "SIZE":           "#8b5cf6",
    "QUANTITY":       "#10b981",
    "DELIVERY_DATE":  "#06b6d4",
    "PAYMENT_METHOD": "#f97316",
}

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background: #0f1117; }
    .block-container { padding-top: 2rem; max-width: 1200px; }

    .hero-title {
        font-size: 2.4rem; font-weight: 800; text-align: center;
        background: linear-gradient(135deg, #818cf8, #6366f1, #a78bfa);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text; margin-bottom: 0.3rem;
    }
    .hero-sub {
        text-align: center; color: #94a3b8; font-size: 1rem;
        margin-bottom: 2rem;
    }

    .intent-badge {
        display: inline-block; padding: 8px 20px; border-radius: 8px;
        font-size: 1.1rem; font-weight: 700; letter-spacing: 0.5px;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: #1e2130; border-radius: 12px; padding: 1.2rem;
        border: 1px solid rgba(99,102,241,0.15); text-align: center;
    }
    .metric-val { font-size: 1.8rem; font-weight: 800; }
    .metric-label { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; }

    .slot-chip {
        display: inline-block; padding: 4px 10px; border-radius: 6px;
        font-size: 0.8rem; font-weight: 600; margin: 3px; cursor: default;
    }
    .token-row { display: flex; flex-wrap: wrap; gap: 6px; margin: 1rem 0; }
    .token-chip {
        display: inline-flex; flex-direction: column; align-items: center;
        padding: 6px 10px; border-radius: 6px;
        background: #1e2130; border: 1px solid #2d3148;
        font-size: 0.85rem; gap: 2px;
    }
    .step-box {
        background: #161824; border-left: 3px solid #6366f1;
        padding: 1rem 1.2rem; border-radius: 0 8px 8px 0;
        margin: 0.5rem 0; font-family: monospace; font-size: 0.85rem;
    }
    .compare-card {
        background: #1a1f35; border-radius: 12px; padding: 1rem;
        border: 1px solid rgba(255,255,255,0.06);
    }
    div[data-testid="stTab"] button { font-size: 0.95rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# CACHED LOADERS
# ══════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_model_cached(variant: str, seed: int):
    """Load and cache a trained model + tokenizer."""
    ckpt = CHECKPOINTS_DIR / variant / f"seed_{seed}" / "best_model.pt"
    if not ckpt.exists():
        return None, None, f"Checkpoint not found: {ckpt}"

    model_name = VARIANT_MODEL[variant]
    try:
        if variant == "mbert_peft":
            from train_peft import apply_lora_bitfit
            model = JointNLUModel(model_name=model_name)
            model = apply_lora_bitfit(model)
        else:
            model = JointNLUModel(model_name=model_name)

        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state, strict=False)
        model.eval()
        # mT5 uses SentencePiece — use_fast=False avoids tiktoken conflict in transformers 5.x
        use_fast = "t5" not in model_name.lower()
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=use_fast)
        return model, tokenizer, None
    except Exception as e:
        return None, None, str(e)


def run_inference(model, tokenizer, text: str):
    """Run model inference and return structured results."""
    cleaned = clean_text(text)
    words   = cleaned.split()

    enc = tokenizer(
        words,
        is_split_into_words=True,
        max_length=FT_MAX_SEQ_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    word_ids = enc.word_ids(batch_index=0)

    with torch.no_grad():
        out = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            token_type_ids=enc.get("token_type_ids", torch.zeros_like(enc["input_ids"])),
        )

    intent_logits = out["intent_logits"][0]
    slot_logits   = out["slot_logits"][0]
    intent_probs  = torch.softmax(intent_logits, dim=-1).numpy()
    intent_pred   = int(torch.argmax(intent_logits))
    slot_preds    = torch.argmax(slot_logits, dim=-1).numpy()

    # Align slot preds to original words
    seen, token_slots = set(), []
    for pos, wid in enumerate(word_ids):
        if wid is None or wid in seen:
            continue
        seen.add(wid)
        if wid < len(words):
            tag = ID_TO_BIO_TAG.get(int(slot_preds[pos]), "O")
            token_slots.append({"word": words[wid], "tag": tag})

    # Extract named entities
    entities, current = [], None
    for ts in token_slots:
        tag = ts["tag"]
        if tag.startswith("B-"):
            if current:
                entities.append(current)
            current = {"type": tag[2:], "value": ts["word"]}
        elif tag.startswith("I-") and current and tag[2:] == current["type"]:
            current["value"] += " " + ts["word"]
        else:
            if current:
                entities.append(current)
                current = None
    if current:
        entities.append(current)

    return {
        "cleaned":        cleaned,
        "words":          words,
        "intent_pred":    intent_pred,
        "intent_label":   ID_TO_INTENT[intent_pred],
        "intent_probs":   intent_probs,
        "token_slots":    token_slots,
        "entities":       entities,
    }


def load_all_results():
    """Load all seed result JSONs into a dict keyed by variant."""
    data = {}
    for f in sorted(RESULTS_DIR.glob("**/seed_*.json")):
        v = f.parent.name
        with open(f) as fp:
            d = json.load(fp)
        data.setdefault(v, []).append(d)
    return data


@st.cache_data(show_spinner=False)
def get_best_results():
    """Return the single best seed result per variant (by combined F1)."""
    all_r = load_all_results()
    best  = {}
    for v, results in all_r.items():
        top = max(
            results,
            key=lambda d: (
                d["test_metrics"].get("intent_macro_f1", 0)
                + d["test_metrics"].get("slot_entity_f1", 0)
            ) / 2,
        )
        best[v] = top
    return best


def best_seed_for(variant: str) -> int:
    """Return the seed number of the best-performing run for a variant."""
    br = get_best_results()
    if variant in br:
        return int(br[variant].get("seed", 42))
    return 42


# ══════════════════════════════════════════════════════════════════
# HERO HEADER
# ══════════════════════════════════════════════════════════════════

st.markdown('<div class="hero-title">NLU Core prototype</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub"></div>',
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs([
    "Pipeline Walkthrough",
    "Model Comparison",
])


# ══════════════════════════════════════════════════════════════════
# TAB 1 — PIPELINE WALKTHROUGH
# ══════════════════════════════════════════════════════════════════

with tab1:
    st.markdown("### Step-by-Step: How the Model Processes One Query")

    pw_col1, pw_col2 = st.columns([2, 1])
    with pw_col1:
        pw_query = st.text_input(
            "Query to trace",
            value="Kelan darating ang order ko? Order no. 1234567890123",
            key="pw_query",
        )
    with pw_col2:
        pw_variant = st.selectbox(
            "Variant", list(VARIANT_LABEL.keys()),
            format_func=lambda v: VARIANT_LABEL[v], index=1, key="pw_variant"
        )
        pw_seed = best_seed_for(pw_variant)
        st.caption(f"🏆 Best seed: **{pw_seed}**")

    if st.button("🔬 Trace Pipeline", type="primary"):
        # ── Step 1: Text Cleaning ─────────────────────────────────
        with st.expander("**Step 1 — Text Cleaning & Normalization**", expanded=True):
            cleaned = clean_text(pw_query)
            cs_ratio, cs_level = compute_cs_level(cleaned)
            c1, c2, c3 = st.columns(3)
            c1.markdown(f"**Raw input:**\n```\n{pw_query}\n```")
            c2.markdown(f"**Cleaned:**\n```\n{cleaned}\n```")
            c3.metric("CS Level", cs_level, f"{cs_ratio:.0%} English tokens")

        # ── Step 2: BIO Annotation ────────────────────────────────
        with st.expander("**Step 2 — Rule-Based BIO Slot Annotation**", expanded=True):
            bio_pairs = annotate_bio_tags(cleaned)
            bio_html  = '<div class="token-row">'
            for word, tag in bio_pairs:
                if tag == "O":
                    bio_html += (
                        f'<div class="token-chip">'
                        f'<span>{word}</span>'
                        f'<span style="color:#475569;font-size:0.7rem;">O</span>'
                        f'</div>'
                    )
                else:
                    slot_type = tag[2:]
                    col = SLOT_COLORS.get(slot_type, "#888")
                    bio_html += (
                        f'<div class="token-chip" style="border-color:{col}66;">'
                        f'<span style="color:{col};font-weight:600;">{word}</span>'
                        f'<span style="background:{col}33;color:{col};'
                        f'font-size:0.65rem;padding:1px 5px;border-radius:4px;">'
                        f'{tag}</span>'
                        f'</div>'
                    )
            bio_html += '</div>'
            st.markdown(bio_html, unsafe_allow_html=True)
            tagged = [(w, t) for w, t in bio_pairs if t != "O"]
            if tagged:
                st.success(f"Found {len(tagged)} slot token(s): " + ", ".join(f"`{w}→{t}`" for w, t in tagged))

        # ── Step 3: Tokenization ──────────────────────────────────
        with st.expander("**Step 3 — Subword Tokenization (mBERT WordPiece)**", expanded=True):
            model_name = VARIANT_MODEL[pw_variant]
            tokenizer  = AutoTokenizer.from_pretrained(model_name)
            words      = cleaned.split()
            enc        = tokenizer(
                words, is_split_into_words=True,
                max_length=FT_MAX_SEQ_LENGTH, padding="max_length",
                truncation=True, return_tensors="pt",
            )
            word_ids = enc.word_ids(batch_index=0)
            subwords = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
            visible  = [t for t in subwords if t not in {"[PAD]", "<pad>"}]

            st.markdown(f"**Original words:** `{words}`")
            st.markdown(f"**Subword tokens:** `{visible}`")

            sw_html = '<div class="token-row">'
            for tok in visible:
                color = "#94a3b8" if tok.startswith("##") else "#e2e8f0"
                sw_html += (
                    f'<div class="token-chip">'
                    f'<span style="color:{color};">{tok}</span>'
                    f'</div>'
                )
            sw_html += '</div>'
            st.markdown(sw_html, unsafe_allow_html=True)
            st.caption(f"Tokens starting with `##` are subword continuations. Padded to max_length={FT_MAX_SEQ_LENGTH}.")

        # ── Step 4–6: Encoder + Heads ─────────────────────────────
        with st.expander("**Steps 4–6 — Encoder → Intent Head → Slot Head**", expanded=True):
            with st.spinner("Loading model checkpoint..."):
                model, tok2, err = load_model_cached(pw_variant, pw_seed)

            if err:
                st.error(f"Model load error: {err}")
            else:
                with torch.no_grad():
                    out = model(
                        input_ids=enc["input_ids"],
                        attention_mask=enc["attention_mask"],
                        token_type_ids=enc.get("token_type_ids", torch.zeros_like(enc["input_ids"])),
                    )

                intent_logits = out["intent_logits"][0]
                slot_logits   = out["slot_logits"][0]
                intent_probs  = torch.softmax(intent_logits, dim=-1).detach().numpy()
                slot_preds    = torch.argmax(slot_logits, dim=-1).detach().numpy()
                intent_pred   = int(torch.argmax(intent_logits))
                intent_lbl    = ID_TO_INTENT[intent_pred]

                s4c1, s4c2 = st.columns(2)
                with s4c1:
                    st.markdown("**Encoder Output (shapes)**")
                    st.markdown(
                        '<div class="step-box">'
                        f'Input  : (1, {FT_MAX_SEQ_LENGTH})<br>'
                        f'H      : (1, {FT_MAX_SEQ_LENGTH}, 768)<br>'
                        f'H[CLS] : (1, 768)  → Intent head<br>'
                        f'H[1:n] : (1, seq, 768) → Slot head'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                with s4c2:
                    st.markdown("**Intent Head Output**")
                    st.markdown(
                        '<div class="step-box">'
                        f'Linear(768→768) → Tanh → Linear(768→6)<br>'
                        f'Logits  : [{", ".join(f"{x:.2f}" for x in intent_logits.detach().numpy())}]<br>'
                        f'→ softmax → predicted: <b>{intent_lbl}</b> ({intent_probs[intent_pred]*100:.1f}%)'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                # Intent prob bars
                st.markdown("**Intent Probability Breakdown**")
                for i, lbl in enumerate(INTENT_LABELS):
                    prob = intent_probs[i]
                    c    = INTENT_COLORS.get(lbl, "#6366f1")
                    cols = st.columns([2, 5, 1])
                    with cols[0]:
                        weight = "700" if i == intent_pred else "400"
                        st.markdown(
                            f'<span style="font-size:0.85rem;font-weight:{weight};color:{c};">{lbl}</span>',
                            unsafe_allow_html=True,
                        )
                    with cols[1]:
                        st.progress(float(prob))
                    with cols[2]:
                        st.caption(f"{prob*100:.1f}%")

                # Slot predictions
                st.markdown("**Slot Head Predictions (per-token)**")
                seen, token_slots = set(), []
                for pos, wid in enumerate(word_ids):
                    if wid is None or wid in seen:
                        continue
                    seen.add(wid)
                    if wid < len(words):
                        tag = ID_TO_BIO_TAG.get(int(slot_preds[pos]), "O")
                        token_slots.append({"word": words[wid], "tag": tag})

                ts_html = '<div class="token-row">'
                for ts in token_slots:
                    tag = ts["tag"]
                    if tag == "O":
                        ts_html += (
                            f'<div class="token-chip">'
                            f'<span>{ts["word"]}</span>'
                            f'<span style="color:#475569;font-size:0.7rem;">O</span>'
                            f'</div>'
                        )
                    else:
                        slot_type = tag[2:]
                        col = SLOT_COLORS.get(slot_type, "#888")
                        ts_html += (
                            f'<div class="token-chip" style="border-color:{col}66;">'
                            f'<span style="color:{col};font-weight:600;">{ts["word"]}</span>'
                            f'<span style="background:{col}33;color:{col};'
                            f'font-size:0.65rem;padding:1px 5px;border-radius:4px;">'
                            f'{tag}</span>'
                            f'</div>'
                        )
                ts_html += '</div>'
                st.markdown(ts_html, unsafe_allow_html=True)

        # ── Step 7: Loss formula ──────────────────────────────────
        with st.expander("**Step 7 — Joint Loss Function (training only)**", expanded=False):
            st.markdown(r"""
            During training, all three terms are combined:

            $$\mathcal{L} = \lambda_1 \cdot \mathcal{L}_{\text{intent}} + \lambda_2 \cdot \mathcal{L}_{\text{slot}} + \lambda_3 \cdot \mathcal{L}_{\text{CS}}$$

            | Term | Formula | Weight |
            |------|---------|--------|
            | Intent loss | Weighted CrossEntropy over 6 classes | λ₁ = 1.0 |
            | Slot loss | CrossEntropy per token (ignore padding) | λ₂ = 1.0 |
            | CS regularization | mean(intent_logits²) | λ₃ = 0.1 |

            Early stopping monitors: **(Intent Macro-F1 + Slot Entity-F1) / 2**
            """)


# ══════════════════════════════════════════════════════════════════
# TAB 2 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════

with tab2:
    st.markdown("### Run the Same Query Across All Variants")
    st.caption("Compare how each model responds to the same Taglish input.")

    cmp_query = st.text_input(
        "Query to compare",
        value="Pwede bang i-cancel ang order ko na blue large headset? COD lang sana",
        key="cmp_query",
    )
    st.caption("Compares all 5 model variants using each model's best-performing seed.")
    # Always compare all 5 variants — fixed, no user selection needed
    cmp_variants = ["mbert_ft", "mbert_dapt_tapt", "mbert_peft", "xlmr_ft", "mt5_ft"]

    run_compare = st.button("⚖️ Compare All", type="primary")

    if run_compare:
        st.markdown(f"**Query:** `{cmp_query}`")
        st.divider()
        # Pre-load all models and collect results
        all_res = {}
        for v in cmp_variants:
            cmp_seed = best_seed_for(v)
            model, tokenizer, err = load_model_cached(v, cmp_seed)
            if err or model is None:
                all_res[v] = {"error": err or "No checkpoint", "seed": cmp_seed}
                continue
            try:
                t0  = time.time()
                res = run_inference(model, tokenizer, cmp_query)
                ms  = (time.time() - t0) * 1000
                all_res[v] = {
                    "error":        None,
                    "seed":         cmp_seed,
                    "intent_label": res["intent_label"],
                    "intent_pred":  res["intent_pred"],
                    "intent_probs": [float(p) for p in res["intent_probs"]],
                    "entities":     res["entities"],
                    "ms":           ms,
                }
            except Exception as ex:
                all_res[v] = {"error": str(ex), "seed": cmp_seed}

        # Render side-by-side
        cols = st.columns(len(cmp_variants))
        for col, v in zip(cols, cmp_variants):
            r     = all_res.get(v, {"error": "Not run", "seed": "?"})
            color = VARIANT_COLORS.get(v, "#888")
            with col:
                st.markdown(
                    f'<div style="border-top:3px solid {color};padding-top:8px;'
                    f'font-weight:700;font-size:0.85rem;color:{color};">'
                    f'{VARIANT_LABEL[v]}</div>'
                    f'<div style="font-size:0.7rem;color:#64748b;margin-bottom:8px;">seed {r.get("seed","?")}</div>',
                    unsafe_allow_html=True,
                )
                if r["error"]:
                    st.error(r["error"])
                    continue

                ilbl = r["intent_label"]
                conf = r["intent_probs"][r["intent_pred"]]
                icol = INTENT_COLORS.get(ilbl, "#6366f1")

                st.markdown(
                    f'<div class="compare-card">'
                    f'<div style="font-size:0.75rem;color:#94a3b8;">INTENT</div>'
                    f'<div style="background:{icol}22;color:{icol};border:1px solid {icol}44;'
                    f'border-radius:6px;padding:6px 12px;font-weight:700;margin:6px 0;">'
                    f'{ilbl}</div>'
                    f'<div style="font-size:0.8rem;color:#64748b;">'
                    f'{conf*100:.1f}% conf · {r["ms"]:.0f}ms</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.markdown("")
                if r["entities"]:
                    st.markdown("**Slots:**")
                    for ent in r["entities"]:
                        sc = SLOT_COLORS.get(ent["type"], "#888")
                        st.markdown(
                            f'<span class="slot-chip" style="background:{sc}22;'
                            f'color:{sc};border:1px solid {sc}44;">'
                            f'[{ent["type"]}] {ent["value"]}</span>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.caption("_No slots_")
                st.divider()
                st.caption("**Intent probs:**")
                for i, lbl in enumerate(INTENT_LABELS):
                    p = r["intent_probs"][i]
                    st.progress(p, text=f"{lbl[:14]} {p*100:.0f}%")

    # ── Performance comparison table ──────────────────────────────
    st.divider()
    st.markdown("#### Benchmark Results — Best Configuration Per Model")

    best_results   = get_best_results()
    VARIANTS_ORDER = ["mbert_ft", "mbert_dapt_tapt", "mbert_peft", "xlmr_ft", "mt5_ft"]

    table_rows = []
    for v in VARIANTS_ORDER:
        if v not in best_results:
            continue
        d   = best_results[v]
        m   = d["test_metrics"]
        table_rows.append({
            "Variant":         VARIANT_LABEL[v],
            "Best Seed":       str(d.get("seed", "?")),
            "Intent Acc":      f"{m.get('intent_accuracy', 0):.3f}",
            "Intent Macro-F1": f"{m.get('intent_macro_f1', 0):.3f}",
            "Slot Entity-F1":  f"{m.get('slot_entity_f1', 0):.3f}",
            "Trainable %":     f"{d.get('pct_trainable', 100.0):.1f}%",
        })

    st.table(table_rows)

# ── Footer ────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Calalo · Hernandez · Quejada — Taglish NLU for E-commerce | "
    "mBERT + DAPT/TAPT + LoRA + BitFit | Dataset: LazadaQA-Taglish-7k"
)
