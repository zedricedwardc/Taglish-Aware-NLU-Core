"""
Evaluation and Analysis Script.

Produces:
  1. Per-variant aggregated results (mean ± std across 5 seeds)
  2. Per-class F1 breakdown
  3. Per-code-switching-level analysis
  4. Confusion matrices
  5. Statistical tests (Wilcoxon signed-rank + Holm-Bonferroni)
  6. Computational cost summary
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from itertools import combinations
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, accuracy_score,
)
from seqeval.metrics import f1_score as seq_f1_score, classification_report as seq_classification_report

from src.config import (
    RESULTS_DIR, TRAINING_SEEDS, INTENT_LABELS, ID_TO_INTENT,
    ID_TO_BIO_TAG, CS_LEVELS, MODEL_VARIANTS,
)


def load_all_results():
    """Load results for all variants and seeds."""
    results = defaultdict(list)

    for variant in MODEL_VARIANTS:
        variant_dir = RESULTS_DIR / variant
        if not variant_dir.exists():
            continue

        for seed in TRAINING_SEEDS:
            result_path = variant_dir / f"seed_{seed}.json"
            if result_path.exists():
                with open(result_path) as f:
                    data = json.load(f)
                results[variant].append(data)

    return results


def aggregate_results(results):
    """Compute mean ± std for each metric across seeds."""
    summary = []

    for variant, seed_results in results.items():
        if not seed_results:
            continue

        intent_f1s = [r["test_metrics"]["intent_macro_f1"] for r in seed_results]
        intent_accs = [r["test_metrics"]["intent_accuracy"] for r in seed_results]
        intent_precs = [r["test_metrics"].get("intent_macro_precision", 0) for r in seed_results]
        intent_recalls = [r["test_metrics"].get("intent_macro_recall", 0) for r in seed_results]
        slot_f1s = [r["test_metrics"]["slot_entity_f1"] for r in seed_results]
        slot_precs = [r["test_metrics"].get("slot_entity_precision", 0) for r in seed_results]
        slot_recalls = [r["test_metrics"].get("slot_entity_recall", 0) for r in seed_results]
        slot_token_f1s = [r["test_metrics"].get("slot_token_f1", 0) for r in seed_results]
        times = [r.get("training_time_seconds", 0) for r in seed_results]

        summary.append({
            "Variant": variant,
            "Seeds": len(seed_results),
            "Intent Acc": f"{np.mean(intent_accs):.4f} ± {np.std(intent_accs):.4f}",
            "Intent F1": f"{np.mean(intent_f1s):.4f} ± {np.std(intent_f1s):.4f}",
            "Intent Prec": f"{np.mean(intent_precs):.4f} ± {np.std(intent_precs):.4f}",
            "Intent Recall": f"{np.mean(intent_recalls):.4f} ± {np.std(intent_recalls):.4f}",
            "Slot F1": f"{np.mean(slot_f1s):.4f} ± {np.std(slot_f1s):.4f}",
            "Slot Prec": f"{np.mean(slot_precs):.4f} ± {np.std(slot_precs):.4f}",
            "Slot Recall": f"{np.mean(slot_recalls):.4f} ± {np.std(slot_recalls):.4f}",
            "Slot Token F1": f"{np.mean(slot_token_f1s):.4f} ± {np.std(slot_token_f1s):.4f}",
            "Avg Time (s)": f"{np.mean(times):.1f}",
            # Raw values for statistical tests
            "_intent_f1s": intent_f1s,
            "_slot_f1s": slot_f1s,
        })

    return summary


def statistical_tests(summary):
    """
    Run paired Wilcoxon signed-rank tests for ablation comparisons.

    Comparisons:
      1. mBERT-FT vs mBERT-DAPT+TAPT (effect of continued pretraining)
      2. mBERT-DAPT+TAPT vs mBERT-PEFT (full FT vs PEFT)
      3. mBERT-FT vs mBERT-PEFT (baseline vs PEFT)
    """
    ablation_pairs = [
        ("mbert_ft", "mbert_dapt_tapt"),
        ("mbert_dapt_tapt", "mbert_peft"),
        ("mbert_ft", "mbert_peft"),
    ]

    # Build lookup
    variant_data = {s["Variant"]: s for s in summary if "_intent_f1s" in s}

    test_results = []
    p_values = []

    for v1, v2 in ablation_pairs:
        if v1 not in variant_data or v2 not in variant_data:
            continue

        f1_a = variant_data[v1]["_intent_f1s"]
        f1_b = variant_data[v2]["_intent_f1s"]

        if len(f1_a) != len(f1_b) or len(f1_a) < 5:
            continue

        # Paired differences
        diffs = [b - a for a, b in zip(f1_a, f1_b)]
        delta = np.mean(diffs)

        try:
            stat, p_value = wilcoxon(f1_a, f1_b, alternative="two-sided")
        except ValueError:
            stat, p_value = 0, 1.0

        p_values.append(p_value)
        test_results.append({
            "Comparison": f"{v1} vs {v2}",
            "Δ Intent-F1": f"{delta:.4f}",
            "W-statistic": f"{stat:.4f}",
            "p-value": f"{p_value:.4f}",
        })

    # Holm-Bonferroni correction
    if p_values:
        sorted_indices = np.argsort(p_values)
        m = len(p_values)
        for rank, idx in enumerate(sorted_indices):
            adjusted_alpha = 0.05 / (m - rank)
            is_sig = p_values[idx] < adjusted_alpha
            practical = abs(float(test_results[idx]["Δ Intent-F1"])) >= 0.01
            test_results[idx]["Significant"] = "Yes" if (is_sig and practical) else "No"
            test_results[idx]["Adjusted α"] = f"{adjusted_alpha:.4f}"

    return test_results


def per_cs_level_analysis(results):
    """Compute intent F1 stratified by code-switching level."""
    cs_results = []

    for variant, seed_results in results.items():
        for r in seed_results:
            if "all_intent_preds" not in r or "all_cs_levels" not in r:
                continue

            preds = r["all_intent_preds"]
            labels = r["all_intent_labels"]
            cs_levels = r["all_cs_levels"]

            for level in CS_LEVELS:
                mask = [i for i, cs in enumerate(cs_levels) if cs == level]
                if not mask:
                    continue
                level_preds = [preds[i] for i in mask]
                level_labels = [labels[i] for i in mask]
                f1 = f1_score(level_labels, level_preds, average="macro", zero_division=0)

                cs_results.append({
                    "Variant": variant,
                    "Seed": r["seed"],
                    "CS Level": level,
                    "Count": len(mask),
                    "Intent F1": f1,
                })

    if cs_results:
        df = pd.DataFrame(cs_results)
        # Aggregate
        agg = df.groupby(["Variant", "CS Level"])["Intent F1"].agg(["mean", "std"]).reset_index()
        agg.columns = ["Variant", "CS Level", "Mean F1", "Std F1"]
        return agg

    return pd.DataFrame()


def generate_confusion_matrix(results, save_dir):
    """Generate confusion matrix plots for each variant (best seed)."""
    for variant, seed_results in results.items():
        if not seed_results:
            continue

        # Use the seed with the best intent F1
        best = max(seed_results, key=lambda r: r["test_metrics"]["intent_macro_f1"])

        if "all_intent_preds" not in best:
            continue

        preds = best["all_intent_preds"]
        labels = best["all_intent_labels"]
        all_label_ids = list(range(len(INTENT_LABELS)))
        label_names = [ID_TO_INTENT[i] for i in all_label_ids]

        cm = confusion_matrix(labels, preds, labels=all_label_ids)
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=label_names,
            yticklabels=label_names,
            title=f"Confusion Matrix: {variant}",
            ylabel="True label",
            xlabel="Predicted label",
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

        # Add text annotations
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], "d"),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")

        fig.tight_layout()
        fig.savefig(save_dir / f"confusion_{variant}.png", dpi=150)
        plt.close(fig)


def run_evaluation():
    """Run the full evaluation pipeline."""
    print("=" * 60)
    print("EVALUATION AND ANALYSIS")
    print("=" * 60)

    results = load_all_results()

    if not results:
        print("❌ No results found. Run training first.")
        return

    # 1. Aggregate results
    print("\n📊 Aggregated Results (Mean ± Std):")
    summary = aggregate_results(results)
    summary_df = pd.DataFrame([{k: v for k, v in s.items() if not k.startswith("_")} for s in summary])
    print(summary_df.to_string(index=False))

    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(RESULTS_DIR / "aggregated_results.csv", index=False)

    # 2. Statistical tests
    print("\n📈 Statistical Tests (Wilcoxon + Holm-Bonferroni):")
    stat_results = statistical_tests(summary)
    if stat_results:
        stat_df = pd.DataFrame(stat_results)
        print(stat_df.to_string(index=False))
        stat_df.to_csv(RESULTS_DIR / "statistical_tests.csv", index=False)
    else:
        print("  Not enough data for statistical tests (need 5 seeds per variant)")

    # 3. Per-CS-level analysis
    print("\n🔀 Per-Code-Switching-Level Analysis:")
    cs_df = per_cs_level_analysis(results)
    if not cs_df.empty:
        print(cs_df.to_string(index=False))
        cs_df.to_csv(RESULTS_DIR / "cs_level_analysis.csv", index=False)

    # 4. Confusion matrices
    print("\n📉 Generating confusion matrices...")
    generate_confusion_matrix(results, RESULTS_DIR)
    print(f"  Saved to {RESULTS_DIR}")

    # 5. Computational cost
    print("\n⏱️  Computational Cost Summary:")
    cost_data = []
    for variant, seed_results in results.items():
        if seed_results:
            r = seed_results[0]
            cost_data.append({
                "Variant": variant,
                "Model Size (MB)": f"{r.get('model_size_mb', r.get('total_params', 0) * 4 / (1024**2)):.1f}",
                "Total Params": f"{r.get('total_params', 0):,}",
                "Trainable Params": f"{r.get('trainable_params', 0):,}",
                "% Trainable": f"{r.get('pct_trainable', 0):.2f}%",
                "Peak VRAM (GB)": f"{r.get('peak_vram_gb', 0):.2f}",
                "Time (h)": f"{r.get('training_time_hours', 0):.3f}",
                "GPU-hours": f"{r.get('gpu_hours', 0):.3f}",
                "Update Steps": r.get('update_steps', '—'),
                "Avg Time (s)": f"{np.mean([s.get('training_time_seconds', 0) for s in seed_results]):.1f}",
            })
    if cost_data:
        cost_df = pd.DataFrame(cost_data)
        print(cost_df.to_string(index=False))
        cost_df.to_csv(RESULTS_DIR / "computational_cost.csv", index=False)

    # 6. Parameter Efficiency Ratio
    print("\n📈 Parameter Efficiency Ratio (PEFT vs baselines):")
    peft_variant = "mbert_peft"
    baseline_variants = ["mbert_ft", "mbert_dapt_tapt", "xlmr_ft", "mt5_ft"]
    efficiency_data = []
    if peft_variant in results and results[peft_variant]:
        peft_trainable = results[peft_variant][0].get("trainable_params", 0)
        if peft_trainable > 0:
            for base_v in baseline_variants:
                if base_v not in results or not results[base_v]:
                    continue
                base_trainable = results[base_v][0].get("trainable_params", 0)
                ratio = base_trainable / peft_trainable if peft_trainable > 0 else 0
                efficiency_data.append({
                    "PEFT Variant": peft_variant,
                    "Baseline": base_v,
                    "PEFT Trainable": f"{peft_trainable:,}",
                    "Baseline Trainable": f"{base_trainable:,}",
                    "Efficiency Ratio": f"{ratio:.1f}×",
                })
    if efficiency_data:
        eff_df = pd.DataFrame(efficiency_data)
        print(eff_df.to_string(index=False))
        eff_df.to_csv(RESULTS_DIR / "parameter_efficiency.csv", index=False)
    else:
        print("  Not enough PEFT results for efficiency ratio computation")

    print(f"\n✅ All results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    run_evaluation()
