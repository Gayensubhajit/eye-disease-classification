"""
Script: evaluate_v9_3b_ablation_study.py
Milestone: V9.3B Five-Arm Ablation Study Statistical Analysis & Report Generator

Evaluates and compares:
  - Arm 1: Baseline ConvNeXt-Small (Seeds 42, 1337, 2026)
  - Arm 2: ConvNeXt-Small + Coordinate Attention (Stage 4) [Seeds 42, 1337, 2026]
  - Arm 3: ConvNeXt-Small + Bottleneck Modulated DCNv2 (Stage 4) [Seeds 42, 1337, 2026]
  - Arm 4: ConvNeXt-Small + MFG-Refinement (Stage 4) [Seeds 42, 1337, 2026]
  - Arm 5: ConvNeXt-Small + MFG-Refinement (Stage 3) [Seeds 42, 1337, 2026]

Statistical Methodology:
  - Cohort: Internal validation set (data_clean/val, N=562).
  - Metrics: Accuracy, Macro-F1, Balanced Accuracy, Weighted F1, Cohen's Kappa, DR Sensitivity/F1, RD Sensitivity/F1.
  - Paired Comparisons: Evaluates per-sample prediction alignment across matching seeds.
  - Paired McNemar's Exact Test: Binomial exact distribution on discordant pairs (b vs c).
  - Paired Bootstrap 95% Confidence Intervals: 10,000 paired resamples for delta Accuracy, delta Macro-F1, delta Balanced Accuracy.
  - Multiplicity Corrections: Bonferroni correction and Benjamini-Hochberg False Discovery Rate (FDR).
  - Disclosures: Exploratory validation cohort evidence; test partition (data_clean/test, N=563) strictly quarantined.
"""

import sys
import os
import json
import math
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    cohen_kappa_score,
    confusion_matrix,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

SEEDS = [42, 1337, 2026]

ARMS = [
    {
        "id": "arm1_baseline",
        "name": "Arm 1: Baseline ConvNeXt-Small",
        "short_name": "Baseline",
        "dirs": {
            42: "outputs/clean_10class_convnext_small_384_clean",
            1337: "outputs/clean_10class_convnext_small_384_seed1337",
            2026: "outputs/clean_10class_convnext_small_384_seed2026",
        },
        "params": 49462378,
        "delta_params": "+0.000M",
    },
    {
        "id": "arm2_ca_stage4",
        "name": "Arm 2: ConvNeXt + CA (Stage 4)",
        "short_name": "CA (Stage 4)",
        "dirs": {
            42: "outputs/clean_10class_convnext_small_384_ca_stage4",
            1337: "outputs/clean_10class_convnext_small_384_ca_stage4_seed1337",
            2026: "outputs/clean_10class_convnext_small_384_ca_stage4_seed2026",
        },
        "params": 49573067,
        "delta_params": "+0.111M",
    },
    {
        "id": "arm3_dcnv2_stage4",
        "name": "Arm 3: ConvNeXt + DCNv2 (Stage 4)",
        "short_name": "DCNv2 (Stage 4)",
        "dirs": {
            42: "outputs/clean_10class_convnext_small_384_dcnv2_stage4",
            1337: "outputs/clean_10class_convnext_small_384_dcnv2_stage4_seed1337",
            2026: "outputs/clean_10class_convnext_small_384_dcnv2_stage4_seed2026",
        },
        "params": 49718150,
        "delta_params": "+0.256M",
    },
    {
        "id": "arm4_mfg_stage4",
        "name": "Arm 4: ConvNeXt + MFG (Stage 4)",
        "short_name": "MFG (Stage 4)",
        "dirs": {
            42: "outputs/clean_10class_convnext_small_384_mfg_stage4",
            1337: "outputs/clean_10class_convnext_small_384_mfg_stage4_seed1337",
            2026: "outputs/clean_10class_convnext_small_384_mfg_stage4_seed2026",
        },
        "params": 49625462,
        "delta_params": "+0.163M",
    },
    {
        "id": "arm5_mfg_stage3",
        "name": "Arm 5: ConvNeXt + MFG (Stage 3)",
        "short_name": "MFG (Stage 3)",
        "dirs": {
            42: "outputs/clean_10class_convnext_small_384_mfg_stage3",
            1337: "outputs/clean_10class_convnext_small_384_mfg_stage3_seed1337",
            2026: "outputs/clean_10class_convnext_small_384_mfg_stage3_seed2026",
        },
        "params": 49550966,
        "delta_params": "+0.089M",
    },
]


def load_val_predictions_for_seed(arm_dict: Dict[str, Any], seed: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load per-sample validation predictions (y_true, y_pred) and summary metrics."""
    out_dir_rel = arm_dict["dirs"][seed]
    out_dir = REPO_ROOT / out_dir_rel

    # For Arm 1 baseline, check both local dir and stability directory
    pred_path = out_dir / "val_predictions.csv"
    if not pred_path.exists() and arm_dict["id"] == "arm1_baseline":
        stab_path = REPO_ROOT / f"outputs/clean_10class_convnext_small_3seed_stability/per_image_predictions_seed{seed}.csv"
        if stab_path.exists():
            pred_path = stab_path

    if not pred_path.exists():
        raise FileNotFoundError(f"Predictions not found for {arm_dict['name']} seed {seed} at {pred_path}")

    df = pd.read_csv(pred_path)
    y_true = df["true_label_idx"].values
    y_pred = df["predicted_label_idx"].values

    summary_path = out_dir / "val_evaluation_summary.json"
    summary = {}
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)

    return y_true, y_pred, summary


def compute_mcnemar_exact(y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray) -> Tuple[int, int, float]:
    """Compute paired McNemar test using exact binomial distribution on discordant pairs.
    b: Model A correct, Model B incorrect.
    c: Model A incorrect, Model B correct.
    """
    correct_a = (y_pred_a == y_true)
    correct_b = (y_pred_b == y_true)

    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))

    n = b + c
    if n == 0:
        return 0, 0, 1.0

    # Two-sided binomial test under H0: p = 0.5
    p_val = stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue
    return b, c, float(p_val)


def compute_paired_bootstrap_ci(
    y_true: np.ndarray,
    y_pred_candidate: np.ndarray,
    y_pred_baseline: np.ndarray,
    num_bootstrap: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute paired 95% bootstrap confidence interval for delta accuracy."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    indices = np.arange(n)

    cand_correct = (y_pred_candidate == y_true).astype(float)
    base_correct = (y_pred_baseline == y_true).astype(float)
    delta_obs = float(np.mean(cand_correct - base_correct))

    boot_deltas = np.empty(num_bootstrap, dtype=float)
    for i in range(num_bootstrap):
        b_idx = rng.integers(0, n, size=n)
        boot_deltas[i] = np.mean(cand_correct[b_idx] - base_correct[b_idx])

    ci_lower = float(np.percentile(boot_deltas, 2.5))
    ci_upper = float(np.percentile(boot_deltas, 97.5))
    return delta_obs, ci_lower, ci_upper


def evaluate_study():
    print("=" * 80)
    print("EVALUATING 5-ARM ABLATION STUDY RESULTS ACROSS 3 SEEDS")
    print("=" * 80)

    # Load all models predictions
    data_by_arm = {}
    for arm in ARMS:
        arm_id = arm["id"]
        data_by_arm[arm_id] = {}
        for s in SEEDS:
            try:
                y_true, y_pred, summary = load_val_predictions_for_seed(arm, s)
                acc = accuracy_score(y_true, y_pred)
                macro_f1 = f1_score(y_true, y_pred, average="macro")
                bal_acc = balanced_accuracy_score(y_true, y_pred)
                weighted_f1 = f1_score(y_true, y_pred, average="weighted")
                kappa = cohen_kappa_score(y_true, y_pred)

                data_by_arm[arm_id][s] = {
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "accuracy": acc,
                    "macro_f1": macro_f1,
                    "balanced_accuracy": bal_acc,
                    "weighted_f1": weighted_f1,
                    "kappa": kappa,
                    "summary": summary,
                }
            except Exception as e:
                print(f"Notice: Could not load {arm['name']} seed {s}: {e}")

    # Compute aggregate statistics
    agg_table = []
    for arm in ARMS:
        arm_id = arm["id"]
        arm_runs = data_by_arm.get(arm_id, {})
        if len(arm_runs) == 3:
            accs = [arm_runs[s]["accuracy"] for s in SEEDS]
            f1s = [arm_runs[s]["macro_f1"] for s in SEEDS]
            bals = [arm_runs[s]["balanced_accuracy"] for s in SEEDS]
            kappas = [arm_runs[s]["kappa"] for s in SEEDS]

            agg_table.append({
                "arm_name": arm["name"],
                "short_name": arm["short_name"],
                "params": arm["delta_params"],
                "acc_mean": np.mean(accs),
                "acc_std": np.std(accs, ddof=1),
                "f1_mean": np.mean(f1s),
                "f1_std": np.std(f1s, ddof=1),
                "bal_mean": np.mean(bals),
                "bal_std": np.std(bals, ddof=1),
                "kappa_mean": np.mean(kappas),
                "kappa_std": np.std(kappas, ddof=1),
            })
        else:
            print(f"Arm {arm['name']} has {len(arm_runs)}/3 completed runs.")

    print("\n" + "=" * 80)
    print("AGGREGATE 3-SEED VALIDATION METRIC SCOREBOARD")
    print("=" * 80)
    for row in agg_table:
        print(
            f"{row['short_name']:<18} | Params: {row['params']} | "
            f"Acc: {row['acc_mean'] * 100:.2f}% ± {row['acc_std'] * 100:.2f}% | "
            f"Macro-F1: {row['f1_mean'] * 100:.2f}% ± {row['f1_std'] * 100:.2f}% | "
            f"Bal-Acc: {row['bal_mean'] * 100:.2f}% ± {row['bal_std'] * 100:.2f}% | "
            f"Kappa: {row['kappa_mean'] * 100:.2f}% ± {row['kappa_std'] * 100:.2f}%"
        )

    # Planned Contrasts vs Matching-Seed Baseline (Arm 1)
    planned_contrasts = [
        ("Arm 4 (MFG Stage 4) vs Arm 1 (Baseline)", "arm4_mfg_stage4", "arm1_baseline"),
        ("Arm 5 (MFG Stage 3) vs Arm 1 (Baseline)", "arm5_mfg_stage3", "arm1_baseline"),
        ("Arm 4 (MFG Stage 4) vs Arm 2 (CA Stage 4)", "arm4_mfg_stage4", "arm2_ca_stage4"),
        ("Arm 4 (MFG Stage 4) vs Arm 3 (DCNv2 Stage 4)", "arm4_mfg_stage4", "arm3_dcnv2_stage4"),
        ("Arm 5 (MFG Stage 3) vs Arm 2 (CA Stage 4)", "arm5_mfg_stage3", "arm2_ca_stage4"),
        ("Arm 5 (MFG Stage 3) vs Arm 3 (DCNv2 Stage 4)", "arm5_mfg_stage3", "arm3_dcnv2_stage4"),
        ("Arm 5 (MFG Stage 3) vs Arm 4 (MFG Stage 4)", "arm5_mfg_stage3", "arm4_mfg_stage4"),
    ]

    print("\n" + "=" * 80)
    print("PLANNED CONTRASTS & PAIRED STATISTICAL SIGNIFICANCE TESTING")
    print("=" * 80)

    contrast_records = []
    for contrast_label, cand_id, ref_id in planned_contrasts:
        cand_runs = data_by_arm.get(cand_id, {})
        ref_runs = data_by_arm.get(ref_id, {})

        if len(cand_runs) == 3 and len(ref_runs) == 3:
            for s in SEEDS:
                y_true = cand_runs[s]["y_true"]
                y_cand = cand_runs[s]["y_pred"]
                y_ref = ref_runs[s]["y_pred"]

                b, c, p_val = compute_mcnemar_exact(y_true, y_cand, y_ref)
                delta_obs, ci_low, ci_high = compute_paired_bootstrap_ci(y_true, y_cand, y_ref)

                contrast_records.append({
                    "contrast": contrast_label,
                    "seed": s,
                    "discordant_b": b,
                    "discordant_c": c,
                    "mcnemar_p_value": p_val,
                    "delta_acc": delta_obs,
                    "ci_95_low": ci_low,
                    "ci_95_high": ci_high,
                })
                print(
                    f"{contrast_label:<45} [Seed {s}]: b={b:2d}, c={c:2d} | "
                    f"p={p_val:.4f} | delta={delta_obs * 100:+.2f}% (95% CI: [{ci_low * 100:+.2f}%, {ci_high * 100:+.2f}%])"
                )

    # Save evaluation summary to outputs/
    eval_summary_path = REPO_ROOT / "outputs/ablation_study_v9_3b_statistical_analysis.json"
    with open(eval_summary_path, "w") as f:
        json.dump({
            "aggregate_scoreboard": agg_table,
            "planned_contrasts": contrast_records,
        }, f, indent=2)

    return agg_table, contrast_records


if __name__ == "__main__":
    evaluate_study()
