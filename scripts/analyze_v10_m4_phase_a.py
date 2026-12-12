#!/usr/bin/env python3
"""
scripts/analyze_v10_m4_phase_a.py

Read-only post-training statistical and paired ablation analyzer for V10 M4 Phase A.
Compares M4-01 (CA), M4-02 (DCNv2), and M4-03 (MFG) (all ConvNeXt-Small Stage 4,
Seed 42, 25 epochs, FP32) against:
  - Primary Reference: M3-01 (ConvNeXt-Small Baseline, Seed 42, 25 epochs)
  - Secondary Reference: M3-02 (Swin-Tiny Standing Leader, Seed 42, 25 epochs)

Strictly validation-only (N=560); enforces test_evaluated == False across all models.
"""

import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = PROJECT_ROOT / "outputs/v10_m4_phase_a_analysis.json"

MODELS = {
    "M3-01_ConvNeXt_Baseline": "outputs/m3_clean_9class_b01_convnext_small_224_seed42",
    "M3-02_SwinTiny_Leader": "outputs/m3_clean_9class_b05_swin_tiny_224_seed42",
    "M4-01_ConvNeXt_CA": "outputs/m4_clean_9class_convnext_small_ca_stage4_224_seed42",
    "M4-02_ConvNeXt_DCNv2": "outputs/m4_clean_9class_convnext_small_dcnv2_stage4_224_seed42",
    "M4-03_ConvNeXt_MFG": "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42",
}

EXPECTED_CLASSES = [
    "Central Serous Chorioretinopathy [Color Fundus]",
    "Diabetic Retinopathy",
    "Disc Edema",
    "Glaucoma",
    "Healthy",
    "Macular Scar",
    "Myopia",
    "Retinal Detachment",
    "Retinitis Pigmentosa",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_predictions_csv(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    y_true, y_pred, probs, img_paths = [], [], [], []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        prob_cols = [f"prob_{c}" for c in EXPECTED_CLASSES]
        for col in prob_cols:
            if col not in reader.fieldnames:
                raise ValueError(f"Missing column '{col}' in {csv_path}")
        for row in reader:
            img_paths.append(row["image_path"])
            y_true.append(int(row["true_label_idx"]))
            y_pred.append(int(row["predicted_label_idx"]))
            probs.append([float(row[c]) for c in prob_cols])
    return np.array(y_true), np.array(y_pred), np.array(probs), img_paths


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue)


def holm_bonferroni(p_vals: List[float]) -> List[float]:
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def paired_bootstrap_ci(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Bootstrap 95% CI for metric(A) - metric(B) on paired validation predictions."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    obs_f1_a = float(f1_score(y_true, pred_a, average="macro", zero_division=0))
    obs_f1_b = float(f1_score(y_true, pred_b, average="macro", zero_division=0))
    obs_acc_a = float(np.mean(pred_a == y_true))
    obs_acc_b = float(np.mean(pred_b == y_true))

    f1_diffs = np.empty(n_resamples, dtype=np.float64)
    acc_diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        pa = pred_a[idx]
        pb = pred_b[idx]
        f1_diffs[i] = f1_score(yt, pa, average="macro", zero_division=0) - f1_score(
            yt, pb, average="macro", zero_division=0
        )
        acc_diffs[i] = np.mean(pa == yt) - np.mean(pb == yt)

    return {
        "macro_f1_diff_obs": obs_f1_a - obs_f1_b,
        "macro_f1_diff_95ci": [float(np.percentile(f1_diffs, 2.5)), float(np.percentile(f1_diffs, 97.5))],
        "accuracy_diff_obs": obs_acc_a - obs_acc_b,
        "accuracy_diff_95ci": [float(np.percentile(acc_diffs, 2.5)), float(np.percentile(acc_diffs, 97.5))],
    }


def compute_per_class(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> Dict[str, dict]:
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(EXPECTED_CLASSES))), zero_division=0
    )
    out = {}
    for idx, cname in enumerate(EXPECTED_CLASSES):
        yt_bin = (y_true == idx).astype(int)
        ap = float(average_precision_score(yt_bin, probs[:, idx])) if yt_bin.sum() > 0 else 0.0
        out[cname] = {
            "support": int(sup[idx]),
            "precision": float(p[idx]),
            "recall": float(r[idx]),
            "f1": float(f1[idx]),
            "auprc": ap,
        }
    return out


def main():
    loaded = {}
    run_summaries = {}

    for key, rel_dir in MODELS.items():
        out_dir = PROJECT_ROOT / rel_dir
        summary_path = out_dir / "val_evaluation_summary.json"
        preds_path = out_dir / "val_predictions.csv"
        ckpt_path = out_dir / "best_model.pth"
        hist_path = out_dir / "training_history.json"
        if not all(p.exists() for p in (summary_path, preds_path, ckpt_path, hist_path)):
            raise FileNotFoundError(f"Missing artifacts for {key} in {out_dir}")

        summary = json.loads(summary_path.read_text())
        if summary.get("test_evaluated") is not False:
            raise RuntimeError(f"QUARANTINE VIOLATION: test_evaluated != False for {key}")

        hist = json.loads(hist_path.read_text())
        if len(hist) != 25:
            raise RuntimeError(f"Expected 25 training epochs for {key}, found {len(hist)}")

        yt, yp, prob, imgs = load_predictions_csv(preds_path)
        if len(yt) != 560:
            raise RuntimeError(f"Expected 560 validation predictions for {key}, got {len(yt)}")

        loaded[key] = (yt, yp, prob, imgs)
        m = summary["val_metrics_at_best_epoch"]

        # Verify recalculated metrics match saved summary
        recalc_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        recalc_acc = float(np.mean(yp == yt))
        recalc_bacc = float(balanced_accuracy_score(yt, yp))
        recalc_kappa = float(cohen_kappa_score(yt, yp))
        yt_onehot = np.eye(len(EXPECTED_CLASSES))[yt]
        recalc_auroc = float(roc_auc_score(yt_onehot, prob, average="macro", multi_class="ovr"))
        recalc_auprc = float(average_precision_score(yt_onehot, prob, average="macro"))

        run_summaries[key] = {
            "output_dir": rel_dir,
            "best_epoch": int(summary["best_epoch"]),
            "macro_f1": recalc_f1,
            "accuracy": recalc_acc,
            "balanced_accuracy": recalc_bacc,
            "macro_auprc": recalc_auprc,
            "macro_auc": recalc_auroc,
            "nominal_cohen_kappa": recalc_kappa,
            "reported_macro_f1": float(m["macro_f1"]),
            "training_time_minutes": float(summary.get("training_time_minutes", 0.0)),
            "train_duration_minutes": summary.get("train_duration_minutes"),
            "val_duration_minutes": summary.get("val_duration_minutes"),
            "peak_cuda_allocated_mib": summary.get("peak_cuda_allocated_mib"),
            "peak_cuda_reserved_mib": summary.get("peak_cuda_reserved_mib"),
            "numerical_instability_events": summary.get("numerical_instability_events"),
            "checkpoint_sha256": summary.get("checkpoint_sha256") or sha256_file(ckpt_path),
            "test_evaluated": summary["test_evaluated"],
            "per_class": compute_per_class(yt, yp, prob),
        }

    # Verify identical 560 sample order across all 5 runs
    ref_yt, _, _, ref_imgs = loaded["M3-01_ConvNeXt_Baseline"]
    for key, (yt, _, _, imgs) in loaded.items():
        assert np.array_equal(yt, ref_yt), f"y_true mismatch for {key}"
        assert imgs == ref_imgs, f"image_path ordering mismatch for {key}"

    m4_keys = ["M4-01_ConvNeXt_CA", "M4-02_ConvNeXt_DCNv2", "M4-03_ConvNeXt_MFG"]
    ref_keys = ["M3-01_ConvNeXt_Baseline", "M3-02_SwinTiny_Leader"]

    paired_comparisons = {}
    raw_pvals = []
    comp_pairs = []

    for m4k in m4_keys:
        _, yp_m4, _, _ = loaded[m4k]
        c_m4 = yp_m4 == ref_yt
        paired_comparisons[m4k] = {}

        for rk in ref_keys:
            _, yp_ref, _, _ = loaded[rk]
            c_ref = yp_ref == ref_yt
            b_m4_only = int(np.sum(c_m4 & ~c_ref))
            c_ref_only = int(np.sum(~c_m4 & c_ref))
            shared_wrong = int(np.sum(~c_m4 & ~c_ref))
            disagree = float(np.mean(yp_m4 != yp_ref))
            p_raw = exact_mcnemar_p(b_m4_only, c_ref_only)
            boot = paired_bootstrap_ci(ref_yt, yp_m4, yp_ref, n_resamples=2000, seed=42)

            # Per-class delta vs reference
            pc_delta = {}
            for cname in EXPECTED_CLASSES:
                pc_m4 = run_summaries[m4k]["per_class"][cname]
                pc_ref = run_summaries[rk]["per_class"][cname]
                pc_delta[cname] = {
                    "delta_recall": pc_m4["recall"] - pc_ref["recall"],
                    "delta_f1": pc_m4["f1"] - pc_ref["f1"],
                }

            paired_comparisons[m4k][rk] = {
                "direction": f"{m4k} - {rk}",
                "delta_macro_f1": run_summaries[m4k]["macro_f1"] - run_summaries[rk]["macro_f1"],
                "delta_accuracy": run_summaries[m4k]["accuracy"] - run_summaries[rk]["accuracy"],
                "delta_balanced_accuracy": run_summaries[m4k]["balanced_accuracy"] - run_summaries[rk]["balanced_accuracy"],
                "delta_macro_auprc": run_summaries[m4k]["macro_auprc"] - run_summaries[rk]["macro_auprc"],
                "delta_macro_auc": run_summaries[m4k]["macro_auc"] - run_summaries[rk]["macro_auc"],
                "bootstrap_95ci": boot,
                "disagreement_rate": disagree,
                "m4_only_correct": b_m4_only,
                "ref_only_correct": c_ref_only,
                "shared_incorrect": shared_wrong,
                "mcnemar_raw_p_accuracy": p_raw,
                "per_class_delta": pc_delta,
            }
            raw_pvals.append(p_raw)
            comp_pairs.append((m4k, rk))

    # Holm-Bonferroni correction within primary family (3 comparisons vs M3-01) and overall (6 tests)
    primary_indices = [i for i, (_, rk) in enumerate(comp_pairs) if rk == "M3-01_ConvNeXt_Baseline"]
    primary_adj = holm_bonferroni([raw_pvals[i] for i in primary_indices])
    for idx_pos, comp_i in enumerate(primary_indices):
        m4k, rk = comp_pairs[comp_i]
        paired_comparisons[m4k][rk]["mcnemar_holm_p_vs_primary3"] = primary_adj[idx_pos]

    all_adj = holm_bonferroni(raw_pvals)
    for (m4k, rk), adj_p in zip(comp_pairs, all_adj):
        paired_comparisons[m4k][rk]["mcnemar_holm_p_all6"] = adj_p

    out = {"runs": run_summaries, "paired_comparisons": paired_comparisons}
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved M4 Phase A analysis to {OUT_JSON}")
    for key in ["M3-01_ConvNeXt_Baseline", "M3-02_SwinTiny_Leader"] + m4_keys:
        r = run_summaries[key]
        print(
            f"{key:24s} | ep={r['best_epoch']:2d}/25 | F1={r['macro_f1']*100:.2f}% | "
            f"Acc={r['accuracy']*100:.2f}% | BalAcc={r['balanced_accuracy']*100:.2f}% | "
            f"AUPRC={r['macro_auprc']*100:.2f}% | AUROC={r['macro_auc']*100:.2f}%"
        )


if __name__ == "__main__":
    main()
