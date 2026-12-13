#!/usr/bin/env python3
"""
scripts/analyze_v10_m5_phase_a.py

Comprehensive read-only statistical, gating, and complementarity analyzer for M5 Phase A.
Compares H01-H09 against:
  - End-to-end Seed 42 references (M3-01 ConvNeXt Base, M4-03 ConvNeXt+MFG, M3-02 Swin-Tiny)
  - Seed 42 equal-weight 50/50 probability fusion baselines (Base+Swin, MFG+Swin)
  - Single-branch frozen controls (H01, H02, H03)
  - Concatenation (H04, H05) & parameter-matched MLP controls (H06, H07)
And evaluates full gate diagnostics + inference-time branch suppression for H08 & H09.
"""

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml
from scipy.stats import binomtest
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.hybrid import build_hybrid_head

MANIFEST_PATH = PROJECT_ROOT / "configs/m5_phase_a_manifest.yaml"
OUT_JSON = PROJECT_ROOT / "outputs/v10_m5_phase_a_analysis.json"

END_TO_END_REFS = {
    "Ref_M3-01_ConvNeXt_Base": "outputs/m3_clean_9class_b01_convnext_small_224_seed42",
    "Ref_M4-03_ConvNeXt_MFG": "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42",
    "Ref_M3-02_Swin_Tiny": "outputs/m3_clean_9class_b05_swin_tiny_224_seed42",
}


def load_predictions_csv(csv_path: Path, class_names: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    y_true, y_pred, probs, paths = [], [], [], []
    prob_cols = [f"prob_{c}" for c in class_names]
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for c in prob_cols:
            if c not in reader.fieldnames:
                raise ValueError(f"Missing column {c} in {csv_path}")
        for row in reader:
            paths.append(row["image_path"])
            y_true.append(int(row["true_label_idx"]))
            y_pred.append(int(row["predicted_label_idx"]))
            probs.append([float(row[c]) for c in prob_cols])
    return np.array(y_true), np.array(y_pred), np.array(probs), paths


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray, class_names: List[str]) -> dict:
    yt_oh = np.eye(len(class_names))[y_true]
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    pc = {}
    for idx, cname in enumerate(class_names):
        yt_bin = (y_true == idx).astype(int)
        ap = float(average_precision_score(yt_bin, probs[:, idx])) if yt_bin.sum() > 0 else 0.0
        pc[cname] = {
            "support": int(sup[idx]),
            "precision": float(p[idx]),
            "recall": float(r[idx]),
            "f1": float(f1[idx]),
            "auprc": ap,
        }
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(np.mean(y_pred == y_true)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_auprc": float(average_precision_score(yt_oh, probs, average="macro")),
        "macro_auc": float(roc_auc_score(yt_oh, probs, average="macro", multi_class="ovr")),
        "nominal_cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))).tolist(),
        "per_class": pc,
    }


def paired_comparison(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_resamples: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    f1_a = float(f1_score(y_true, pred_a, average="macro", zero_division=0))
    f1_b = float(f1_score(y_true, pred_b, average="macro", zero_division=0))
    acc_a = float(np.mean(pred_a == y_true))
    acc_b = float(np.mean(pred_b == y_true))

    f1_diffs = np.empty(n_resamples, dtype=np.float64)
    acc_diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        pa = pred_a[idx]
        pb = pred_b[idx]
        f1_diffs[i] = f1_score(yt, pa, average="macro", zero_division=0) - f1_score(yt, pb, average="macro", zero_division=0)
        acc_diffs[i] = np.mean(pa == yt) - np.mean(pb == yt)

    ca = pred_a == y_true
    cb = pred_b == y_true
    b_only = int(np.sum(ca & ~cb))
    c_only = int(np.sum(~ca & cb))
    shared_err = int(np.sum(~ca & ~cb))
    p_raw = 1.0 if (b_only + c_only) == 0 else float(binomtest(min(b_only, c_only), n=b_only + c_only, p=0.5).pvalue)

    return {
        "delta_macro_f1": f1_a - f1_b,
        "macro_f1_diff_95ci": [float(np.percentile(f1_diffs, 2.5)), float(np.percentile(f1_diffs, 97.5))],
        "delta_accuracy": acc_a - acc_b,
        "accuracy_diff_95ci": [float(np.percentile(acc_diffs, 2.5)), float(np.percentile(acc_diffs, 97.5))],
        "disagreement_rate": float(np.mean(pred_a != pred_b)),
        "a_only_correct": b_only,
        "b_only_correct": c_only,
        "shared_incorrect": shared_err,
        "mcnemar_raw_p_accuracy": p_raw,
    }


def analyze_gate(cond: dict, manifest: dict, cache: dict, class_names: List[str]) -> dict:
    out_dir = PROJECT_ROOT / cond["output_dir"]
    gate_data = torch.load(out_dir / "val_gate_activations.pt", map_location="cpu", weights_only=False)
    g = gate_data["g"].numpy()  # (560, 256)
    zc_n = gate_data["zc_norm"].numpy()
    zs_n = gate_data["zs_norm"].numpy()
    gzc_n = gate_data["g_zc_norm"].numpy()
    mgzs_n = gate_data["1mg_zs_norm"].numpy()
    labels = gate_data["labels"].numpy()

    rel_cnn_share = gzc_n / (gzc_n + mgzs_n + 1e-8)
    feat_var = np.var(g, axis=0)  # variance across 560 samples for each of 256 dims
    sample_var = np.var(g, axis=1)  # variance across 256 dims per sample

    per_class_gate = {}
    for idx, cname in enumerate(class_names):
        mask = labels == idx
        g_cls = g[mask]
        rc_cls = rel_cnn_share[mask]
        per_class_gate[cname] = {
            "support": int(mask.sum()),
            "gate_mean": float(np.mean(g_cls)),
            "gate_sd": float(np.std(g_cls, ddof=1)) if mask.sum() > 1 else 0.0,
            "cnn_rel_contrib_mean": float(np.mean(rc_cls)),
            "cnn_rel_contrib_sd": float(np.std(rc_cls, ddof=1)) if mask.sum() > 1 else 0.0,
        }

    # Inference-time branch suppression diagnostics
    c_cfg = yaml.safe_load((out_dir / "config_resolved.yaml").read_text())
    head, _ = build_hybrid_head(c_cfg)
    ckpt = torch.load(out_dir / "best_model.pth", map_location="cpu", weights_only=False)
    head.load_state_dict(ckpt["model_state_dict"])
    head.eval()

    xc = cache["val"][cond["cnn_branch"]]
    xs = cache["val"][cond["trans_branch"]]
    suppression = {}
    with torch.no_grad():
        for mode in ("both", "cnn_only", "trans_only", "equal_half"):
            logits, _ = head.forward_with_details(xc, xs, branch_mode=mode)
            probs = torch.softmax(logits, dim=1).numpy()
            preds = np.argmax(probs, axis=1)
            suppression[mode] = {
                "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
                "accuracy": float(np.mean(preds == labels)),
                "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
            }

    return {
        "global_gate_mean": float(np.mean(g)),
        "global_gate_sd": float(np.std(g)),
        "global_gate_median": float(np.median(g)),
        "global_gate_p10": float(np.percentile(g, 10)),
        "global_gate_p90": float(np.percentile(g, 90)),
        "global_gate_min": float(np.min(g)),
        "global_gate_max": float(np.max(g)),
        "feature_wise_sample_variance": {
            "mean": float(np.mean(feat_var)),
            "median": float(np.median(feat_var)),
            "p90": float(np.percentile(feat_var, 90)),
            "max": float(np.max(feat_var)),
        },
        "within_sample_channel_variance_mean": float(np.mean(sample_var)),
        "saturation": {
            "frac_lt_0_05": float(np.mean(g < 0.05)),
            "frac_lt_0_10": float(np.mean(g < 0.10)),
            "frac_gt_0_90": float(np.mean(g > 0.90)),
            "frac_gt_0_95": float(np.mean(g > 0.95)),
            "frac_intermediate_0_20_to_0_80": float(np.mean((g >= 0.20) & (g <= 0.80))),
        },
        "relative_cnn_branch_contribution": {
            "mean": float(np.mean(rel_cnn_share)),
            "sd": float(np.std(rel_cnn_share, ddof=1)),
            "zc_norm_mean": float(np.mean(zc_n)),
            "zs_norm_mean": float(np.mean(zs_n)),
        },
        "per_class_gate": per_class_gate,
        "inference_branch_suppression": suppression,
    }


def main():
    manifest = yaml.safe_load(MANIFEST_PATH.read_text())
    class_names = manifest["data"]["class_names"]
    cache = torch.load(PROJECT_ROOT / manifest["data"]["embeddings_cache"], map_location="cpu", weights_only=False)

    models_data = {}
    summary_table = {}

    # 1. Load End-to-End Seed 42 references
    for ref_key, rel_dir in END_TO_END_REFS.items():
        d = PROJECT_ROOT / rel_dir
        s = json.loads((d / "val_evaluation_summary.json").read_text())
        assert s.get("test_evaluated") is False
        yt, yp, prob, paths = load_predictions_csv(d / "val_predictions.csv", class_names)
        models_data[ref_key] = (yt, yp, prob, paths)
        summary_table[ref_key] = {
            "kind": "end_to_end_reference",
            "best_epoch": int(s["best_epoch"]),
            "test_evaluated": False,
            **compute_all_metrics(yt, yp, prob, class_names),
        }

    # 2. Construct Seed 42 50/50 Probability Fusion Baselines
    yt_ref, _, pr_base, paths_ref = models_data["Ref_M3-01_ConvNeXt_Base"]
    _, _, pr_mfg, _ = models_data["Ref_M4-03_ConvNeXt_MFG"]
    _, _, pr_swin, _ = models_data["Ref_M3-02_Swin_Tiny"]

    for prob_key, p_avg in (
        ("Ref_50_50_Base_plus_Swin", 0.5 * pr_base + 0.5 * pr_swin),
        ("Ref_50_50_MFG_plus_Swin", 0.5 * pr_mfg + 0.5 * pr_swin),
    ):
        pred_avg = np.argmax(p_avg, axis=1)
        models_data[prob_key] = (yt_ref, pred_avg, p_avg, paths_ref)
        summary_table[prob_key] = {
            "kind": "seed42_prob_50_50",
            "test_evaluated": False,
            **compute_all_metrics(yt_ref, pred_avg, p_avg, class_names),
        }

    # 3. Load H01..H09
    gate_diagnostics = {}
    for cond in manifest["conditions"]:
        cid = cond["id"]
        d = PROJECT_ROOT / cond["output_dir"]
        s = json.loads((d / "val_evaluation_summary.json").read_text())
        assert s.get("test_evaluated") is False
        yt, yp, prob, paths = load_predictions_csv(d / "val_predictions.csv", class_names)
        assert np.array_equal(yt, yt_ref)
        assert paths == paths_ref
        models_data[cid] = (yt, yp, prob, paths)
        summary_table[cid] = {
            "kind": cond["hybrid_type"],
            "name": cond["name"],
            "cnn_branch": cond["cnn_branch"],
            "trans_branch": cond["trans_branch"],
            "head_trainable_params": s["head_trainable_params"],
            "best_epoch": s["best_epoch"],
            "head_train_seconds": s["head_train_seconds"],
            "head_inference_ms_per_image": s["head_inference_ms_per_image"],
            "peak_cuda_allocated_mib": s["peak_cuda_allocated_mib"],
            "peak_cuda_reserved_mib": s["peak_cuda_reserved_mib"],
            "checkpoint_sha256": s["checkpoint_sha256"],
            "test_evaluated": False,
            **compute_all_metrics(yt, yp, prob, class_names),
        }
        if cond["hybrid_type"] == "gated":
            gate_diagnostics[cid] = analyze_gate(cond, manifest, cache, class_names)

    # 4. Key Paired Comparisons (Bootstraps + McNemar)
    comparison_pairs = [
        # vs End-to-End References
        ("H01", "Ref_M3-01_ConvNeXt_Base"),
        ("H02", "Ref_M4-03_ConvNeXt_MFG"),
        ("H03", "Ref_M3-02_Swin_Tiny"),
        ("H04", "Ref_M3-02_Swin_Tiny"),
        ("H05", "Ref_M4-03_ConvNeXt_MFG"),
        ("H05", "Ref_M3-02_Swin_Tiny"),
        ("H06", "Ref_M3-02_Swin_Tiny"),
        ("H07", "Ref_M4-03_ConvNeXt_MFG"),
        ("H07", "Ref_M3-02_Swin_Tiny"),
        ("H08", "Ref_M3-01_ConvNeXt_Base"),
        ("H08", "Ref_M3-02_Swin_Tiny"),
        ("H08", "Ref_50_50_Base_plus_Swin"),
        ("H09", "Ref_M4-03_ConvNeXt_MFG"),
        ("H09", "Ref_M3-02_Swin_Tiny"),
        ("H09", "Ref_50_50_MFG_plus_Swin"),
        # Within-M5 Controlled Ablations (Gated vs Single, Simple Concat, Matched MLP; MFG vs Base)
        ("H08", "H01"),
        ("H08", "H03"),
        ("H08", "H04"),
        ("H08", "H06"),
        ("H09", "H02"),
        ("H09", "H03"),
        ("H09", "H05"),
        ("H09", "H07"),
        ("H09", "H08"),
        ("H07", "H06"),
        ("H05", "H04"),
    ]
    comparisons = {}
    for a, b in comparison_pairs:
        _, pa, _, _ = models_data[a]
        _, pb, _, _ = models_data[b]
        comparisons[f"{a}__minus__{b}"] = paired_comparison(yt_ref, pa, pb, n_resamples=2000, seed=42)

    out = {
        "models": summary_table,
        "paired_comparisons": comparisons,
        "gate_diagnostics": gate_diagnostics,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved M5 Phase A analysis to {OUT_JSON}")
    for key, m in summary_table.items():
        print(
            f"{key:26s} | F1={m['macro_f1']*100:.2f}% | Acc={m['accuracy']*100:.2f}% | "
            f"BAcc={m['balanced_accuracy']*100:.2f}% | AUPRC={m['macro_auprc']*100:.2f}% | AUROC={m['macro_auc']*100:.2f}%"
        )


if __name__ == "__main__":
    main()
