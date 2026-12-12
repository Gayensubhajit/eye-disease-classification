#!/usr/bin/env python3
"""
scripts/analyze_v10_m5c.py

Comprehensive read-only analyzer for V10 M5-C Bounded Selective Co-Adaptation (Seed 42):
  - Evaluates M5C-01..04 against Seed 42 references (E2E Base M3-01, E2E Swin M3-02,
    E2E MFG M4-03, Frozen H01..H04, and Prob_50_50_Base_Swin) on identical N=560 val images.
  - Paired bootstrap CIs (n=2000) & exact McNemar accuracy p-values for all key contrasts.
  - Pairwise prediction agreement/complementarity & 50/50 probability ensemble of M5C-01+M5C-02.
  - Learning dynamics (Epochs 1..10) & train-val overfitting gaps + Stage 4 parameter drift.
  - 9-class P/R/F1/AUPRC, confusion matrices, and 8-class non-CSCR sensitivity decomposition.
  - Standardized CUDA FP32 end-to-end inference latency benchmark (bs=1 and bs=4).
  - Applies pre-registered promotion rule (>= +0.50 pp over strongest matched standalone control).
"""

import csv
import json
import os
import sys
import time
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

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v10_m5c import build_m5c_model, load_manifest
from src.train import get_cuda_memory_stats, set_seed

PHASE_A_MANIFEST = PROJECT_ROOT / "configs/m5_phase_a_manifest.yaml"
PHASE_B_JSON = PROJECT_ROOT / "outputs/v10_m5_phase_b_analysis.json"
OUT_JSON = PROJECT_ROOT / "outputs/v10_m5c_analysis.json"


def load_predictions_csv(csv_path: Path, class_names: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    y_true, y_pred, probs, paths = [], [], [], []
    prob_cols = [f"prob_{c}" for c in class_names]
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            paths.append(row["image_path"])
            y_true.append(int(row["true_label_idx"]))
            y_pred.append(int(row["predicted_label_idx"]))
            probs.append([float(row[c]) for c in prob_cols])
    return np.array(y_true), np.array(y_pred), np.array(probs), paths


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray, class_names: List[str]) -> dict:
    num_c = len(class_names)
    yt_oh = np.eye(num_c)[y_true]
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=list(range(num_c)), zero_division=0)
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
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    non_cscr_f1s = [pc[c]["f1"] for c in class_names if "Central Serous" not in c]
    return {
        "macro_f1": macro_f1,
        "non_cscr_8class_mean_f1": float(np.mean(non_cscr_f1s)),
        "cscr_contribution_to_macro_f1": float(pc[class_names[0]]["f1"] / num_c),
        "accuracy": float(np.mean(y_pred == y_true)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_auprc": float(average_precision_score(yt_oh, probs, average="macro")),
        "macro_auc": float(roc_auc_score(yt_oh, probs, average="macro", multi_class="ovr")),
        "nominal_cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(num_c))).tolist(),
        "per_class": pc,
    }


def _fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, k: int = 9) -> float:
    cm = np.bincount(k * y_true + y_pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    denom = 2 * tp + (cm.sum(axis=0) - tp) + (cm.sum(axis=1) - tp)
    f1s = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)
    return float(f1s.mean())


def paired_comparison(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_resamples: int = 2000, seed: int = 42) -> dict:
    # Verify fast macro-F1 matches sklearn exactly
    f1_a = float(f1_score(y_true, pred_a, average="macro", zero_division=0))
    f1_b = float(f1_score(y_true, pred_b, average="macro", zero_division=0))
    assert abs(_fast_macro_f1(y_true, pred_a) - f1_a) < 1e-12
    assert abs(_fast_macro_f1(y_true, pred_b) - f1_b) < 1e-12

    rng = np.random.default_rng(seed)
    n = len(y_true)
    acc_a = float(np.mean(pred_a == y_true))
    acc_b = float(np.mean(pred_b == y_true))

    f1_diffs = np.empty(n_resamples, dtype=np.float64)
    acc_diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        pa = pred_a[idx]
        pb = pred_b[idx]
        f1_diffs[i] = _fast_macro_f1(yt, pa) - _fast_macro_f1(yt, pb)
        acc_diffs[i] = np.mean(pa == yt) - np.mean(pb == yt)

    ca = pred_a == y_true
    cb = pred_b == y_true
    a_only = int(np.sum(ca & ~cb))
    b_only = int(np.sum(~ca & cb))
    shared_err = int(np.sum(~ca & ~cb))
    p_raw = 1.0 if (a_only + b_only) == 0 else float(binomtest(min(a_only, b_only), n=a_only + b_only, p=0.5).pvalue)
    return {
        "delta_macro_f1": f1_a - f1_b,
        "macro_f1_diff_95ci": [float(np.percentile(f1_diffs, 2.5)), float(np.percentile(f1_diffs, 97.5))],
        "delta_accuracy": acc_a - acc_b,
        "accuracy_diff_95ci": [float(np.percentile(acc_diffs, 2.5)), float(np.percentile(acc_diffs, 97.5))],
        "disagreement_rate": float(np.mean(pred_a != pred_b)),
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "shared_incorrect": shared_err,
        "mcnemar_raw_p_accuracy": p_raw,
    }


def benchmark_m5c_latency(manifest: dict) -> dict:
    """Measure end-to-end CUDA FP32 image-to-logits latency & inference VRAM for trained M5C-01..04 checkpoints."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(42)
    results = {}
    warmup, reps = 20, 100

    for cond in manifest["conditions"]:
        cid = cond["id"]
        ckpt_path = PROJECT_ROOT / cond["output_dir"] / "best_model.pth"
        model, _ = build_m5c_model(cond, manifest, torch.device("cpu"))
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
        model.load_state_dict(state, strict=True)
        model = model.to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False

        entry = {"total_params": int(sum(p.numel() for p in model.parameters()))}
        for bs in (1, 4):
            x = torch.randn(bs, 3, 224, 224, device=device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                for _ in range(warmup):
                    _ = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_list = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    _ = model(x)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t_list.append((time.perf_counter() - t0) * 1000.0)
            mem = get_cuda_memory_stats(device)
            mean_ms = float(np.mean(t_list))
            sd_ms = float(np.std(t_list, ddof=1))
            entry[f"bs{bs}"] = {
                "ms_per_batch_mean": round(mean_ms, 3),
                "ms_per_batch_sd": round(sd_ms, 3),
                "ms_per_image": round(mean_ms / bs, 3),
                "throughput_img_per_sec": round(1000.0 * bs / mean_ms, 2),
                "peak_cuda_allocated_mib": round(float(mem["peak_cuda_allocated_mib"]), 2),
                "peak_cuda_reserved_mib": round(float(mem["peak_cuda_reserved_mib"]), 2),
            }
        results[cid] = entry
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[LATENCY] {cid:8s} | params={entry['total_params']:10,d} | "
            f"bs=1: {entry['bs1']['ms_per_image']:.2f} ms/img (res={entry['bs1']['peak_cuda_reserved_mib']:.0f} MiB) | "
            f"bs=4: {entry['bs4']['ms_per_image']:.2f} ms/img ({entry['bs4']['throughput_img_per_sec']:.1f} img/s, res={entry['bs4']['peak_cuda_reserved_mib']:.0f} MiB)"
        )
    return results


def main() -> None:
    manifest = load_manifest()
    ma = yaml.safe_load(PHASE_A_MANIFEST.read_text())
    phase_b_agg = json.loads(PHASE_B_JSON.read_text())["group_aggregates"] if PHASE_B_JSON.exists() else {}
    class_names = manifest["data"]["class_names"]

    # Map Seed 42 reference directories
    ref_dirs = {
        "M3-01_E2E_Base": PROJECT_ROOT / "outputs/m3_clean_9class_b01_convnext_small_224_seed42",
        "M3-02_E2E_Swin": PROJECT_ROOT / "outputs/m3_clean_9class_b05_swin_tiny_224_seed42",
        "M4-03_E2E_MFG": PROJECT_ROOT / "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42",
    }
    for cond in ma["conditions"]:
        if cond["id"] in ("H01", "H02", "H03", "H04", "H06", "H08"):
            ref_dirs[f"{cond['id']}_Frozen_s42"] = PROJECT_ROOT / cond["output_dir"]

    preds_cache = {}
    models_summary = {}

    for cond in manifest["conditions"]:
        cid = cond["id"]
        odir = PROJECT_ROOT / cond["output_dir"]
        yt, yp, prob, paths = load_predictions_csv(odir / "val_predictions.csv", class_names)
        assert len(yt) == 560
        preds_cache[cid] = (yt, yp, prob, paths)
        metrics = compute_all_metrics(yt, yp, prob, class_names)
        summary = json.loads((odir / "val_evaluation_summary.json").read_text())
        hist = json.loads((odir / "training_history.json").read_text())
        best_ep_entry = hist[int(summary["best_epoch"]) - 1]
        final_ep_entry = hist[-1]
        models_summary[cid] = {
            "id": cid,
            "name": cond["name"],
            "mode": cond["mode"],
            "best_epoch": summary["best_epoch"],
            "training_time_minutes": summary["training_time_minutes"],
            "peak_cuda_allocated_mib": summary["peak_cuda_allocated_mib"],
            "peak_cuda_reserved_mib": summary["peak_cuda_reserved_mib"],
            "checkpoint_sha256": summary["checkpoint_sha256"],
            "parameter_audit": summary["parameter_audit"],
            "best_checkpoint_rel_param_drift": summary["best_checkpoint_rel_param_drift"],
            "metrics": metrics,
            "learning_dynamics": {
                "ep1_train_loss": hist[0]["train_loss"],
                "ep1_train_f1": hist[0]["train_macro_f1"],
                "ep1_val_loss": hist[0]["val_loss"],
                "ep1_val_f1": hist[0]["val_metrics"]["macro_f1"],
                "best_ep_train_loss": best_ep_entry["train_loss"],
                "best_ep_train_f1": best_ep_entry["train_macro_f1"],
                "best_ep_val_loss": best_ep_entry["val_loss"],
                "best_ep_val_f1": best_ep_entry["val_metrics"]["macro_f1"],
                "best_ep_train_val_f1_gap": best_ep_entry["train_macro_f1"] - best_ep_entry["val_metrics"]["macro_f1"],
                "ep10_train_loss": final_ep_entry["train_loss"],
                "ep10_train_f1": final_ep_entry["train_macro_f1"],
                "ep10_val_loss": final_ep_entry["val_loss"],
                "ep10_val_f1": final_ep_entry["val_metrics"]["macro_f1"],
                "ep10_train_val_f1_gap": final_ep_entry["train_macro_f1"] - final_ep_entry["val_metrics"]["macro_f1"],
                "curve": [
                    {
                        "epoch": h["epoch"],
                        "backbone_lr": h["backbone_lr"],
                        "head_lr": h["head_lr"],
                        "train_loss": h["train_loss"],
                        "train_f1": h["train_macro_f1"],
                        "val_loss": h["val_loss"],
                        "val_f1": h["val_metrics"]["macro_f1"],
                    }
                    for h in hist
                ],
            },
        }

    ref_yt, _, _, ref_paths = preds_cache["M5C-01"]
    for rname, rdir in ref_dirs.items():
        yt, yp, prob, paths = load_predictions_csv(rdir / "val_predictions.csv", class_names)
        assert paths == ref_paths and np.array_equal(yt, ref_yt)
        preds_cache[rname] = (yt, yp, prob, paths)
        models_summary[rname] = {"id": rname, "metrics": compute_all_metrics(yt, yp, prob, class_names)}

    # Seed 42 50/50 E2E Base + Swin probability average
    p50 = 0.5 * preds_cache["M3-01_E2E_Base"][2] + 0.5 * preds_cache["M3-02_E2E_Swin"][2]
    pred50 = np.argmax(p50, axis=1)
    preds_cache["Prob_50_50_Base_Swin_s42"] = (ref_yt, pred50, p50, ref_paths)
    models_summary["Prob_50_50_Base_Swin_s42"] = {"id": "Prob_50_50_Base_Swin_s42", "metrics": compute_all_metrics(ref_yt, pred50, p50, class_names)}

    # Equal-weight M5C-01 + M5C-02 probability average diagnostic
    p_m5c_12 = 0.5 * preds_cache["M5C-01"][2] + 0.5 * preds_cache["M5C-02"][2]
    pred_m5c_12 = np.argmax(p_m5c_12, axis=1)
    preds_cache["Prob_50_50_M5C01_M5C02"] = (ref_yt, pred_m5c_12, p_m5c_12, ref_paths)
    models_summary["Prob_50_50_M5C01_M5C02"] = {"id": "Prob_50_50_M5C01_M5C02", "metrics": compute_all_metrics(ref_yt, pred_m5c_12, p_m5c_12, class_names)}

    # Key paired comparisons
    pair_specs = [
        ("M5C-04", "M5C-01"),
        ("M5C-04", "M5C-02"),
        ("M5C-04", "M5C-03"),
        ("M5C-04", "H04_Frozen_s42"),
        ("M5C-04", "M4-03_E2E_MFG"),
        ("M5C-04", "M3-02_E2E_Swin"),
        ("M5C-04", "M3-01_E2E_Base"),
        ("M5C-04", "Prob_50_50_Base_Swin_s42"),
        ("M5C-04", "Prob_50_50_M5C01_M5C02"),
        ("M5C-03", "M4-03_E2E_MFG"),
        ("M5C-03", "H02_Frozen_s42"),
        ("M5C-03", "M5C-01"),
        ("M5C-03", "M5C-02"),
        ("M5C-02", "M3-02_E2E_Swin"),
        ("M5C-02", "H03_Frozen_s42"),
        ("M5C-01", "M3-01_E2E_Base"),
        ("M5C-01", "H01_Frozen_s42"),
        ("M5C-01", "M5C-02"),
    ]
    comparisons = {}
    for a, b in pair_specs:
        pa = preds_cache[a][1]
        pb = preds_cache[b][1]
        comp = paired_comparison(ref_yt, pa, pb, n_resamples=2000, seed=42)
        ma_m = models_summary[a]["metrics"]
        mb_m = models_summary[b]["metrics"]
        comp["delta_non_cscr_8class_mean_f1"] = ma_m["non_cscr_8class_mean_f1"] - mb_m["non_cscr_8class_mean_f1"]
        comp["delta_cscr_f1"] = (
            ma_m["per_class"][class_names[0]]["f1"] - mb_m["per_class"][class_names[0]]["f1"]
        )
        comparisons[f"{a}__minus__{b}"] = comp

    # Promotion rule evaluation
    single_controls = ["M5C-01", "M5C-02", "M5C-03"]
    strongest_ctrl = max(single_controls, key=lambda x: models_summary[x]["metrics"]["macro_f1"])
    strongest_ctrl_f1 = models_summary[strongest_ctrl]["metrics"]["macro_f1"]
    m5c04_f1 = models_summary["M5C-04"]["metrics"]["macro_f1"]
    h04_f1 = models_summary["H04_Frozen_s42"]["metrics"]["macro_f1"]
    m403_f1 = models_summary["M4-03_E2E_MFG"]["metrics"]["macro_f1"]
    margin_over_strongest_ctrl = (m5c04_f1 - strongest_ctrl_f1) * 100.0
    promotion_eval = {
        "strongest_matched_control": strongest_ctrl,
        "strongest_matched_control_macro_f1": strongest_ctrl_f1,
        "m5c04_macro_f1": m5c04_f1,
        "margin_pp_over_strongest_control": margin_over_strongest_ctrl,
        "margin_pp_over_h04_frozen_s42": (m5c04_f1 - h04_f1) * 100.0,
        "margin_pp_over_m403_e2e_s42": (m5c04_f1 - m403_f1) * 100.0,
        "meets_0_5pp_promotion_rule_vs_controls": bool(margin_over_strongest_ctrl >= 0.50),
        "beats_h04_frozen": bool(m5c04_f1 > h04_f1),
        "beats_m403_e2e": bool(m5c04_f1 > m403_f1),
    }

    latency = benchmark_m5c_latency(manifest)
    out = {
        "models_summary": models_summary,
        "comparisons": comparisons,
        "promotion_evaluation": promotion_eval,
        "latency_benchmark": latency,
        "m5_phase_b_3seed_anchors": {
            k: {
                "macro_f1_mean": v["macro_f1"]["mean"],
                "macro_f1_sd": v["macro_f1"]["sd"],
                "balanced_acc_mean": v["balanced_accuracy"]["mean"],
            }
            for k, v in phase_b_agg.items()
            if k in ("E2E_ConvNeXt_MFG", "E2E_Swin_Tiny", "E2E_ConvNeXt_Base", "H01", "H02", "H03", "H04", "H08")
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved complete M5-C analysis to {OUT_JSON}")
    for k in ["M3-01_E2E_Base", "M3-02_E2E_Swin", "M4-03_E2E_MFG", "H01_Frozen_s42", "H02_Frozen_s42", "H03_Frozen_s42", "H04_Frozen_s42", "M5C-01", "M5C-02", "M5C-03", "M5C-04", "Prob_50_50_M5C01_M5C02"]:
        m = models_summary[k]["metrics"]
        print(
            f"{k:24s} | F1={m['macro_f1']*100:.2f}% | 8cls={m['non_cscr_8class_mean_f1']*100:.2f}% | "
            f"Acc={m['accuracy']*100:.2f}% | BAcc={m['balanced_accuracy']*100:.2f}% | "
            f"AUPRC={m['macro_auprc']*100:.2f}% | AUROC={m['macro_auc']*100:.2f}%"
        )
    print("\nPromotion rule check:", json.dumps(promotion_eval, indent=2))


if __name__ == "__main__":
    main()

