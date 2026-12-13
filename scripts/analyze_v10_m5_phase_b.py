#!/usr/bin/env python3
"""
scripts/analyze_v10_m5_phase_b.py

Comprehensive read-only multi-seed analyzer for V10 M5 Phase B (Parts F, G, H, I, J):
  - Multi-seed scoreboard across Seeds 42, 1337, 2026 for H01, H02, H03, H04, H06, H08
    alongside E2E references (ConvNeXt Base, Swin-Tiny, ConvNeXt+MFG) & 50/50 Base+Swin
  - Paired bootstrap CIs & McNemar comparisons for all primary comparisons (Part F)
  - Classifier learning dynamics & train-val Macro-F1 overfitting gaps across all 18 runs (Part G)
  - Multi-seed hybrid branch/gate diagnostics for H08, H04, and H06 (Part H)
  - Controlled 3-checkpoint probability ensembles vs individual means & 3ckpt(MFG) (Part I)
  - Standardized CUDA FP32 end-to-end image-to-logits inference latency benchmark (Part J)
"""

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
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

from src.models.backbone import build_model
from src.models.hybrid import AMCTFusionClassifier, build_hybrid_head
from src.train import get_cuda_memory_stats, set_seed

PHASE_A_MANIFEST = PROJECT_ROOT / "configs/m5_phase_a_manifest.yaml"
PHASE_B_MANIFEST = PROJECT_ROOT / "configs/m5_phase_b_manifest.yaml"
OUT_JSON = PROJECT_ROOT / "outputs/v10_m5_phase_b_analysis.json"

SEEDS = [42, 1337, 2026]
COND_IDS = ["H01", "H02", "H03", "H04", "H06", "H08"]

E2E_DIRS = {
    "E2E_ConvNeXt_Base": {
        42: "outputs/m3_clean_9class_b01_convnext_small_224_seed42",
        1337: "outputs/m3_clean_9class_b01_convnext_small_224_seed1337",
        2026: "outputs/m3_clean_9class_b01_convnext_small_224_seed2026",
    },
    "E2E_Swin_Tiny": {
        42: "outputs/m3_clean_9class_b05_swin_tiny_224_seed42",
        1337: "outputs/m3_clean_9class_b05_swin_tiny_224_seed1337",
        2026: "outputs/m3_clean_9class_b05_swin_tiny_224_seed2026",
    },
    "E2E_ConvNeXt_MFG": {
        42: "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42",
        1337: "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed1337",
        2026: "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed2026",
    },
}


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


def resolve_m5_dir(cid: str, seed: int, ma: dict, mb: dict) -> Path:
    if seed == 42:
        for c in ma["conditions"]:
            if c["id"] == cid:
                return PROJECT_ROOT / c["output_dir"]
    else:
        for c in mb["conditions"]:
            if c["id"] == cid:
                slug = c["name"].lower()
                return PROJECT_ROOT / f"outputs/m5_phase_b_{cid.lower()}_{slug}_seed{seed}"
    raise ValueError(f"Unknown condition {cid} seed {seed}")


def get_seed_caches(seed: int, ma: dict, mb: dict) -> Tuple[dict, dict]:
    if seed == 42:
        c = torch.load(PROJECT_ROOT / ma["data"]["embeddings_cache"], map_location="cpu", weights_only=False)
        tr = {"labels": c["train"]["labels"], "embeddings": {k: c["train"][k] for k in ("convnext_base", "convnext_mfg", "swin_tiny")}}
        va = {"labels": c["val"]["labels"], "embeddings": {k: c["val"][k] for k in ("convnext_base", "convnext_mfg", "swin_tiny")}}
        return tr, va
    scfg = mb["seeds"][seed]
    tr_raw = torch.load(PROJECT_ROOT / scfg["train_cache"], map_location="cpu", weights_only=False)
    va_raw = torch.load(PROJECT_ROOT / scfg["val_cache"], map_location="cpu", weights_only=False)
    return tr_raw, va_raw


def evaluate_train_gap_and_dynamics(cid: str, seed: int, out_dir: Path, tr_cache: dict, va_cache: dict) -> dict:
    hist = json.loads((out_dir / "training_history.json").read_text())
    cfg = yaml.safe_load((out_dir / "config_resolved.yaml").read_text())
    head, branch_target = build_hybrid_head(cfg)
    ckpt = torch.load(out_dir / "best_model.pth", map_location="cpu", weights_only=False)
    head.load_state_dict(ckpt["model_state_dict"])
    head.eval()

    y_tr = tr_cache["labels"].numpy()
    y_va = va_cache["labels"].numpy()
    mcfg = cfg["model"]

    def run_eval_split(cache_split: dict):
        embs = cache_split["embeddings"]
        with torch.no_grad():
            if branch_target == "cnn_only":
                logits = head(embs[mcfg["cnn_branch"]])
            elif branch_target == "trans_only":
                logits = head(embs[mcfg["trans_branch"]])
            else:
                logits = head(embs[mcfg["cnn_branch"]], embs[mcfg["trans_branch"]])
        probs = torch.softmax(logits, dim=1).numpy()
        preds = np.argmax(probs, axis=1)
        yt = cache_split["labels"].numpy()
        return {
            "loss": float(nn.CrossEntropyLoss()(logits, cache_split["labels"]).item()),
            "macro_f1": float(f1_score(yt, preds, average="macro", zero_division=0)),
            "accuracy": float(np.mean(preds == yt)),
        }

    best_train = run_eval_split(tr_cache)
    best_val = run_eval_split(va_cache)

    ep50_path = out_dir / "epoch50_model.pth"
    ep50_train = None
    if ep50_path.exists():
        ckpt50 = torch.load(ep50_path, map_location="cpu", weights_only=False)
        head.load_state_dict(ckpt50["model_state_dict"])
        ep50_train = run_eval_split(tr_cache)

    val_f1s = [float(e["val_metrics"]["macro_f1"]) for e in hist]
    val_accs = [float(e["val_metrics"]["accuracy"]) for e in hist]
    val_aucs = [float(e["val_metrics"]["macro_auc"]) for e in hist]
    val_auprcs = [float(e["val_metrics"]["macro_auprc"]) for e in hist]
    val_losses = [float(e["val_loss"]) for e in hist]
    tr_losses = [float(e["train_loss"]) for e in hist]

    best_f1_idx = int(np.argmax(val_f1s))
    min_vloss_idx = int(np.argmin(val_losses))
    max_auc_idx = int(np.argmax(val_aucs))
    max_auprc_idx = int(np.argmax(val_auprcs))

    return {
        "best_f1_epoch": best_f1_idx + 1,
        "min_val_loss_epoch": min_vloss_idx + 1,
        "max_val_auc_epoch": max_auc_idx + 1,
        "max_val_auprc_epoch": max_auprc_idx + 1,
        "train_at_best_f1_ep": best_train,
        "val_at_best_f1_ep": best_val,
        "train_val_f1_gap_at_best_ep": best_train["macro_f1"] - best_val["macro_f1"],
        "train_at_ep50": ep50_train,
        "ep50_metrics": {
            "train_loss": tr_losses[-1],
            "val_loss": val_losses[-1],
            "val_macro_f1": val_f1s[-1],
            "val_acc": val_accs[-1],
            "val_auc": val_aucs[-1],
            "val_auprc": val_auprcs[-1],
        },
        "at_best_f1_ep_metrics": {
            "train_loss": tr_losses[best_f1_idx],
            "val_loss": val_losses[best_f1_idx],
            "val_macro_f1": val_f1s[best_f1_idx],
            "val_auc": val_aucs[best_f1_idx],
            "val_auprc": val_auprcs[best_f1_idx],
        },
        "ranking_delta_ep50_minus_best_f1_ep": {
            "delta_val_macro_f1": val_f1s[-1] - val_f1s[best_f1_idx],
            "delta_val_auc": val_aucs[-1] - val_aucs[best_f1_idx],
            "delta_val_auprc": val_auprcs[-1] - val_auprcs[best_f1_idx],
            "delta_val_loss": val_losses[-1] - val_losses[best_f1_idx],
        },
    }


def evaluate_hybrid_diagnostics(cid: str, out_dir: Path, va_cache: dict, class_names: List[str]) -> dict:
    cfg = yaml.safe_load((out_dir / "config_resolved.yaml").read_text())
    head, _ = build_hybrid_head(cfg)
    ckpt = torch.load(out_dir / "best_model.pth", map_location="cpu", weights_only=False)
    head.load_state_dict(ckpt["model_state_dict"])
    head.eval()

    embs = va_cache["embeddings"]
    xc = embs[cfg["model"]["cnn_branch"]]
    xs = embs[cfg["model"]["trans_branch"]]
    labels = va_cache["labels"].numpy()

    with torch.no_grad():
        zc = head.proj_cnn(xc)
        zs = head.proj_trans(xs)
        zc_norm = torch.linalg.vector_norm(zc, dim=1)
        zs_norm = torch.linalg.vector_norm(zs, dim=1)

        if cid == "H08":
            gate_data = torch.load(out_dir / "val_gate_activations.pt", map_location="cpu", weights_only=False)
            g = gate_data["g"].numpy()
            gzc_n = gate_data["g_zc_norm"].numpy()
            mgzs_n = gate_data["1mg_zs_norm"].numpy()
            rel_cnn_share = gzc_n / (gzc_n + mgzs_n + 1e-8)
            suppression = {}
            for mode in ("both", "cnn_only", "trans_only", "equal_half"):
                logits, _ = head.forward_with_details(xc, xs, branch_mode=mode)
                preds = np.argmax(torch.softmax(logits, dim=1).numpy(), axis=1)
                suppression[mode] = {
                    "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
                    "accuracy": float(np.mean(preds == labels)),
                }
            per_class_share = {}
            for idx, cname in enumerate(class_names):
                m = labels == idx
                per_class_share[cname] = {
                    "gate_mean": float(np.mean(g[m])),
                    "cnn_rel_share": float(np.mean(rel_cnn_share[m])),
                }
            return {
                "gate_mean": float(np.mean(g)),
                "gate_sd": float(np.std(g)),
                "intermediate_0_2_to_0_8": float(np.mean((g >= 0.2) & (g <= 0.8))),
                "sat_lt_0_1": float(np.mean(g < 0.1)),
                "sat_gt_0_9": float(np.mean(g > 0.9)),
                "zc_norm_mean": float(zc_norm.mean().item()),
                "zs_norm_mean": float(zs_norm.mean().item()),
                "cnn_rel_contrib_mean": float(np.mean(rel_cnn_share)),
                "cnn_rel_contrib_sd": float(np.std(rel_cnn_share, ddof=1)),
                "branch_suppression": suppression,
                "per_class_gate": per_class_share,
            }

        # Comparable read-only diagnostics for H04 (Concat) & H06 (Matched MLP)
        if cid == "H04":
            w = head.classifier[2].weight  # (9, 512)
            def forward_cat(a, b):
                return head.classifier(torch.cat([a, b], dim=-1))
        else:  # H06
            w = head.fusion_mlp[1].weight  # (194, 512)
            def forward_cat(a, b):
                return head.classifier(head.fusion_mlp(torch.cat([a, b], dim=-1)))

        w_cnn_norm = float(torch.linalg.norm(w[:, :256]).item())
        w_trans_norm = float(torch.linalg.norm(w[:, 256:]).item())
        # Linear signal norms ||W_cnn @ z_c||_2 vs ||W_trans @ z_s||_2 per sample
        sig_cnn = torch.linalg.vector_norm(zc @ w[:, :256].T, dim=1)
        sig_trans = torch.linalg.vector_norm(zs @ w[:, 256:].T, dim=1)
        rel_cnn_sig = (sig_cnn / (sig_cnn + sig_trans + 1e-8)).numpy()

        suppression = {}
        zeros = torch.zeros_like(zc)
        for mode, (a, b) in (
            ("both", (zc, zs)),
            ("cnn_only", (zc, zeros)),
            ("trans_only", (zeros, zs)),
        ):
            logits = forward_cat(a, b)
            preds = np.argmax(torch.softmax(logits, dim=1).numpy(), axis=1)
            suppression[mode] = {
                "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
                "accuracy": float(np.mean(preds == labels)),
            }

        return {
            "zc_norm_mean": float(zc_norm.mean().item()),
            "zs_norm_mean": float(zs_norm.mean().item()),
            "w_cnn_frobenius": w_cnn_norm,
            "w_trans_frobenius": w_trans_norm,
            "w_cnn_share": w_cnn_norm / (w_cnn_norm + w_trans_norm),
            "cnn_signal_share_mean": float(np.mean(rel_cnn_sig)),
            "cnn_signal_share_sd": float(np.std(rel_cnn_sig, ddof=1)),
            "branch_suppression": suppression,
        }


def benchmark_end_to_end_latency(ma: dict) -> dict:
    """Standardized CUDA FP32 end-to-end image-to-logits latency & VRAM benchmark (Seed 42 checkpoints)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(42)

    def load_enc(rel_dir: str):
        d = PROJECT_ROOT / rel_dir
        cfg = yaml.safe_load((d / "config_resolved.yaml").read_text())
        cfg["model"]["pretrained"] = False
        m = build_model(cfg)
        m.load_state_dict(torch.load(d / "best_model.pth", map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
        return m

    def load_head(cid: str):
        d = resolve_m5_dir(cid, 42, ma, {})
        cfg = yaml.safe_load((d / "config_resolved.yaml").read_text())
        h, bt = build_hybrid_head(cfg)
        h.load_state_dict(torch.load(d / "best_model.pth", map_location="cpu", weights_only=False)["model_state_dict"])
        h.eval()
        return h, bt

    configs_to_bench = [
        ("E2E_ConvNeXt_MFG", lambda: load_enc("outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42")),
        ("E2E_ConvNeXt_Base", lambda: load_enc("outputs/m3_clean_9class_b01_convnext_small_224_seed42")),
        ("E2E_Swin_Tiny", lambda: load_enc("outputs/m3_clean_9class_b05_swin_tiny_224_seed42")),
        ("H01_Frozen_Single", lambda: AMCTFusionClassifier(load_enc("outputs/m3_clean_9class_b01_convnext_small_224_seed42"), None, load_head("H01")[0], "cnn_only")),
        ("H03_Frozen_Swin", lambda: AMCTFusionClassifier(None, load_enc("outputs/m3_clean_9class_b05_swin_tiny_224_seed42"), load_head("H03")[0], "trans_only")),
        ("H04_Dual_Concat", lambda: AMCTFusionClassifier(load_enc("outputs/m3_clean_9class_b01_convnext_small_224_seed42"), load_enc("outputs/m3_clean_9class_b05_swin_tiny_224_seed42"), load_head("H04")[0], "dual")),
        ("H06_Dual_MatchedMLP", lambda: AMCTFusionClassifier(load_enc("outputs/m3_clean_9class_b01_convnext_small_224_seed42"), load_enc("outputs/m3_clean_9class_b05_swin_tiny_224_seed42"), load_head("H06")[0], "dual")),
        ("H08_Dual_Gated", lambda: AMCTFusionClassifier(load_enc("outputs/m3_clean_9class_b01_convnext_small_224_seed42"), load_enc("outputs/m3_clean_9class_b05_swin_tiny_224_seed42"), load_head("H08")[0], "dual")),
    ]

    results = {}
    warmup, reps = 20, 100
    for name, builder in configs_to_bench:
        model = builder().to(device)
        model.eval()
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
        results[name] = entry
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[LATENCY] {name:20s} | params={entry['total_params']:10,d} | "
            f"bs=1: {entry['bs1']['ms_per_image']:.2f} ms/img (res={entry['bs1']['peak_cuda_reserved_mib']:.0f} MiB) | "
            f"bs=4: {entry['bs4']['ms_per_image']:.2f} ms/img ({entry['bs4']['throughput_img_per_sec']:.1f} img/s, res={entry['bs4']['peak_cuda_reserved_mib']:.0f} MiB)"
        )
    return results


def main():
    ma = yaml.safe_load(PHASE_A_MANIFEST.read_text())
    mb = yaml.safe_load(PHASE_B_MANIFEST.read_text())
    class_names = mb["data"]["class_names"]

    preds_cache = {}
    per_run = {}
    group_aggregates = {}

    # 1. Load E2E references
    for gname, sdict in E2E_DIRS.items():
        per_run[gname] = {}
        for seed in SEEDS:
            d = PROJECT_ROOT / sdict[seed]
            s = json.loads((d / "val_evaluation_summary.json").read_text())
            assert s.get("test_evaluated") is False
            yt, yp, prob, paths = load_predictions_csv(d / "val_predictions.csv", class_names)
            preds_cache[(gname, seed)] = (yt, yp, prob, paths)
            per_run[gname][str(seed)] = {
                "best_epoch": int(s["best_epoch"]),
                "checkpoint_sha256": s["checkpoint_sha256"],
                **compute_all_metrics(yt, yp, prob, class_names),
            }

    # Same-seed 50/50 Base+Swin
    per_run["Prob_50_50_Base_Swin"] = {}
    ref_yt, _, _, ref_paths = preds_cache[("E2E_ConvNeXt_Base", 42)]
    for seed in SEEDS:
        _, _, pr_b, _ = preds_cache[("E2E_ConvNeXt_Base", seed)]
        _, _, pr_s, _ = preds_cache[("E2E_Swin_Tiny", seed)]
        p_avg = 0.5 * pr_b + 0.5 * pr_s
        pred_avg = np.argmax(p_avg, axis=1)
        preds_cache[("Prob_50_50_Base_Swin", seed)] = (ref_yt, pred_avg, p_avg, ref_paths)
        per_run["Prob_50_50_Base_Swin"][str(seed)] = compute_all_metrics(ref_yt, pred_avg, p_avg, class_names)

    # 2. Load M5 H01, H02, H03, H04, H06, H08 across all 3 seeds + dynamics + diagnostics
    learning_dynamics = {}
    hybrid_diagnostics = {}
    seed_caches = {s: get_seed_caches(s, ma, mb) for s in SEEDS}

    for cid in COND_IDS:
        per_run[cid] = {}
        learning_dynamics[cid] = {}
        if cid in ("H04", "H06", "H08"):
            hybrid_diagnostics[cid] = {}
        for seed in SEEDS:
            d = resolve_m5_dir(cid, seed, ma, mb)
            s = json.loads((d / "val_evaluation_summary.json").read_text())
            assert s.get("test_evaluated") is False
            yt, yp, prob, paths = load_predictions_csv(d / "val_predictions.csv", class_names)
            assert np.array_equal(yt, ref_yt) and paths == ref_paths
            preds_cache[(cid, seed)] = (yt, yp, prob, paths)

            per_run[cid][str(seed)] = {
                "best_epoch": int(s["best_epoch"]),
                "head_trainable_params": s["head_trainable_params"],
                "head_train_seconds": s["head_train_seconds"],
                "peak_cuda_allocated_mib": s["peak_cuda_allocated_mib"],
                "peak_cuda_reserved_mib": s["peak_cuda_reserved_mib"],
                "checkpoint_sha256": s["checkpoint_sha256"],
                **compute_all_metrics(yt, yp, prob, class_names),
            }
            tr_c, va_c = seed_caches[seed]
            learning_dynamics[cid][str(seed)] = evaluate_train_gap_and_dynamics(cid, seed, d, tr_c, va_c)
            if cid in ("H04", "H06", "H08"):
                hybrid_diagnostics[cid][str(seed)] = evaluate_hybrid_diagnostics(cid, d, va_c, class_names)

    # 3. 3-seed aggregates
    all_groups = list(E2E_DIRS.keys()) + ["Prob_50_50_Base_Swin"] + COND_IDS
    for gname in all_groups:
        agg = {}
        for k in ("macro_f1", "accuracy", "balanced_accuracy", "macro_auprc", "macro_auc", "nominal_cohen_kappa"):
            vals = [per_run[gname][str(s)][k] for s in SEEDS]
            agg[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "seeds": vals}
        if gname in COND_IDS:
            agg["best_epochs"] = [per_run[gname][str(s)]["best_epoch"] for s in SEEDS]
            agg["head_train_seconds"] = {
                "mean": float(np.mean([per_run[gname][str(s)]["head_train_seconds"] for s in SEEDS])),
                "values": [per_run[gname][str(s)]["head_train_seconds"] for s in SEEDS],
            }
            agg["peak_cuda_allocated_mib"] = max(per_run[gname][str(s)]["peak_cuda_allocated_mib"] for s in SEEDS)
            agg["peak_cuda_reserved_mib"] = max(per_run[gname][str(s)]["peak_cuda_reserved_mib"] for s in SEEDS)
        agg["per_class"] = {}
        for c in class_names:
            agg["per_class"][c] = {
                "support": per_run[gname]["42"]["per_class"][c]["support"],
                "precision_mean": float(np.mean([per_run[gname][str(s)]["per_class"][c]["precision"] for s in SEEDS])),
                "precision_sd": float(np.std([per_run[gname][str(s)]["per_class"][c]["precision"] for s in SEEDS], ddof=1)),
                "recall_mean": float(np.mean([per_run[gname][str(s)]["per_class"][c]["recall"] for s in SEEDS])),
                "recall_sd": float(np.std([per_run[gname][str(s)]["per_class"][c]["recall"] for s in SEEDS], ddof=1)),
                "f1_mean": float(np.mean([per_run[gname][str(s)]["per_class"][c]["f1"] for s in SEEDS])),
                "f1_sd": float(np.std([per_run[gname][str(s)]["per_class"][c]["f1"] for s in SEEDS], ddof=1)),
                "auprc_mean": float(np.mean([per_run[gname][str(s)]["per_class"][c]["auprc"] for s in SEEDS])),
            }
        group_aggregates[gname] = agg

    # 4. Part F: Matched seed-wise comparisons
    matched_specs = [
        ("H04", "H01"),
        ("H04", "H03"),
        ("H04", "E2E_ConvNeXt_Base"),
        ("H04", "E2E_Swin_Tiny"),
        ("H04", "E2E_ConvNeXt_MFG"),
        ("H04", "Prob_50_50_Base_Swin"),
        ("H08", "H04"),
        ("H08", "H06"),
        ("H06", "H04"),
        ("H01", "E2E_ConvNeXt_Base"),
        ("H02", "E2E_ConvNeXt_MFG"),
        ("H03", "E2E_Swin_Tiny"),
    ]
    matched_comparisons = {}
    for a, b in matched_specs:
        key = f"{a}__minus__{b}"
        per_seed = {}
        df1s, daccs = [], []
        for seed in SEEDS:
            _, pa, _, _ = preds_cache[(a, seed)]
            _, pb, _, _ = preds_cache[(b, seed)]
            comp = paired_comparison(ref_yt, pa, pb, n_resamples=2000, seed=42)
            per_seed[str(seed)] = comp
            df1s.append(comp["delta_macro_f1"])
            daccs.append(comp["delta_accuracy"])
        matched_comparisons[key] = {
            "per_seed": per_seed,
            "mean_delta_macro_f1": float(np.mean(df1s)),
            "sd_delta_macro_f1": float(np.std(df1s, ddof=1)),
            "mean_delta_accuracy": float(np.mean(daccs)),
            "sd_delta_accuracy": float(np.std(daccs, ddof=1)),
        }

    # 5. Part I: Controlled 3-checkpoint probability ensembles
    ensembles_3ckpt = {}
    ens_preds = {}
    for gname in ["E2E_ConvNeXt_Base", "E2E_Swin_Tiny", "E2E_ConvNeXt_MFG"] + COND_IDS:
        avg_p = np.mean([preds_cache[(gname, s)][2] for s in SEEDS], axis=0)
        avg_pred = np.argmax(avg_p, axis=1)
        ens_preds[gname] = avg_pred
        m = compute_all_metrics(ref_yt, avg_pred, avg_p, class_names)
        ind_mean_f1 = group_aggregates[gname]["macro_f1"]["mean"]
        ensembles_3ckpt[gname] = {
            **m,
            "individual_3seed_mean_f1": ind_mean_f1,
            "ensemble_gain_over_ind_mean": m["macro_f1"] - ind_mean_f1,
        }

    ensemble_comparisons = {}
    for gname in COND_IDS:
        ensemble_comparisons[f"3ckpt_{gname}__minus__3ckpt_E2E_ConvNeXt_MFG"] = paired_comparison(
            ref_yt, ens_preds[gname], ens_preds["E2E_ConvNeXt_MFG"], n_resamples=2000, seed=42
        )
    ensemble_comparisons["3ckpt_H04__minus__3ckpt_H01"] = paired_comparison(
        ref_yt, ens_preds["H04"], ens_preds["H01"], n_resamples=2000, seed=42
    )
    ensemble_comparisons["3ckpt_H08__minus__3ckpt_H04"] = paired_comparison(
        ref_yt, ens_preds["H08"], ens_preds["H04"], n_resamples=2000, seed=42
    )

    # 6. Part J: End-to-end CUDA inference latency benchmark
    latency_bench = benchmark_end_to_end_latency(ma)

    out = {
        "per_run": per_run,
        "group_aggregates": group_aggregates,
        "matched_comparisons": matched_comparisons,
        "learning_dynamics": learning_dynamics,
        "hybrid_diagnostics": hybrid_diagnostics,
        "ensembles_3ckpt": ensembles_3ckpt,
        "ensemble_comparisons": ensemble_comparisons,
        "end_to_end_latency_benchmark": latency_bench,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved complete M5 Phase B analysis to {OUT_JSON}")
    for g in ["E2E_ConvNeXt_Base", "E2E_Swin_Tiny", "E2E_ConvNeXt_MFG"] + COND_IDS:
        ag = group_aggregates[g]
        ens_f1 = ensembles_3ckpt[g]["macro_f1"] * 100
        print(
            f"{g:18s} | 3-seed F1={ag['macro_f1']['mean']*100:.2f}% ± {ag['macro_f1']['sd']*100:.2f}pp | "
            f"Acc={ag['accuracy']['mean']*100:.2f}% | BAcc={ag['balanced_accuracy']['mean']*100:.2f}% | "
            f"AUPRC={ag['macro_auprc']['mean']*100:.2f}% | AUROC={ag['macro_auc']['mean']*100:.2f}% | 3ckpt={ens_f1:.2f}%"
        )


if __name__ == "__main__":
    main()
