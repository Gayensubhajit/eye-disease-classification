#!/usr/bin/env python3
"""
scripts/analyze_v10_m4_phase_b.py

Comprehensive read-only post-training analyzer for V10 M4 Phase B:
  - Part E: Checkpoint MFG diagnostics (gamma, parameter L2 deltas vs seeded init,
            validation residual norm ratio R = ||gamma*F(x)||_2 / (||x||_2 + eps),
            branch scale weights, and post-hoc checkpoint gradient sensitivity).
  - Part F: Matched 3-seed evaluation of ConvNeXt+MFG Stage 4 (M4-03, M4-04, M4-05)
            vs canonical ConvNeXt-Small (M3-01, M3-05, M3-09) & Swin-Tiny (M3-02, M3-06, M3-10).
  - Part G: Exploratory validation-only same-seed and 6-checkpoint complementarity of
            (ConvNeXt+MFG + Swin) vs (ConvNeXt + Swin).

Strictly validation-only (N=560); enforces test_evaluated == False across all runs.
"""

import csv
import hashlib
import json
import os
import sys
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
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import create_dataloaders
from src.models.backbone import build_model
from src.train import set_seed

OUT_JSON = PROJECT_ROOT / "outputs/v10_m4_phase_b_analysis.json"

SEEDS = [42, 1337, 2026]

RUN_GROUPS = {
    "ConvNeXt_Base": {
        42: ("M3-01", "outputs/m3_clean_9class_b01_convnext_small_224_seed42"),
        1337: ("M3-05", "outputs/m3_clean_9class_b01_convnext_small_224_seed1337"),
        2026: ("M3-09", "outputs/m3_clean_9class_b01_convnext_small_224_seed2026"),
    },
    "Swin_Tiny": {
        42: ("M3-02", "outputs/m3_clean_9class_b05_swin_tiny_224_seed42"),
        1337: ("M3-06", "outputs/m3_clean_9class_b05_swin_tiny_224_seed1337"),
        2026: ("M3-10", "outputs/m3_clean_9class_b05_swin_tiny_224_seed2026"),
    },
    "ConvNeXt_MFG": {
        42: ("M4-03", "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42"),
        1337: ("M4-04", "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed1337"),
        2026: ("M4-05", "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed2026"),
    },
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


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> dict:
    yt_onehot = np.eye(len(EXPECTED_CLASSES))[y_true]
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(EXPECTED_CLASSES))), zero_division=0
    )
    pc = {}
    for idx, cname in enumerate(EXPECTED_CLASSES):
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
        "macro_auprc": float(average_precision_score(yt_onehot, probs, average="macro")),
        "macro_auc": float(roc_auc_score(yt_onehot, probs, average="macro", multi_class="ovr")),
        "nominal_cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "per_class": pc,
    }


def run_mfg_checkpoint_diagnostics() -> dict:
    """Part E: Read-only diagnostics on saved M4-03, M4-04, M4-05 checkpoints."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eps = 1e-8
    diagnostics = {}

    for seed in SEEDS:
        matrix_id, rel_dir = RUN_GROUPS["ConvNeXt_MFG"][seed]
        out_dir = PROJECT_ROOT / rel_dir
        cfg_path = out_dir / "config_resolved.yaml"
        ckpt_path = out_dir / "best_model.pth"
        with open(cfg_path, "r") as f:
            cfg = yaml.safe_load(f)

        # Fresh seeded initialization baseline for exact delta inspection
        set_seed(seed)
        init_model = build_model(cfg)
        init_mfg_state = {
            k: v.detach().cpu().clone()
            for k, v in init_model.backbone.refinement_module.state_dict().items()
        }
        del init_model

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = build_model(cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)
        trained_mfg_state = {
            k: v.detach().cpu().clone()
            for k, v in model.backbone.refinement_module.state_dict().items()
        }

        # 1. Parameter change relative to initialization (trainable params)
        param_deltas = {}
        total_sq_delta = 0.0
        total_sq_init = 0.0
        for name, p_tr in model.backbone.refinement_module.named_parameters():
            t_init = init_mfg_state[name].float()
            t_fin = trained_mfg_state[name].float()
            diff_norm = float(torch.linalg.vector_norm(t_fin - t_init).item())
            init_norm = float(torch.linalg.vector_norm(t_init).item())
            fin_norm = float(torch.linalg.vector_norm(t_fin).item())
            param_deltas[name] = {
                "init_l2": init_norm,
                "final_l2": fin_norm,
                "delta_l2": diff_norm,
                "rel_delta": diff_norm / (init_norm + eps) if init_norm > 0 else None,
            }
            if name != "gamma":
                total_sq_delta += diff_norm ** 2
                total_sq_init += init_norm ** 2

        non_gamma_rel_change = (total_sq_delta ** 0.5) / ((total_sq_init ** 0.5) + eps)

        # 2. Relative residual magnitude R = ||gamma * F(x)||_2 / (||x||_2 + eps) on all 560 val images
        set_seed(seed)
        train_loader, val_loader, test_loader = create_dataloaders(cfg, load_test=False)
        assert test_loader is None

        model.eval()
        mfg = model.backbone.refinement_module
        r_vals = []
        fx_norms = []
        x_norms = []
        gate_weights_list = []

        with torch.no_grad():
            for imgs, _ in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                # Forward through ConvNeXt backbone up to Stage 4 output x
                x = model.backbone.stem(imgs)
                x = model.backbone.stages[0](x)
                x = model.backbone.stages[1](x)
                x = model.backbone.stages[2](x)
                x = model.backbone.stages[3](x)

                # Inspect internal MFG terms explicitly (mirroring MultiScaleFocalGlobalRefinement.forward)
                z = mfg.act(mfg.bn_in(mfg.in_proj(x)))
                f_focal = mfg.act(mfg.bn_focal(mfg.focal_branch(z)))
                f_meso = mfg.act(mfg.bn_meso(mfg.meso_branch(z)))
                pool_h = z.mean(dim=3, keepdim=True)
                pool_w = z.mean(dim=2, keepdim=True)
                f_global = mfg.act(mfg.bn_global(mfg.global_proj(pool_h + pool_w)))
                scale_weights = torch.softmax(mfg.gate(z), dim=1)  # (B, 3, 1, 1)
                f_routed = (
                    scale_weights[:, 0:1] * f_focal
                    + scale_weights[:, 1:2] * f_meso
                    + scale_weights[:, 2:3] * f_global
                )
                fx = mfg.bn_out(mfg.out_proj(f_routed))
                delta = mfg.gamma * fx

                # Per-sample L2 norms across (C, H, W)
                x_flat_norm = torch.linalg.vector_norm(x.flatten(1), ord=2, dim=1)
                d_flat_norm = torch.linalg.vector_norm(delta.flatten(1), ord=2, dim=1)
                ratio = d_flat_norm / (x_flat_norm + eps)

                x_norms.extend(x_flat_norm.cpu().tolist())
                fx_norms.extend(d_flat_norm.cpu().tolist())
                r_vals.extend(ratio.cpu().tolist())
                gate_weights_list.append(scale_weights.squeeze(-1).squeeze(-1).cpu().numpy())

        r_arr = np.array(r_vals, dtype=np.float64)
        gw_arr = np.concatenate(gate_weights_list, axis=0)

        # 3. Post-hoc read-only checkpoint gradient sensitivity on 1 training batch
        model.train()
        criterion = nn.CrossEntropyLoss()
        imgs_tr, labels_tr = next(iter(train_loader))
        model.zero_grad()
        loss_tr = criterion(model(imgs_tr.to(device)), labels_tr.to(device))
        loss_tr.backward()
        gamma_grad_posthoc = float(mfg.gamma.grad.abs().item())
        branch_grad_l2_posthoc = float(
            sum((p.grad.detach() ** 2).sum().item() for p in mfg.parameters() if p.grad is not None) ** 0.5
        )
        model.zero_grad()

        diagnostics[matrix_id] = {
            "seed": seed,
            "best_epoch": int(ckpt.get("epoch", 0)),
            "gamma_initial": 0.0,
            "gamma_learned": float(mfg.gamma.item()),
            "non_gamma_relative_l2_change": float(non_gamma_rel_change),
            "parameter_deltas": param_deltas,
            "val_residual_ratio_R": {
                "n_val_images": int(len(r_arr)),
                "mean": float(np.mean(r_arr)),
                "sd": float(np.std(r_arr, ddof=1)),
                "median": float(np.median(r_arr)),
                "p10": float(np.percentile(r_arr, 10)),
                "p90": float(np.percentile(r_arr, 90)),
                "min": float(np.min(r_arr)),
                "max": float(np.max(r_arr)),
            },
            "val_x_l2_mean": float(np.mean(x_norms)),
            "val_gamma_fx_l2_mean": float(np.mean(fx_norms)),
            "val_scale_gate_weights_mean": {
                "w_focal": float(np.mean(gw_arr[:, 0])),
                "w_meso": float(np.mean(gw_arr[:, 1])),
                "w_global": float(np.mean(gw_arr[:, 2])),
            },
            "val_scale_gate_weights_sd": {
                "w_focal": float(np.std(gw_arr[:, 0], ddof=1)),
                "w_meso": float(np.std(gw_arr[:, 1], ddof=1)),
                "w_global": float(np.std(gw_arr[:, 2], ddof=1)),
            },
            "posthoc_checkpoint_1batch_grad_sensitivity": {
                "gamma_abs_grad": gamma_grad_posthoc,
                "total_mfg_grad_l2": branch_grad_l2_posthoc,
                "note": "Evaluated post-hoc on saved best_model.pth without modifying weights; historical per-step gradients were not logged during training.",
            },
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return diagnostics


def main():
    preds_cache = {}
    per_run = {}
    group_aggregates = {}

    for group_name, seed_map in RUN_GROUPS.items():
        per_run[group_name] = {}
        scalar_lists = {
            k: []
            for k in (
                "macro_f1",
                "accuracy",
                "balanced_accuracy",
                "macro_auprc",
                "macro_auc",
                "nominal_cohen_kappa",
                "training_time_minutes",
            )
        }
        pc_collect = {
            c: {"precision": [], "recall": [], "f1": [], "auprc": [], "support": None}
            for c in EXPECTED_CLASSES
        }
        allocs, reserves, best_epochs = [], [], []

        for seed in SEEDS:
            matrix_id, rel_dir = seed_map[seed]
            out_dir = PROJECT_ROOT / rel_dir
            summary = json.loads((out_dir / "val_evaluation_summary.json").read_text())
            if summary.get("test_evaluated") is not False:
                raise RuntimeError(f"QUARANTINE VIOLATION for {matrix_id}")
            hist = json.loads((out_dir / "training_history.json").read_text())
            if len(hist) != 25:
                raise RuntimeError(f"Expected 25 epochs for {matrix_id}, found {len(hist)}")

            yt, yp, prob, imgs = load_predictions_csv(out_dir / "val_predictions.csv")
            if len(yt) != 560:
                raise RuntimeError(f"Expected 560 rows for {matrix_id}, got {len(yt)}")
            preds_cache[(group_name, seed)] = (yt, yp, prob, imgs)

            metrics = compute_all_metrics(yt, yp, prob)
            sha = summary.get("checkpoint_sha256") or sha256_file(out_dir / "best_model.pth")
            pa = summary.get("peak_cuda_allocated_mib")
            pr = summary.get("peak_cuda_reserved_mib")
            if pa is not None:
                allocs.append(float(pa))
            if pr is not None:
                reserves.append(float(pr))
            best_epochs.append(int(summary["best_epoch"]))

            # Learning curve checkpoints (epochs 1, 5, 10, 15, 20, 25)
            milestones = {}
            for ep_num in (1, 5, 10, 15, 20, 25):
                rec = hist[ep_num - 1]
                vm = rec["val_metrics"]
                milestones[str(ep_num)] = {
                    "train_loss": float(rec["train_loss"]),
                    "val_loss": float(rec["val_loss"]),
                    "val_macro_f1": float(vm["macro_f1"]),
                    "val_acc": float(vm["accuracy"]),
                }

            per_run[group_name][str(seed)] = {
                "matrix_id": matrix_id,
                "seed": seed,
                "best_epoch": int(summary["best_epoch"]),
                "training_time_minutes": float(summary["training_time_minutes"]),
                "train_duration_minutes": summary.get("train_duration_minutes"),
                "val_duration_minutes": summary.get("val_duration_minutes"),
                "peak_cuda_allocated_mib": pa,
                "peak_cuda_reserved_mib": pr,
                "numerical_instability_events": summary.get("numerical_instability_events"),
                "checkpoint_sha256": sha,
                "test_evaluated": summary["test_evaluated"],
                "learning_curve_milestones": milestones,
                **metrics,
            }

            for k in ("macro_f1", "accuracy", "balanced_accuracy", "macro_auprc", "macro_auc", "nominal_cohen_kappa"):
                scalar_lists[k].append(metrics[k])
            scalar_lists["training_time_minutes"].append(float(summary["training_time_minutes"]))
            for c in EXPECTED_CLASSES:
                pc_collect[c]["support"] = metrics["per_class"][c]["support"]
                for mkey in ("precision", "recall", "f1", "auprc"):
                    pc_collect[c][mkey].append(metrics["per_class"][c][mkey])

        agg = {"best_epochs": best_epochs}
        for k, vals in scalar_lists.items():
            agg[k] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)),
                "seeds": vals,
            }
        agg["peak_cuda_allocated_mib"] = {"max": max(allocs) if allocs else None, "values": allocs}
        agg["peak_cuda_reserved_mib"] = {"max": max(reserves) if reserves else None, "values": reserves}
        agg["per_class"] = {
            c: {
                "support": pc_collect[c]["support"],
                "precision_mean": float(np.mean(pc_collect[c]["precision"])),
                "precision_sd": float(np.std(pc_collect[c]["precision"], ddof=1)),
                "recall_mean": float(np.mean(pc_collect[c]["recall"])),
                "recall_sd": float(np.std(pc_collect[c]["recall"], ddof=1)),
                "f1_mean": float(np.mean(pc_collect[c]["f1"])),
                "f1_sd": float(np.std(pc_collect[c]["f1"], ddof=1)),
                "auprc_mean": float(np.mean(pc_collect[c]["auprc"])),
                "auprc_sd": float(np.std(pc_collect[c]["auprc"], ddof=1)),
            }
            for c in EXPECTED_CLASSES
        }
        group_aggregates[group_name] = agg

    # Verify identical 560 validation order across all 9 checkpoints
    ref_yt, _, _, ref_imgs = preds_cache[("ConvNeXt_MFG", 42)]
    for gk, (yt, _, _, imgs) in preds_cache.items():
        assert np.array_equal(yt, ref_yt), f"y_true mismatch in {gk}"
        assert imgs == ref_imgs, f"image_path ordering mismatch in {gk}"

    # Part F: Matched seed-wise differences & paired validation bootstraps
    matched_diffs = {}
    for ref_group in ("ConvNeXt_Base", "Swin_Tiny"):
        per_seed = {}
        f1_deltas = []
        acc_deltas = []
        raw_ps = []
        for seed in SEEDS:
            _, yp_mfg, _, _ = preds_cache[("ConvNeXt_MFG", seed)]
            _, yp_ref, _, _ = preds_cache[(ref_group, seed)]
            boot = paired_bootstrap_ci(ref_yt, yp_mfg, yp_ref, n_resamples=2000, seed=42)
            c1 = yp_mfg == ref_yt
            c2 = yp_ref == ref_yt
            b = int(np.sum(c1 & ~c2))
            c = int(np.sum(~c1 & c2))
            p_raw = exact_mcnemar_p(b, c)
            raw_ps.append(p_raw)
            f1_deltas.append(boot["macro_f1_diff_obs"])
            acc_deltas.append(boot["accuracy_diff_obs"])
            per_seed[str(seed)] = {
                "direction": f"ConvNeXt_MFG - {ref_group} (Seed {seed})",
                **boot,
                "mfg_only_correct": b,
                "ref_only_correct": c,
                "shared_incorrect": int(np.sum(~c1 & ~c2)),
                "disagreement_rate": float(np.mean(yp_mfg != yp_ref)),
                "mcnemar_raw_p": p_raw,
            }
        adj_ps = holm_bonferroni(raw_ps)
        for idx_s, seed in enumerate(SEEDS):
            per_seed[str(seed)]["mcnemar_holm_p_3seeds"] = adj_ps[idx_s]
        matched_diffs[f"MFG_minus_{ref_group}"] = {
            "per_seed": per_seed,
            "mean_delta_macro_f1": float(np.mean(f1_deltas)),
            "sd_delta_macro_f1": float(np.std(f1_deltas, ddof=1)),
            "mean_delta_accuracy": float(np.mean(acc_deltas)),
            "sd_delta_accuracy": float(np.std(acc_deltas, ddof=1)),
        }

    # Within-architecture 3-checkpoint probability ensembles & paired bootstraps
    ens_3ckpt = {}
    ens_3ckpt_preds = {}
    ens_3ckpt_probs = {}
    for gname in RUN_GROUPS:
        avg_prob = np.mean([preds_cache[(gname, s)][2] for s in SEEDS], axis=0)
        avg_pred = np.argmax(avg_prob, axis=1)
        ens_3ckpt_probs[gname] = avg_prob
        ens_3ckpt_preds[gname] = avg_pred
        ens_3ckpt[gname] = compute_all_metrics(ref_yt, avg_pred, avg_prob)

    ens_3ckpt_comparisons = {}
    for ref_group in ("ConvNeXt_Base", "Swin_Tiny"):
        pm = ens_3ckpt_preds["ConvNeXt_MFG"]
        pr = ens_3ckpt_preds[ref_group]
        c1 = pm == ref_yt
        c2 = pr == ref_yt
        b = int(np.sum(c1 & ~c2))
        c = int(np.sum(~c1 & c2))
        ens_3ckpt_comparisons[f"3ckpt_MFG_minus_3ckpt_{ref_group}"] = {
            **paired_bootstrap_ci(ref_yt, pm, pr, n_resamples=2000, seed=42),
            "mfg_3ckpt_only_correct": b,
            "ref_3ckpt_only_correct": c,
            "shared_incorrect": int(np.sum(~c1 & ~c2)),
            "mcnemar_raw_p": exact_mcnemar_p(b, c),
        }

    # Part G: Exploratory Same-Seed & 6-Checkpoint Fusion with Swin-Tiny
    same_seed_fusion = {"ConvNeXt_Base__plus__Swin_Tiny": {}, "ConvNeXt_MFG__plus__Swin_Tiny": {}}
    for cnn_group, label in (
        ("ConvNeXt_Base", "ConvNeXt_Base__plus__Swin_Tiny"),
        ("ConvNeXt_MFG", "ConvNeXt_MFG__plus__Swin_Tiny"),
    ):
        f1s, accs, deltas_vs_swin = [], [], []
        for seed in SEEDS:
            _, yp_cnn, pr_cnn, _ = preds_cache[(cnn_group, seed)]
            _, yp_swin, pr_swin, _ = preds_cache[("Swin_Tiny", seed)]
            ens_p = 0.5 * pr_cnn + 0.5 * pr_swin
            ens_pred = np.argmax(ens_p, axis=1)
            m = compute_all_metrics(ref_yt, ens_pred, ens_p)
            swin_f1 = per_run["Swin_Tiny"][str(seed)]["macro_f1"]
            c1 = yp_cnn == ref_yt
            c2 = yp_swin == ref_yt
            b_cnn = int(np.sum(c1 & ~c2))
            c_swin = int(np.sum(~c1 & c2))
            shared_wrong = int(np.sum(~c1 & ~c2))
            same_seed_fusion[label][str(seed)] = {
                "macro_f1": m["macro_f1"],
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "delta_f1_vs_swin_seed": m["macro_f1"] - swin_f1,
                "disagreement_rate": float(np.mean(yp_cnn != yp_swin)),
                "cnn_only_correct": b_cnn,
                "swin_only_correct": c_swin,
                "shared_incorrect": shared_wrong,
                "mcnemar_raw_p": exact_mcnemar_p(b_cnn, c_swin),
                "per_class": m["per_class"],
            }
            f1s.append(m["macro_f1"])
            accs.append(m["accuracy"])
            deltas_vs_swin.append(m["macro_f1"] - swin_f1)
        same_seed_fusion[label]["summary"] = {
            "mean_macro_f1": float(np.mean(f1s)),
            "sd_macro_f1": float(np.std(f1s, ddof=1)),
            "mean_accuracy": float(np.mean(accs)),
            "mean_delta_f1_vs_swin": float(np.mean(deltas_vs_swin)),
        }

    # 6-checkpoint equal-weight ensembles
    ens_6ckpt = {}
    for cnn_group, label in (
        ("ConvNeXt_Base", "6ckpt_ConvNeXt_Base__plus__Swin_Tiny"),
        ("ConvNeXt_MFG", "6ckpt_ConvNeXt_MFG__plus__Swin_Tiny"),
    ):
        probs_6 = [preds_cache[(cnn_group, s)][2] for s in SEEDS] + [
            preds_cache[("Swin_Tiny", s)][2] for s in SEEDS
        ]
        avg_6 = np.mean(probs_6, axis=0)
        pred_6 = np.argmax(avg_6, axis=1)
        m6 = compute_all_metrics(ref_yt, pred_6, avg_6)
        pcnn_3 = ens_3ckpt_preds[cnn_group] == ref_yt
        pswin_3 = ens_3ckpt_preds["Swin_Tiny"] == ref_yt
        ens_6ckpt[label] = {
            **m6,
            "cnn_3ckpt_only_correct": int(np.sum(pcnn_3 & ~pswin_3)),
            "swin_3ckpt_only_correct": int(np.sum(~pcnn_3 & pswin_3)),
            "shared_incorrect_3ckpt": int(np.sum(~pcnn_3 & ~pswin_3)),
            "bootstrap_vs_3ckpt_swin": paired_bootstrap_ci(
                ref_yt, pred_6, ens_3ckpt_preds["Swin_Tiny"], n_resamples=2000, seed=42
            ),
        }

    # Difference between the two 6-checkpoint ensembles
    p_6base = np.argmax(
        np.mean([preds_cache[("ConvNeXt_Base", s)][2] for s in SEEDS] + [preds_cache[("Swin_Tiny", s)][2] for s in SEEDS], axis=0),
        axis=1,
    )
    p_6mfg = np.argmax(
        np.mean([preds_cache[("ConvNeXt_MFG", s)][2] for s in SEEDS] + [preds_cache[("Swin_Tiny", s)][2] for s in SEEDS], axis=0),
        axis=1,
    )
    ens_6ckpt["6ckpt_MFG_minus_6ckpt_Base_bootstrap"] = paired_bootstrap_ci(ref_yt, p_6mfg, p_6base, n_resamples=2000, seed=42)

    diagnostics = run_mfg_checkpoint_diagnostics()

    output = {
        "per_run": per_run,
        "group_aggregates": group_aggregates,
        "matched_seed_differences": matched_diffs,
        "within_arch_3ckpt": ens_3ckpt,
        "within_arch_3ckpt_comparisons": ens_3ckpt_comparisons,
        "same_seed_swin_fusion": same_seed_fusion,
        "combined_6ckpt_swin_fusion": ens_6ckpt,
        "mfg_diagnostics": diagnostics,
    }
    OUT_JSON.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved M4 Phase B analysis to {OUT_JSON}")
    for gname in RUN_GROUPS:
        ag = group_aggregates[gname]
        print(
            f"{gname:14s} | F1={ag['macro_f1']['mean']*100:.2f}% ± {ag['macro_f1']['sd']*100:.2f}pp | "
            f"Acc={ag['accuracy']['mean']*100:.2f}% | BAcc={ag['balanced_accuracy']['mean']*100:.2f}% | "
            f"AUPRC={ag['macro_auprc']['mean']*100:.2f}% | AUROC={ag['macro_auc']['mean']*100:.2f}%"
        )


if __name__ == "__main__":
    main()
