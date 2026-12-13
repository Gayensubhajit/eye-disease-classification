#!/usr/bin/env python3
"""
scripts/analyze_v10_m6.py

Comprehensive read-only multi-seed analyzer for V10 M6 (Parts F, G, H):
  - Evaluates 4 selective architectures across Seeds 42, 1337, 2026 (12 runs) alongside
    E2E references (ConvNeXt Base, Swin-Tiny, ConvNeXt+MFG), Frozen H04/H08, and
    same-seed 50/50 Selective CNN + Swin probability averaging.
  - Reports 3-seed Mean +/- Sample SD, 8-class non-CSCR sensitivity decomposition,
    learning dynamics, thermal telemetry, VRAM, and inference latency.
  - Computes 2,000-resample paired bootstrap 95% CIs + raw AND Holm-Bonferroni
    adjusted McNemar p-values.
  - Evaluates the 6 predetermined controlled validation probability ensembles (Part G)
    and checks the +0.50 pp provisional promotion threshold (Part H).
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_v10_m5_phase_b import E2E_DIRS, resolve_m5_dir
from scripts.analyze_v10_m5c import _fast_macro_f1, compute_all_metrics, load_predictions_csv, paired_comparison
from scripts.run_v10_m6 import build_m6_model, load_manifest
from src.train import get_cuda_memory_stats, set_seed

SEEDS = [42, 1337, 2026]
SELECTIVE_GROUPS = ["Selective_ConvNeXt", "Selective_Swin", "Selective_MFG", "Selective_Hybrid"]
PHASE_A_MANIFEST = PROJECT_ROOT / "configs/m5_phase_a_manifest.yaml"
PHASE_B_MANIFEST = PROJECT_ROOT / "configs/m5_phase_b_manifest.yaml"
M5C_MANIFEST = PROJECT_ROOT / "configs/m5c_manifest.yaml"
OUT_JSON = PROJECT_ROOT / "outputs/v10_m6_analysis.json"


def holm_adjust(p_values: List[float]) -> List[float]:
    """Exact step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def collect_run_dirs(m6_manifest: dict, m5c_manifest: dict, ma: dict, mb: dict) -> Dict[Tuple[str, int], Path]:
    dirs: Dict[Tuple[str, int], Path] = {}
    for cond in m5c_manifest["conditions"]:
        grp = {
            "M5C-01": "Selective_ConvNeXt",
            "M5C-02": "Selective_Swin",
            "M5C-03": "Selective_MFG",
            "M5C-04": "Selective_Hybrid",
        }[cond["id"]]
        dirs[(grp, 42)] = PROJECT_ROOT / cond["output_dir"]

    for cond in m6_manifest["conditions"]:
        dirs[(cond["group"], int(cond["seed"]))] = PROJECT_ROOT / cond["output_dir"]

    for e2e_name, sdict in E2E_DIRS.items():
        for s, rel in sdict.items():
            dirs[(e2e_name, int(s))] = PROJECT_ROOT / rel

    for hid, gname in (("H04", "Frozen_H04"), ("H08", "Frozen_H08")):
        for s in SEEDS:
            dirs[(gname, s)] = resolve_m5_dir(hid, s, ma, mb)
    return dirs


def aggregate_group(per_seed_runs: Dict[int, dict], class_names: List[str]) -> dict:
    scalars = [
        "macro_f1",
        "non_cscr_8class_mean_f1",
        "cscr_contribution_to_macro_f1",
        "accuracy",
        "balanced_accuracy",
        "macro_auprc",
        "macro_auc",
        "nominal_cohen_kappa",
    ]
    agg: dict = {}
    for sc in scalars:
        vals = [per_seed_runs[s]["metrics"][sc] for s in SEEDS]
        agg[sc] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "min": float(min(vals)), "max": float(max(vals))}

    times = [per_seed_runs[s]["training_time_minutes"] for s in SEEDS if per_seed_runs[s].get("training_time_minutes") is not None]
    if times:
        agg["training_time_minutes"] = {"mean": float(np.mean(times)), "sd": float(np.std(times, ddof=1))}
    allocs = [per_seed_runs[s]["peak_cuda_allocated_mib"] for s in SEEDS if per_seed_runs[s].get("peak_cuda_allocated_mib") is not None]
    resvs = [per_seed_runs[s]["peak_cuda_reserved_mib"] for s in SEEDS if per_seed_runs[s].get("peak_cuda_reserved_mib") is not None]
    if allocs:
        agg["peak_cuda_allocated_mib_max"] = float(max(allocs))
    if resvs:
        agg["peak_cuda_reserved_mib_max"] = float(max(resvs))

    agg["per_class"] = {}
    for c in class_names:
        agg["per_class"][c] = {
            "support": per_seed_runs[42]["metrics"]["per_class"][c]["support"],
            "precision_mean": float(np.mean([per_seed_runs[s]["metrics"]["per_class"][c]["precision"] for s in SEEDS])),
            "precision_sd": float(np.std([per_seed_runs[s]["metrics"]["per_class"][c]["precision"] for s in SEEDS], ddof=1)),
            "recall_mean": float(np.mean([per_seed_runs[s]["metrics"]["per_class"][c]["recall"] for s in SEEDS])),
            "recall_sd": float(np.std([per_seed_runs[s]["metrics"]["per_class"][c]["recall"] for s in SEEDS], ddof=1)),
            "f1_mean": float(np.mean([per_seed_runs[s]["metrics"]["per_class"][c]["f1"] for s in SEEDS])),
            "f1_sd": float(np.std([per_seed_runs[s]["metrics"]["per_class"][c]["f1"] for s in SEEDS], ddof=1)),
            "auprc_mean": float(np.mean([per_seed_runs[s]["metrics"]["per_class"][c]["auprc"] for s in SEEDS])),
        }
    return agg


def benchmark_selective_latency(m6_manifest: dict) -> dict:
    """Measure standardized CUDA FP32 bs=1 and bs=4 image-to-logits latency for Seed 1337 M6-01..04 checkpoints."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(42)
    results = {}
    warmup, reps = 20, 100
    for cond in m6_manifest["conditions"][:4]:
        grp = cond["group"]
        ckpt_path = PROJECT_ROOT / cond["output_dir"] / "best_model.pth"
        model, _ = build_m6_model(cond, m6_manifest, torch.device("cpu"))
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
            entry[f"bs{bs}"] = {
                "ms_per_image": round(mean_ms / bs, 3),
                "throughput_img_per_sec": round(1000.0 * bs / mean_ms, 2),
                "peak_cuda_allocated_mib": round(float(mem["peak_cuda_allocated_mib"]), 2),
                "peak_cuda_reserved_mib": round(float(mem["peak_cuda_reserved_mib"]), 2),
            }
        results[grp] = entry
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[LATENCY] {grp:18s} | params={entry['total_params']:10,d} | "
            f"bs=1: {entry['bs1']['ms_per_image']:.2f} ms (res={entry['bs1']['peak_cuda_reserved_mib']:.0f} MiB) | "
            f"bs=4: {entry['bs4']['ms_per_image']:.2f} ms ({entry['bs4']['throughput_img_per_sec']:.1f} img/s)"
        )
    return results


def main() -> None:
    m6_manifest = load_manifest()
    m5c_manifest = yaml.safe_load(M5C_MANIFEST.read_text())
    ma = yaml.safe_load(PHASE_A_MANIFEST.read_text())
    mb = yaml.safe_load(PHASE_B_MANIFEST.read_text())
    class_names = m6_manifest["data"]["class_names"]

    all_groups = SELECTIVE_GROUPS + [
        "E2E_ConvNeXt_Base",
        "E2E_Swin_Tiny",
        "E2E_ConvNeXt_MFG",
        "Frozen_H04",
        "Frozen_H08",
    ]
    run_dirs = collect_run_dirs(m6_manifest, m5c_manifest, ma, mb)

    preds_cache = {}
    per_group_runs: Dict[str, Dict[int, dict]] = {g: {} for g in all_groups}
    ref_yt, ref_paths = None, None

    for grp in all_groups:
        for s in SEEDS:
            odir = run_dirs[(grp, s)]
            yt, yp, prob, paths = load_predictions_csv(odir / "val_predictions.csv", class_names)
            assert len(yt) == 560
            if ref_yt is None:
                ref_yt, ref_paths = yt, paths
            else:
                assert np.array_equal(yt, ref_yt) and paths == ref_paths
            preds_cache[(grp, s)] = (yt, yp, prob, paths)
            metrics = compute_all_metrics(yt, yp, prob, class_names)
            summary_p = odir / "val_evaluation_summary.json"
            hist_p = odir / "training_history.json"
            summary = json.loads(summary_p.read_text()) if summary_p.exists() else {}
            hist = json.loads(hist_p.read_text()) if hist_p.exists() else []

            run_rec: dict = {
                "experiment_id": summary.get("experiment_id", f"{grp}_s{s}"),
                "best_epoch": summary.get("best_epoch"),
                "training_time_minutes": summary.get("training_time_minutes"),
                "peak_cuda_allocated_mib": summary.get("peak_cuda_allocated_mib"),
                "peak_cuda_reserved_mib": summary.get("peak_cuda_reserved_mib"),
                "checkpoint_sha256": summary.get("checkpoint_sha256"),
                "thermal_telemetry": summary.get("thermal_telemetry"),
                "parameter_audit": summary.get("parameter_audit"),
                "metrics": metrics,
            }
            if hist and summary.get("best_epoch"):
                b_ep = hist[int(summary["best_epoch"]) - 1]
                f_ep = hist[-1]
                if "train_macro_f1" in b_ep:
                    run_rec["learning_dynamics"] = {
                        "best_ep_train_f1": b_ep["train_macro_f1"],
                        "best_ep_val_f1": b_ep["val_metrics"]["macro_f1"],
                        "best_ep_gap": b_ep["train_macro_f1"] - b_ep["val_metrics"]["macro_f1"],
                        "ep_final_train_f1": f_ep["train_macro_f1"],
                        "ep_final_val_f1": f_ep["val_metrics"]["macro_f1"],
                        "ep_final_gap": f_ep["train_macro_f1"] - f_ep["val_metrics"]["macro_f1"],
                        "best_ep_train_loss": b_ep["train_loss"],
                        "best_ep_val_loss": b_ep["val_loss"],
                    }
            per_group_runs[grp][s] = run_rec

    # Compute SameSeed_Selective_CNN_Swin_50_50
    per_group_runs["SameSeed_Selective_CNN_Swin_50_50"] = {}
    for s in SEEDS:
        p50 = 0.5 * preds_cache[("Selective_ConvNeXt", s)][2] + 0.5 * preds_cache[("Selective_Swin", s)][2]
        pred50 = np.argmax(p50, axis=1)
        preds_cache[("SameSeed_Selective_CNN_Swin_50_50", s)] = (ref_yt, pred50, p50, ref_paths)
        per_group_runs["SameSeed_Selective_CNN_Swin_50_50"][s] = {
            "experiment_id": f"Sel_50_50_s{s}",
            "metrics": compute_all_metrics(ref_yt, pred50, p50, class_names),
        }

    group_aggregates = {g: aggregate_group(per_group_runs[g], class_names) for g in per_group_runs}

    # Part F: Matched seed-wise paired comparisons + raw & Holm-adjusted McNemar p-values
    pair_specs = [
        ("Selective_Hybrid", "Selective_ConvNeXt"),
        ("Selective_Hybrid", "Selective_Swin"),
        ("Selective_Hybrid", "Selective_MFG"),
        ("Selective_Hybrid", "E2E_ConvNeXt_MFG"),
        ("Selective_Hybrid", "E2E_ConvNeXt_Base"),
        ("Selective_Hybrid", "E2E_Swin_Tiny"),
        ("Selective_Hybrid", "Frozen_H04"),
        ("Selective_Hybrid", "Frozen_H08"),
        ("Selective_Hybrid", "SameSeed_Selective_CNN_Swin_50_50"),
        ("Selective_ConvNeXt", "E2E_ConvNeXt_Base"),
        ("Selective_Swin", "E2E_Swin_Tiny"),
        ("Selective_MFG", "E2E_ConvNeXt_MFG"),
    ]
    matched_comparisons = {}
    raw_p_flat = []
    flat_keys = []
    for a, b in pair_specs:
        key = f"{a}__minus__{b}"
        per_seed = {}
        df1s, d8s, daccs = [], [], []
        seed_pvals = []
        for s in SEEDS:
            _, pa, _, _ = preds_cache[(a, s)]
            _, pb, _, _ = preds_cache[(b, s)]
            comp = paired_comparison(ref_yt, pa, pb, n_resamples=2000, seed=42)
            ma = per_group_runs[a][s]["metrics"]
            mb_m = per_group_runs[b][s]["metrics"]
            comp["delta_non_cscr_8class_mean_f1"] = ma["non_cscr_8class_mean_f1"] - mb_m["non_cscr_8class_mean_f1"]
            comp["delta_cscr_f1"] = ma["per_class"][class_names[0]]["f1"] - mb_m["per_class"][class_names[0]]["f1"]
            per_seed[str(s)] = comp
            df1s.append(comp["delta_macro_f1"])
            d8s.append(comp["delta_non_cscr_8class_mean_f1"])
            daccs.append(comp["delta_accuracy"])
            seed_pvals.append(comp["mcnemar_raw_p_accuracy"])
            raw_p_flat.append(comp["mcnemar_raw_p_accuracy"])
            flat_keys.append((key, str(s)))

        adj_3 = holm_adjust(seed_pvals)
        for idx, s in enumerate(SEEDS):
            per_seed[str(s)]["mcnemar_holm_p_3seeds"] = adj_3[idx]

        matched_comparisons[key] = {
            "per_seed": per_seed,
            "mean_delta_macro_f1": float(np.mean(df1s)),
            "sd_delta_macro_f1": float(np.std(df1s, ddof=1)),
            "mean_delta_non_cscr_8class_f1": float(np.mean(d8s)),
            "mean_delta_accuracy": float(np.mean(daccs)),
            "sd_delta_accuracy": float(np.std(daccs, ddof=1)),
        }

    # Global Holm-Bonferroni adjustment across all 36 pairwise McNemar tests
    global_holm = holm_adjust(raw_p_flat)
    for idx, (k, sk) in enumerate(flat_keys):
        matched_comparisons[k]["per_seed"][sk]["mcnemar_holm_p_global_36"] = global_holm[idx]

    # Part G: Six predetermined controlled ensembles
    ens_specs = [
        ("Ens1_3ckpt_E2E_MFG", [("E2E_ConvNeXt_MFG", s) for s in SEEDS], "E2E_ConvNeXt_MFG", 3, 49.62 * 3, 9.30 * 3),
        ("Ens2_3ckpt_Selective_Hybrid", [("Selective_Hybrid", s) for s in SEEDS], "Selective_Hybrid", 3, 77.39 * 3, None),
        ("Ens3_3ckpt_Selective_ConvNeXt", [("Selective_ConvNeXt", s) for s in SEEDS], "Selective_ConvNeXt", 3, 49.86 * 3, None),
        ("Ens4_3ckpt_Selective_Swin", [("Selective_Swin", s) for s in SEEDS], "Selective_Swin", 3, 27.93 * 3, None),
        ("Ens5_3ckpt_Selective_MFG", [("Selective_MFG", s) for s in SEEDS], "Selective_MFG", 3, 50.03 * 3, None),
    ]
    latency = benchmark_selective_latency(m6_manifest)
    controlled_ensembles = {}
    ens_probs_map = {}
    ens_preds_map = {}
    for ename, members, ref_grp, n_ckpts, params_m, est_ms in ens_specs:
        probs = np.mean([preds_cache[m][2] for m in members], axis=0)
        preds = np.argmax(probs, axis=1)
        ens_probs_map[ename] = probs
        ens_preds_map[ename] = preds
        m = compute_all_metrics(ref_yt, preds, probs, class_names)
        ind_mean = group_aggregates[ref_grp]["macro_f1"]["mean"]
        bs1_single = latency[ref_grp]["bs1"]["ms_per_image"] if ref_grp in latency else (est_ms / n_ckpts)
        controlled_ensembles[ename] = {
            "num_checkpoints": n_ckpts,
            "total_params_millions": round(params_m, 2),
            "est_sequential_bs1_ms": round(bs1_single * n_ckpts, 2),
            "individual_3seed_mean_macro_f1": ind_mean,
            "ensemble_gain_over_individual_mean": m["macro_f1"] - ind_mean,
            "metrics": m,
        }

    # Ensemble 6: Equal-weight combination of 3ckpt(E2E MFG) + 3ckpt(Selective Hybrid)
    probs_6 = 0.5 * ens_probs_map["Ens1_3ckpt_E2E_MFG"] + 0.5 * ens_probs_map["Ens2_3ckpt_Selective_Hybrid"]
    preds_6 = np.argmax(probs_6, axis=1)
    ens_preds_map["Ens6_6ckpt_MFG_plus_SelHybrid"] = preds_6
    m6 = compute_all_metrics(ref_yt, preds_6, probs_6, class_names)
    controlled_ensembles["Ens6_6ckpt_MFG_plus_SelHybrid"] = {
        "num_checkpoints": 6,
        "total_params_millions": round(49.62 * 3 + 77.39 * 3, 2),
        "est_sequential_bs1_ms": round(
            controlled_ensembles["Ens1_3ckpt_E2E_MFG"]["est_sequential_bs1_ms"]
            + controlled_ensembles["Ens2_3ckpt_Selective_Hybrid"]["est_sequential_bs1_ms"],
            2,
        ),
        "metrics": m6,
    }

    ens_pair_specs = [
        ("Ens2_3ckpt_Selective_Hybrid", "Ens1_3ckpt_E2E_MFG"),
        ("Ens6_6ckpt_MFG_plus_SelHybrid", "Ens1_3ckpt_E2E_MFG"),
        ("Ens6_6ckpt_MFG_plus_SelHybrid", "Ens2_3ckpt_Selective_Hybrid"),
        ("Ens2_3ckpt_Selective_Hybrid", "Ens3_3ckpt_Selective_ConvNeXt"),
    ]
    ens_comps = {}
    ens_raw_ps = []
    for a, b in ens_pair_specs:
        c = paired_comparison(ref_yt, ens_preds_map[a], ens_preds_map[b], n_resamples=2000, seed=42)
        c["delta_non_cscr_8class_mean_f1"] = (
            controlled_ensembles[a]["metrics"]["non_cscr_8class_mean_f1"]
            - controlled_ensembles[b]["metrics"]["non_cscr_8class_mean_f1"]
        )
        ens_comps[f"{a}__minus__{b}"] = c
        ens_raw_ps.append(c["mcnemar_raw_p_accuracy"])
    ens_holm = holm_adjust(ens_raw_ps)
    for idx, k in enumerate(ens_comps):
        ens_comps[k]["mcnemar_holm_p"] = ens_holm[idx]

    # Part H: Final Architecture Selection Rule Evaluation
    hyb_mean = group_aggregates["Selective_Hybrid"]["macro_f1"]["mean"]
    mfg_mean = group_aggregates["E2E_ConvNeXt_MFG"]["macro_f1"]["mean"]
    h04_mean = group_aggregates["Frozen_H04"]["macro_f1"]["mean"]
    sel_controls = ["Selective_ConvNeXt", "Selective_Swin", "Selective_MFG"]
    strongest_ctrl = max(sel_controls, key=lambda g: group_aggregates[g]["macro_f1"]["mean"])
    strongest_ctrl_mean = group_aggregates[strongest_ctrl]["macro_f1"]["mean"]
    selection_rule = {
        "selective_hybrid_3seed_mean_f1": hyb_mean,
        "e2e_mfg_3seed_mean_f1": mfg_mean,
        "strongest_matched_selective_control": strongest_ctrl,
        "strongest_matched_selective_control_mean_f1": strongest_ctrl_mean,
        "frozen_h04_3seed_mean_f1": h04_mean,
        "delta_pp_vs_e2e_mfg": (hyb_mean - mfg_mean) * 100.0,
        "delta_pp_vs_strongest_control": (hyb_mean - strongest_ctrl_mean) * 100.0,
        "delta_pp_vs_frozen_h04": (hyb_mean - h04_mean) * 100.0,
        "beats_e2e_mfg_by_0_5pp": bool((hyb_mean - mfg_mean) * 100.0 >= 0.50),
        "beats_strongest_control_by_0_5pp": bool((hyb_mean - strongest_ctrl_mean) * 100.0 >= 0.50),
        "beats_frozen_h04_by_0_5pp": bool((hyb_mean - h04_mean) * 100.0 >= 0.50),
    }

    out = {
        "per_group_runs": per_group_runs,
        "group_aggregates": group_aggregates,
        "matched_comparisons": matched_comparisons,
        "controlled_ensembles": controlled_ensembles,
        "ensemble_comparisons": ens_comps,
        "selection_rule_evaluation": selection_rule,
        "latency_benchmark": latency,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved complete M6 analysis to {OUT_JSON}")
    for g in SELECTIVE_GROUPS + ["E2E_ConvNeXt_MFG", "E2E_Swin_Tiny", "E2E_ConvNeXt_Base", "Frozen_H04", "Frozen_H08", "SameSeed_Selective_CNN_Swin_50_50"]:
        ag = group_aggregates[g]
        print(
            f"{g:34s} | F1={ag['macro_f1']['mean']*100:.2f} +/- {ag['macro_f1']['sd']*100:.2f}pp | "
            f"8cls={ag['non_cscr_8class_mean_f1']['mean']*100:.2f}% | Acc={ag['accuracy']['mean']*100:.2f}% | "
            f"BAcc={ag['balanced_accuracy']['mean']*100:.2f}% | AUPRC={ag['macro_auprc']['mean']*100:.2f}% | AUROC={ag['macro_auc']['mean']*100:.2f}%"
        )
    print("\nPart H Selection Rule Check:", json.dumps(selection_rule, indent=2))


if __name__ == "__main__":
    main()
