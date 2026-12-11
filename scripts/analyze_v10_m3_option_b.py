#!/usr/bin/env python3
"""
scripts/analyze_v10_m3_option_b.py

Computes exact multi-seed summary statistics (3-seed mean +/- sample SD),
per-class precision/recall/F1 mean +/- SD, 25-epoch summed runtime & peak VRAM,
M2 vs M3 deltas, and cross-architecture prediction complementarity across all 9
completed Option B runs (3 architectures x 3 seeds, 224x224, 25 epochs, FP32).

Strictly validation-only (560 samples). Zero test-set access.
"""

import csv
import json
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

RUNS = {
    "B01_ConvNeXt_Small": {
        42: "outputs/m3_clean_9class_b01_convnext_small_224_seed42",
        1337: "outputs/m3_clean_9class_b01_convnext_small_224_seed1337",
        2026: "outputs/m3_clean_9class_b01_convnext_small_224_seed2026",
    },
    "B05_Swin_Tiny": {
        42: "outputs/m3_clean_9class_b05_swin_tiny_224_seed42",
        1337: "outputs/m3_clean_9class_b05_swin_tiny_224_seed1337",
        2026: "outputs/m3_clean_9class_b05_swin_tiny_224_seed2026",
    },
    "B02_EfficientNet_B3": {
        42: "outputs/m3_clean_9class_b02_efficientnet_b3_224_seed42",
        1337: "outputs/m3_clean_9class_b02_efficientnet_b3_224_seed1337",
        2026: "outputs/m3_clean_9class_b02_efficientnet_b3_224_seed2026",
    },
}

M2_BASELINES = {
    "B01_ConvNeXt_Small": "outputs/clean_9class_convnext_small_224_seed42",
    "B05_Swin_Tiny": "outputs/clean_9class_b05_swin_tiny_224_seed42",
    "B02_EfficientNet_B3": "outputs/clean_9class_b02_efficientnet_b3_224_seed42",
}


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) * (0.5 ** n) * 2.0
    return min(1.0, p)


def holm_bonferroni(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def load_preds(csv_path: Path):
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        rows = list(reader)
    assert len(rows) == 560, f"Expected 560 rows, got {len(rows)} in {csv_path}"
    prob_cols = [c for c in cols if c.startswith("prob_")]
    y_true = np.array([int(r["true_label_idx"]) for r in rows])
    y_pred = np.array([int(r["predicted_label_idx"]) for r in rows])
    y_prob = np.array([[float(r[c]) for c in prob_cols] for r in rows])
    img_paths = [Path(r["image_path"]).name for r in rows]
    return y_true, y_pred, y_prob, img_paths


def main():
    results = {"runs": {}, "architectures": {}, "m2_comparison": {}, "complementarity": {}}

    # 1. Per-run & per-architecture aggregation
    preds_cache = {}
    for arch, seed_dirs in RUNS.items():
        results["runs"][arch] = {}
        agg_metrics = {k: [] for k in ["macro_f1", "accuracy", "balanced_accuracy", "macro_auprc", "macro_auc", "nominal_cohen_kappa"]}
        durations_25ep = []
        alloc_peaks = []
        res_peaks = []
        best_epochs = []
        per_class_collect = {}

        for seed, d_str in seed_dirs.items():
            d = Path(d_str)
            summ = json.loads((d / "val_evaluation_summary.json").read_text())
            hist = json.loads((d / "training_history.json").read_text())
            assert len(hist) == 25, f"Expected 25 epochs in {d}, got {len(hist)}"
            assert summ["test_evaluated"] is False, f"Quarantine violation in {d}"

            m = summ["val_metrics_at_best_epoch"]
            for k in agg_metrics:
                agg_metrics[k].append(float(m[k]))

            # Duration: sum train+val seconds if instrumented, else summary training_time_minutes
            if "train_duration_seconds" in hist[0]:
                total_train_min = sum(e.get("train_duration_seconds", 0.0) for e in hist) / 60.0
                total_val_min = sum(e.get("val_duration_seconds", 0.0) for e in hist) / 60.0
                total_25ep_min = total_train_min + total_val_min
            else:
                total_train_min = None
                total_val_min = None
                total_25ep_min = float(summ["training_time_minutes"])

            alloc_vals = [e["peak_cuda_allocated_mib"] for e in hist if e.get("peak_cuda_allocated_mib") is not None]
            res_vals = [e["peak_cuda_reserved_mib"] for e in hist if e.get("peak_cuda_reserved_mib") is not None]
            peak_alloc = max(alloc_vals) if alloc_vals else None
            peak_res = max(res_vals) if res_vals else None

            durations_25ep.append(total_25ep_min)
            if peak_alloc is not None:
                alloc_peaks.append(peak_alloc)
            if peak_res is not None:
                res_peaks.append(peak_res)
            best_epochs.append(int(summ["best_epoch"]))

            results["runs"][arch][str(seed)] = {
                "best_epoch": int(summ["best_epoch"]),
                "checkpoint_sha256": summ["checkpoint_sha256"],
                "macro_f1": float(m["macro_f1"]),
                "accuracy": float(m["accuracy"]),
                "balanced_accuracy": float(m["balanced_accuracy"]),
                "macro_auprc": float(m["macro_auprc"]),
                "macro_auc": float(m["macro_auc"]),
                "nominal_cohen_kappa": float(m["nominal_cohen_kappa"]),
                "full_25ep_minutes": total_25ep_min,
                "full_train_minutes": total_train_min,
                "full_val_minutes": total_val_min,
                "summary_segment_minutes": float(summ["training_time_minutes"]),
                "peak_cuda_allocated_mib": peak_alloc,
                "peak_cuda_reserved_mib": peak_res,
                "numerical_instability_events": summ.get("numerical_instability_events", 0),
                "per_class": m["per_class"],
            }

            for pc in m["per_class"]:
                cname = pc["class_name"]
                if cname not in per_class_collect:
                    per_class_collect[cname] = {"support": pc["support"], "precision": [], "recall": [], "f1_score": [], "auprc": []}
                per_class_collect[cname]["precision"].append(float(pc["precision"]))
                per_class_collect[cname]["recall"].append(float(pc["recall"]))
                per_class_collect[cname]["f1_score"].append(float(pc["f1_score"]))
                per_class_collect[cname]["auprc"].append(float(pc["auprc"]))

            preds_cache[(arch, seed)] = load_preds(d / "val_predictions.csv")

        arch_stats = {}
        for k, vals in agg_metrics.items():
            arr = np.array(vals, dtype=float)
            arch_stats[k] = {
                "mean": float(np.mean(arr)),
                "sd": float(np.std(arr, ddof=1)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "seeds": vals,
            }
        arch_stats["duration_25ep_minutes"] = {
            "mean": float(np.mean(durations_25ep)),
            "sd": float(np.std(durations_25ep, ddof=1)),
            "seeds": durations_25ep,
        }
        arch_stats["best_epochs"] = best_epochs
        arch_stats["peak_cuda_allocated_mib"] = {
            "max_observed": max(alloc_peaks) if alloc_peaks else None,
            "values": alloc_peaks,
        }
        arch_stats["peak_cuda_reserved_mib"] = {
            "max_observed": max(res_peaks) if res_peaks else None,
            "values": res_peaks,
        }
        arch_stats["per_class"] = {}
        for cname, d_pc in per_class_collect.items():
            arch_stats["per_class"][cname] = {
                "support": d_pc["support"],
                "precision_mean": float(np.mean(d_pc["precision"])),
                "precision_sd": float(np.std(d_pc["precision"], ddof=1)),
                "recall_mean": float(np.mean(d_pc["recall"])),
                "recall_sd": float(np.std(d_pc["recall"], ddof=1)),
                "f1_mean": float(np.mean(d_pc["f1_score"])),
                "f1_sd": float(np.std(d_pc["f1_score"], ddof=1)),
                "auprc_mean": float(np.mean(d_pc["auprc"])),
                "auprc_sd": float(np.std(d_pc["auprc"], ddof=1)),
            }
        results["architectures"][arch] = arch_stats

        # M2 baseline comparison
        m2_sum = json.loads((Path(M2_BASELINES[arch]) / "val_evaluation_summary.json").read_text())
        m2_m = m2_sum["val_metrics_at_best_epoch"]
        results["m2_comparison"][arch] = {
            "m2_macro_f1": float(m2_m["macro_f1"]),
            "m3_seed42_macro_f1": float(agg_metrics["macro_f1"][0]),
            "m3_mean_macro_f1": float(arch_stats["macro_f1"]["mean"]),
            "delta_seed42": float(agg_metrics["macro_f1"][0] - m2_m["macro_f1"]),
            "delta_mean_vs_m2": float(arch_stats["macro_f1"]["mean"] - m2_m["macro_f1"]),
            "m2_accuracy": float(m2_m["accuracy"]),
            "m3_mean_accuracy": float(arch_stats["accuracy"]["mean"]),
            "m2_best_epoch": int(m2_sum["best_epoch"]),
        }

    # 2. Cross-architecture complementarity per seed + 3-seed averaged logits/probs
    archs = list(RUNS.keys())
    seeds = [42, 1337, 2026]
    # Verify identical sample ordering across all 9 CSVs
    ref_true, _, _, ref_imgs = preds_cache[(archs[0], 42)]
    for k_tuple, (yt, _, _, imgs) in preds_cache.items():
        assert np.array_equal(yt, ref_true), f"Label mismatch in {k_tuple}"
        assert imgs == ref_imgs, f"Image order mismatch in {k_tuple}"

    results["complementarity"]["per_seed_pairs"] = {}
    pair_list = list(combinations(archs, 2))
    raw_pvals_all = []
    pair_keys_all = []

    for seed in seeds:
        seed_key = str(seed)
        results["complementarity"]["per_seed_pairs"][seed_key] = {}
        # Also 3-model all wrong count
        errs_3 = sum((preds_cache[(a, seed)][1] != ref_true).astype(int) for a in archs)
        results["complementarity"]["per_seed_pairs"][seed_key]["all_3_wrong_count"] = int(np.sum(errs_3 == 3))

        for a1, a2 in pair_list:
            _, p1, prob1, _ = preds_cache[(a1, seed)]
            _, p2, prob2, _ = preds_cache[(a2, seed)]
            disagree = float(np.mean(p1 != p2))
            c1 = p1 == ref_true
            c2 = p2 == ref_true
            b = int(np.sum(c1 & ~c2))
            c = int(np.sum(~c1 & c2))
            shared_wrong = int(np.sum(~c1 & ~c2))
            p_raw = exact_mcnemar_p(b, c)

            ens_prob = 0.5 * prob1 + 0.5 * prob2
            ens_pred = np.argmax(ens_prob, axis=1)
            ens_acc = float(np.mean(ens_pred == ref_true))
            ens_f1 = float(f1_score(ref_true, ens_pred, average="macro", zero_division=0))
            f1_1 = float(f1_score(ref_true, p1, average="macro", zero_division=0))
            f1_2 = float(f1_score(ref_true, p2, average="macro", zero_division=0))

            pkey = f"{a1}__vs__{a2}"
            results["complementarity"]["per_seed_pairs"][seed_key][pkey] = {
                "disagreement_rate": disagree,
                "b_m1_corr_m2_incorr": b,
                "c_m1_incorr_m2_corr": c,
                "shared_incorrect": shared_wrong,
                "mcnemar_raw_p": p_raw,
                "ens_50_50_acc": ens_acc,
                "ens_50_50_macro_f1": ens_f1,
                "delta_f1_over_max_individual": ens_f1 - max(f1_1, f1_2),
            }
            raw_pvals_all.append(p_raw)
            pair_keys_all.append((seed_key, pkey))

    adj_pvals = holm_bonferroni(raw_pvals_all)
    for (s_k, p_k), adj_p in zip(pair_keys_all, adj_pvals):
        results["complementarity"]["per_seed_pairs"][s_k][p_k]["mcnemar_holm_bonferroni_p"] = adj_p

    # 3. 3-seed averaged predictions per architecture + multi-seed cross-architecture paired bootstrap
    arch_3seed_prob = {}
    arch_3seed_f1 = {}
    for a in archs:
        p_avg = sum(preds_cache[(a, s)][2] for s in seeds) / 3.0
        arch_3seed_prob[a] = p_avg
        pred_avg = np.argmax(p_avg, axis=1)
        arch_3seed_f1[a] = {
            "seed_avg_prob_acc": float(np.mean(pred_avg == ref_true)),
            "seed_avg_prob_macro_f1": float(f1_score(ref_true, pred_avg, average="macro", zero_division=0)),
        }
    results["complementarity"]["within_arch_3seed_prob_avg"] = arch_3seed_f1

    # Mean pairwise 50/50 ensemble F1 across the 3 matched seeds + 3-seed cross-arch fusion
    pair_summary = {}
    rng = np.random.default_rng(42)
    boot_idx = rng.integers(0, len(ref_true), size=(2000, len(ref_true)))
    for a1, a2 in pair_list:
        pkey = f"{a1}__vs__{a2}"
        seed_f1s = [results["complementarity"]["per_seed_pairs"][str(s)][pkey]["ens_50_50_macro_f1"] for s in seeds]
        seed_deltas = [results["complementarity"]["per_seed_pairs"][str(s)][pkey]["delta_f1_over_max_individual"] for s in seeds]
        seed_disagrees = [results["complementarity"]["per_seed_pairs"][str(s)][pkey]["disagreement_rate"] for s in seeds]
        seed_shared = [results["complementarity"]["per_seed_pairs"][str(s)][pkey]["shared_incorrect"] for s in seeds]

        # Paired bootstrap CI of seed-averaged single-model difference (a1 vs a2)
        pred1 = np.argmax(arch_3seed_prob[a1], axis=1)
        pred2 = np.argmax(arch_3seed_prob[a2], axis=1)
        obs_diff = float(f1_score(ref_true, pred1, average="macro") - f1_score(ref_true, pred2, average="macro"))
        diffs = []
        for idx_arr in boot_idx:
            yt_b = ref_true[idx_arr]
            f1_a = f1_score(yt_b, pred1[idx_arr], average="macro", zero_division=0)
            f1_b = f1_score(yt_b, pred2[idx_arr], average="macro", zero_division=0)
            diffs.append(f1_a - f1_b)
        ci_low, ci_high = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

        # 50/50 fusion of 3-seed averaged probs (purely exploratory val-only)
        p_comb = 0.5 * arch_3seed_prob[a1] + 0.5 * arch_3seed_prob[a2]
        pred_comb = np.argmax(p_comb, axis=1)

        pair_summary[pkey] = {
            "mean_matched_seed_50_50_f1": float(np.mean(seed_f1s)),
            "sd_matched_seed_50_50_f1": float(np.std(seed_f1s, ddof=1)),
            "mean_delta_over_max_single_seed": float(np.mean(seed_deltas)),
            "mean_disagreement_rate": float(np.mean(seed_disagrees)),
            "mean_shared_incorrect": float(np.mean(seed_shared)),
            "seed_avg_prob_diff_obs": obs_diff,
            "seed_avg_prob_diff_95ci": [ci_low, ci_high],
            "combined_6ckpt_equal_f1": float(f1_score(ref_true, pred_comb, average="macro", zero_division=0)),
            "combined_6ckpt_equal_acc": float(np.mean(pred_comb == ref_true)),
        }

    # All-3-arch equal avg across 3 seeds
    p_all3 = (arch_3seed_prob[archs[0]] + arch_3seed_prob[archs[1]] + arch_3seed_prob[archs[2]]) / 3.0
    pred_all3 = np.argmax(p_all3, axis=1)
    results["complementarity"]["pair_summary"] = pair_summary
    results["complementarity"]["all_3_arch_9ckpt_equal_avg"] = {
        "macro_f1": float(f1_score(ref_true, pred_all3, average="macro", zero_division=0)),
        "accuracy": float(np.mean(pred_all3 == ref_true)),
    }

    out_path = Path("outputs/v10_m3_option_b_analysis.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved full analysis to {out_path}")

    print("\n=== ARCHITECTURE 3-SEED SUMMARY ===")
    for arch, st in results["architectures"].items():
        print(
            f"{arch:22s} | F1={st['macro_f1']['mean']*100:.2f}% ± {st['macro_f1']['sd']*100:.2f}pp "
            f"[{st['macro_f1']['min']*100:.2f}–{st['macro_f1']['max']*100:.2f}] | "
            f"Acc={st['accuracy']['mean']*100:.2f}%±{st['accuracy']['sd']*100:.2f} | "
            f"BalAcc={st['balanced_accuracy']['mean']*100:.2f}%±{st['balanced_accuracy']['sd']*100:.2f} | "
            f"AUPRC={st['macro_auprc']['mean']*100:.2f}%±{st['macro_auprc']['sd']*100:.2f} | "
            f"AUROC={st['macro_auc']['mean']*100:.2f}%±{st['macro_auc']['sd']*100:.2f} | "
            f"Kappa={st['nominal_cohen_kappa']['mean']*100:.2f}%±{st['nominal_cohen_kappa']['sd']*100:.2f} | "
            f"25ep={st['duration_25ep_minutes']['mean']:.1f}m | "
            f"VRAM(alloc/res)={st['peak_cuda_allocated_mib']['max_observed']}/{st['peak_cuda_reserved_mib']['max_observed']} MiB"
        )

    print("\n=== COMPLEMENTARITY PAIR SUMMARY (MATCHED SEEDS) ===")
    for pkey, ps in pair_summary.items():
        print(
            f"{pkey:44s} | Disagr={ps['mean_disagreement_rate']*100:.2f}% | "
            f"SharedErr={ps['mean_shared_incorrect']:.1f}/560 | "
            f"Mean 50/50 F1={ps['mean_matched_seed_50_50_f1']*100:.2f}% "
            f"(d={ps['mean_delta_over_max_single_seed']*100:+.2f}pp) | "
            f"6-ckpt F1={ps['combined_6ckpt_equal_f1']*100:.2f}% | "
            f"SeedAvgDiff 95%CI=[{ps['seed_avg_prob_diff_95ci'][0]*100:+.2f}, {ps['seed_avg_prob_diff_95ci'][1]*100:+.2f}]pp"
        )


if __name__ == "__main__":
    main()
