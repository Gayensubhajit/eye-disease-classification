#!/usr/bin/env python3
"""
scripts/analyze_v10_m7_external.py

Offline analysis of locked M7-C2 RFMiD external softmax probabilities (zero model inference).
Computes disease-wise OvR AUROC and Average Precision (AP), primary 5-category Macro-AP
and Macro-AUROC, 3-seed means/SDs, 3 fixed equal-weight ensembles, paired 2,000-resample
image-index bootstrap CIs (tracking any undefined resamples for rare classes),
Holm-Bonferroni adjusted comparison p-values, and ROC/PR curves.
"""

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
MAN = yaml.safe_load((ROOT / "configs/M7_EXTERNAL_LOCKED_MANIFEST.yaml").read_text())
OUT = ROOT / "outputs/m7_external_rfmid"
FIG = OUT / "figures"

PRIMARY_CATS = MAN["mappings"]["primary_compatible"]
SURROGATE_CATS = MAN["mappings"]["secondary_surrogate_or_conditional"]
EXPLORATORY_CATS = MAN["mappings"]["exploratory_only"]
ALL_EVAL_CATS = PRIMARY_CATS + SURROGATE_CATS + EXPLORATORY_CATS

N_BOOT = int(MAN["endpoints_and_statistics"]["bootstrap"]["resamples"])
BOOT_SEED = int(MAN["endpoints_and_statistics"]["bootstrap"]["seed"])


def holm(ps: List[float]) -> List[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def eval_scores(probs: np.ndarray, gt: Dict[str, np.ndarray]) -> dict:
    per_cat = {}
    for c in ALL_EVAL_CATS:
        y = gt[c["rfmid_col"]]
        s = probs[:, int(c["edid_idx"])]
        pos, neg = int(y.sum()), int((1 - y).sum())
        per_cat[c["rfmid_col"]] = {
            "edid_class": c["edid_class"],
            "pos": pos,
            "neg": neg,
            "prevalence": float(pos / len(y)),
            "auroc": float(roc_auc_score(y, s)),
            "ap": float(average_precision_score(y, s)),
        }
    p_cols = [c["rfmid_col"] for c in PRIMARY_CATS]
    return {
        "primary_macro_ap": float(np.mean([per_cat[col]["ap"] for col in p_cols])),
        "primary_macro_auroc": float(np.mean([per_cat[col]["auroc"] for col in p_cols])),
        "per_category": per_cat,
    }


def make_boot_indices(n: int) -> List[np.ndarray]:
    rng = np.random.default_rng(BOOT_SEED)
    return [rng.integers(0, n, size=n) for _ in range(N_BOOT)]


def paired_bootstrap_stat(scores_a: List[np.ndarray], scores_b: List[np.ndarray], gt: Dict[str, np.ndarray], boot_idx: List[np.ndarray]) -> dict:
    """Paired bootstrap of primary Macro-AP and Macro-AUROC diffs (mean over members in scores_a vs scores_b)."""
    p_cols = [c["rfmid_col"] for c in PRIMARY_CATS]

    def macro_ap_auroc(sc_list, idx=None):
        aps, aurocs = [], []
        for col, cinfo in zip(p_cols, PRIMARY_CATS):
            y = gt[col] if idx is None else gt[col][idx]
            if y.min() == y.max():
                return None, None
            c_idx = int(cinfo["edid_idx"])
            ap_m = np.mean([average_precision_score(y, sc[:, c_idx] if idx is None else sc[idx, c_idx]) for sc in sc_list])
            au_m = np.mean([roc_auc_score(y, sc[:, c_idx] if idx is None else sc[idx, c_idx]) for sc in sc_list])
            aps.append(ap_m)
            aurocs.append(au_m)
        return float(np.mean(aps)), float(np.mean(aurocs))

    ap_a0, au_a0 = macro_ap_auroc(scores_a)
    ap_b0, au_b0 = macro_ap_auroc(scores_b)
    d_ap0 = ap_a0 - ap_b0
    d_au0 = au_a0 - au_b0

    d_aps, d_aus = [], []
    undef = 0
    for idx in boot_idx:
        apa, aua = macro_ap_auroc(scores_a, idx)
        apb, aub = macro_ap_auroc(scores_b, idx)
        if apa is None or apb is None:
            undef += 1
            continue
        d_aps.append(apa - apb)
        d_aus.append(aua - aub)

    # Paired per-category bootstrap CIs (also tracking undefined)
    per_cat = {}
    for cinfo in ALL_EVAL_CATS:
        col = cinfo["rfmid_col"]
        c_idx = int(cinfo["edid_idx"])
        y0 = gt[col]
        ap0 = float(np.mean([average_precision_score(y0, sc[:, c_idx]) for sc in scores_a]) - np.mean([average_precision_score(y0, sc[:, c_idx]) for sc in scores_b]))
        au0 = float(np.mean([roc_auc_score(y0, sc[:, c_idx]) for sc in scores_a]) - np.mean([roc_auc_score(y0, sc[:, c_idx]) for sc in scores_b]))
        cd_ap, cd_au, c_undef = [], [], 0
        for idx in boot_idx:
            yb = y0[idx]
            if yb.min() == yb.max():
                c_undef += 1
                continue
            cd_ap.append(float(np.mean([average_precision_score(yb, sc[idx, c_idx]) for sc in scores_a]) - np.mean([average_precision_score(yb, sc[idx, c_idx]) for sc in scores_b])))
            cd_au.append(float(np.mean([roc_auc_score(yb, sc[idx, c_idx]) for sc in scores_a]) - np.mean([roc_auc_score(yb, sc[idx, c_idx]) for sc in scores_b])))
        per_cat[col] = {
            "delta_ap": ap0,
            "ap_diff_95ci": [float(np.percentile(cd_ap, 2.5)), float(np.percentile(cd_ap, 97.5))],
            "delta_auroc": au0,
            "auroc_diff_95ci": [float(np.percentile(cd_au, 2.5)), float(np.percentile(cd_au, 97.5))],
            "undefined_resamples": c_undef,
        }

    # Two-sided bootstrap p-value on Macro-AP diff
    d_arr = np.array(d_aps)
    p_ap = float(2.0 * min(np.mean(d_arr <= 0.0), np.mean(d_arr >= 0.0)))
    p_ap = min(1.0, max(p_ap, 1.0 / (len(d_arr) + 1)))
    au_arr = np.array(d_aus)
    p_au = float(2.0 * min(np.mean(au_arr <= 0.0), np.mean(au_arr >= 0.0)))
    p_au = min(1.0, max(p_au, 1.0 / (len(au_arr) + 1)))

    return {
        "delta_primary_macro_ap": d_ap0,
        "primary_macro_ap_95ci": [float(np.percentile(d_aps, 2.5)), float(np.percentile(d_aps, 97.5))],
        "bootstrap_p_raw_ap": p_ap,
        "delta_primary_macro_auroc": d_au0,
        "primary_macro_auroc_95ci": [float(np.percentile(d_aus, 2.5)), float(np.percentile(d_aus, 97.5))],
        "bootstrap_p_raw_auroc": p_au,
        "undefined_primary_resamples": undef,
        "per_category": per_cat,
    }


def plot_curves(probs_map: Dict[str, np.ndarray], gt: Dict[str, np.ndarray]) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for name, pr in probs_map.items():
        fig, axs = plt.subplots(1, 2, figsize=(13, 5))
        for c in PRIMARY_CATS:
            col, idx = c["rfmid_col"], int(c["edid_idx"])
            y, s = gt[col], pr[:, idx]
            fpr, tpr, _ = roc_curve(y, s)
            pre, rec, _ = precision_recall_curve(y, s)
            axs[0].plot(fpr, tpr, label=f"{col} (AUC={roc_auc_score(y,s):.3f})")
            axs[1].plot(rec, pre, label=f"{col} (AP={average_precision_score(y,s):.3f})")
        axs[0].plot([0, 1], [0, 1], "k--", lw=0.6)
        axs[0].set_title(f"RFMiD Primary ROC (OvR): {name}")
        axs[0].set_xlabel("FPR"); axs[0].set_ylabel("TPR"); axs[0].legend(fontsize=8)
        axs[1].set_title(f"RFMiD Primary PR (OvR): {name}")
        axs[1].set_xlabel("Recall"); axs[1].set_ylabel("Precision"); axs[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / f"rfmid_roc_pr_{name}.png", dpi=140)
        plt.close(fig)


def main() -> None:
    gt_npz = np.load(OUT / "external_gt_labels.npz")
    gt = {k: gt_npz[k] for k in gt_npz.files}
    n = len(gt["DR"])
    assert n == 3152

    entries = {e["id"]: e for fam in MAN["families"].values() for e in fam}
    probs_map = {eid: np.load(OUT / f"probs_{eid}.npy") for eid in entries}
    for ens in MAN["ensembles"]:
        probs_map[ens["id"]] = sum(w * probs_map[m] for w, m in zip(ens["weights"], ens["members"]))

    indiv_metrics = {k: eval_scores(pr, gt) for k, pr in probs_map.items()}

    fam_agg = {}
    for fam, ents in MAN["families"].items():
        aps = [indiv_metrics[e["id"]]["primary_macro_ap"] for e in ents]
        aus = [indiv_metrics[e["id"]]["primary_macro_auroc"] for e in ents]
        pc = {}
        for c in ALL_EVAL_CATS:
            col = c["rfmid_col"]
            c_aps = [indiv_metrics[e["id"]]["per_category"][col]["ap"] for e in ents]
            c_aus = [indiv_metrics[e["id"]]["per_category"][col]["auroc"] for e in ents]
            pc[col] = {
                "pos": indiv_metrics[ents[0]["id"]]["per_category"][col]["pos"],
                "neg": indiv_metrics[ents[0]["id"]]["per_category"][col]["neg"],
                "ap_mean": float(np.mean(c_aps)), "ap_sd": float(np.std(c_aps, ddof=1)),
                "auroc_mean": float(np.mean(c_aus)), "auroc_sd": float(np.std(c_aus, ddof=1)),
            }
        fam_agg[fam] = {
            "primary_macro_ap": {"per_seed": aps, "mean": float(np.mean(aps)), "sd": float(np.std(aps, ddof=1))},
            "primary_macro_auroc": {"per_seed": aus, "mean": float(np.mean(aus)), "sd": float(np.std(aus, ddof=1))},
            "per_category": pc,
        }

    boot_idx = make_boot_indices(n)
    comps = []
    for cmp_spec in MAN["endpoints_and_statistics"]["comparison_family"]:
        if cmp_spec["type"] == "ensemble":
            sa, sb = [probs_map[cmp_spec["a"]]], [probs_map[cmp_spec["b"]]]
        else:
            sa = [probs_map[e["id"]] for e in MAN["families"][cmp_spec["a"]]]
            sb = [probs_map[e["id"]] for e in MAN["families"][cmp_spec["b"]]]
        res = paired_bootstrap_stat(sa, sb, gt, boot_idx)
        res.update(cmp_spec)
        comps.append(res)

    holm_ap = holm([c["bootstrap_p_raw_ap"] for c in comps])
    holm_au = holm([c["bootstrap_p_raw_auroc"] for c in comps])
    for c, pa, pu in zip(comps, holm_ap, holm_au):
        c["bootstrap_p_holm_ap"] = pa
        c["bootstrap_p_holm_auroc"] = pu

    plot_curves({k: probs_map[k] for k in ("orig_mfg_s42", "ens_orig_mfg", "ens_orig_convnext", "ens_selective_mfg")}, gt)

    out = {
        "n_eligible": n,
        "individual_and_ensemble_metrics": indiv_metrics,
        "family_aggregates": fam_agg,
        "predeclared_comparisons": comps,
    }
    (OUT / "v10_m7_external_analysis.json").write_text(json.dumps(out, indent=2))
    print("Saved", OUT / "v10_m7_external_analysis.json")
    for fam, fd in fam_agg.items():
        print(f"{fam:18s} | Macro-AP={fd['primary_macro_ap']['mean']*100:.2f}+/-{fd['primary_macro_ap']['sd']*100:.2f}pp | Macro-AUROC={fd['primary_macro_auroc']['mean']*100:.2f}+/-{fd['primary_macro_auroc']['sd']*100:.2f}pp")
    for ens in MAN["ensembles"]:
        em = indiv_metrics[ens["id"]]
        print(f"{ens['id']:18s} | Macro-AP={em['primary_macro_ap']*100:.2f}% | Macro-AUROC={em['primary_macro_auroc']*100:.2f}%")
    for c in comps:
        print(f"{c['id']} ({c['a']} - {c['b']}): dAP={c['delta_primary_macro_ap']*100:+.2f}pp {c['primary_macro_ap_95ci']} p_holm={c['bootstrap_p_holm_ap']:.4f} | dAUC={c['delta_primary_macro_auroc']*100:+.2f}pp")


if __name__ == "__main__":
    main()
