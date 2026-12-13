#!/usr/bin/env python3
"""
scripts/analyze_v10_m7.py

Offline analysis of the locked M7 internal-test predictions. Performs NO model inference.
All individual, ensemble, statistical and calibration results derive from saved logits.
Exact metric definitions are given in METRIC_DEFINITIONS (also written to the output JSON).
"""

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml
from scipy.stats import binomtest
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_recall_fscore_support, roc_auc_score, roc_curve,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
MAN = yaml.safe_load((ROOT / "configs/M7_LOCKED_EVALUATION_MANIFEST.yaml").read_text())
OUT = ROOT / "outputs/m7_internal_test"
FIG = OUT / "figures"
CLASSES = MAN["classes"]
K = 9
N_BOOT = int(MAN["statistics"]["bootstrap"]["resamples"])
BOOT_SEED = int(MAN["statistics"]["bootstrap"]["seed"])

METRIC_DEFINITIONS = {
    "macro_f1": "sklearn f1_score(average='macro', zero_division=0) over the nine classes",
    "weighted_f1": "sklearn f1_score(average='weighted')",
    "balanced_accuracy": "sklearn balanced_accuracy_score (mean per-class recall)",
    "macro_average_precision": "sklearn average_precision_score(onehot, probs, average='macro'); step-wise average precision per class, NOT trapezoidal PR-AUC",
    "macro_auroc": "sklearn roc_auc_score(onehot, probs, average='macro', multi_class='ovr')",
    "kappa": "nominal (unweighted) Cohen's kappa",
    "nll": "mean of -log(max(p_true,1e-15))",
    "brier": "mean over samples of sum over the nine classes of (p_k - y_k)^2 (range 0..2)",
    "ece": "15 equal-width top-label confidence bins; sum_b |B_b|/N * |acc_b - conf_b|",
    "eight_class_mean_f1": "unweighted mean F1 over the eight non-CSCR classes (sensitivity analysis only)",
}


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece_bins(probs, y, n_bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, rows = 0.0, []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            rows.append({"lo": lo, "hi": hi, "n": 0, "acc": None, "conf": None})
            continue
        ece += m.sum() / len(y) * abs(acc[m].mean() - conf[m].mean())
        rows.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()), "acc": float(acc[m].mean()), "conf": float(conf[m].mean())})
    return float(ece), rows


def full_metrics(y, probs):
    pred = probs.argmax(1)
    oh = np.eye(K)[y]
    p, r, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(K)), zero_division=0)
    per_class = {}
    for i, c in enumerate(CLASSES):
        yb = (y == i).astype(int)
        per_class[c] = {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "support": int(sup[i]),
                        "average_precision": float(average_precision_score(yb, probs[:, i])),
                        "auroc": float(roc_auc_score(yb, probs[:, i]))}
    ece, _ = ece_bins(probs, y)
    return {
        "n": int(len(y)), "n_correct": int((pred == y).sum()), "n_incorrect": int((pred != y).sum()),
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
        "macro_average_precision": float(average_precision_score(oh, probs, average="macro")),
        "macro_auroc": float(roc_auc_score(oh, probs, average="macro", multi_class="ovr")),
        "kappa": float(cohen_kappa_score(y, pred)),
        "nll": float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-15, 1.0)))),
        "brier": float(np.mean(np.sum((probs - oh) ** 2, axis=1))),
        "ece": ece,
        "eight_class_mean_f1": float(np.mean([f1[i] for i in range(K) if i != 0])),
        "cscr_f1": float(f1[0]),
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(K))).tolist(),
        "per_class": per_class,
    }


def fast_f1(y, pred):
    cm = np.bincount(K * y + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return np.where(den > 0, 2.0 * tp / np.maximum(den, 1), 0.0)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def make_boot_indices(n):
    rng = np.random.default_rng(BOOT_SEED)
    return [rng.integers(0, n, size=n) for _ in range(N_BOOT)]


def paired(y, pa, pb, boot_idx):
    f1a, f1b = fast_f1(y, pa), fast_f1(y, pb)
    d = []
    for idx in boot_idx:
        yt = y[idx]
        d.append(fast_f1(yt, pa[idx]).mean() - fast_f1(yt, pb[idx]).mean())
    ca, cb = pa == y, pb == y
    a_only, b_only = int((ca & ~cb).sum()), int((~ca & cb).sum())
    pval = 1.0 if a_only + b_only == 0 else float(binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue)
    return {
        "delta_macro_f1": float(f1a.mean() - f1b.mean()),
        "macro_f1_diff_95ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "delta_accuracy": float(ca.mean() - cb.mean()),
        "a_only_correct": a_only, "b_only_correct": b_only, "shared_correct": int((ca & cb).sum()), "shared_incorrect": int((~ca & ~cb).sum()),
        "mcnemar_exact_p_raw": pval,
        "delta_eight_class_f1": float(np.delete(f1a, 0).mean() - np.delete(f1b, 0).mean()),
        "per_class_delta_f1": {CLASSES[i]: float(f1a[i] - f1b[i]) for i in range(K)},
    }


def load_val(entry):
    rows = list(csv.DictReader(open(ROOT / entry["val_predictions"])))
    y = np.array([int(r["true_label_idx"]) for r in rows])
    p = np.array([[float(r[f"prob_{c}"]) for c in CLASSES] for r in rows])
    return y, p


def plot_all(y, probs_map):
    FIG.mkdir(parents=True, exist_ok=True)
    short = [c.split(" [")[0][:14] for c in CLASSES]
    # confusion matrices
    for name, pr in probs_map.items():
        cm = confusion_matrix(y, pr.argmax(1), labels=list(range(K)))
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(K)); ax.set_yticks(range(K)); ax.set_xticklabels(short, rotation=60, ha="right"); ax.set_yticklabels(short)
        for i in range(K):
            for j in range(K):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=7)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix (test): {name}")
        fig.tight_layout(); fig.savefig(FIG / f"confusion_{name}.png", dpi=130); plt.close(fig)
    for name, pr in probs_map.items():
        oh = np.eye(K)[y]
        fig, axs = plt.subplots(1, 2, figsize=(13, 5))
        for i in range(K):
            fpr, tpr, _ = roc_curve(oh[:, i], pr[:, i]); axs[0].plot(fpr, tpr, label=short[i])
            pre, rec, _ = precision_recall_curve(oh[:, i], pr[:, i]); axs[1].plot(rec, pre, label=short[i])
        axs[0].plot([0, 1], [0, 1], "k--", lw=0.5); axs[0].set_title(f"Class-wise ROC (OvR): {name}"); axs[0].set_xlabel("FPR"); axs[0].set_ylabel("TPR")
        axs[1].set_title(f"Class-wise precision-recall: {name}"); axs[1].set_xlabel("Recall"); axs[1].set_ylabel("Precision"); axs[1].legend(fontsize=6)
        fig.tight_layout(); fig.savefig(FIG / f"roc_pr_{name}.png", dpi=130); plt.close(fig)
        _, rows = ece_bins(pr, y)
        fig, ax = plt.subplots(figsize=(5, 5))
        xs = [r["conf"] for r in rows if r["n"]]; ys = [r["acc"] for r in rows if r["n"]]; ns = [r["n"] for r in rows if r["n"]]
        ax.plot([0, 1], [0, 1], "k--"); ax.scatter(xs, ys, s=[10 + n / 3 for n in ns]); ax.plot(xs, ys, alpha=0.5)
        ax.set_xlabel("Mean confidence"); ax.set_ylabel("Accuracy"); ax.set_title(f"Reliability (test, uncalibrated): {name}")
        fig.tight_layout(); fig.savefig(FIG / f"reliability_{name}.png", dpi=130); plt.close(fig)


def main():
    y = np.load(OUT / "test_labels.npy")
    ids = json.loads((OUT / "test_sample_ids.json").read_text())
    entries = {e["id"]: e for fam in MAN["families"].values() for e in fam}
    test_p, val_p = {}, {}
    yv = None
    for eid, e in entries.items():
        test_p[eid] = softmax(np.load(OUT / f"logits_{eid}.npy"))
        yv_i, pv = load_val(e)
        val_p[eid] = pv
        yv = yv_i if yv is None else yv
    for ens in MAN["ensembles"]:
        w = ens["weights"]
        test_p[ens["id"]] = sum(wi * test_p[m] for wi, m in zip(w, ens["members"]))
        val_p[ens["id"]] = sum(wi * val_p[m] for wi, m in zip(w, ens["members"]))

    # per-model predictions CSV
    for k, pr in test_p.items():
        with open(OUT / f"predictions_{k}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sample_id", "true_idx", "pred_idx"] + [f"prob_{c}" for c in CLASSES])
            for i in range(len(y)):
                w.writerow([ids[i], int(y[i]), int(pr[i].argmax())] + [f"{v:.8f}" for v in pr[i]])

    test_m = {k: full_metrics(y, pr) for k, pr in test_p.items()}
    val_m = {k: full_metrics(yv, pr) for k, pr in val_p.items()}

    # family aggregates
    fam_agg = {}
    for fam, ents in MAN["families"].items():
        for src, store in (("test", test_m), ("val", val_m)):
            for met in ("macro_f1", "accuracy", "balanced_accuracy", "macro_average_precision", "macro_auroc", "kappa", "weighted_f1", "nll", "brier", "ece", "eight_class_mean_f1", "cscr_f1", "macro_precision", "macro_recall"):
                vals = [store[e["id"]][met] for e in ents]
                fam_agg.setdefault(fam, {}).setdefault(src, {})[met] = {"per_seed": vals, "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
        fam_agg[fam]["per_class_f1_mean"] = {
            "test": {c: float(np.mean([test_m[e["id"]]["per_class"][c]["f1"] for e in ents])) for c in CLASSES},
            "val": {c: float(np.mean([val_m[e["id"]]["per_class"][c]["f1"] for e in ents])) for c in CLASSES},
        }

    # predeclared confirmatory family
    boot = make_boot_indices(len(y))
    fam_cmp = []
    for c in MAN["statistics"]["predeclared_family"]:
        r = paired(y, test_p[c["a"]].argmax(1), test_p[c["b"]].argmax(1), boot)
        r.update({"id": c["id"], "a": c["a"], "b": c["b"]})
        fam_cmp.append(r)
    adj = holm([r["mcnemar_exact_p_raw"] for r in fam_cmp])
    for r, a in zip(fam_cmp, adj):
        r["mcnemar_holm_adjusted_p_family11"] = a

    # three-seed mean bootstrap (shared indices)
    def seed_ids(fam):
        return [e["id"] for e in MAN["families"][fam]]
    pairs = {"MFG_minus_ConvNeXt": ("orig_mfg", "orig_convnext"), "SelectiveMFG_minus_MFG": ("selective_mfg", "orig_mfg"), "Hybrid_minus_MFG": ("selective_hybrid", "orig_mfg"),
             "SelectiveMFG_minus_Hybrid": ("selective_mfg", "selective_hybrid"), "MFG_minus_Swin": ("orig_mfg", "orig_swin"), "Swin_minus_ConvNeXt": ("orig_swin", "orig_convnext")}
    three_seed = {}
    for name, (fa, fb) in pairs.items():
        pa = [test_p[i].argmax(1) for i in seed_ids(fa)]
        pb = [test_p[i].argmax(1) for i in seed_ids(fb)]
        pt = float(np.mean([fast_f1(y, p).mean() for p in pa]) - np.mean([fast_f1(y, p).mean() for p in pb]))
        ds = []
        for idx in boot:
            yt = y[idx]
            ds.append(np.mean([fast_f1(yt, p[idx]).mean() for p in pa]) - np.mean([fast_f1(yt, p[idx]).mean() for p in pb]))
        per_seed = [float(fast_f1(y, a).mean() - fast_f1(y, b).mean()) for a, b in zip(pa, pb)]
        three_seed[name] = {"mean_delta_macro_f1": pt, "bootstrap_95ci_image_sampling_only": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
                            "per_seed_delta": per_seed, "seed_sd_of_delta": float(np.std(per_seed, ddof=1))}

    # exploratory (not in Holm family)
    expl_specs = [("ens_selective_mfg", "ens_orig_convnext"), ("ens_orig_mfg", "orig_mfg_s42"), ("orig_swin_s42", "orig_convnext_s42"),
                  ("orig_mfg_s42", "orig_swin_s42"), ("selective_hybrid_s42", "selective_mfg_s42"), ("selective_hybrid_s1337", "selective_mfg_s1337"), ("selective_hybrid_s2026", "selective_mfg_s2026"),
                  ("ens_orig_convnext", "orig_convnext_s42")]
    expl = []
    for a, b in expl_specs:
        r = paired(y, test_p[a].argmax(1), test_p[b].argmax(1), boot)
        r.update({"a": a, "b": b, "family": "exploratory_unadjusted"})
        expl.append(r)

    # validation-vs-test generalization
    gen = {}
    for k in test_m:
        gen[k] = {"val_macro_f1": val_m[k]["macro_f1"], "test_macro_f1": test_m[k]["macro_f1"], "delta": test_m[k]["macro_f1"] - val_m[k]["macro_f1"],
                  "val_acc": val_m[k]["accuracy"], "test_acc": test_m[k]["accuracy"],
                  "per_class_f1_delta_test_minus_val": {c: test_m[k]["per_class"][c]["f1"] - val_m[k]["per_class"][c]["f1"] for c in CLASSES}}

    # CSCR concentration of MFG-vs-ConvNeXt (test and val), 3-seed mean
    def decomp(store, fa, fb):
        d = {}
        for c in CLASSES:
            d[c] = float(np.mean([store[e["id"]]["per_class"][c]["f1"] for e in MAN["families"][fa]]) - np.mean([store[e["id"]]["per_class"][c]["f1"] for e in MAN["families"][fb]]))
        tot = float(np.mean(list(d.values())))
        cscr = d[CLASSES[0]] / K
        return {"per_class_delta_f1": d, "total_macro_f1_delta": tot, "cscr_contribution": cscr, "other_eight_contribution": tot - cscr,
                "cscr_share_of_total": (cscr / tot) if abs(tot) > 1e-12 else None}
    cscr_conc = {f"{tag}_{n}": decomp(st, fa, fb) for tag, st in (("test", test_m), ("val", val_m)) for n, (fa, fb) in {"MFG_vs_ConvNeXt": ("orig_mfg", "orig_convnext"), "SelMFG_vs_MFG": ("selective_mfg", "orig_mfg"), "Hybrid_vs_MFG": ("selective_hybrid", "orig_mfg")}.items()}

    plot_all(y, {k: test_p[k] for k in ("ens_orig_mfg", "orig_mfg_s42", "ens_orig_convnext", "ens_selective_mfg")})
    out = {"metric_definitions": METRIC_DEFINITIONS, "n_test": int(len(y)), "test_metrics": test_m, "val_metrics": val_m, "family_aggregates": fam_agg,
           "predeclared_family_comparisons": fam_cmp, "three_seed_mean_comparisons": three_seed, "exploratory_comparisons": expl,
           "generalization": gen, "cscr_concentration": cscr_conc, "deployment_checkpoint": MAN["predetermined_deployment_checkpoint"]}
    (OUT / "v10_m7_analysis.json").write_text(json.dumps(out, indent=2))
    print("saved", OUT / "v10_m7_analysis.json")
    for k in test_m:
        m = test_m[k]
        print(f"{k:24s} F1={m['macro_f1']*100:.2f} Acc={m['accuracy']*100:.2f} BAcc={m['balanced_accuracy']*100:.2f} 8cls={m['eight_class_mean_f1']*100:.2f} | val F1={val_m[k]['macro_f1']*100:.2f}")


if __name__ == "__main__":
    main()
