import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, accuracy_score

# 1. Load predictions
PRED_FILES = {
    "B01_ConvNeXt_224": "outputs/clean_9class_convnext_small_224_seed42/val_predictions.csv",
    "B02_EffNet_B3": "outputs/clean_9class_b02_efficientnet_b3_224_seed42/val_predictions.csv",
    "B03_DenseNet121": "outputs/clean_9class_b03_densenet121_224_seed42/val_predictions.csv",
    "B04_ResNet50d": "outputs/clean_9class_b04_resnet50d_224_seed42/val_predictions.csv",
    "B05_Swin_Tiny": "outputs/clean_9class_b05_swin_tiny_224_seed42/val_predictions.csv",
    "B07a_RETFound_Froz": "outputs/clean_9class_b07a_retfound_frozen_224_seed42/val_predictions.csv",
    "B07b_RETFound_PFT": "outputs/clean_9class_b07b_retfound_partial_ft_224_seed42/val_predictions.csv",
    "ConvNeXt_384_anchor": "outputs/clean_9class_convnext_small_384_seed42/val_predictions.csv",
}

dfs = {}
for name, p in PRED_FILES.items():
    if Path(p).exists():
        df = pd.read_csv(p)
        assert len(df) == 560, f"{name} has {len(df)} rows, expected 560"
        dfs[name] = df
    else:
        print(f"Warning: {p} does not exist")

model_names = list(dfs.keys())
y_true = dfs["B01_ConvNeXt_224"]["true_label_idx"].values
classes = sorted(dfs["B01_ConvNeXt_224"]["true_label_name"].unique())
class_to_idx = {c: i for i, c in enumerate(classes)}

# Verify ground truths match
for name, df in dfs.items():
    assert np.array_equal(df["true_label_idx"].values, y_true), f"Ground truth mismatch for {name}"

prob_cols = [c for c in dfs["B01_ConvNeXt_224"].columns if c.startswith("prob_")]

results = {
    "summary": {},
    "pairwise_disagreement": {},
    "mcnemar_tests": {},
    "bootstrap_macro_f1_ci": {},
    "unique_correct": {},
    "shared_incorrect": {},
    "class_disagreement": {},
    "exploratory_ensemble_pairs": {}
}

# Overall metrics
for name, df in dfs.items():
    y_pred = df["predicted_label_idx"].values
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    errors = np.sum(y_true != y_pred)
    results["summary"][name] = {
        "accuracy": float(acc),
        "macro_f1": float(f1),
        "total_errors": int(errors)
    }

# Pairwise comparisons
n = len(model_names)
p_vals = []
pairs_list = []

for i in range(n):
    for j in range(i + 1, n):
        m1 = model_names[i]
        m2 = model_names[j]
        pred1 = dfs[m1]["predicted_label_idx"].values
        pred2 = dfs[m2]["predicted_label_idx"].values
        correct1 = (pred1 == y_true)
        correct2 = (pred2 == y_true)

        # Disagreement rate
        disagree = np.mean(pred1 != pred2)
        
        # McNemar contingency table
        # b: m1 correct, m2 incorrect
        # c: m1 incorrect, m2 correct
        b = np.sum(correct1 & ~correct2)
        c = np.sum(~correct1 & correct2)
        shared_correct = np.sum(correct1 & correct2)
        shared_incorrect = np.sum(~correct1 & ~correct2)

        # Exact binomial McNemar p-value if b+c < 25, else chi-square with continuity correction
        if (b + c) > 0:
            if b + c < 25:
                # Two-sided exact binomial test
                p_val = stats.binomtest(b, b + c, p=0.5, alternative='two-sided').pvalue
            else:
                chi2 = (abs(b - c) - 1.0)**2 / (b + c)
                p_val = stats.chi2.sf(chi2, df=1)
        else:
            p_val = 1.0

        p_vals.append(p_val)
        pairs_list.append((m1, m2))

        # Bootstrap 95% CI for Macro-F1 difference (m1 - m2)
        np.random.seed(42)
        f1_diffs = []
        n_boot = 1000
        for _ in range(n_boot):
            idx = np.random.choice(len(y_true), size=len(y_true), replace=True)
            f1_m1 = f1_score(y_true[idx], pred1[idx], average="macro", zero_division=0)
            f1_m2 = f1_score(y_true[idx], pred2[idx], average="macro", zero_division=0)
            f1_diffs.append(f1_m1 - f1_m2)
        ci_lower = np.percentile(f1_diffs, 2.5)
        ci_upper = np.percentile(f1_diffs, 97.5)
        observed_diff = results["summary"][m1]["macro_f1"] - results["summary"][m2]["macro_f1"]

        pair_key = f"{m1}__vs__{m2}"
        results["pairwise_disagreement"][pair_key] = float(disagree)
        results["mcnemar_tests"][pair_key] = {
            "b_m1_corr_m2_incorr": int(b),
            "c_m1_incorr_m2_corr": int(c),
            "shared_correct": int(shared_correct),
            "shared_incorrect": int(shared_incorrect),
            "raw_p_value": float(p_val)
        }
        results["bootstrap_macro_f1_ci"][pair_key] = {
            "observed_f1_diff": float(observed_diff),
            "ci_95_lower": float(ci_lower),
            "ci_95_upper": float(ci_upper)
        }

        # Exploratory equal-weight ensemble of pair (validation-only diagnostic)
        prob1 = dfs[m1][prob_cols].values
        prob2 = dfs[m2][prob_cols].values
        avg_prob = 0.5 * (prob1 + prob2)
        ens_pred = np.argmax(avg_prob, axis=1)
        ens_acc = accuracy_score(y_true, ens_pred)
        ens_f1 = f1_score(y_true, ens_pred, average="macro")
        results["exploratory_ensemble_pairs"][pair_key] = {
            "ensemble_acc": float(ens_acc),
            "ensemble_macro_f1": float(ens_f1),
            "delta_f1_over_m1": float(ens_f1 - results["summary"][m1]["macro_f1"]),
            "delta_f1_over_m2": float(ens_f1 - results["summary"][m2]["macro_f1"]),
            "delta_f1_over_max": float(ens_f1 - max(results["summary"][m1]["macro_f1"], results["summary"][m2]["macro_f1"]))
        }

# Multiple testing correction (Holm-Bonferroni) on McNemar p-values
# Sort p-values
sorted_indices = np.argsort(p_vals)
m_tests = len(p_vals)
adjusted_p_vals = np.zeros(m_tests)
for rank, idx in enumerate(sorted_indices):
    adj_p = min(1.0, p_vals[idx] * (m_tests - rank))
    adjusted_p_vals[idx] = adj_p

# Ensure monotonicity
for i in range(1, m_tests):
    idx_curr = sorted_indices[i]
    idx_prev = sorted_indices[i-1]
    adjusted_p_vals[idx_curr] = max(adjusted_p_vals[idx_curr], adjusted_p_vals[idx_prev])

for idx, (m1, m2) in enumerate(pairs_list):
    pair_key = f"{m1}__vs__{m2}"
    results["mcnemar_tests"][pair_key]["holm_bonferroni_p_value"] = float(adjusted_p_vals[idx])

# Unique correct cases per model (cases where model i is correct, but ALL other 3 promoted finalists are incorrect)
promoted = ["B01_ConvNeXt_224", "B05_Swin_Tiny", "B07b_RETFound_PFT", "B02_EffNet_B3"]
promoted_preds = {m: dfs[m]["predicted_label_idx"].values for m in promoted}
for m in promoted:
    corr_m = (promoted_preds[m] == y_true)
    other_m = [other for other in promoted if other != m]
    all_other_wrong = np.ones(len(y_true), dtype=bool)
    for other in other_m:
        all_other_wrong &= (promoted_preds[other] != y_true)
    unique_correct_idx = np.where(corr_m & all_other_wrong)[0]
    results["unique_correct"][m] = {
        "count": len(unique_correct_idx),
        "sample_indices": unique_correct_idx.tolist(),
        "classes": [dfs[m].iloc[idx]["true_label_name"] for idx in unique_correct_idx]
    }

# All 4 promoted models wrong simultaneously
all_promoted_wrong = np.ones(len(y_true), dtype=bool)
for m in promoted:
    all_promoted_wrong &= (promoted_preds[m] != y_true)
results["shared_incorrect"]["all_4_promoted"] = {
    "count": int(np.sum(all_promoted_wrong)),
    "classes": [dfs["B01_ConvNeXt_224"].iloc[idx]["true_label_name"] for idx in np.where(all_promoted_wrong)[0]]
}

# Per-class error overlap among promoted models
class_breakdown = {}
for c_name in classes:
    c_idx = class_to_idx[c_name]
    mask = (y_true == c_idx)
    support = int(np.sum(mask))
    class_breakdown[c_name] = {
        "support": support,
        "errors_by_model": {m: int(np.sum(mask & (promoted_preds[m] != y_true))) for m in promoted},
        "all_wrong": int(np.sum(mask & all_promoted_wrong))
    }
results["class_disagreement"] = class_breakdown

with open("outputs/v10_m2_complementarity_audit.json", "w") as f:
    json.dump(results, f, indent=2)

print("Complementarity audit completed successfully! Output saved to outputs/v10_m2_complementarity_audit.json")
