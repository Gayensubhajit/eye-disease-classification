#!/usr/bin/env python3
"""
scripts/build_m7_manifest.py

Builds configs/M7_LOCKED_EVALUATION_MANIFEST.yaml for V10 M7-A. Reads ONLY checkpoint files, configs,
and the audited split manifest. Opens NO test images and runs NO model inference.
Hashes are computed from the actual checkpoint files on disk (never copied from experiment ids).
"""

import hashlib
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "configs/M7_LOCKED_EVALUATION_MANIFEST.yaml"
CLASS_NAMES = [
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
SEEDS = [42, 1337, 2026]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def e2e(fid, run_id, seed, rel):
    ck = ROOT / rel / "best_model.pth"
    return {
        "id": fid,
        "run_id": run_id,
        "seed": seed,
        "kind": "e2e",
        "checkpoint": f"{rel}/best_model.pth",
        "sha256": sha256_file(ck),
        "config_resolved": f"{rel}/config_resolved.yaml",
        "val_predictions": f"{rel}/val_predictions.csv",
    }


def selective(fid, run_id, seed, rel, builder, manifest_path, cond_id):
    ck = ROOT / rel / "best_model.pth"
    m = yaml.safe_load((ROOT / manifest_path).read_text())
    cond = [c for c in m["conditions"] if c["id"] == cond_id][0]
    return {
        "id": fid,
        "run_id": run_id,
        "seed": seed,
        "kind": builder,
        "checkpoint": f"{rel}/best_model.pth",
        "sha256": sha256_file(ck),
        "builder_manifest": manifest_path,
        "builder_condition_id": cond_id,
        "mode": cond["mode"],
        "val_predictions": f"{rel}/val_predictions.csv",
    }


def main():
    fam = {}
    fam["orig_convnext"] = [
        e2e("orig_convnext_s42", "M3-01", 42, "outputs/m3_clean_9class_b01_convnext_small_224_seed42"),
        e2e("orig_convnext_s1337", "M3-05", 1337, "outputs/m3_clean_9class_b01_convnext_small_224_seed1337"),
        e2e("orig_convnext_s2026", "M3-09", 2026, "outputs/m3_clean_9class_b01_convnext_small_224_seed2026"),
    ]
    fam["orig_swin"] = [
        e2e("orig_swin_s42", "M3-02", 42, "outputs/m3_clean_9class_b05_swin_tiny_224_seed42"),
        e2e("orig_swin_s1337", "M3-06", 1337, "outputs/m3_clean_9class_b05_swin_tiny_224_seed1337"),
        e2e("orig_swin_s2026", "M3-10", 2026, "outputs/m3_clean_9class_b05_swin_tiny_224_seed2026"),
    ]
    fam["orig_mfg"] = [
        e2e("orig_mfg_s42", "M4-03", 42, "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42"),
        e2e("orig_mfg_s1337", "M4-04", 1337, "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed1337"),
        e2e("orig_mfg_s2026", "M4-05", 2026, "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed2026"),
    ]
    fam["selective_mfg"] = [
        selective("selective_mfg_s42", "M5C-03", 42, "outputs/m5c_03_convnext_mfg_stage4_seed42", "selective_m5c", "configs/m5c_manifest.yaml", "M5C-03"),
        selective("selective_mfg_s1337", "M6-03", 1337, "outputs/m6_03_convnext_mfg_stage4_seed1337", "selective_m6", "configs/m6_manifest.yaml", "M6-03"),
        selective("selective_mfg_s2026", "M6-07", 2026, "outputs/m6_07_convnext_mfg_stage4_seed2026", "selective_m6", "configs/m6_manifest.yaml", "M6-07"),
    ]
    fam["selective_hybrid"] = [
        selective("selective_hybrid_s42", "M5C-04", 42, "outputs/m5c_04_base_swin_concat_stage4_seed42", "selective_m5c", "configs/m5c_manifest.yaml", "M5C-04"),
        selective("selective_hybrid_s1337", "M6-04", 1337, "outputs/m6_04_base_swin_concat_stage4_seed1337", "selective_m6", "configs/m6_manifest.yaml", "M6-04"),
        selective("selective_hybrid_s2026", "M6-08", 2026, "outputs/m6_08_base_swin_concat_stage4_seed2026", "selective_m6", "configs/m6_manifest.yaml", "M6-08"),
    ]

    split_csv = ROOT / "outputs/audit/final_clean_split_manifest_v4.csv"
    manifest = {
        "manifest_version": "M7-A-1",
        "project": "EDID V10 native nine-class",
        "branch": "research/v10-native-9class",
        "status": "LOCKED_BEFORE_TEST_INFERENCE",
        "rules": [
            "No post-test model selection, checkpoint swapping, retraining, or architecture change.",
            "No ensemble-weight optimization or checkpoint-subset search; ensembles use fixed equal weights.",
            "No calibration parameters (temperature etc.) are fitted on test, RFMiD, or the repeatedly used validation set.",
            "Exactly one inference pass per checkpoint on the internal test set; all ensembles and statistics derive from saved logits.",
            "Test results must not be used to reopen architecture selection. Any later change is a new research version needing independent evaluation.",
            "The M7 internal test set was historically accessed before V10 (see audit); it is not a virgin holdout.",
            "Native nine-class Macro-F1 is the primary endpoint; the CSCR-excluded eight-class mean is a sensitivity analysis only.",
        ],
        "classes": CLASS_NAMES,
        "dataset": {
            "test_dir": "data_clean/test",
            "val_dir": "data_clean/val",
            "audited_split_manifest": "outputs/audit/final_clean_split_manifest_v4.csv",
            "audited_split_manifest_sha256": sha256_file(split_csv),
            "expected_native_nine_class_test_images": 561,
            "excluded_class_folder": "Pterygium (2 images on disk; not part of the nine-class label space)",
            "expected_class_support": {
                CLASS_NAMES[0]: 11, CLASS_NAMES[1]: 191, CLASS_NAMES[2]: 15, CLASS_NAMES[3]: 124,
                CLASS_NAMES[4]: 105, CLASS_NAMES[5]: 47, CLASS_NAMES[6]: 37, CLASS_NAMES[7]: 14, CLASS_NAMES[8]: 17,
            },
        },
        "preprocessing": {
            "crop_fundus": True,
            "apply_clahe": True,
            "resize": [224, 224],
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
            "augmentation": "none",
            "note": "No lossless cache exists for the test split; crop+CLAHE are applied on the fly (identical function that produced the bit-exact val/train cache; equivalence re-verified in the gate).",
        },
        "inference": {"precision": "FP32", "batch_size": 4, "device": "cuda", "model_mode": "eval", "seed": 42,
                      "output_dir": "outputs/m7_internal_test"},
        "ensembles": [
            {"id": "ens_orig_convnext", "members": [m["id"] for m in fam["orig_convnext"]], "weights": [1/3, 1/3, 1/3], "method": "arithmetic mean of softmax probabilities"},
            {"id": "ens_orig_mfg", "members": [m["id"] for m in fam["orig_mfg"]], "weights": [1/3, 1/3, 1/3], "method": "arithmetic mean of softmax probabilities"},
            {"id": "ens_selective_mfg", "members": [m["id"] for m in fam["selective_mfg"]], "weights": [1/3, 1/3, 1/3], "method": "arithmetic mean of softmax probabilities"},
        ],
        "predetermined_deployment_checkpoint": "orig_mfg_s42",
        "families": fam,
        "metrics": {
            "primary": "native nine-class Macro-F1 (sklearn f1_score average=macro, zero_division=0)",
            "reported": [
                "accuracy", "macro_f1", "weighted_f1", "balanced_accuracy", "macro_precision", "macro_recall",
                "macro_average_precision (sklearn average_precision_score, macro, one-vs-rest; NOT trapezoidal PR-AUC)",
                "macro_auroc (sklearn roc_auc_score ovr macro)", "nominal Cohen kappa", "per-class P/R/F1/support",
                "confusion matrix", "n_correct/n_incorrect", "multiclass NLL", "multiclass Brier (sum over classes, mean over samples)",
                "ECE (15 equal-width top-label bins)", "eight-class mean F1 excluding CSCR (sensitivity only)",
            ],
        },
        "statistics": {
            "bootstrap": {"resamples": 2000, "seed": 42, "scheme": "paired resampling of image indices, identical indices for every comparison"},
            "mcnemar": "exact two-sided binomial test on discordant correctness (tests accuracy correctness, not Macro-F1)",
            "multiplicity": "Holm step-down over the predeclared confirmatory family below",
            "predeclared_family": [
                {"id": "C1", "a": "orig_mfg_s42", "b": "orig_convnext_s42"},
                {"id": "C2", "a": "orig_mfg_s1337", "b": "orig_convnext_s1337"},
                {"id": "C3", "a": "orig_mfg_s2026", "b": "orig_convnext_s2026"},
                {"id": "C4", "a": "ens_orig_mfg", "b": "ens_orig_convnext"},
                {"id": "C5", "a": "selective_mfg_s42", "b": "orig_mfg_s42"},
                {"id": "C6", "a": "selective_mfg_s1337", "b": "orig_mfg_s1337"},
                {"id": "C7", "a": "selective_mfg_s2026", "b": "orig_mfg_s2026"},
                {"id": "C8", "a": "ens_selective_mfg", "b": "ens_orig_mfg"},
                {"id": "C9", "a": "selective_hybrid_s42", "b": "orig_mfg_s42"},
                {"id": "C10", "a": "selective_hybrid_s1337", "b": "orig_mfg_s1337"},
                {"id": "C11", "a": "selective_hybrid_s2026", "b": "orig_mfg_s2026"},
            ],
            "three_seed_mean_bootstrap": "for MFG-vs-ConvNeXt, Selective-MFG-vs-MFG, Hybrid-vs-MFG: bootstrap of mean over seeds of Macro-F1 difference using shared image indices",
            "caveats": [
                "Seeds are not independent test cohorts; all models are scored on the same test images.",
                "Bootstrap CIs capture image-sampling uncertainty only; training-seed variability is reported separately (per-seed deltas, SD).",
                "Patient identifiers are unavailable, so patient-level clustering cannot be verified.",
            ],
        },
        "hypotheses": {
            "primary_predeclared": [
                {"id": "P1", "text": "MFG improves Macro-F1 over the matched original ConvNeXt-Small baseline (C1-C3, three-seed mean)."},
                {"id": "P2", "text": "The fixed three-checkpoint MFG ensemble improves Macro-F1 over the fixed three-checkpoint original ConvNeXt ensemble (C4)."},
            ],
            "secondary_predeclared": [
                {"id": "S1", "text": "Selective fine-tuning may improve MFG (C5-C8)."},
                {"id": "S2", "text": "Hybrid complexity does not necessarily improve Macro-F1 over MFG (C9-C11)."},
                {"id": "S3", "text": "Observed minority-class gains (CSCR, Myopia, Macular Scar) may or may not generalize (descriptive)."},
            ],
            "exploratory_from_M0_M6": [
                "Swin-Tiny comparisons, CSCR-concentration of MFG gains, 8-class sensitivity, validation-derived ranking of selective vs original MFG.",
            ],
        },
        "references": {
            "pretrained_weight_provenance": "timm ImageNet weights (ConvNeXt-Small, Swin-Tiny) loaded offline; hashes recorded in the integrity audit.",
        },
    }
    OUT.write_text(yaml.safe_dump(manifest, sort_keys=False, width=140))
    print(f"Wrote {OUT}")
    for f, items in fam.items():
        for it in items:
            print(f"{it['id']:24s} {it['run_id']:7s} {it['sha256']}")


if __name__ == "__main__":
    main()
