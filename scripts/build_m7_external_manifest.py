#!/usr/bin/env python3
"""
scripts/build_m7_external_manifest.py

Generates configs/M7_EXTERNAL_LOCKED_MANIFEST.yaml and M7_EXTERNAL_COHORT_FINAL.csv
for V10 M7-C2 locked RFMiD v1.0 cross-dataset evaluation (zero model inference).
"""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
INTERNAL_MAN = yaml.safe_load((ROOT / "configs/M7_LOCKED_EVALUATION_MANIFEST.yaml").read_text())
OUT_MAN = ROOT / "configs/M7_EXTERNAL_LOCKED_MANIFEST.yaml"
OUT_CSV_REPO = ROOT / "outputs/m7_external_rfmid/M7_EXTERNAL_COHORT_FINAL.csv"
OUT_CSV_ART = Path("/home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89/M7_EXTERNAL_COHORT_FINAL.csv")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(1 << 20):
            h.update(c)
    return h.hexdigest()


def main():
    raw = ROOT / "data_external/rfmid_v1/download_raw"
    pending_rows = list(csv.DictReader(open(ROOT / "outputs/audit/rfmid_flagged_pairs_review_package/pending_71_pairs_review_sheet.csv")))
    flagged_map = defaultdict(list)
    for r in pending_rows:
        flagged_map[r["rfmid_image_path"]].append(r["pair_id"])

    parts = [
        ("Training_Set", "Training_Set/Training_Set/RFMiD_Training_Labels.csv", "data_external/rfmid_v1/download_raw/Training_Set/Training_Set/Training"),
        ("Evaluation_Set", "Evaluation_Set/Evaluation_Set/RFMiD_Validation_Labels.csv", "data_external/rfmid_v1/download_raw/Evaluation_Set/Evaluation_Set/Validation"),
        ("Test_Set", "Test_Set/Test_Set/RFMiD_Testing_Labels.csv", "data_external/rfmid_v1/download_raw/Test_Set/Test_Set/Test"),
    ]

    cohort_rows = []
    excluded_list = []
    csv_hashes = {}
    for part_name, csv_rel, img_prefix in parts:
        csv_p = raw / csv_rel
        csv_hashes[part_name] = {"file": csv_rel, "sha256": sha256_file(csv_p)}
        for r in csv.DictReader(open(csv_p, encoding="utf-8-sig")):
            uid = f"{part_name}_{r['ID']}"
            rel_img = f"{img_prefix}/{r['ID']}.png"
            img_p = ROOT / rel_img
            assert img_p.exists(), f"Missing RFMiD image: {img_p}"
            pids = sorted(flagged_map.get(rel_img, []), key=int)
            excluded = len(pids) > 0
            reason = f"conservative_exclusion_pending_overlap_pair_ids:{';'.join(pids)}" if excluded else "retained_screened_non_flagged"
            row = {
                "sample_uid": uid,
                "rfmid_partition": part_name,
                "rfmid_id": r["ID"],
                "image_path": rel_img,
                "image_sha256": sha256_file(img_p),
                "excluded_flag": excluded,
                "exclusion_reason": reason,
                "Disease_Risk": int(r["Disease_Risk"]),
                "DR": int(r["DR"]),
                "Healthy_Normal": 1 if int(r["Disease_Risk"]) == 0 else 0,
                "ODE": int(r["ODE"]),
                "CSR": int(r["CSR"]),
                "MS": int(r["MS"]),
                "ODC": int(r["ODC"]),
                "MYA": int(r["MYA"]),
                "RP": int(r["RP"]),
                "RT_excluded_target": int(r["RT"]),
            }
            cohort_rows.append(row)
            if excluded:
                excluded_list.append({"sample_uid": uid, "image_path": rel_img, "pair_ids": pids})

    OUT_CSV_REPO.parent.mkdir(parents=True, exist_ok=True)
    for out_p in (OUT_CSV_REPO, OUT_CSV_ART):
        with open(out_p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cohort_rows[0].keys()))
            w.writeheader()
            w.writerows(cohort_rows)

    n_ret = sum(1 for r in cohort_rows if not r["excluded_flag"])
    assert len(cohort_rows) == 3200 and n_ret == 3152 and len(excluded_list) == 48

    manifest = {
        "manifest_version": "M7-C-LOCKED-1",
        "project": "EDID V10 M7-C Locked Cross-Dataset Evaluation",
        "branch": "research/v10-native-9class",
        "status": "LOCKED_BEFORE_EXTERNAL_INFERENCE",
        "rules": [
            "No further model training, checkpoint modification, threshold optimization, or ensemble weight tuning.",
            "No post-external reselection of models or ensembles regardless of external scores.",
            "Use original 9-class softmax outputs without renormalization over compatible categories.",
            "Do not interpret 9-class softmax probabilities as independently calibrated multi-label posteriors.",
            "Do not present RFMiD ranking results as 9-class classification accuracy.",
            "Disclose historical pre-V10 EfficientNet-B0 (2026-10-11) and V6 ConvNeXt/Swin (2026-10-23) RFMiD exposure.",
        ],
        "dataset": {
            "name": "RFMiD v1.0",
            "citation": "Pachade et al., Data 2021, 6(2), 14 (doi:10.3390/data6020014)",
            "license": "CC BY 4.0",
            "local_dir": "data_external/rfmid_v1/download_raw",
            "cohort_csv": "outputs/m7_external_rfmid/M7_EXTERNAL_COHORT_FINAL.csv",
            "cohort_csv_sha256": sha256_file(OUT_CSV_REPO),
            "label_csv_hashes": csv_hashes,
            "total_acquired_images": 3200,
            "excluded_flagged_images_count": 48,
            "eligible_retained_images_count": 3152,
            "patient_independence_status": "UNVERIFIABLE_WITHOUT_PATIENT_IDENTIFIERS",
            "excluded_images": excluded_list,
        },
        "classes": INTERNAL_MAN["classes"],
        "mappings": {
            "primary_compatible": [
                {"edid_class": "Diabetic Retinopathy", "edid_idx": 1, "rfmid_col": "DR", "pos_rule": "DR == 1", "neg_rule": "DR == 0", "eligible_pos": 617, "eligible_neg": 2535},
                {"edid_class": "Healthy", "edid_idx": 4, "rfmid_col": "Healthy_Normal", "pos_rule": "Disease_Risk == 0", "neg_rule": "Disease_Risk == 1", "eligible_pos": 657, "eligible_neg": 2495},
                {"edid_class": "Disc Edema", "edid_idx": 2, "rfmid_col": "ODE", "pos_rule": "ODE == 1", "neg_rule": "ODE == 0", "eligible_pos": 96, "eligible_neg": 3056},
                {"edid_class": "Central Serous Chorioretinopathy [Color Fundus]", "edid_idx": 0, "rfmid_col": "CSR", "pos_rule": "CSR == 1", "neg_rule": "CSR == 0", "eligible_pos": 61, "eligible_neg": 3091},
                {"edid_class": "Macular Scar", "edid_idx": 5, "rfmid_col": "MS", "pos_rule": "MS == 1", "neg_rule": "MS == 0", "eligible_pos": 27, "eligible_neg": 3125},
            ],
            "secondary_surrogate_or_conditional": [
                {"edid_class": "Glaucoma", "edid_idx": 3, "rfmid_col": "ODC", "tier": "surrogate_sign_only", "pos_rule": "ODC == 1", "neg_rule": "ODC == 0", "eligible_pos": 434, "eligible_neg": 2718},
                {"edid_class": "Myopia", "edid_idx": 6, "rfmid_col": "MYA", "tier": "conditional_morphological_surrogate", "pos_rule": "MYA == 1", "neg_rule": "MYA == 0", "eligible_pos": 167, "eligible_neg": 2985},
            ],
            "exploratory_only": [
                {"edid_class": "Retinitis Pigmentosa", "edid_idx": 8, "rfmid_col": "RP", "tier": "exploratory_underpowered", "pos_rule": "RP == 1", "neg_rule": "RP == 0", "eligible_pos": 10, "eligible_neg": 3142},
            ],
            "excluded": [
                {"edid_class": "Retinal Detachment", "edid_idx": 7, "rfmid_col": "RT", "reason": "Retinal traction/traction detachment != general primary RD (excluded)"},
            ],
        },
        "preprocessing": INTERNAL_MAN["preprocessing"],
        "inference": {
            "precision": "FP32",
            "batch_size": 4,
            "device": "cuda",
            "model_mode": "eval",
            "seed": 42,
            "gpu_safety_ceiling_mib": 3600.0,
            "output_dir": "outputs/m7_external_rfmid",
        },
        "predetermined_deployment_checkpoint": INTERNAL_MAN["predetermined_deployment_checkpoint"],
        "families": INTERNAL_MAN["families"],
        "ensembles": INTERNAL_MAN["ensembles"],
        "endpoints_and_statistics": {
            "primary_endpoint": "Macro Average Precision (average_precision_score) across the 5 primary_compatible categories",
            "supporting_endpoint": "Macro AUROC (roc_auc_score) across the 5 primary_compatible categories",
            "bootstrap": {"resamples": 2000, "seed": 42, "scheme": "paired image-level resampling preserving multi-label correlation"},
            "multiplicity": "Holm step-down over the 5 predeclared primary & secondary comparisons below",
            "comparison_family": [
                {"id": "E1", "tier": "primary", "a": "orig_mfg", "b": "orig_convnext", "type": "3seed_mean"},
                {"id": "E2", "tier": "primary", "a": "ens_orig_mfg", "b": "ens_orig_convnext", "type": "ensemble"},
                {"id": "E3", "tier": "secondary", "a": "selective_mfg", "b": "orig_mfg", "type": "3seed_mean"},
                {"id": "E4", "tier": "secondary", "a": "ens_selective_mfg", "b": "ens_orig_mfg", "type": "ensemble"},
                {"id": "E5", "tier": "secondary", "a": "selective_hybrid", "b": "orig_mfg", "type": "3seed_mean"},
            ],
        },
    }
    OUT_MAN.write_text(yaml.safe_dump(manifest, sort_keys=False, width=140))
    print(f"Wrote {OUT_MAN} and {OUT_CSV_REPO} (retained={n_ret}, excluded={len(excluded_list)})")


if __name__ == "__main__":
    main()
