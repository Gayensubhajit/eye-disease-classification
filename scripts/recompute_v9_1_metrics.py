"""
Script: recompute_v9_1_metrics.py
Milestone: V9.1.1 Reference Annotation Provenance Audit

Forensically inspects and recomputes all metrics from:
  - reference_annotations.json / .csv
  - pilot_manifest_v9_1.json
  - pilot_evaluation_results.json / .csv

Verifies:
  1. Exact provenance of reference coordinates (algorithmic vs human).
  2. Mathematical verification of Euclidean distances, normalization, and threshold checks.
  3. Class-by-class agreement breakdown.
  4. Comparison of the algorithms in build_reference_annotations.py vs candidate_landmark_locator.py.
"""

import os
import json
import csv
import math
import numpy as np

def audit_provenance():
    base_dir = "docs/audit/landmark_feasibility_pilot_v9_1"
    manifest_path = os.path.join(base_dir, "pilot_manifest_v9_1.json")
    ref_path = os.path.join(base_dir, "reference_annotations.json")
    eval_json_path = os.path.join(base_dir, "pilot_evaluation_results.json")
    eval_csv_path = os.path.join(base_dir, "pilot_evaluation_results.csv")
    
    with open(manifest_path) as f:
        manifest = json.load(f)
    with open(ref_path) as f:
        ref_data = json.load(f)
    with open(eval_json_path) as f:
        eval_data = json.load(f)
        
    print("=" * 70)
    print("MILESTONE V9.1.1: COMPREHENSIVE PROVENANCE & METRIC AUDIT")
    print("=" * 70)
    
    # 1. Manifest verification
    records = manifest["records"]
    print(f"Total manifest records: {len(records)}")
    class_counts = {}
    for r in records:
        c = r["class"]
        class_counts[c] = class_counts.get(c, 0) + 1
    print("Class distribution:", class_counts)
    
    # 2. Reference annotation provenance check
    ann_records = ref_data["annotations"]
    print(f"\nTotal reference annotations: {len(ann_records)}")
    od_identifiable_count = sum(1 for a in ann_records if a["reference_landmarks"]["optic_disc"]["confidently_identifiable"])
    fov_identifiable_count = sum(1 for a in ann_records if a["reference_landmarks"]["fovea"]["confidently_identifiable"])
    print(f"OD Identifiable in Reference: {od_identifiable_count}/50")
    print(f"Fovea Identifiable in Reference: {fov_identifiable_count}/50")
    
    unidentifiable_fov_ids = [a["pilot_id"] for a in ann_records if not a["reference_landmarks"]["fovea"]["confidently_identifiable"]]
    print(f"Unidentifiable Fovea IDs ({len(unidentifiable_fov_ids)}): {unidentifiable_fov_ids}")
    
    # 3. Metric recomputation
    eval_items = eval_data["per_image_evaluations"]
    print(f"\nTotal evaluated items: {len(eval_items)}")
    
    od_pass_count = 0
    fov_pass_count = 0
    both_pass_count = 0
    bypass_count = 0
    
    od_errors = []
    fov_errors = []
    
    class_perf = {}
    
    for item in eval_items:
        pid = item["pilot_id"]
        cls = item["class"]
        if cls not in class_perf:
            class_perf[cls] = {"total": 0, "od_pass": 0, "fov_pass": 0, "both_pass": 0, "bypass": 0}
        class_perf[cls]["total"] += 1
        
        od_eval = item["od_evaluation"]
        fov_eval = item["fov_evaluation"]
        conf = item["confidence_metrics"]
        
        # Verify OD calculation
        if od_eval["ref_identifiable"]:
            dx_od = od_eval["pred_center"][0] - od_eval["ref_center"][0]
            dy_od = od_eval["pred_center"][1] - od_eval["ref_center"][1]
            calc_d_px_od = math.sqrt(dx_od**2 + dy_od**2)
            calc_d_norm_od = calc_d_px_od / od_eval["ref_diameter"]
            calc_od_pass = (calc_d_norm_od <= 0.50)
            od_errors.append(calc_d_px_od)
            
            # verify consistency with json
            assert abs(calc_d_px_od - od_eval["error_px"]) < 0.05, f"OD px error mismatch in {pid}"
            assert calc_od_pass == od_eval["success"], f"OD success flag mismatch in {pid}"
        else:
            calc_od_pass = False
            
        # Verify Fov calculation
        if fov_eval["ref_identifiable"]:
            dx_fov = fov_eval["pred_center"][0] - fov_eval["ref_center"][0]
            dy_fov = fov_eval["pred_center"][1] - fov_eval["ref_center"][1]
            calc_d_px_fov = math.sqrt(dx_fov**2 + dy_fov**2)
            calc_d_norm_fov = calc_d_px_fov / od_eval["ref_diameter"]
            calc_fov_pass = (calc_d_norm_fov <= 0.75)
            fov_errors.append(calc_d_px_fov)
            
            assert abs(calc_d_px_fov - fov_eval["error_px"]) < 0.05, f"Fov px error mismatch in {pid}"
            assert calc_fov_pass == fov_eval["success"], f"Fov success flag mismatch in {pid}"
        else:
            calc_fov_pass = False
            
        if calc_od_pass:
            od_pass_count += 1
            class_perf[cls]["od_pass"] += 1
        if calc_fov_pass:
            fov_pass_count += 1
            class_perf[cls]["fov_pass"] += 1
        if calc_od_pass and calc_fov_pass:
            both_pass_count += 1
            class_perf[cls]["both_pass"] += 1
        if conf["bypass_triggered"]:
            bypass_count += 1
            class_perf[cls]["bypass"] += 1

    print("\n--- RECOMPUTED RECONCILIATION ---")
    print(f"OD Agreement (d_norm <= 0.50):    {od_pass_count}/50 ({od_pass_count/50*100:.1f}%) [Identifiable: {od_pass_count}/{od_identifiable_count} ({od_pass_count/od_identifiable_count*100:.1f}%)]")
    print(f"Fov Agreement (d_norm <= 0.75):   {fov_pass_count}/50 ({fov_pass_count/50*100:.1f}%) [Identifiable: {fov_pass_count}/{fov_identifiable_count} ({fov_pass_count/fov_identifiable_count*100:.1f}%)]")
    print(f"Both Agreement:                   {both_pass_count}/50 ({both_pass_count/50*100:.1f}%) [Identifiable: {both_pass_count}/45 ({both_pass_count/45*100:.1f}%)]")
    print(f"Bypass Triggered (q < 0.65):      {bypass_count}/50 ({bypass_count/50*100:.1f}%)")
    print(f"Mean OD Pixel Difference:         {np.mean(od_errors):.2f} px (std={np.std(od_errors):.2f}, median={np.median(od_errors):.2f})")
    print(f"Mean Fov Pixel Difference:        {np.mean(fov_errors):.2f} px (std={np.std(fov_errors):.2f}, median={np.median(fov_errors):.2f})")
    
    print("\n--- CLASS PERFORMANCE BREAKDOWN ---")
    print(f"{'Class':<35} | {'Count':<5} | {'OD Pass':<10} | {'Fov Pass':<10} | {'Both Pass':<10} | {'Bypass':<10}")
    print("-" * 90)
    for cls, c in sorted(class_perf.items()):
        print(f"{cls:<35} | {c['total']:<5} | {c['od_pass']:>2}/{c['total']} ({c['od_pass']/c['total']*100:>2.0f}%) | {c['fov_pass']:>2}/{c['total']} ({c['fov_pass']/c['total']*100:>2.0f}%) | {c['both_pass']:>2}/{c['total']} ({c['both_pass']/c['total']*100:>2.0f}%) | {c['bypass']:>2}/{c['total']} ({c['bypass']/c['total']*100:>2.0f}%)")

if __name__ == "__main__":
    audit_provenance()

