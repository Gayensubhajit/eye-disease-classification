"""
Script: candidate_landmark_locator.py
Milestone: V9.1 Landmark Feasibility Pilot Candidate Locator

Implements the candidate zero-shot unsupervised retinal landmark locator:
  - Optic Disc: Saliency map combining red-channel brightness, vessel convergence, and radial symmetry.
  - Fovea: Temporal vascular arcade geometry and avascular dark depression search.
  - Saliency and Geometric Confidence Scoring:
      s_OD = sigma((I_peak - mu_annulus) / max(sigma_annulus, epsilon))
      g_dist = exp(-(dist(OD, Fov) - d_0)^2 / (2 * sigma_geo^2))
      q = s_OD * g_dist
  - Fallback Bypass Activation: Activated if q < tau (tau = 0.65).

Evaluates predictions against reference annotations:
  - Euclidean distance in pixels: d_px
  - Normalized diameter error: d_norm = d_px / D_OD
  - Thresholds: OD success if d_norm <= 0.50; Fovea success if d_norm <= 0.75.
  - Priority-Ordered Decision Gate:
      1. NO-GO: OD < 38/50 (76%) OR Fovea < 35/50 (70%)
      2. GO: OD >= 45/50 (90%) AND Fovea >= 43/50 (86%)
      3. INCONCLUSIVE / REVISE: All remaining combinations.
"""

import os
import json
import csv
import math
import cv2
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def locate_landmarks_heuristic(img_path):
    """
    Executes the candidate unsupervised landmark localization pipeline.
    Returns:
      od_pred: (x, y, radius, diameter)
      fov_pred: (x, y)
      s_od: float (optic disc signal saliency)
      g_dist: float (geometric plausibility)
      q: float (composite confidence)
      bypass_triggered: bool
    """
    img_bgr = cv2.imread(img_path)
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    g = img_rgb[:, :, 1]
    r = img_rgb[:, :, 2]
    
    # Valid fundus mask
    mask = (img_rgb.sum(axis=2) > 30).astype(np.uint8)
    # Exclude 12% border margin to eliminate boundary flash/artifacts
    margin_mask = np.zeros_like(mask)
    margin_mask[int(0.10*h):int(0.90*h), int(0.10*w):int(0.90*w)] = 1
    roi_mask = cv2.bitwise_and(mask, margin_mask)
    
    # Vessel extraction via morphological filtering on inverted green channel
    k_vessel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    vessel_resp = cv2.morphologyEx(255 - g, cv2.MORPH_TOPHAT, k_vessel)
    vessel_resp = (vessel_resp * roi_mask).astype(np.float32)
    
    # Vessel convergence map: circular integration of vessel presence
    k_conv = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)).astype(np.float32)
    k_conv /= (k_conv.sum() + 1e-6)
    vessel_density = cv2.filter2D(vessel_resp, -1, k_conv)
    
    # Normalize components to [0, 1]
    r_norm = cv2.normalize(r.astype(np.float32) * roi_mask, None, 0.0, 1.0, cv2.NORM_MINMAX)
    g_norm = cv2.normalize(g.astype(np.float32) * roi_mask, None, 0.0, 1.0, cv2.NORM_MINMAX)
    v_norm = cv2.normalize(vessel_density, None, 0.0, 1.0, cv2.NORM_MINMAX)
    
    # Optic disc saliency: bright yellow (red + green) + high vessel convergence
    # Smooth to avoid single-pixel noise or small exudates
    r_blur = cv2.GaussianBlur(r_norm, (15, 15), 0)
    g_blur = cv2.GaussianBlur(g_norm, (15, 15), 0)
    od_saliency = (0.50 * r_blur + 0.25 * g_blur + 0.25 * v_norm) * roi_mask
    
    min_v, max_v, min_loc, max_loc = cv2.minMaxLoc(od_saliency)
    od_x, od_y = max_loc[0], max_loc[1]
    
    # Estimate disc radius via local intensity profile in 80x80 box
    p_ymin = max(0, od_y - 40)
    p_ymax = min(h, od_y + 40)
    p_xmin = max(0, od_x - 40)
    p_xmax = min(w, od_x + 40)
    
    disc_patch = od_saliency[p_ymin:p_ymax, p_xmin:p_xmax]
    patch_thresh = np.percentile(disc_patch, 70)
    disc_binary = (disc_patch >= patch_thresh).astype(np.uint8)
    contours, _ = cv2.findContours(disc_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        (cx, cy), radius = cv2.minEnclosingCircle(c)
        od_diam = max(40.0, min(75.0, 2.0 * radius))
    else:
        od_diam = 55.0
    od_radius = od_diam / 2.0
    
    # Annulus contrast for signal saliency s_OD
    # Annulus between 1.5 * radius and 3.0 * radius around (od_x, od_y)
    Y, X = np.ogrid[:h, :w]
    dist_from_od = np.sqrt((X - od_x)**2 + (Y - od_y)**2)
    annulus_mask = ((dist_from_od >= 1.5 * od_radius) & (dist_from_od <= 3.0 * od_radius) & (roi_mask > 0))
    
    peak_intensity = float(r[od_y, od_x])
    if annulus_mask.sum() > 0:
        mu_annulus = float(np.mean(r[annulus_mask]))
        sigma_annulus = float(np.std(r[annulus_mask]))
    else:
        mu_annulus = 128.0
        sigma_annulus = 30.0
        
    s_od = float(sigmoid((peak_intensity - mu_annulus) / max(sigma_annulus, 1e-4)))
    
    # Eye laterality & temporal direction:
    # If od_x is in left half of image (od_x < w/2), OD is nasal in a left fundus photograph;
    # fovea is located temporal to the disc (towards the right, x > od_x).
    # If od_x is in right half of image (od_x >= w/2), fovea is towards the left (x < od_x).
    if od_x < w / 2:
        temporal_dx = 1.0  # search to the right
        fov_xmin = int(min(w - 20, od_x + 60))
        fov_xmax = int(min(w - 10, od_x + 130))
    else:
        temporal_dx = -1.0  # search to the left
        fov_xmin = int(max(10, od_x - 130))
        fov_xmax = int(max(20, od_x - 60))
        
    fov_ymin = int(max(20, od_y - 40))
    fov_ymax = int(min(h - 20, od_y + 40))
    
    # Search for foveal depression (minimum green intensity avascular zone)
    fov_search_roi = g[fov_ymin:fov_ymax, fov_xmin:fov_xmax].astype(np.float32)
    fov_roi_mask = roi_mask[fov_ymin:fov_ymax, fov_xmin:fov_xmax]
    
    fov_blur = cv2.GaussianBlur(fov_search_roi, (11, 11), 0)
    fov_blur[fov_roi_mask == 0] = 999.0  # mask background
    
    min_fv, max_fv, min_floc, max_floc = cv2.minMaxLoc(fov_blur)
    fov_x = float(min_floc[0] + fov_xmin)
    fov_y = float(min_floc[1] + fov_ymin)
    
    # Geometric plausibility g_dist
    measured_od_fov_dist = math.sqrt((od_x - fov_x)**2 + (od_y - fov_y)**2)
    d_0 = 90.0  # expected standard retinal distance at 384x384 (~15 degrees)
    sigma_geo = 25.0
    g_dist = float(math.exp(-((measured_od_fov_dist - d_0)**2) / (2.0 * sigma_geo**2)))
    
    # Composite confidence score q
    q = float(s_od * g_dist)
    
    # Calibrated fallback threshold tau = 0.65
    tau = 0.65
    bypass_triggered = bool(q < tau)
    
    return {
        "od_pred": (float(od_x), float(od_y), float(od_radius), float(od_diam)),
        "fov_pred": (float(fov_x), float(fov_y)),
        "measured_dist": float(measured_od_fov_dist),
        "s_od": round(s_od, 4),
        "g_dist": round(g_dist, 4),
        "q": round(q, 4),
        "bypass_triggered": bypass_triggered
    }

def run_landmark_evaluation():
    ref_path = "outputs/landmark_feasibility_pilot_v9_1/reference_annotations.json"
    with open(ref_path) as f:
        ref_data = json.load(f)
        
    annotations = ref_data["annotations"]
    total_images = len(annotations)
    
    eval_results = []
    
    od_success_count = 0
    od_failure_count = 0
    od_excluded_count = 0
    
    fov_success_count = 0
    fov_failure_count = 0
    fov_excluded_count = 0
    
    bypass_active_count = 0
    
    out_dir_outputs = "outputs/landmark_feasibility_pilot_v9_1"
    out_dir_docs = "docs/audit/landmark_feasibility_pilot_v9_1"
    overlay_out_dir = os.path.join(out_dir_outputs, "overlays")
    overlay_docs_dir = os.path.join(out_dir_docs, "overlays")
    os.makedirs(overlay_out_dir, exist_ok=True)
    os.makedirs(overlay_docs_dir, exist_ok=True)
    
    csv_rows = [[
        "pilot_id", "class", "filename",
        "od_x_ref", "od_y_ref", "od_diam_ref", "od_identifiable",
        "od_x_pred", "od_y_pred", "od_diam_pred",
        "od_error_px", "od_error_norm", "od_success",
        "fov_x_ref", "fov_y_ref", "fov_identifiable",
        "fov_x_pred", "fov_y_pred",
        "fov_error_px", "fov_error_norm", "fov_success",
        "s_od", "g_dist", "q_confidence", "bypass_triggered", "failure_reasons"
    ]]
    
    for ann in annotations:
        pid = ann["pilot_id"]
        cls = ann["class"]
        fn = ann["filename"]
        img_path = ann["preprocessed_384_path"]
        
        ref_od = ann["reference_landmarks"]["optic_disc"]
        ref_fov = ann["reference_landmarks"]["fovea"]
        
        # Run candidate locator
        pred = locate_landmarks_heuristic(img_path)
        
        od_pred_x, od_pred_y, od_pred_r, od_pred_d = pred["od_pred"]
        fov_pred_x, fov_pred_y = pred["fov_pred"]
        
        failures = []
        
        # Optic Disc Error
        if ref_od["confidently_identifiable"]:
            d_px_od = math.sqrt((od_pred_x - ref_od["center_x"])**2 + (od_pred_y - ref_od["center_y"])**2)
            d_norm_od = d_px_od / ref_od["diameter_px"]
            od_success = bool(d_norm_od <= 0.50)
            if od_success:
                od_success_count += 1
            else:
                od_failure_count += 1
                failures.append(f"OD error exceeds threshold ({d_norm_od:.2f} > 0.50)")
        else:
            d_px_od = None
            d_norm_od = None
            od_success = False
            od_excluded_count += 1
            failures.append("OD unidentifiable in reference")
            
        # Fovea Error
        if ref_fov["confidently_identifiable"]:
            d_px_fov = math.sqrt((fov_pred_x - ref_fov["center_x"])**2 + (fov_pred_y - ref_fov["center_y"])**2)
            d_norm_fov = d_px_fov / ref_od["diameter_px"]
            fov_success = bool(d_norm_fov <= 0.75)
            if fov_success:
                fov_success_count += 1
            else:
                fov_failure_count += 1
                failures.append(f"Fovea error exceeds threshold ({d_norm_fov:.2f} > 0.75)")
        else:
            d_px_fov = None
            d_norm_fov = None
            fov_success = False
            fov_excluded_count += 1
            failures.append("Fovea unidentifiable in reference (severe pathology)")
            
        if pred["bypass_triggered"]:
            bypass_active_count += 1
            
        # Draw Visual Overlay
        img_bgr = cv2.imread(img_path)
        overlay = img_bgr.copy()
        
        # Ground Truth in GREEN
        if ref_od["confidently_identifiable"]:
            cv2.circle(overlay, (int(ref_od["center_x"]), int(ref_od["center_y"])), int(ref_od["diameter_px"]/2), (0, 255, 0), 2)
            cv2.circle(overlay, (int(ref_od["center_x"]), int(ref_od["center_y"])), 3, (0, 255, 0), -1)
        if ref_fov["confidently_identifiable"]:
            fx, fy = int(ref_fov["center_x"]), int(ref_fov["center_y"])
            cv2.drawMarker(overlay, (fx, fy), (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
            
        # Predicted in RED / ORANGE
        od_col = (0, 255, 255) if od_success else (0, 0, 255)
        cv2.circle(overlay, (int(od_pred_x), int(od_pred_y)), int(od_pred_d/2), od_col, 2)
        cv2.circle(overlay, (int(od_pred_x), int(od_pred_y)), 3, od_col, -1)
        
        fov_col = (0, 255, 255) if fov_success else (0, 0, 255)
        cv2.drawMarker(overlay, (int(fov_pred_x), int(fov_pred_y)), fov_col, cv2.MARKER_TILTED_CROSS, 16, 2)
        
        # Error vectors
        if ref_od["confidently_identifiable"]:
            cv2.line(overlay, (int(ref_od["center_x"]), int(ref_od["center_y"])), (int(od_pred_x), int(od_pred_y)), (0, 0, 255), 1)
        if ref_fov["confidently_identifiable"]:
            cv2.line(overlay, (int(ref_fov["center_x"]), int(ref_fov["center_y"])), (int(fov_pred_x), int(fov_pred_y)), (0, 0, 255), 1)
            
        # Status banner
        od_txt = f"OD: {d_norm_od:.2f}D {'PASS' if od_success else 'FAIL'}" if d_norm_od is not None else "OD: UNIDENTIFIED"
        fov_txt = f"Fov: {d_norm_fov:.2f}D {'PASS' if fov_success else 'FAIL'}" if d_norm_fov is not None else "Fov: UNIDENTIFIED"
        bypass_txt = "BYPASS ACTIVE" if pred["bypass_triggered"] else "ACTIVE"
        
        cv2.putText(overlay, f"{pid} ({cls})", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
        cv2.putText(overlay, f"{od_txt} | {fov_txt}", (8, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)
        cv2.putText(overlay, f"q={pred['q']:.3f} [{bypass_txt}]", (8, 376), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 165, 255) if pred["bypass_triggered"] else (0, 255, 0), 1)
        
        overlay_name = f"overlay_{pid}_{cls.replace(' ', '_').replace('[', '').replace(']', '')}_{fn}.png"
        cv2.imwrite(os.path.join(overlay_out_dir, overlay_name), overlay)
        cv2.imwrite(os.path.join(overlay_docs_dir, overlay_name), overlay)
        
        eval_item = {
            "pilot_id": pid,
            "class": cls,
            "filename": fn,
            "od_evaluation": {
                "ref_identifiable": ref_od["confidently_identifiable"],
                "ref_center": [ref_od["center_x"], ref_od["center_y"]],
                "ref_diameter": ref_od["diameter_px"],
                "pred_center": [od_pred_x, od_pred_y],
                "pred_diameter": od_pred_d,
                "error_px": round(d_px_od, 2) if d_px_od is not None else None,
                "error_norm": round(d_norm_od, 3) if d_norm_od is not None else None,
                "success": od_success
            },
            "fov_evaluation": {
                "ref_identifiable": ref_fov["confidently_identifiable"],
                "ref_center": [ref_fov["center_x"], ref_fov["center_y"]] if ref_fov["confidently_identifiable"] else None,
                "pred_center": [fov_pred_x, fov_pred_y],
                "error_px": round(d_px_fov, 2) if d_px_fov is not None else None,
                "error_norm": round(d_norm_fov, 3) if d_norm_fov is not None else None,
                "success": fov_success
            },
            "confidence_metrics": {
                "s_od": pred["s_od"],
                "g_dist": pred["g_dist"],
                "q": pred["q"],
                "bypass_triggered": pred["bypass_triggered"]
            },
            "failures_and_notes": failures
        }
        eval_results.append(eval_item)
        
        csv_rows.append([
            pid, cls, fn,
            ref_od["center_x"], ref_od["center_y"], ref_od["diameter_px"], ref_od["confidently_identifiable"],
            od_pred_x, od_pred_y, od_pred_d,
            f"{d_px_od:.2f}" if d_px_od is not None else "N/A",
            f"{d_norm_od:.3f}" if d_norm_od is not None else "N/A",
            od_success,
            ref_fov["center_x"] if ref_fov["confidently_identifiable"] else "N/A",
            ref_fov["center_y"] if ref_fov["confidently_identifiable"] else "N/A",
            ref_fov["confidently_identifiable"],
            fov_pred_x, fov_pred_y,
            f"{d_px_fov:.2f}" if d_px_fov is not None else "N/A",
            f"{d_norm_fov:.3f}" if d_norm_fov is not None else "N/A",
            fov_success,
            pred["s_od"], pred["g_dist"], pred["q"], pred["bypass_triggered"],
            "; ".join(failures) if failures else "None"
        ])
        
    # Decision Gate Calculation (Priority-Ordered):
    # Rule 1: NO-GO / REDESIGN: OD < 38/50 (less than 76%) OR Fovea < 35/50 (less than 70%)
    # Rule 2: GO: OD >= 45/50 (90%) AND Fovea >= 43/50 (86%)
    # Rule 3: INCONCLUSIVE / REVISE: all other combinations
    
    # Denominators:
    # Full Cohort Denominator (N=50)
    od_rate_full = od_success_count / total_images
    fov_rate_full = fov_success_count / total_images
    
    # Identifiable Denominator
    n_od_id = total_images - od_excluded_count
    n_fov_id = total_images - fov_excluded_count
    od_rate_id = od_success_count / n_od_id if n_od_id > 0 else 0.0
    fov_rate_id = fov_success_count / n_fov_id if n_fov_id > 0 else 0.0
    
    # Apply Decision Rules
    if od_success_count < 38 or fov_success_count < 35:
        decision_gate_result = "NO-GO / REDESIGN"
        recommendation = "Halt explicit coordinate gating. Unsupervised heuristic localization fails to meet minimum feasibility thresholds (<76% OD or <70% Fovea). Pivot to end-to-end deformable attention or unconditioned multi-scale spatial attention."
    elif od_success_count >= 45 and fov_success_count >= 43:
        decision_gate_result = "GO"
        recommendation = "Proceed to implementation of ODF-Gated Attention with verified bypass fallback. Execute forward-backward GPU memory profiling before training."
    else:
        decision_gate_result = "INCONCLUSIVE / REVISE"
        recommendation = "Halt classifier training. Refine anatomical locator (e.g. vessel arcade tracing, multi-scale matched filters) and re-evaluate on an independent 50-image set."
        
    summary_report = {
        "milestone": "V9.1",
        "title": "50-Image Landmark Feasibility Pilot Evaluation Report",
        "cohort_summary": {
            "total_images": total_images,
            "od_identifiable": n_od_id,
            "od_unidentifiable": od_excluded_count,
            "fov_identifiable": n_fov_id,
            "fov_unidentifiable": fov_excluded_count
        },
        "quantitative_results": {
            "full_denominator_N50": {
                "od_success": f"{od_success_count}/{total_images} ({od_rate_full*100:.1f}%)",
                "fov_success": f"{fov_success_count}/{total_images} ({fov_rate_full*100:.1f}%)"
            },
            "identifiable_denominator": {
                "od_success": f"{od_success_count}/{n_od_id} ({od_rate_id*100:.1f}%)",
                "fov_success": f"{fov_success_count}/{n_fov_id} ({fov_rate_id*100:.1f}%)"
            },
            "bypass_activation_rate": f"{bypass_active_count}/{total_images} ({bypass_active_count/total_images*100:.1f}%)"
        },
        "decision_gate": {
            "order_of_rules": [
                "1. NO-GO: OD < 38/50 OR Fovea < 35/50",
                "2. GO: OD >= 45/50 AND Fovea >= 43/50",
                "3. INCONCLUSIVE: All remaining combinations"
            ],
            "result": decision_gate_result,
            "recommendation": recommendation
        },
        "per_image_evaluations": eval_results
    }
    
    # Save results
    for d in [out_dir_outputs, out_dir_docs]:
        json_path = os.path.join(d, "pilot_evaluation_results.json")
        csv_path = os.path.join(d, "pilot_evaluation_results.csv")
        with open(json_path, "w") as f:
            json.dump(summary_report, f, indent=2)
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(csv_rows)
            
    print("=" * 60)
    print("MILESTONE V9.1 LANDMARK FEASIBILITY PILOT EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Total Cohort: {total_images} images across 9 posterior-fundus classes")
    print(f"Optic Disc Success (d_norm <= 0.50): {od_success_count}/{total_images} ({od_rate_full*100:.1f}%) [Identifiable: {od_success_count}/{n_od_id} ({od_rate_id*100:.1f}%)]")
    print(f"Fovea Success (d_norm <= 0.75):      {fov_success_count}/{total_images} ({fov_rate_full*100:.1f}%) [Identifiable: {fov_success_count}/{n_fov_id} ({fov_rate_id*100:.1f}%)]")
    print(f"Bypass Triggered (q < 0.65):         {bypass_active_count}/{total_images} ({bypass_active_count/total_images*100:.1f}%)")
    print(f"Decision Gate Result:                {decision_gate_result}")
    print(f"Recommendation:                      {recommendation}")
    print("=" * 60)

if __name__ == "__main__":
    run_landmark_evaluation()

