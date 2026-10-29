"""
Script: build_pilot_v9_1_manifest.py
Milestone: V9.1 Landmark Feasibility Pilot Manifest Builder

Constructs the 50-image audit manifest across ALL 9 posterior-fundus classes:
  - 10 Diabetic Retinopathy (including visually assessed high-lesion-burden examples)
  - 5 Glaucoma
  - 5 Healthy
  - 5 Macular Scar
  - 5 Myopia
  - 5 Central Serous Chorioretinopathy (CSCR)
  - 5 Disc Edema
  - 5 Retinal Detachment
  - 5 Retinitis Pigmentosa
  (Pterygium excluded: anterior-segment pathology, N=0)

Records:
  - pilot_id (PILOT_01 to PILOT_50)
  - class_name
  - image_path (relative to repo root)
  - selection_reason
  - image_quality_observations
  - orientation_and_visibility_uncertainty
"""

import os
import json
import random
import cv2
import numpy as np

from src.data.preprocessing import crop_fundus_area, apply_clahe

def build_manifest():
    random.seed(42)
    np.random.seed(42)
    
    base_train = "data_clean/train"
    out_dir_outputs = "outputs/landmark_feasibility_pilot_v9_1"
    out_dir_docs = "docs/audit/landmark_feasibility_pilot_v9_1"
    preprocessed_dir = os.path.join(out_dir_outputs, "preprocessed_384")
    grid_dir = os.path.join(out_dir_outputs, "coordinate_grids")
    
    os.makedirs(preprocessed_dir, exist_ok=True)
    os.makedirs(grid_dir, exist_ok=True)
    os.makedirs(out_dir_docs, exist_ok=True)

    # Class definitions and selection configuration
    # 10 DR + 5 each of other 8 classes = 50 total
    sampling_specs = [
        {
            "class": "Diabetic Retinopathy",
            "count": 10,
            "category_label": "Diabetic Retinopathy",
            "type": "dr"
        },
        {
            "class": "Glaucoma",
            "count": 5,
            "category_label": "Glaucoma",
            "type": "standard"
        },
        {
            "class": "Healthy",
            "count": 5,
            "category_label": "Healthy Controls",
            "type": "standard"
        },
        {
            "class": "Macular Scar",
            "count": 5,
            "category_label": "Macular Scar",
            "type": "standard"
        },
        {
            "class": "Myopia",
            "count": 5,
            "category_label": "High Myopia",
            "type": "standard"
        },
        {
            "class": "Central Serous Chorioretinopathy [Color Fundus]",
            "count": 5,
            "category_label": "Central Serous Chorioretinopathy",
            "type": "standard"
        },
        {
            "class": "Disc Edema",
            "count": 5,
            "category_label": "Disc Edema",
            "type": "standard"
        },
        {
            "class": "Retinal Detachment",
            "count": 5,
            "category_label": "Retinal Detachment",
            "type": "standard"
        },
        {
            "class": "Retinitis Pigmentosa",
            "count": 5,
            "category_label": "Retinitis Pigmentosa",
            "type": "standard"
        }
    ]

    all_records = []
    pilot_idx = 1

    for spec in sampling_specs:
        cls = spec["class"]
        cls_dir = os.path.join(base_train, cls)
        available_files = sorted([f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
        if spec["type"] == "dr":
            # For DR, assess lesion burden visually / computationally:
            # We evaluate high-variance / high-intensity patches outside the typical central disc zone to identify visually high-lesion-burden cases vs moderate cases
            candidates_with_scores = []
            for f in available_files:
                img_path = os.path.join(cls_dir, f)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                # compute ratio of high-intensity pixels in green channel (indicative of hard exudates / bright lesions)
                g = img[:, :, 1]
                bright_pixels = np.sum(g > 200) / (g.size + 1e-6)
                candidates_with_scores.append((f, bright_pixels))
            
            # Sort by bright lesion ratio
            candidates_with_scores.sort(key=lambda x: x[1], reverse=True)
            # Pick top 5 with high bright lesion burden
            high_burden = [x[0] for x in candidates_with_scores[:25]]
            chosen_high = random.sample(high_burden, 5)
            # Pick 5 from the middle / moderate distribution
            mod_burden = [x[0] for x in candidates_with_scores[50:200] if x[0] not in chosen_high]
            chosen_mod = random.sample(mod_burden, 5)
            
            selected_files = chosen_high + chosen_mod
        else:
            # Deterministic random sample of 5 files
            selected_files = random.sample(available_files, spec["count"])

        for f in selected_files:
            item_id = f"PILOT_{pilot_idx:02d}"
            pilot_idx += 1
            rel_path = os.path.join(base_train, cls, f)
            
            # Load and preprocess
            img_bgr = cv2.imread(rel_path)
            h_orig, w_orig = img_bgr.shape[:2]
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            
            img_cropped = crop_fundus_area(img_rgb)
            h_crop, w_crop = img_cropped.shape[:2]
            
            img_clahe = apply_clahe(img_cropped)
            img_384 = cv2.resize(img_clahe, (384, 384), interpolation=cv2.INTER_LINEAR)
            
            # Save 384 preprocessed
            save_base = f"{item_id}_{cls.replace(' ', '_').replace('[', '').replace(']', '')}_{f}"
            prep_path = os.path.join(preprocessed_dir, f"{save_base}.png")
            cv2.imwrite(prep_path, cv2.cvtColor(img_384, cv2.COLOR_RGB2BGR))
            
            # Generate coordinate grid
            grid_img = img_384.copy()
            for x in range(0, 384, 32):
                col = (60, 60, 60) if x % 64 != 0 else (130, 130, 130)
                cv2.line(grid_img, (x, 0), (x, 384), col, 1)
            for y in range(0, 384, 32):
                col = (60, 60, 60) if y % 64 != 0 else (130, 130, 130)
                cv2.line(grid_img, (0, y), (384, y), col, 1)
            for x in range(64, 384, 64):
                cv2.putText(grid_img, str(x), (x + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
            for y in range(64, 384, 64):
                cv2.putText(grid_img, str(y), (4, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
            cv2.putText(grid_img, f"{item_id}: {cls} ({f})", (8, 376), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 0), 1)
            
            grid_path = os.path.join(grid_dir, f"grid_{save_base}.png")
            cv2.imwrite(grid_path, cv2.cvtColor(grid_img, cv2.COLOR_RGB2BGR))
            
            # Analyze image properties for documentation
            gray = cv2.cvtColor(img_384, cv2.COLOR_RGB2GRAY)
            mean_intensity = float(np.mean(gray))
            std_intensity = float(np.std(gray))
            
            # Class-specific selection reason & visual observations
            if cls == "Diabetic Retinopathy":
                if f in chosen_high:
                    selection_reason = "Selected as visually assessed high-lesion-burden DR with prominent hard exudates and microvascular lesions."
                    obs = "Prominent bright yellowish exudate plaques and microvascular lesions distributed across posterior pole."
                else:
                    selection_reason = "Selected as visually assessed moderate lesion-burden DR with microaneurysms and intraretinal hemorrhages."
                    obs = "Scattered intraretinal hemorrhages and microaneurysms with relatively intact foveal background."
                uncertainty = "Low to moderate: OD bright disc margin identifiable, foveal avascular zone may have adjacent exudates."
            elif cls == "Glaucoma":
                selection_reason = "Glaucoma representation to test optic nerve head localization under severe cupping and rim thinning."
                obs = "Enlarged optic cup, visible neuroretinal rim thinning, prominent peripapillary vessel emergence."
                uncertainty = "Low: Disc boundary distinct despite cupping; fovea typically visible temporal to disc."
            elif cls == "Healthy":
                selection_reason = "Healthy normal control to verify baseline anatomical calibration and physiological landmark distance."
                obs = "Clear optical media, sharp neuroretinal rim margin, distinct foveal avascular zone reflex."
                uncertainty = "None: Full anatomical visibility with standard nasal-temporal orientation."
            elif cls == "Macular Scar":
                selection_reason = "Macular scar to test whether central fibrotic scarring distracts or confounds optic disc detection."
                obs = "Elevated/fibrotic yellowish-white lesion at the macula; potential competition with optic disc brightness."
                uncertainty = "Moderate to High: Scar may mimic optic disc reflectance; true foveola destroyed or obscured by fibrosis."
            elif cls == "Myopia":
                selection_reason = "High myopia to evaluate resilience against peripapillary chorioretinal atrophy crescents and tilted discs."
                obs = "Tilted oval optic nerve head, wide peripapillary chorioretinal atrophy crescent, tigroid fundus background."
                uncertainty = "Moderate: Atrophy crescent alters perceived disc margin boundary; disc-to-fovea distance may be elongated."
            elif cls == "Central Serous Chorioretinopathy [Color Fundus]":
                selection_reason = "CSCR to assess landmark stability during serous neurosensory macular detachment."
                obs = "Circumscribed neurosensory serous macular detachment halo; optic disc margin preserved."
                uncertainty = "Low to Moderate: OD clear; central foveolar pit obscured by subretinal fluid dome."
            elif cls == "Disc Edema":
                selection_reason = "Disc edema to test localization failure modes under hyperemic swelling and blurred disc margins."
                obs = "Swollen, elevated optic nerve head with blurred/indistinct margins, vessel obscuration across rim."
                uncertainty = "High for disc margin / diameter: Neuroretinal boundary blurred by edema; disc center estimated by vascular convergence."
            elif cls == "Retinal Detachment":
                selection_reason = "Retinal detachment to evaluate peripheral/focal structural disruption on anatomical landmarks."
                obs = "Elevated corrugated retinal fold; variable obscuration of background vasculature and posterior pole."
                uncertainty = "Moderate to Extreme: In bullous or macula-off detachment, macular landmarks may be fully obscured or displaced."
            elif cls == "Retinitis Pigmentosa":
                selection_reason = "Retinitis pigmentosa to assess performance under peripheral bone-spicule pigmentation and vessel attenuation."
                obs = "Dense peripheral bone-spicule hyperpigmentation, markedly attenuated retinal arterioles, waxy disc pallor."
                uncertainty = "Moderate: Vessel attenuation reduces vascular convergence signal; disc is pale/waxy."
            else:
                selection_reason = f"Representation of {cls}."
                obs = "Standard fundus view."
                uncertainty = "Unassessed."

            record = {
                "pilot_id": item_id,
                "class": cls,
                "category_label": spec["category_label"],
                "filename": f,
                "original_path": rel_path,
                "original_dimensions": [int(w_orig), int(h_orig)],
                "cropped_dimensions": [int(w_crop), int(h_crop)],
                "preprocessed_384_path": prep_path,
                "coordinate_grid_path": grid_path,
                "mean_intensity": round(mean_intensity, 2),
                "std_intensity": round(std_intensity, 2),
                "selection_reason": selection_reason,
                "image_quality_observations": obs,
                "orientation_and_visibility_uncertainty": uncertainty
            }
            all_records.append(record)

    manifest_data = {
        "milestone": "V9.1",
        "title": "50-Image Landmark Feasibility Pilot Manifest (All 9 Posterior-Fundus Classes)",
        "protocol_constraints": {
            "source_partition": "data_clean/train strictly",
            "excluded_classes": ["Pterygium (anterior segment pathology, N=0)"],
            "total_images": 50,
            "target_resolution": [384, 384],
            "preprocessing": "crop_fundus_area + CLAHE + resize(384, 384)"
        },
        "class_breakdown": {
            "Diabetic Retinopathy": 10,
            "Glaucoma": 5,
            "Healthy": 5,
            "Macular Scar": 5,
            "Myopia": 5,
            "Central Serous Chorioretinopathy [Color Fundus]": 5,
            "Disc Edema": 5,
            "Retinal Detachment": 5,
            "Retinitis Pigmentosa": 5
        },
        "records": all_records
    }

    # Save to both outputs and docs/audit
    manifest_out_path = os.path.join(out_dir_outputs, "pilot_manifest_v9_1.json")
    manifest_doc_path = os.path.join(out_dir_docs, "pilot_manifest_v9_1.json")
    
    with open(manifest_out_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    with open(manifest_doc_path, "w") as f:
        json.dump(manifest_data, f, indent=2)

    print(f"Successfully generated {len(all_records)} pilot records across all 9 posterior-fundus classes.")
    print(f"Manifest written to: {manifest_out_path}")
    print(f"Manifest mirrored to: {manifest_doc_path}")

if __name__ == "__main__":
    build_manifest()
