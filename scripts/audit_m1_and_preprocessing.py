import json
import hashlib
import time
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix
import cv2
import torch

from src.metrics import compute_metrics

NINE_DISEASE_CLASSES = [
    'Central Serous Chorioretinopathy [Color Fundus]',
    'Diabetic Retinopathy',
    'Disc Edema',
    'Glaucoma',
    'Healthy',
    'Macular Scar',
    'Myopia',
    'Retinal Detachment',
    'Retinitis Pigmentosa'
]

def sha256_file(filepath):
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def run_m1_output_verification():
    print("--- 1. VERIFYING M1 OUTPUTS ---")
    p224_ckpt = "outputs/clean_9class_convnext_small_224_seed42/best_model.pth"
    p384_ckpt = "outputs/clean_9class_convnext_small_384_seed42/best_model.pth"
    
    hash_224 = sha256_file(p224_ckpt)
    hash_384 = sha256_file(p384_ckpt)
    
    print(f"224 Checkpoint: {p224_ckpt}")
    print(f"  SHA-256: {hash_224}")
    print(f"  File size: {os.path.getsize(p224_ckpt):,} bytes")
    
    print(f"384 Checkpoint: {p384_ckpt}")
    print(f"  SHA-256: {hash_384}")
    print(f"  File size: {os.path.getsize(p384_ckpt):,} bytes")

    # Load summary json
    with open("outputs/clean_9class_convnext_small_224_seed42/val_evaluation_summary.json") as f:
        sum_224 = json.load(f)
    with open("outputs/clean_9class_convnext_small_384_seed42/val_evaluation_summary.json") as f:
        sum_384 = json.load(f)
        
    return {
        "ckpt_224": {"path": p224_ckpt, "sha256": hash_224, "size": os.path.getsize(p224_ckpt), "summary": sum_224},
        "ckpt_384": {"path": p384_ckpt, "sha256": hash_384, "size": os.path.getsize(p384_ckpt), "summary": sum_384}
    }

def run_recalculation_and_paired_analysis():
    print("\n--- 2 & 3. RECALCULATING METRICS & PAIRED STATISTICAL ANALYSIS ---")
    df_224 = pd.read_csv("outputs/clean_9class_convnext_small_224_seed42/val_predictions.csv")
    df_384 = pd.read_csv("outputs/clean_9class_convnext_small_384_seed42/val_predictions.csv")
    
    assert len(df_224) == 560, f"Expected 560 samples, got {len(df_224)}"
    assert len(df_384) == 560, f"Expected 560 samples, got {len(df_384)}"
    assert (df_224["image_path"] == df_384["image_path"]).all(), "Validation sample alignment mismatch!"
    assert (df_224["true_label_idx"] == df_384["true_label_idx"]).all(), "Ground truth label mismatch!"

    y_true = df_224["true_label_idx"].values
    y_pred_224 = df_224["predicted_label_idx"].values
    y_pred_384 = df_384["predicted_label_idx"].values
    
    prob_cols_224 = [f"prob_{c}" for c in NINE_DISEASE_CLASSES]
    prob_cols_384 = [f"prob_{c}" for c in NINE_DISEASE_CLASSES]
    y_prob_224 = df_224[prob_cols_224].values
    y_prob_384 = df_384[prob_cols_384].values

    metrics_224 = compute_metrics(y_true, y_pred_224, y_prob_224, NINE_DISEASE_CLASSES)
    metrics_384 = compute_metrics(y_true, y_pred_384, y_prob_384, NINE_DISEASE_CLASSES)
    
    print(f"224 Recalculated: Acc={metrics_224['accuracy']:.4f}, Macro-F1={metrics_224['macro_f1']:.4f}, BalAcc={metrics_224['balanced_accuracy']:.4f}, Kappa={metrics_224['nominal_cohen_kappa']:.4f}")
    print(f"384 Recalculated: Acc={metrics_384['accuracy']:.4f}, Macro-F1={metrics_384['macro_f1']:.4f}, BalAcc={metrics_384['balanced_accuracy']:.4f}, Kappa={metrics_384['nominal_cohen_kappa']:.4f}")

    # McNemar's Test for Paired Accuracy
    # Both evaluated on same 560 samples
    corr_224 = (y_pred_224 == y_true)
    corr_384 = (y_pred_384 == y_true)
    
    n11 = int(np.sum(corr_224 & corr_384))    # Both correct
    n10 = int(np.sum(corr_224 & ~corr_384))   # 224 correct, 384 wrong (regressed)
    n01 = int(np.sum(~corr_224 & corr_384))   # 224 wrong, 384 correct (improved)
    n00 = int(np.sum(~corr_224 & ~corr_384))  # Both wrong
    
    print(f"\nMcNemar Contingency Table:")
    print(f"                 384 Correct    384 Incorrect    Total")
    print(f"224 Correct        {n11:^11d}    {n10:^13d}    {n11+n10:^5d}")
    print(f"224 Incorrect      {n01:^11d}    {n00:^13d}    {n01+n00:^5d}")
    print(f"Total              {n11+n01:^11d}    {n10+n00:^13d}    560")
    
    # Discordant pairs: b = n01 (improved by 384), c = n10 (regressed by 384)
    # With continuity correction: (|b - c| - 1)^2 / (b + c)
    b = n01
    c = n10
    total_discordant = b + c
    
    chi2_corrected = ((abs(b - c) - 1.0) ** 2) / total_discordant if total_discordant > 0 else 0.0
    p_val_corrected = stats.chi2.sf(chi2_corrected, df=1)
    
    chi2_uncorrected = ((b - c) ** 2) / total_discordant if total_discordant > 0 else 0.0
    p_val_uncorrected = stats.chi2.sf(chi2_uncorrected, df=1)
    
    # Exact binomial two-sided test
    exact_binom_res = stats.binomtest(min(b, c), total_discordant, 0.5, alternative='two-sided')
    exact_p_val = exact_binom_res.pvalue
    
    print(f"Discordant pairs: Improved={b}, Regressed={c}, Total={total_discordant}")
    print(f"McNemar with continuity correction: chi2 = {chi2_corrected:.4f}, p = {p_val_corrected:.4f}")
    print(f"McNemar uncorrected: chi2 = {chi2_uncorrected:.4f}, p = {p_val_uncorrected:.4f}")
    print(f"Exact Binomial two-sided test: p = {exact_p_val:.4f}")

    # Paired Stratified Bootstrap
    print("\nRunning Paired Stratified Bootstrap (10,000 resamples)...")
    np.random.seed(42)
    B = 10000
    
    # Group indices by class for stratified sampling
    class_indices = [np.where(y_true == c)[0] for c in range(len(NINE_DISEASE_CLASSES))]
    
    diff_macro_f1 = np.zeros(B)
    diff_bal_acc = np.zeros(B)
    diff_acc = np.zeros(B)
    diff_kappa = np.zeros(B)
    
    f1_224_boot = np.zeros(B)
    f1_384_boot = np.zeros(B)
    bal_acc_224_boot = np.zeros(B)
    bal_acc_384_boot = np.zeros(B)
    
    for i in range(B):
        # Sample with replacement within each class
        boot_idx = np.concatenate([
            np.random.choice(c_idx, size=len(c_idx), replace=True)
            for c_idx in class_indices
        ])
        
        m_224_b = compute_metrics(y_true[boot_idx], y_pred_224[boot_idx], None, NINE_DISEASE_CLASSES)
        m_384_b = compute_metrics(y_true[boot_idx], y_pred_384[boot_idx], None, NINE_DISEASE_CLASSES)
        
        diff_macro_f1[i] = m_384_b['macro_f1'] - m_224_b['macro_f1']
        diff_bal_acc[i] = m_384_b['balanced_accuracy'] - m_224_b['balanced_accuracy']
        diff_acc[i] = m_384_b['accuracy'] - m_224_b['accuracy']
        diff_kappa[i] = m_384_b['nominal_cohen_kappa'] - m_224_b['nominal_cohen_kappa']
        
        f1_224_boot[i] = m_224_b['macro_f1']
        f1_384_boot[i] = m_384_b['macro_f1']
        bal_acc_224_boot[i] = m_224_b['balanced_accuracy']
        bal_acc_384_boot[i] = m_384_b['balanced_accuracy']
        
    ci_macro_f1 = np.percentile(diff_macro_f1, [2.5, 97.5])
    ci_bal_acc = np.percentile(diff_bal_acc, [2.5, 97.5])
    ci_acc = np.percentile(diff_acc, [2.5, 97.5])
    ci_kappa = np.percentile(diff_kappa, [2.5, 97.5])
    
    ci_f1_224 = np.percentile(f1_224_boot, [2.5, 97.5])
    ci_f1_384 = np.percentile(f1_384_boot, [2.5, 97.5])
    ci_bal_224 = np.percentile(bal_acc_224_boot, [2.5, 97.5])
    ci_bal_384 = np.percentile(bal_acc_384_boot, [2.5, 97.5])
    
    p_boot_f1 = np.mean(diff_macro_f1 <= 0)
    p_boot_bal = np.mean(diff_bal_acc <= 0)
    p_boot_acc = np.mean(diff_acc <= 0)
    
    print(f"Macro-F1 224: {metrics_224['macro_f1']*100:.2f}% [95% CI: {ci_f1_224[0]*100:.2f}%, {ci_f1_224[1]*100:.2f}%]")
    print(f"Macro-F1 384: {metrics_384['macro_f1']*100:.2f}% [95% CI: {ci_f1_384[0]*100:.2f}%, {ci_f1_384[1]*100:.2f}%]")
    print(f"Delta Macro-F1 (384 - 224): {np.mean(diff_macro_f1)*100:+.2f} pp [95% CI: {ci_macro_f1[0]*100:+.2f} pp, {ci_macro_f1[1]*100:+.2f} pp], P(Delta <= 0) = {p_boot_f1:.4f}")
    print(f"Delta Balanced Acc (384 - 224): {np.mean(diff_bal_acc)*100:+.2f} pp [95% CI: {ci_bal_acc[0]*100:+.2f} pp, {ci_bal_acc[1]*100:+.2f} pp], P(Delta <= 0) = {p_boot_bal:.4f}")
    print(f"Delta Accuracy (384 - 224): {np.mean(diff_acc)*100:+.2f} pp [95% CI: {ci_acc[0]*100:+.2f} pp, {ci_acc[1]*100:+.2f} pp], P(Delta <= 0) = {p_boot_acc:.4f}")

    # Detailed Error Overlap & Disagreements
    disagreements = []
    both_wrong = []
    for idx in range(len(df_224)):
        row_224 = df_224.iloc[idx]
        row_384 = df_384.iloc[idx]
        true_name = row_224["true_label_name"]
        pred_224_name = row_224["predicted_label_name"]
        pred_384_name = row_384["predicted_label_name"]
        c_224 = row_224["is_correct"]
        c_384 = row_384["is_correct"]
        
        if c_224 != c_384:
            disagreements.append({
                "sample_index": idx,
                "image_path": row_224["image_path"],
                "true_class": true_name,
                "pred_224": pred_224_name,
                "pred_384": pred_384_name,
                "status": "Fixed by 384" if c_384 else "Regressed by 384",
                "conf_224": float(row_224["confidence"]),
                "conf_384": float(row_384["confidence"])
            })
        elif not c_224 and not c_384:
            both_wrong.append({
                "sample_index": idx,
                "image_path": row_224["image_path"],
                "true_class": true_name,
                "pred_224": pred_224_name,
                "pred_384": pred_384_name
            })
            
    print(f"\nTotal Disagreements: {len(disagreements)}")
    print(f"  Fixed by 384: {sum(1 for d in disagreements if d['status'] == 'Fixed by 384')}")
    print(f"  Regressed by 384: {sum(1 for d in disagreements if d['status'] == 'Regressed by 384')}")
    print(f"Total samples misclassified by both models: {len(both_wrong)}")

    paired_summary = {
        "metrics_224": metrics_224,
        "metrics_384": metrics_384,
        "mcnemar": {
            "n11_both_correct": n11,
            "n10_224corr_384wrong": n10,
            "n01_224wrong_384corr": n01,
            "n00_both_wrong": n00,
            "chi2_corrected": float(chi2_corrected),
            "p_val_corrected": float(p_val_corrected),
            "chi2_uncorrected": float(chi2_uncorrected),
            "p_val_uncorrected": float(p_val_uncorrected),
            "exact_binomial_p": float(exact_p_val)
        },
        "bootstrap_10000": {
            "ci_macro_f1_diff": [float(ci_macro_f1[0]), float(ci_macro_f1[1])],
            "ci_bal_acc_diff": [float(ci_bal_acc[0]), float(ci_bal_acc[1])],
            "ci_acc_diff": [float(ci_acc[0]), float(ci_acc[1])],
            "ci_kappa_diff": [float(ci_kappa[0]), float(ci_kappa[1])],
            "ci_f1_224": [float(ci_f1_224[0]), float(ci_f1_224[1])],
            "ci_f1_384": [float(ci_f1_384[0]), float(ci_f1_384[1])],
            "ci_bal_224": [float(ci_bal_224[0]), float(ci_bal_224[1])],
            "ci_bal_384": [float(ci_bal_384[0]), float(ci_bal_384[1])],
            "p_boot_f1": float(p_boot_f1),
            "p_boot_bal": float(p_boot_bal),
            "p_boot_acc": float(p_boot_acc)
        },
        "disagreements": disagreements,
        "both_wrong_count": len(both_wrong)
    }
    
    with open("outputs/v10_m1_paired_analysis.json", "w") as f:
        json.dump(paired_summary, f, indent=2)
        
    return paired_summary

def run_clahe_mathematical_audit():
    print("\n--- 4. CLAHE MATHEMATICAL AND TIMING AUDIT ---")
    from src.data.preprocessing import crop_fundus_area, apply_clahe
    
    # Test on a representative subset of validation images
    sample_images = [
        "data_clean/val/Diabetic Retinopathy/DR101.jpg",
        "data_clean/val/Glaucoma/Glaucoma106.jpg",
        "data_clean/val/Macular Scar/Macular Scar101.jpg",
        "data_clean/val/Central Serous Chorioretinopathy [Color Fundus]/CSCR21.jpg",
    ]
    
    diff_records = []
    
    for img_p in sample_images:
        if not os.path.exists(img_p):
            continue
        raw_bgr = cv2.imread(img_p)
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
        h, w = raw_rgb.shape[:2]
        
        # Method 1: Current Existing Pipeline (Ground Truth)
        # Crop -> CLAHE at native resolution -> Resize to 224/384
        t0 = time.perf_counter()
        c_img = crop_fundus_area(raw_rgb)
        clahe_native = apply_clahe(c_img, clip_limit=2.0, tile_grid_size=(8, 8))
        img_m1_224 = cv2.resize(clahe_native, (224, 224), interpolation=cv2.INTER_LINEAR)
        img_m1_384 = cv2.resize(clahe_native, (384, 384), interpolation=cv2.INTER_LINEAR)
        t_m1 = time.perf_counter() - t0
        
        # Method 2: Resized First (Ablation Condition)
        # Crop -> Resize to 224/384 -> CLAHE at resized resolution
        t0 = time.perf_counter()
        c_img2 = crop_fundus_area(raw_rgb)
        res_224 = cv2.resize(c_img2, (224, 224), interpolation=cv2.INTER_LINEAR)
        img_m2_224 = apply_clahe(res_224, clip_limit=2.0, tile_grid_size=(8, 8))
        res_384 = cv2.resize(c_img2, (384, 384), interpolation=cv2.INTER_LINEAR)
        img_m2_384 = apply_clahe(res_384, clip_limit=2.0, tile_grid_size=(8, 8))
        t_m2 = time.perf_counter() - t0
        
        # Compute exact mathematical differences
        # For 224
        diff_224 = np.abs(img_m1_224.astype(np.float32) - img_m2_224.astype(np.float32))
        mae_224 = np.mean(diff_224)
        rmse_224 = np.sqrt(np.mean(diff_224**2))
        max_delta_224 = np.max(diff_224)
        psnr_224 = cv2.PSNR(img_m1_224, img_m2_224)
        
        # For 384
        diff_384 = np.abs(img_m1_384.astype(np.float32) - img_m2_384.astype(np.float32))
        mae_384 = np.mean(diff_384)
        rmse_384 = np.sqrt(np.mean(diff_384**2))
        max_delta_384 = np.max(diff_384)
        psnr_384 = cv2.PSNR(img_m1_384, img_m2_384)
        
        diff_records.append({
            "image": Path(img_p).name,
            "raw_shape": f"{w}x{h}",
            "mae_224": float(mae_224),
            "rmse_224": float(rmse_224),
            "max_delta_224": float(max_delta_224),
            "psnr_224_db": float(psnr_224),
            "mae_384": float(mae_384),
            "rmse_384": float(rmse_384),
            "max_delta_384": float(max_delta_384),
            "psnr_384_db": float(psnr_384),
            "time_m1_ms": t_m1 * 1000,
            "time_m2_ms": t_m2 * 1000,
        })
        
    print(f"Analyzed {len(diff_records)} fundus images across pipelines.")
    for r in diff_records:
        print(f"[{r['image']}] Raw {r['raw_shape']}:")
        print(f"  At 224: MAE = {r['mae_224']:.2f}/255, RMSE = {r['rmse_224']:.2f}, Max Delta = {r['max_delta_224']:.0f}, PSNR = {r['psnr_224_db']:.2f} dB")
        print(f"  At 384: MAE = {r['mae_384']:.2f}/255, RMSE = {r['rmse_384']:.2f}, Max Delta = {r['max_delta_384']:.0f}, PSNR = {r['psnr_384_db']:.2f} dB")
        print(f"  Time: Existing M1 pipeline = {r['time_m1_ms']:.1f}ms vs Resized-first = {r['time_m2_ms']:.1f}ms")

    # Now assess Deterministic Caching:
    # If we cache the preprocessed image: crop_fundus_area + apply_clahe (native resolution)
    # How much time does it take to load from cache vs compute from raw?
    test_img = sample_images[0]
    raw_bgr = cv2.imread(test_img)
    raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
    preprocessed_exact = apply_clahe(crop_fundus_area(raw_rgb), clip_limit=2.0, tile_grid_size=(8, 8))
    
    cache_dir = Path("outputs/.cache_test")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file_png = cache_dir / "test_preprocessed.png"
    cache_file_jpg = cache_dir / "test_preprocessed.jpg"
    
    cv2.imwrite(str(cache_file_png), cv2.cvtColor(preprocessed_exact, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    cv2.imwrite(str(cache_file_jpg), cv2.cvtColor(preprocessed_exact, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    
    # Measure time to compute vs load from disk
    N_BENCH = 20
    t0 = time.perf_counter()
    for _ in range(N_BENCH):
        _ = apply_clahe(crop_fundus_area(cv2.cvtColor(cv2.imread(test_img), cv2.COLOR_BGR2RGB)), clip_limit=2.0, tile_grid_size=(8, 8))
    t_compute = (time.perf_counter() - t0) / N_BENCH
    
    t0 = time.perf_counter()
    for _ in range(N_BENCH):
        _ = cv2.imread(str(cache_file_png))
    t_read_png = (time.perf_counter() - t0) / N_BENCH
    
    t0 = time.perf_counter()
    for _ in range(N_BENCH):
        _ = cv2.imread(str(cache_file_jpg))
    t_read_jpg = (time.perf_counter() - t0) / N_BENCH
    
    print(f"\nCaching Benchmark:")
    print(f"  Raw Read + Crop + Native CLAHE compute time: {t_compute*1000:.1f} ms")
    print(f"  Load preprocessed from PNG cache: {t_read_png*1000:.1f} ms (Speedup: {t_compute/t_read_png:.1f}x)")
    print(f"  Load preprocessed from JPG (Q=95) cache: {t_read_jpg*1000:.1f} ms (Speedup: {t_compute/t_read_jpg:.1f}x)")
    
    # Calculate dataset size on disk if cached:
    # 2612 train + 560 val = 3172 images
    png_size = os.path.getsize(str(cache_file_png))
    jpg_size = os.path.getsize(str(cache_file_jpg))
    total_gb_png = (png_size * 3172) / (1024**3)
    total_gb_jpg = (jpg_size * 3172) / (1024**3)
    
    print(f"  Preprocessed image size: PNG={png_size/1024:.1f} KB, JPG={jpg_size/1024:.1f} KB")
    print(f"  Total dataset cache footprint (3,172 images): PNG = {total_gb_png:.2f} GB, JPG = {total_gb_jpg:.2f} GB")
    
    # Clean up test cache
    cache_file_png.unlink(missing_ok=True)
    cache_file_jpg.unlink(missing_ok=True)
    cache_dir.rmdir()

    clahe_summary = {
        "differences": diff_records,
        "caching_bench": {
            "compute_ms": float(t_compute * 1000),
            "read_png_ms": float(t_read_png * 1000),
            "read_jpg_ms": float(t_read_jpg * 1000),
            "speedup_png": float(t_compute / t_read_png),
            "speedup_jpg": float(t_compute / t_read_jpg),
            "total_gb_png": float(total_gb_png),
            "total_gb_jpg": float(total_gb_jpg)
        }
    }
    
    with open("outputs/v10_clahe_audit.json", "w") as f:
        json.dump(clahe_summary, f, indent=2)
        
    return clahe_summary

if __name__ == "__main__":
    v3 = run_clahe_mathematical_audit()
    print("\nCLAHE AUDIT COMPLETE.")
