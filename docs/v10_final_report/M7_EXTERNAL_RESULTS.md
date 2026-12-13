# M7-C External Evaluation Results (RFMiD v1.0)

**Cohort:** `3,152` screened, non-flagged RFMiD v1.0 images (`48` images from `71` pending overlap pairs conservatively excluded from `3,200` total)  
**Primary Endpoint:** Macro Average Precision (`average_precision_score`) across the `5` primary compatible categories (`DR`, `Healthy_Normal` [`Disease_Risk == 0`], `ODE`, `CSR`, `MS`)  
**Supporting Endpoint:** Macro-AUROC across the same `5` primary categories  

---

## 1. Family-Level Summary (3-Seed Mean ± SD)

| Model Family | Primary Macro-AP (%) | Primary Macro-AUROC (%) | Seed Macro-AP Values (%) |
| :--- | :---: | :---: | :--- |
| **`orig_mfg` (Locked Primary)** | **`50.42 ± 0.70`** | `88.52 ± 0.55` | `50.12`, `49.92`, `51.23` |
| `selective_hybrid` | `50.15 ± 2.04` | `88.25 ± 0.75` | `49.39`, `48.60`, `52.46` |
| `selective_mfg` | `48.91 ± 1.08` | **`88.55 ± 0.05`** | `49.88`, `47.74`, `49.11` |
| `orig_convnext` | `46.56 ± 4.76` | `87.02 ± 2.20` | `50.41`, `41.23`, `48.02` |
| `orig_swin` | `45.90 ± 3.96` | `87.84 ± 1.19` | `42.15`, `45.50`, `50.05` |

## 2. Predetermined 3-Seed Ensemble Summary

| Ensemble ID | Primary Macro-AP (%) | Primary Macro-AUROC (%) |
| :--- | :---: | :---: |
| **`ens_orig_mfg` (Locked Primary Ensemble)** | **`53.20`** | **`89.94`** |
| `ens_selective_mfg` | `51.49` | `89.57` |
| `ens_orig_convnext` | `50.80` | `88.67` |

## 3. Individual Checkpoint Primary Metrics

| Checkpoint | Primary Macro-AP (%) | Primary Macro-AUROC (%) |
| :--- | :---: | :---: |
| `orig_convnext_s42` | `50.41` | `89.45` |
| `orig_convnext_s1337` | `41.23` | `85.16` |
| `orig_convnext_s2026` | `48.02` | `86.43` |
| `orig_swin_s42` | `42.15` | `87.39` |
| `orig_swin_s1337` | `45.50` | `86.93` |
| `orig_swin_s2026` | `50.05` | `89.19` |
| `orig_mfg_s42` | `50.12` | `88.40` |
| `orig_mfg_s1337` | `49.92` | `88.05` |
| `orig_mfg_s2026` | `51.23` | `89.12` |
| `selective_mfg_s42` | `49.88` | `88.49` |
| `selective_mfg_s1337` | `47.74` | `88.56` |
| `selective_mfg_s2026` | `49.11` | `88.59` |
| `selective_hybrid_s42` | `49.39` | `88.21` |
| `selective_hybrid_s1337` | `48.60` | `87.51` |
| `selective_hybrid_s2026` | `52.46` | `89.02` |

## 4. ROC & Precision-Recall Curves

````carousel
![ens_orig_mfg ROC and PR](/home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89/figures/rfmid_roc_pr_ens_orig_mfg.png)
<!-- slide -->
![ens_orig_convnext ROC and PR](/home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89/figures/rfmid_roc_pr_ens_orig_convnext.png)
<!-- slide -->
![ens_selective_mfg ROC and PR](/home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89/figures/rfmid_roc_pr_ens_selective_mfg.png)
<!-- slide -->
![orig_mfg_s42 ROC and PR](/home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89/figures/rfmid_roc_pr_orig_mfg_s42.png)
````

## 5. Key Takeaways

1. **Standalone Stability & Discrimination:** `orig_mfg` achieves the highest 3-seed mean Primary Macro-AP (`50.42%`) with a `6.8x` reduction in seed-to-seed SD (`0.70 pp` vs `4.76 pp` for `orig_convnext`), driven in large part by avoiding the `orig_convnext_s1337` collapse on `CSR` (`14.35%` AP vs `43.79%` for `orig_mfg_s1337`).
2. **Ensemble Ordering:** `ens_orig_mfg` leads at `53.20%` Macro-AP (`89.94%` Macro-AUROC), ahead of `ens_selective_mfg` (`51.49%`) and `ens_orig_convnext` (`50.80%`).
3. **Selective Fine-Tuning & Hybrid:** Neither `selective_mfg` (`48.91%` Macro-AP) nor `selective_hybrid` (`50.15%` Macro-AP) outperformed `orig_mfg` on the RFMiD primary endpoint.
