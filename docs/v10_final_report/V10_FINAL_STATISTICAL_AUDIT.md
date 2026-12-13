# Project V10 — Final Statistical Audit (`V10_FINAL_STATISTICAL_AUDIT.md`)

**Source Code Audited:** [`scripts/analyze_v10_m7_external.py`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/scripts/analyze_v10_m7_external.py) (`L33–147`, `L205–221`), [`configs/M7_EXTERNAL_LOCKED_MANIFEST.yaml`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/configs/M7_EXTERNAL_LOCKED_MANIFEST.yaml)  
**Source Data Audited:** [`outputs/m7_external_rfmid/v10_m7_external_analysis.json`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/outputs/m7_external_rfmid/v10_m7_external_analysis.json)  

---

## 1. Bootstrap Hypothesis-Testing Procedure & Null Construction

1. **Resampling Scheme:** Paired image-index bootstrap (`make_boot_indices`, `N_BOOT = 2,000`, `BOOT_SEED = 42`) drawing `3,152` indices with replacement (`rng.integers(0, 3152, size=3152)`), preserving multi-label co-occurrence and shared identically across `E1`–`E5`.
2. **Treatment of 3 Training Seeds:** For 3-seed family comparisons (`E1`, `E3`, `E5`), `macro_ap_auroc` computes the arithmetic mean across the 3 fixed seed checkpoints (`s42`, `s1337`, `s2026`) within each bootstrap resample `b`, averages across the 5 primary categories (`DR`, `Healthy_Normal`, `ODE`, `CSR`, `MS`), and records `delta_b = mean_A(b) - mean_B(b)`. Thus, **the bootstrap captures RFMiD image-sampling uncertainty given these 3 trained checkpoints; it does not model variance across future random training seeds or patient clusters**.
3. **Undefined Resamples:** `0` undefined resamples occurred across all 5 comparisons and all 8 evaluated categories.
4. **P-Value & Multiplicity Adjustment:** Two-sided tail-mass count against zero (`2 * min(mean(d <= 0), mean(d >= 0))`, floored at `1 / (N_BOOT + 1)`), adjusted via **Holm-Bonferroni** across the `5` predeclared comparisons (`E1`–`E5`) separately for Primary Macro-AP and Primary Macro-AUROC.

---

## 2. Exact Unrounded External Differences (`E1`–`E5`)

| ID | Tier | Comparison (`A - B`) | Δ Macro-AP (pp) | 95% CI (pp) | Raw $p$ (AP) | Holm $p$ (AP) | Δ Macro-AUROC (pp) | Raw $p$ (AUC) | Holm $p$ (AUC) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1`** | Primary | `orig_mfg - orig_convnext` | `+3.866704` | `[+1.710542, +5.542634]` | `0.001000` | **`0.005000`** | `+1.507800` | `0.011000` | `0.055000` |
| **`E2`** | Primary | `ens_orig_mfg - ens_orig_convnext` | `+2.401967` | `[-0.810106, +5.049356]` | `0.152000` | `0.456000` | `+1.279460` | `0.054000` | `0.216000` |
| `E3` | Secondary | `selective_mfg - orig_mfg` | `-1.513627` | `[-3.364805, +0.270447]` | `0.091000` | `0.364000` | `+0.020510` | `0.955000` | `1.000000` |
| `E4` | Secondary | `ens_selective_mfg - ens_orig_mfg` | `-1.710920` | `[-3.825245, +0.732320]` | `0.181000` | `0.456000` | `-0.378374` | `0.361000` | `1.000000` |
| `E5` | Secondary | `selective_hybrid - orig_mfg` | `-0.271605` | `[-2.656242, +2.069608]` | `0.860000` | `0.860000` | `-0.279053` | `0.622000` | `1.000000` |

---

## 3. Exact Class-Wise Contributions to `E1` (`+3.866704 pp`)

| Category (`n_pos`) | `orig_mfg` AP (%) | `orig_convnext` AP (%) | Δ AP (pp) | Contribution to Macro-AP (`Δ/5`, pp) | Share of Total `E1` Gain |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `DR` (`617`) | `60.26` | `58.85` | `+1.409251` | `+0.281850` | `7.29%` |
| `Healthy_Normal` (`657`) | `62.41` | `63.15` | `-0.744094` | `-0.148819` | `-3.85%` |
| `ODE` (`96`) | `67.64` | `63.19` | `+4.450037` | `+0.890007` | `23.02%` |
| **`CSR` (`61`)** | **`47.55`** | **`31.73`** | **`+15.813798`** | **`+3.162760`** | **`81.79%`** |
| `MS` (`27`) | `14.26` | `15.85` | `-1.595475` | `-0.319095` | `-8.25%` |

---

## 4. Exploratory Diagnostic: 4-Category Macro-AP Excluding `CSR`

| Family / Ensemble | 5-Category Primary Macro-AP (%) | 4-Category Diagnostic (No `CSR`) (%) |
| :--- | :---: | :---: |
| `orig_convnext` | `46.5567` | `50.2625` |
| `orig_swin` | `45.9015` | `47.5794` |
| `orig_mfg` | `50.4234` | `51.1425` |
| `selective_mfg` | `48.9097` | `49.4427` |
| `selective_hybrid` | `50.1518` | `51.7858` |
| `ens_orig_convnext` | `50.8015` | `52.1080` |
| `ens_orig_mfg` | `53.2035` | `53.1600` |
| `ens_selective_mfg` | `51.4925` | `50.9009` |

- **4-Category `E1` Difference (`orig_mfg - orig_convnext`):** **`+0.8799 pp`**.

---

## 5. Paired Seed-Wise Differences & Seed 1337 Sensitivity

| Seed | `orig_mfg` 5-Cat AP (%) | `orig_convnext` 5-Cat AP (%) | Δ 5-Cat (pp) | Δ 4-Cat No-CSR (pp) | `orig_mfg` CSR AP (%) | `orig_convnext` CSR AP (%) | Δ CSR (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s42` | `50.1202` | `50.4140` | `-0.2938` | `-1.4975` | `50.70` | `46.18` | `+4.52` |
| `s1337` | `49.9208` | `41.2316` | **`+8.6892`** | `+3.5000` | `43.79` | **`14.35`** | **`+29.45`** |
| `s2026` | `51.2291` | `48.0243` | `+3.2047` | `+0.6373` | `48.14` | `34.67` | `+13.47` |
| **Mean `{s42, s2026}` (No `s1337`)** | `50.6747` | `49.2192` | **`+1.4555`** | **`-0.4301`** | `49.42` | `40.43` | `+9.00` |

**Sensitivity Conclusion:** `s1337` accounts for `74.9%` of the 3-seed mean `E1` gain (`8.6892 / (3 × 3.8667)`), driven by `orig_convnext_s1337` collapsing to `14.35%` CSR AP. Excluding `s1337` reduces the mean difference to `+1.46 pp` (`-0.43 pp` on the 4 non-CSR categories). Thus, `orig_mfg`'s advantage reflects **robust cross-seed stability and CSR preservation** rather than uniform superiority across all diseases and seeds.
