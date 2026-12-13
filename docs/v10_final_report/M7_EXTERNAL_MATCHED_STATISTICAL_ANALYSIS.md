# M7-C Matched Statistical Analysis (RFMiD v1.0)

All comparisons used paired bootstrap resampling on the `3,152` screened, non-flagged RFMiD images (`0` undefined resamples across all comparisons and categories) with Holm-Bonferroni multiplicity adjustment across the `5` predeclared comparisons (`E1`–`E5`).

---

## 1. Predeclared Primary & Secondary Comparisons (Primary 5-Category Macro-AP & Macro-AUROC)

| ID | Tier | Comparison (`A - B`) | Type | Δ Macro-AP (pp) [95% CI] | Raw $p$ (AP) | Holm $p$ (AP) | Δ Macro-AUROC (pp) [95% CI] | Raw $p$ (AUROC) | Holm $p$ (AUROC) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1`** | **Primary** | `orig_mfg - orig_convnext` | 3-seed mean | **`+3.87` `[+1.71, +5.54]`** | `0.0010` | **`0.0050`** | `+1.51` `[+0.31, +2.82]` | `0.0110` | `0.0550` |
| **`E2`** | **Primary** | `ens_orig_mfg - ens_orig_convnext` | Ensemble | `+2.40` `[-0.81, +5.05]` | `0.1520` | `0.4560` | `+1.28` `[-0.01, +2.68]` | `0.0540` | `0.2160` |
| `E3` | Secondary | `selective_mfg - orig_mfg` | 3-seed mean | `-1.51` `[-3.36, +0.27]` | `0.0910` | `0.3640` | `+0.02` `[-0.84, +0.93]` | `0.9550` | `1.0000` |
| `E4` | Secondary | `ens_selective_mfg - ens_orig_mfg` | Ensemble | `-1.71` `[-3.83, +0.73]` | `0.1810` | `0.4560` | `-0.38` `[-1.17, +0.47]` | `0.3610` | `1.0000` |
| `E5` | Secondary | `selective_hybrid - orig_mfg` | 3-seed mean | `-0.27` `[-2.66, +2.07]` | `0.8600` | `0.8600` | `-0.28` `[-1.43, +0.88]` | `0.6220` | `1.0000` |

---

## 2. Category-Level Paired Bootstrap Differences (`E1` and `E2`)

### `E1`: `orig_mfg - orig_convnext` (3-seed mean)

| Category | Tier | Δ AP (pp) [95% CI] | Δ AUROC (pp) [95% CI] | Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| `DR` (`n=617`) | Primary | **`+1.41` `[+0.32, +2.59]`** | **`+0.93` `[+0.45, +1.43]`** | CI excludes 0 (both metrics) |
| `Healthy_Normal` (`n=657`) | Primary | `-0.74` `[-2.24, +0.76]` | `-1.27` `[-1.74, -0.81]` | AP CI includes 0; AUROC negative |
| `ODE` (`n=96`) | Primary | **`+4.45` `[+0.59, +7.89]`** | `+1.29` `[-0.31, +3.11]` | AP CI excludes 0 |
| `CSR` (`n=61`) | Primary | **`+15.81` `[+8.56, +21.64]`** | **`+4.87` `[+2.31, +7.49]`** | Dominant driver (`~82%` of Δ Macro-AP) |
| `MS` (`n=27`) | Primary | `-1.60` `[-8.33, +3.44]` | `+1.73` `[-3.34, +7.66]` | CI includes 0 |
| `ODC` (`n=434`) | Surrogate | **`+1.65` `[+0.04, +3.05]`** | `-0.95` `[-1.72, -0.24]` | AP positive; AUROC negative |
| `MYA` (`n=167`) | Conditional | **`+3.45` `[+0.61, +6.42]`** | **`+3.19` `[+1.43, +5.06]`** | CI excludes 0 (both metrics) |
| `RP` (`n=10`) | Exploratory | `+1.55` `[-9.25, +12.70]` | `+1.09` `[-0.00, +3.17]` | Very small sample (`n=10`) |

### `E2`: `ens_orig_mfg - ens_orig_convnext` (3-seed ensembles)

| Category | Tier | Δ AP (pp) [95% CI] | Δ AUROC (pp) [95% CI] | Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| `DR` (`n=617`) | Primary | **`+4.51` `[+3.00, +6.11]`** | **`+1.29` `[+0.73, +1.86]`** | CI excludes 0 (both metrics) |
| `Healthy_Normal` (`n=657`) | Primary | `-2.06` `[-3.83, -0.24]` | `-0.84` `[-1.42, -0.24]` | Negative difference |
| `ODE` (`n=96`) | Primary | `+4.27` `[-0.91, +9.49]` | `+0.48` `[-1.22, +2.47]` | CI includes 0 |
| `CSR` (`n=61`) | Primary | **`+7.80` `[+0.70, +15.51]`** | `+1.83` `[-1.28, +5.46]` | AP CI excludes 0 |
| `MS` (`n=27`) | Primary | `-2.52` `[-15.36, +7.11]` | `+3.64` `[-1.78, +10.01]` | CI includes 0 |
| `ODC` (`n=434`) | Surrogate | `+2.32` `[-0.05, +4.93]` | `-1.89` `[-2.88, -1.01]` | AP CI includes 0 |
| `MYA` (`n=167`) | Conditional | **`+5.51` `[+1.60, +9.48]`** | `+1.29` `[-0.97, +3.71]` | AP CI excludes 0 |
| `RP` (`n=10`) | Exploratory | `+5.79` `[-6.92, +19.27]` | `+1.44` `[-0.01, +3.63]` | Very small sample (`n=10`) |

---

## 3. Statistical Interpretation

1. **Significant Individual-Model Advantage (`E1`):** `orig_mfg` significantly outperforms `orig_convnext` on the 3-seed mean Primary Macro-AP (`+3.87 pp`, Holm $p = 0.0050$). However, `15.81 / 5 = 3.16 pp` (`81.7%`) of that `3.87 pp` gain originates from `CSR` (`n=61`), where `orig_convnext_s1337` suffered an acute drop (`14.35%` AP). Excluding `CSR`, the remaining 4 primary categories show a smaller `+0.88 pp` mean AP difference (`DR +1.41`, `ODE +4.45`, `Healthy_Normal -0.74`, `MS -1.60`).
2. **Non-Significant Ensemble Advantage (`E2`):** Ensembling 3 seeds of `orig_convnext` recovers much of its single-seed instability (`46.56% -> 50.80%`), narrowing the `ens_orig_mfg - ens_orig_convnext` gap to `+2.40 pp` (`[-0.81, +5.05]`, Holm $p = 0.4560$).
3. **No Evidence Supporting Selective FT or Hybrid (`E3`–`E5`):** All three secondary comparisons (`selective_mfg`, `ens_selective_mfg`, `selective_hybrid`) are slightly negative relative to `orig_mfg` / `ens_orig_mfg` and have CIs spanning zero.
