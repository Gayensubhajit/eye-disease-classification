# Project V10 — Final Research Report (M0 through M7-C2)

**Project:** Eye Disease Classification (Native 9-Class Fundus Photography)  
**Branch / Final Code Commit:** `research/v10-native-9class` @ `add150b044be7afb3e1af08f66dcb31e0ef385fc`  
**Locked Primary Architecture:** ConvNeXt-Small + Stage 4 Multi-scale Focal Global Refinement (`orig_mfg`, `49.62M` params, `9.30 ms` bs=1 latency) and 3-seed ensemble (`ens_orig_mfg`)  

---

## 1. Executive Summary

Project V10 investigated whether architectural refinement (`MFG`) and CNN–Transformer hybridization improve native 9-class retinal disease classification across three progressively stricter evaluation stages:
1. **Validation Screening & Multi-Seed Confirmation (M1–M6, `N=560`):** `orig_mfg` (`88.84% ± 0.20` Macro-F1) and `selective_mfg` (`89.20% ± 0.83`) improved over `orig_convnext` (`87.01% ± 1.19`), while `selective_hybrid` (`88.82% ± 1.24`) failed to justify its `+56%` parameter and `2.37x` latency overhead and was rejected.
2. **Locked Internal Test Evaluation (M7-B, `N=561`):** Validation gains did **not** transfer to internal test Macro-F1: `orig_mfg` scored `85.97% ± 1.34` vs `orig_convnext` `86.28% ± 1.32` (`-0.32 pp [-2.37, +1.53]`), and `ens_orig_mfg` scored `88.46%` F1 vs `ens_orig_convnext` `88.74%` (`-0.28 pp [-2.51, +1.47]`, Holm $p = 1.0000$). However, `orig_mfg` improved ranking metrics (`AP 92.76%` vs `91.11%`, `AUROC 98.38%` vs `98.13%`), and `ens_orig_mfg` reached `89.48%` accuracy (`94.17%` AP).
3. **Locked External Cross-Dataset Evaluation on RFMiD v1.0 (M7-C, `N=3,152` screened non-flagged images):** On the predeclared 5-category Primary Macro-AP endpoint (`DR`, `Healthy_Normal`, `ODE`, `CSR`, `MS`), `orig_mfg` achieved **`50.42% ± 0.70`** vs `orig_convnext` **`46.56% ± 4.76`** (`Δ = +3.87 pp [+1.71, +5.54]`, Holm $p = 0.0050$), primarily driven by avoiding `orig_convnext_s1337`'s collapse on `CSR` (`+15.81 pp` CSR AP). The locked ensemble `ens_orig_mfg` led overall at **`53.20%`** Macro-AP (`89.94%` Macro-AUROC) vs `ens_orig_convnext` **`50.80%`** (`+2.40 pp [-0.81, +5.05]`, Holm $p = 0.4560$).

---

## 2. Cross-Milestone Performance Trajectory

| Architecture / Ensemble | Validation Macro-F1 (3-seed, `N=560`) | Internal Test Macro-F1 (3-seed, `N=561`) | Internal Test AP / AUROC | RFMiD External Primary Macro-AP (`N=3,152`) | RFMiD External Primary Macro-AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `orig_convnext` | `87.01 ± 1.19%` | `86.28 ± 1.32%` | `91.11%` / `98.13%` | `46.56 ± 4.76%` | `87.02 ± 2.20%` |
| `orig_swin` | `87.88 ± 0.93%` | `85.70 ± 0.90%` | — | `45.90 ± 3.96%` | `87.84 ± 1.19%` |
| **`orig_mfg` (Locked)** | `88.84 ± 0.20%` | `85.97 ± 1.34%` | `92.76%` / `98.38%` | **`50.42 ± 0.70%`** | `88.52 ± 0.55%` |
| `selective_mfg` | **`89.20 ± 0.83%`** | `86.85 ± 1.61%` | — | `48.91 ± 1.08%` | **`88.55 ± 0.05%`** |
| `selective_hybrid` | `88.82 ± 1.24%` | **`87.64 ± 1.67%`** | — | `50.15 ± 2.04%` | `88.25 ± 0.75%` |
| `ens_orig_convnext` | `87.82%` | `88.74%` | — | `50.80%` | `88.67%` |
| **`ens_orig_mfg` (Locked)** | **`90.29%`** | `88.46%` | `94.17%` / — | **`53.20%`** | **`89.94%`** |
| `ens_selective_mfg` | `90.26%` | **`88.76%`** | — / **`98.91%`** | `51.49%` | `89.57%` |

---

## 3. Core Scientific Conclusions

1. **Primary Internal Hypothesis Not Confirmed:** On the locked internal test set (`N=561`), `MFG` did not outperform `ConvNeXt-Small` on Macro-F1 (`-0.32 pp`, CI includes zero). Validation gains were heavily concentrated in `CSCR` (`11` validation images).
2. **External Probability-Ranking & Stability Advantage:** On RFMiD (`N=3,152`), `orig_mfg` demonstrated `6.8x` lower seed-to-seed variance (`0.70 pp` vs `4.76 pp`) and a statistically significant `+3.87 pp` Primary Macro-AP gain (`p_holm = 0.0050`), though `~82%` of that gain came from `CSR` (`+15.81 pp`). At the ensemble level, `ens_orig_mfg` remained highest (`53.20%` AP) without statistical significance over `ens_orig_convnext` (`+2.40 pp`, `p_holm = 0.4560`).
3. **Hybrid Complexity Rejected:** `selective_hybrid` (`77.39M` params) did not outperform `orig_mfg` on validation (`88.82%` vs `88.84%`) or external RFMiD (`50.15%` vs `50.42%`, `p_holm = 0.8600`).
4. **Ensembling Consistently Helps:** 3-seed equal-weight averaging improved every family on both internal test (`+1.9` to `+2.5 pp` F1) and external RFMiD (`+2.6` to `+4.2 pp` AP).
