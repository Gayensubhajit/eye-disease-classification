# Project V10 — Project Completion Report (`V10_PROJECT_COMPLETION_REPORT.md`)

**Status:** **CLOSED / COMPLETE** (`8/8` milestones completed; no V11 or further training/inference launched)  
**Date:** `2026-12-13`  
**Git HEAD:** `research/v10-native-9class` @ `add150b044be7afb3e1af08f66dcb31e0ef385fc`  

---

## 1. Final Scientific Summary

1. **Internal 9-Class Classification (`N = 561`):** `orig_convnext` (`86.28%` Macro-F1, `ens 88.74%`) vs `orig_mfg` (`85.97%` Macro-F1, `ens 88.46%`, `89.48%` accuracy). Primary internal superiority hypotheses were **not confirmed**.
2. **External Cross-Dataset Discrimination (`RFMiD v1.0`, `N = 3,152`):** `orig_mfg` (`50.42 ± 0.70%` Macro-AP) outperformed `orig_convnext` (`46.56 ± 4.76%`) by **`+3.87 pp` `[+1.71, +5.54]`** (Holm $p = 0.0050$); `ens_orig_mfg` reached **`53.20%` Macro-AP** and **`89.94%` Macro-AUROC** (`+2.40 pp` vs `ens_orig_convnext`, Holm $p = 0.4560$).

## 2. Closure Deliverables

1. [`V10_SEMINAR_HANDOVER.md`](file:///home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89/V10_SEMINAR_HANDOVER.md)
2. [`V10_MASTER_RESULTS_TABLE.csv`](file:///home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89/V10_MASTER_RESULTS_TABLE.csv)
3. [`V10_FINAL_STATISTICAL_AUDIT.md`](file:///home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89/V10_FINAL_STATISTICAL_AUDIT.md)
4. [`V10_SEMINAR_FIGURES/`](file:///home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89/V10_SEMINAR_FIGURES) (`34` files: PNG + SVG)
5. [`V10_SEMINAR_FIGURE_INDEX.md`](file:///home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89/V10_SEMINAR_FIGURE_INDEX.md)
6. [`V10_REPRODUCIBILITY_ARCHIVE_INDEX.md`](file:///home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89/V10_REPRODUCIBILITY_ARCHIVE_INDEX.md)
7. [`V10_PROJECT_COMPLETION_REPORT.md`](file:///home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89/V10_PROJECT_COMPLETION_REPORT.md)

## 3. Unresolved Limitations
- Historical exposure of both EDID and RFMiD (`2026-10-11`, `2026-10-23`).
- Patient-level independence unverifiable without hospital/patient identifiers.
- External `E1` gain is `81.79%` concentrated in `CSR` (`+15.81 pp`) and `74.9%` driven by `s1337`.
- Authentic `RETFound` (`B08a/b`) remains pending gated Hugging Face access.
- Formal novelty of `MFG` requires dedicated prior-art and branch-ablation study.
