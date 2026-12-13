# Project V10 — Final Limitations & Validity Report

**Purpose:** Honest documentation of methodological boundaries, statistical limitations, and threats to validity across M0–M7-C2.

---

## 1. Internal Evaluation Limitations
1. **Repeated Validation Reuse (M1–M6):** The `560`-image EDID validation split was used repeatedly to screen backbones, evaluate `CA`/`DCNv2`/`MFG`, and design `selective_hybrid`. The subsequent validation-to-test drop (`orig_mfg` `88.84% -> 85.97%`, `-2.87 pp`) is consistent with optimistic validation selection.
2. **Small Minority-Class Counts:** `CSCR` (`11` validation images) drove `~86.8%` of `orig_mfg`'s validation gain over `orig_convnext`, which dropped on internal test (`91.0% -> 78.2%` CSCR F1). `Disc Edema` (`15` validation images) also limits per-class precision.
3. **Negative Primary Internal Test Result:** Neither individual `orig_mfg` (`-0.32 pp`) nor `ens_orig_mfg` (`-0.28 pp`) outperformed `ConvNeXt` on internal test Macro-F1; all internal test CIs included zero and none of the 11 McNemar comparisons survived Holm correction.

## 2. External RFMiD v1.0 Validity & Disclosure
1. **Historically Exposed External Dataset:** RFMiD was previously evaluated in pre-V10 runs (`EfficientNet-B0` on `2026-10-11`, `V6 ConvNeXt-384 / Swin-384` on `2026-10-23`). Thus, M7-C is a **locked cross-dataset evaluation on a historically exposed external dataset**, not a pristine unseen cohort.
2. **Unresolved Near-Duplicates & Patient Independence:** `71` pending overlap pairs (`48` unique RFMiD images, `1.5%`) were conservatively excluded without manual adjudication, leaving `3,152` **screened, non-flagged images**. Patient-level independence across EDID and RFMiD is **unverifiable without patient identifiers**.
3. **Label Taxonomy & Multi-Label Mismatch:**
   - EDID models output a 9-class mutually exclusive softmax, whereas RFMiD is multi-label (`Disease_Risk` + co-occurring conditions).
   - `ODC` (optic disc cupping) is only a surrogate for Glaucoma; `MYA` has conditional compatibility; `RP` has only `10` positive samples; `RT` (`25` samples) was excluded due to clinical non-equivalence.
4. **Concentration of External Gain in `CSR`:** Although `E1` (`orig_mfg - orig_convnext`) achieved `p_holm = 0.0050` (`+3.87 pp` Macro-AP), `81.7%` of this gain came from `CSR` (`+15.81 pp`, `n=61`) where `orig_convnext_s1337` collapsed to `14.35%` AP.

## 3. Scope & Governance Boundaries
- Authentic `RETFound` (`B08a`/`B08b`) remains unevaluated due to gated Hugging Face checkpoint access; earlier `B07a`/`B07b` runs were correctly reclassified as `ViT-Large/16 ImageNet`.
- No calibration, threshold tuning, or post-hoc reselection was performed on internal test or RFMiD external outputs.
