# Project V10 — Reproducibility Archive Index (`V10_REPRODUCIBILITY_ARCHIVE_INDEX.md`)

**Branch:** `research/v10-native-9class`  
**V10 Recovery Baseline Commit:** `99dea5c0399142cd78522e2d76200cfa0ed628f8`  
**Final Locked M7-C Commit:** `add150b044be7afb3e1af08f66dcb31e0ef385fc`  
**Untouched Pre-V10 Working-Tree Items:** `M scripts/verify_v9_3b_preflight.py`, `?? configs/ablation_v9_3b/` (preserved untouched per protocol)

---

## 1. Configuration Manifests & Evaluation Locks
- Locked External Manifest: [`configs/M7_EXTERNAL_LOCKED_MANIFEST.yaml`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/configs/M7_EXTERNAL_LOCKED_MANIFEST.yaml) (`SHA-256: ce8d9d8bb44958359bcf5cb9ea315bc7d20daf8f513adc0bad38b885aa52c6ca`)
- Locked External Cohort CSV: [`outputs/m7_external_rfmid/M7_EXTERNAL_COHORT_FINAL.csv`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/outputs/m7_external_rfmid/M7_EXTERNAL_COHORT_FINAL.csv) (`SHA-256: 1452b7a22669f1a72f6d9edbfbd4d6d266b599859a245a70d49e1b75070458e5`)
- First External Access Lock: [`outputs/m7_external_rfmid/FIRST_EXTERNAL_ACCESS_LOCK.json`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/outputs/m7_external_rfmid/FIRST_EXTERNAL_ACCESS_LOCK.json) (`2026-12-13T05:22:40.963027+00:00`, `gate_report_sha256: 91d8d4772d2fff63863591840db38685493ef6b539aace71890897a664b28e5a`)
- Internal Integrity Gate: [`outputs/m7_integrity_gate.json`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/outputs/m7_integrity_gate.json)

## 2. Analysis & Execution Scripts
- External Manifest Builder: [`scripts/build_m7_external_manifest.py`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/scripts/build_m7_external_manifest.py)
- External Inference Runner: [`scripts/run_v10_m7_external.py`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/scripts/run_v10_m7_external.py)
- External Statistical Analyzer: [`scripts/analyze_v10_m7_external.py`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/scripts/analyze_v10_m7_external.py)
- Model Implementations: [`src/models/refinement.py`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/src/models/refinement.py), [`src/models/backbone.py`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/src/models/backbone.py)

## 3. Machine-Readable Metrics & Saved Predictions
- Internal Test Analysis (`N=561`): [`outputs/m7_internal_test/v10_m7_analysis.json`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/outputs/m7_internal_test/v10_m7_analysis.json)
- External RFMiD Analysis (`N=3,152`): [`outputs/m7_external_rfmid/v10_m7_external_analysis.json`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/outputs/m7_external_rfmid/v10_m7_external_analysis.json)
- External Inference Telemetry & Checkpoint SHA-256s: [`outputs/m7_external_rfmid/inference_summary.json`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/outputs/m7_external_rfmid/inference_summary.json)
- External Ground Truth & Raw Softmax Arrays: `outputs/m7_external_rfmid/external_gt_labels.npz` & `outputs/m7_external_rfmid/probs_*.npy` (`15` files)
- Milestone Scoreboards: `outputs/v10_m{1,2_track_a,3_option_b,4_phase_a,4_phase_b,5_phase_a,5_phase_b,5c,6}_scoreboard.json`

## 4. Dataset & Overlap Audit Records
- EDID Source-Group Map: [`outputs/audit/v4_source_groups.csv`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/outputs/audit/v4_source_groups.csv)
- RFMiD Label CSV SHA-256s: `Training_Set` (`03f3d0af...`), `Evaluation_Set` (`465ed8cb...`), `Test_Set` (`4ebc844d...`)
- Blinded Adjudication Package: [`M7_RFMiD_BLINDED_REVIEW_PACKAGE/`](file:///home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89/M7_RFMiD_BLINDED_REVIEW_PACKAGE) (`71` pending pairs)

## 5. Unit Test Verification (`30/30` Passed)
Executed after final closure (`67.835s`, `OK`):
`tests/test_m7_external_lock.py`, `tests/test_m7_lock.py`, `tests/test_m6_confirmation.py`, `tests/test_m5c_selective.py`, `tests/test_hybrid_m5.py`, `tests/test_refinement_m4.py`, `tests/test_retfound_loader.py`, `tests/test_training_instrumentation.py`.
