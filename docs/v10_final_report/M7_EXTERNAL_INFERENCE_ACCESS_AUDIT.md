# M7-C External Inference Access Audit

**Project:** Eye Disease Classification — V10 Native 9-Class  
**Audit Date:** 2026-12-13  
**Branch / Commit:** `research/v10-native-9class` @ `add150b044be7afb3e1af08f66dcb31e0ef385fc`  

---

## 1. One-Shot Access Lock Verification

External evaluation was executed exactly once via `HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_v10_m7_external.py --evaluate-external` after passing `scripts/run_v10_m7_external.py --gate` and `tests/test_m7_external_lock.py` (`3/3` passed).

| Lock Field | Recorded Value |
| :--- | :--- |
| `first_external_access_utc` | `2026-12-13T05:22:40.963027+00:00` |
| `first_external_access_local` | `2026-12-13T10:52:40.963041+05:30` |
| `git_head` | `add150b044be7afb3e1af08f66dcb31e0ef385fc` |
| `manifest_sha256` | `ce8d9d8bb44958359bcf5cb9ea315bc7d20daf8f513adc0bad38b885aa52c6ca` |
| `cohort_csv_sha256` | `1452b7a22669f1a72f6d9edbfbd4d6d266b599859a245a70d49e1b75070458e5` |
| `gate_report_sha256` | `91d8d4772d2fff63863591840db38685493ef6b539aace71890897a664b28e5a` |
| Total Run Duration | `10m15s` (`615s`, exit code `0`) |
| Materialized Tensor Shape | `(3152, 3, 224, 224)` |

## 2. Protocol & Zero-Fitting Compliance

1. **Zero Retraining / Zero Fitting:** No model weights, classifier heads, temperature scalars, decision thresholds, or ensemble weights were fit or tuned on RFMiD.
2. **Zero Renormalization:** Raw 9-class softmax probabilities from each EDID-trained model were preserved without subset renormalization.
3. **Locked Model Selection:** `orig_mfg` and `ens_orig_mfg` remained locked prior to external access despite the negative internal-test primary difference (`-0.32 pp` Macro-F1 vs `orig_convnext`).
4. **Historical Exposure Disclosure:** RFMiD was previously accessed in pre-V10 exploratory work (`EfficientNet-B0` on `2026-10-11`; `V6 ConvNeXt-Small-384` and `Swin-Base-384` on `2026-10-23`). Accordingly, this evaluation is reported as a **locked cross-dataset evaluation on a historically exposed external dataset**, not a strictly unseen external test.

## 3. Checkpoint Hashes & Inference Telemetry

All 15 checkpoints ran sequentially on `NVIDIA GeForce RTX 3050 Laptop GPU` well below the `3,600 MiB` safety ceiling:

| Model ID | Checkpoint SHA-256 | Peak Reserved VRAM | Duration |
| :--- | :--- | :---: | :---: |
| `orig_convnext_s42` | `c16f2f11a74e5f4b32e0b5c52ed82895be151be50adcd9da20b5394cbed9c281` | `312 MiB` | `27.9s` |
| `orig_convnext_s1337` | `bdbc21902ac2a6fc4ee2f831006af1add52735c5959d505de7db4f03a3911764` | `292 MiB` | `27.1s` |
| `orig_convnext_s2026` | `e43977ae491d4daeebc7660926331bb75054bbbd82403977ff1ba469f3f82029` | `292 MiB` | `27.8s` |
| `orig_swin_s42` | `fba647bd02993a5c8fa393ddcd15abd977dc371dd92186bf712798beb8c847a0` | `216 MiB` | `21.3s` |
| `orig_swin_s1337` | `88c7171eccf0ef25f6c85c0b80310f145938d7145e1be44dfe956b89124c1041` | `216 MiB` | `21.7s` |
| `orig_swin_s2026` | `f8d53e31c22bd81a3b040b9cf135288960007e5b58bb1d951151c2f8ce711e74` | `216 MiB` | `22.0s` |
| `orig_mfg_s42` | `f43b4b761edfe18a977b4debc7bc30ca85b750ec379344538025af7414049acf` | `292 MiB` | `30.1s` |
| `orig_mfg_s1337` | `063cf2b6f75725f6768be7e25c2d952b4b2b93c94d8e92f2814520746ad2c2bd` | `292 MiB` | `30.8s` |
| `orig_mfg_s2026` | `27baedc88db319090cc94fdfba603aa8c7d6082edf579c619be7548452e344d4` | `292 MiB` | `31.0s` |
| `selective_mfg_s42` | `daa79d300e1dd0f77de3ef3c31f0fcb234f362d8a4886f474b38f2d0938beb39` | `292 MiB` | `33.2s` |
| `selective_mfg_s1337` | `15ab767872e4aa39c52f465b8d393c004c85aaaab0ffb09fa84d34bdb133575f` | `292 MiB` | `32.0s` |
| `selective_mfg_s2026` | `17c3ae005554ffba0aecf934c2c5ce91aca0f7443d0dba29416376467ea8eccc` | `292 MiB` | `31.5s` |
| `selective_hybrid_s42` | `60d78e59416b13f65ce154d32c76d4f3b7e64698928a6d4d849bcf973ad86c18` | `406 MiB` | `55.3s` |
| `selective_hybrid_s1337` | `e23fa911acbf33252ddb53dcac63c95a2e0988e5d673070fa6cdff77e933d78f` | `406 MiB` | `55.5s` |
| `selective_hybrid_s2026` | `fb2d45a20c49e9d698db3770ea3c4b873f0295b09d4b874b6f6241027043c558` | `406 MiB` | `56.0s` |
