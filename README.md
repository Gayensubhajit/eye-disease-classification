# Classification of Eye Diseases from Color Fundus Images (Project V10)

> ### Project V10 — Benchmark Status & Scientific Verdict
>
> **Project V10 (`research/v10-native-9class`) is complete (`M0`–`M7-C2`).**
> - **Clean Native 9-Class Fundus Cohort (`data_clean/`):** `3,733` posterior-segment fundus images (`2,612` train / `560` val / `561` locked test) audited from `5,335` raw EDID files with `0.0%` cross-split source-group overlap (`14` anterior-segment *Pterygium* images excluded). Patient-level independence cannot be verified because upstream patient IDs are absent.
> - **Locked Primary Architecture:** `ConvNeXt-Small + Stage-4 Multi-Scale Focal-Global Refinement (MFG-Net)` (`49.62M` params, `+163,084` / `+0.33%` overhead, `9.30 ms` bs=1 latency) and its 3-seed ensemble (`ens_orig_mfg`).
> - **Locked Internal Test (`N = 561`):** `orig_mfg` achieved **`85.97% ± 1.34%`** Macro-F1 (`ens_orig_mfg`: **`88.46%`** Macro-F1, **`89.48%`** accuracy, `94.17%` AP) vs. `orig_convnext` **`86.28% ± 1.32%`** (`ens_orig_convnext`: `88.74%` Macro-F1). **Primary internal classification superiority was not established** (`Δ = -0.32 pp [-2.37, +1.53]`).
> - **Locked External Cross-Dataset Evaluation (`RFMiD v1.0`, `N = 3,152` screened non-flagged images):** On the predeclared 5-category Primary Macro-AP endpoint (`DR`, `Healthy_Normal`, `ODE`, `CSR`, `MS`), `orig_mfg` achieved **`50.42% ± 0.70%`** vs. `orig_convnext` **`46.56% ± 4.76%`** (**`Δ = +3.87 pp [+1.71, +5.54]`**, Holm-adjusted $p = 0.0050$; `81.79%` driven by `CSR`), and `ens_orig_mfg` reached **`53.20%`** Macro-AP / **`89.94%`** Macro-AUROC (`Δ = +2.40 pp [-0.81, +5.05]`, Holm $p = 0.4560$).
> - **Historical Notice:** Legacy pre-cleaning 10-class (`91.83%`) and Kaggle 4-class (`95.74%`) figures are retained solely as historical baselines and must not be conflated with the leakage-audited V10 benchmark.
>
> Full V10 closure reports and locked machine-readable metrics are archived in [`docs/v10_final_report/`](docs/v10_final_report/).

<div align="center">

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.141+-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![V10 Internal Ensemble: 89.48% Acc / 88.46% F1](https://img.shields.io/badge/V10%20Internal%20Test-89.48%25%20Acc%20%7C%2088.46%25%20F1-1e3a8a.svg)](#v10-benchmark-summary-m0m7-c2)
[![RFMiD External: 53.20% AP / 89.94% AUROC](https://img.shields.io/badge/RFMiD%20External-53.20%25%20AP%20%7C%2089.94%25%20AUROC-0f766e.svg)](#v10-benchmark-summary-m0m7-c2)
[![Kaggle 4-Class: 95.74%](https://img.shields.io/badge/Kaggle%204--Class-95.74%25-10b981.svg)](#secondary--historical-benchmarks)

**Department of Information Technology, Jadavpur University**  
*Final-Year B.E. Research Project (Semester VII / VIII)*

</div>

> **Research-use only.** This project is developed for academic and scientific research purposes and is not certified as a standalone medical diagnostic device.

---

## Research Team & Supervision

| Name | Role | Affiliation |
|---|---|---|
| **Chirantan Biswas** | Research Team Member | Department of Information Technology, Jadavpur University |
| **Subhajit Gayen** | Research Team Member | Department of Information Technology, Jadavpur University |
| **Gunjan Basak** | Research Team Member | Department of Information Technology, Jadavpur University |

**Supervisor:** **Dr. Pawan Kumar Singh**, Department of Information Technology, Jadavpur University

---

## V10 Benchmark Summary (`M0`–`M7-C2`)

All V10 models were trained under matched protocols (`224 × 224` RGB, FP32, AdamW, cosine LR, Cross-Entropy, 3 random seeds `42 / 1337 / 2026`, `RTX 3050 4 GB` safety ceiling `<= 3,600 MiB`) with strict test quarantine and zero post-hoc tuning on internal test or external RFMiD outputs.

| Architecture / Ensemble | EDID Val Macro-F1 (`N=560`) | Locked EDID Test Macro-F1 (`N=561`) | Locked EDID Test Acc (`N=561`) | RFMiD Primary Macro-AP (`N=3,152`) | RFMiD Primary Macro-AUROC (`N=3,152`) |
|---|:---:|:---:|:---:|:---:|:---:|
| `orig_convnext` (3-seed) | `87.01 ± 1.19%` | `86.28 ± 1.32%` | `87.94%` | `46.56 ± 4.76%` | `87.02 ± 2.20%` |
| `orig_swin` (3-seed) | `87.88 ± 0.93%` | `85.70 ± 0.90%` | `87.70%` | `45.90 ± 3.96%` | `87.84 ± 1.19%` |
| **`orig_mfg` (Locked Primary)** | `88.84 ± 0.20%` | `85.97 ± 1.34%` | `87.82%` | **`50.42 ± 0.70%`** | `88.52 ± 0.55%` |
| `selective_mfg` (3-seed) | **`89.20 ± 0.83%`** | `86.85 ± 1.61%` | `88.24%` | `48.91 ± 1.08%` | **`88.55 ± 0.05%`** |
| `selective_hybrid` (3-seed) | `88.82 ± 1.24%` | **`87.64 ± 1.67%`** | `88.53%` | `50.15 ± 2.04%` | `88.25 ± 0.75%` |
| `ens_orig_convnext` (3-seed ens) | `87.82%` | `88.74%` | `89.13%` | `50.80%` | `88.67%` |
| **`ens_orig_mfg` (Locked Ensemble)** | **`90.29%`** | `88.46%` | **`89.48%`** | **`53.20%`** | **`89.94%`** |
| `ens_selective_mfg` (3-seed ens) | `90.26%` | **`88.76%`** | **`89.48%`** | `51.49%` | `89.57%` |

### Key Scientific Reports (`docs/v10_final_report/`)
- [V10_FINAL_RESEARCH_REPORT.md](docs/v10_final_report/V10_FINAL_RESEARCH_REPORT.md) — Consolidated M0–M7-C2 findings
- [V10_FINAL_ARCHITECTURE_DOCUMENTATION.md](docs/v10_final_report/V10_FINAL_ARCHITECTURE_DOCUMENTATION.md) — Exact `MFG-Net` operations, tensor shapes, and parameter breakdown
- [V10_FINAL_STATISTICAL_AUDIT.md](docs/v10_final_report/V10_FINAL_STATISTICAL_AUDIT.md) — Bootstrap null construction, Holm-Bonferroni family (`E1`–`E5`), 4-category no-`CSR` diagnostic, and `s1337` sensitivity
- [V10_FINAL_LIMITATIONS_AND_VALIDITY_REPORT.md](docs/v10_final_report/V10_FINAL_LIMITATIONS_AND_VALIDITY_REPORT.md) — Historical exposure, unverifiable patient independence, `CSR` concentration, and negative findings
- [V10_MASTER_RESULTS_TABLE.csv](docs/v10_final_report/V10_MASTER_RESULTS_TABLE.csv) — Machine-readable M2–M7-C metrics
- [V10_REPRODUCIBILITY_ARCHIVE_INDEX.md](docs/v10_final_report/V10_REPRODUCIBILITY_ARCHIVE_INDEX.md) — Commits, manifests, locks, and `30/30` passing unit tests
- [docs/v10_final_report/metrics/](docs/v10_final_report/metrics/) — Locked JSON metrics & access lock (`v10_m7_analysis.json`, `v10_m7_external_analysis.json`, `FIRST_EXTERNAL_ACCESS_LOCK.json`, `inference_summary.json`)

---

## Secondary & Historical Benchmarks

| Benchmark Dataset | Model / Ensemble | Test Accuracy | Macro-F1 | Macro ROC-AUC | Notes |
|---|---|:---:|:---:|:---:|---|
| **Kaggle 4-Class Benchmark**<br/>*(4,217 images; 423 test images: Cataract, DR, Glaucoma, Normal)* | **ResNet-Integrated Quad Ensemble**<br/>(BiomedCLIP + ConvNeXt + ResNet + EfficientNet) | **95.74%**<br/>(405/423) | **95.70%** | **0.9929** | Surpasses *Alsohemi & Dardouri (J. Imaging MDPI 2025, 95.12%)* by `+0.62 pp`; `100.0%` sensitivity, specificity, and F1 on Diabetic Retinopathy. |
| **Legacy 10-Class EDID (Uncleaned Split)**<br/>*(4,000 pre-augmented images; 600 test images)* | **Unified Quad-Ensemble MS-TTA**<br/>(ConvNeXt + EffNet + ResNet + BiomedCLIP) | **91.83%**<br/>(551/600) | **91.78%** | **0.9923** | Retained strictly as a historical baseline prior to V10 forensic deduplication. |

---

## Proposed Architecture: `MFG-Net` (`ConvNeXt-Small + Stage-4 MFG`)

Implemented in [`src/models/refinement.py`](src/models/refinement.py) (`MultiScaleFocalGlobalRefinement`, `RefinedConvNeXt`):
1. **Bottleneck Projection (`r = 8`):** `1×1 Conv + BN + GELU` maps Stage-4 features `(B, 768, 7, 7) -> (B, 96, 7, 7)`.
2. **Parallel Multi-Scale Context Branches:**
   - **Focal (`d = 1`):** `3×3` Depthwise Conv + BN + GELU (fine lesions, microaneurysms)
   - **Meso (`d = 3`):** `3×3` Dilated Depthwise Conv + BN + GELU (optic-disc / macular structure)
   - **Global Strip:** Horizontal + vertical axial strip pooling (`mean_W + mean_H`) + `1×1` Conv + BN + GELU
3. **Dynamic Scale Routing & Zero-Init Residual:** `GAP -> MLP(96 -> 24 -> 3) -> Softmax` routes `(w0, w1, w2)` before `1×1 Conv(96 -> 768) + BN` and residual update `y = x + gamma * out` with `gamma_0 = 0.0` (`+163,084` params / `+0.330%` overhead).

---

## Clean 9-Class EDID Dataset (`N = 3,733`)

Forensic deduplication of the raw `5,335`-image EDID release (MD5 + dHash/pHash + ORB/RANSAC homography + FOV-SSIM + DINOv2) removed exact cross-class label conflicts, redundant burst captures, and `14` anterior-segment *Pterygium* images:

| Disease Condition | Train (`2,612`) | Val (`560`) | Locked Test (`561`) | Total (`3,733`) |
|---|:---:|:---:|:---:|:---:|
| Diabetic Retinopathy (`DR`) | 891 | 191 | 191 | 1,273 |
| Glaucoma | 579 | 124 | 124 | 827 |
| Healthy | 492 | 105 | 105 | 702 |
| Macular Scar (`MS`) | 217 | 47 | 47 | 311 |
| Pathological Myopia | 172 | 37 | 37 | 246 |
| Retinitis Pigmentosa (`RP`) | 81 | 17 | 17 | 115 |
| Disc Edema (`ODE`) | 68 | 15 | 15 | 98 |
| Retinal Detachment (`RD`) | 63 | 13 | 14 | 90 |
| Central Serous Chorioretinopathy (`CSCR`) | 49 | 11 | 11 | 71 |

External cross-dataset evaluation uses **RFMiD v1.0** (`3,200` acquired -> `3,152` conservatively screened non-flagged images; `48` images from `71` pending overlap pairs excluded).

---

## Interactive Screening Studio & Batch CLI

```bash
# Launch Web Screening Studio (http://localhost:8000)
python scripts/run_studio.py --port 8000 --host 0.0.0.0

# Run full V10 unit test suite (30 tests)
.venv/bin/python -m unittest tests/test_m7_external_lock.py tests/test_m7_lock.py tests/test_m6_confirmation.py tests/test_m5c_selective.py tests/test_hybrid_m5.py tests/test_refinement_m4.py tests/test_retfound_loader.py tests/test_training_instrumentation.py
```

---

## Repository Layout

```text
configs/                  Locked M7 internal & external manifests and experiment configs
docs/
  v10_final_report/       Final V10 closure reports, statistical audit, and M7 JSON metrics
  experiments/            Benchmark protocols and historical reports
  audit/                  Deduplication, source-group, and external overlap audit ledgers
  figures/                Architecture and diagnostic figures
scripts/                  Training, locked one-shot evaluation, offline analysis, and studio launchers
src/
  data/                   FOV cropping, LAB L-channel CLAHE, Albumentations transforms
  models/                 Backbones, MFG Stage-4 refinement (refinement.py), and hybrid heads
  utils/                  Grad-CAM explainability and metrics utilities
  web/                    FastAPI clinical screening studio backend
tests/                    V10 unit & lock verification suite (30 tests)
```

---

## Quick Start

```bash
git clone https://github.com/Gayensubhajit/eye-disease-classification.git
cd eye-disease-classification
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## Academic Citation

```bibtex
@article{biswas2026retinal,
  title={Classification of Eye Diseases from Color Fundus Images Using Multi-Scale Focal-Global Feature Refinement},
  author={Biswas, Chirantan and Gayen, Subhajit and Basak, Gunjan and Singh, Pawan Kumar},
  journal={Department of Information Technology, Jadavpur University},
  year={2026}
}
```

## License

This project is licensed under the MIT License. Individual dataset licenses (EDID, RFMiD CC BY 4.0) and medical image policies apply separately.
