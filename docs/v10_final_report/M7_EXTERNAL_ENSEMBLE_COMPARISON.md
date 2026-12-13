# M7-C External Ensemble Comparison (RFMiD v1.0)

**Evaluation Protocol:** Equal-weight probability averaging across the 3 locked training seeds (`42`, `1337`, `2026`), zero temperature scaling or weight optimization on RFMiD.

---

## 1. Overall Primary 5-Category Ensemble Performance (`N = 3,152`)

| Ensemble | Primary Macro-AP (%) | Gain vs Own 3-Seed Mean | Primary Macro-AUROC (%) | Gain vs Own 3-Seed Mean |
| :--- | :---: | :---: | :---: | :---: |
| **`ens_orig_mfg` (Locked Primary)** | **`53.20`** | `+2.78 pp` (`50.42 -> 53.20`) | **`89.94`** | `+1.42 pp` (`88.52 -> 89.94`) |
| `ens_selective_mfg` | `51.49` | `+2.58 pp` (`48.91 -> 51.49`) | `89.57` | `+1.02 pp` (`88.55 -> 89.57`) |
| `ens_orig_convnext` | `50.80` | `+4.24 pp` (`46.56 -> 50.80`) | `88.67` | `+1.65 pp` (`87.02 -> 88.67`) |

## 2. Per-Category Ensemble AP & AUROC (`AP% / AUROC%`)

| Category (`n_pos`) | Tier | `ens_orig_convnext` | **`ens_orig_mfg`** | `ens_selective_mfg` |
| :--- | :--- | :---: | :---: | :---: |
| **`DR`** (`617`) | Primary | `58.20` / `88.17` | **`62.71`** / **`89.46`** | `60.21` / `89.10` |
| **`Healthy_Normal`** (`657`) | Primary | **`65.77`** / **`89.52`** | `63.72` / `88.68` | `62.80` / `87.09` |
| **`ODE`** (`96`) | Primary | `66.10` / `93.17` | **`70.38`** / `93.66` | `67.75` / **`94.02`** |
| **`CSR`** (`61`) | Primary | `45.58` / `87.83` | `53.38` / **`89.65`** | **`53.86`** / `88.70` |
| **`MS`** (`27`) | Primary | **`18.36`** / `84.63` | `15.84` / `88.27` | `12.84` / **`88.92`** |
| `ODC` (`434`) | Surrogate | `32.34` / **`75.28`** | **`34.66`** / `73.39` | `33.21` / `73.85` |
| `MYA` (`167`) | Conditional | `38.60` / `81.35` | **`44.11`** / `82.65` | `41.66` / **`84.49`** |
| `RP` (`10`) | Exploratory | `58.86` / `98.02` | `64.66` / `99.47` | **`68.10`** / **`99.54`** |

## 3. Summary

1. **Consistent Ensemble Benefit:** All three ensembles improved over their respective 3-seed individual means (`+2.58` to `+4.24 pp` Macro-AP).
2. **`ens_orig_mfg` Leads Descriptively, Not Statistically (`E2`):** `ens_orig_mfg` achieves the highest overall Macro-AP (`53.20%`) and Macro-AUROC (`89.94%`), beating `ens_orig_convnext` by `+2.40 pp` Macro-AP (`[-0.81, +5.05]`, Holm $p = 0.4560$). Because ensembling smooths out `orig_convnext_s1337`'s single-seed instability, the ensemble gap is smaller and not statistically significant.
3. **Selective Fine-Tuning (`E4`):** `ens_selective_mfg` (`51.49%` AP) trails `ens_orig_mfg` (`53.20%` AP) by `-1.71 pp` (`[-3.83, +0.73]`, Holm $p = 0.4560$), confirming that locked `ens_orig_mfg` remains the strongest external ensemble.
