# M7-C Classwise External Analysis (RFMiD v1.0)

**Evaluated Cohort:** `N = 3,152` screened, non-flagged RFMiD v1.0 images.  
Note: RFMiD `RT` (`n=25`, retinal traction / traction detachment) is excluded per protocol because it is not clinically equivalent to EDID Retinal Detachment.

---

## 1. Primary Compatible Categories (5 Categories)

### 3-Seed Family Means (AP % / AUROC %)

| Category (`n_pos`) | `orig_convnext` | `orig_swin` | **`orig_mfg`** | `selective_mfg` | `selective_hybrid` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`DR`** (`617`) | `58.85±5.07` / `87.55±0.42` | `49.33±4.31` / `86.31±1.00` | `60.26±1.83` / `88.48±0.41` | `60.41±3.71` / `88.33±0.94` | **`67.80±2.50`** / **`89.03±0.52`** |
| **`Healthy_Normal`** (`657`) | `63.15±2.53` / **`89.51±0.66`** | **`65.77±2.08`** / `88.50±0.63` | `62.41±2.71` / `88.24±0.91` | `60.39±2.17` / `85.91±1.11` | `63.43±2.05` / `85.98±1.33` |
| **`ODE`** (`96`) | `63.19±4.58` / `91.33±1.49` | `61.76±1.87` / `91.95±1.33` | **`67.64±2.91`** / `92.62±0.55` | `65.67±1.98` / **`93.06±0.77`** | `61.55±1.99` / `92.40±0.61` |
| **`CSR`** (`61`) | `31.73±16.12` / `81.19±7.96` | `39.19±9.23` / `86.87±3.97` | **`47.55±3.49`** / `86.06±3.84` | `46.78±3.92` / **`87.62±1.58`** | `43.62±4.48` / `86.67±1.38` |
| **`MS`** (`27`) | **`15.85±2.42`** / `85.51±1.96` | `13.46±4.05` / `85.55±1.01` | `14.26±1.43` / `87.24±2.44` | `11.30±1.83` / **`87.81±0.88`** | `14.37±3.84` / `87.15±1.28` |

## 2. Surrogate, Conditional, and Exploratory Categories

| Category (`n_pos`) | Tier | `orig_convnext` | `orig_swin` | **`orig_mfg`** | `selective_mfg` | `selective_hybrid` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`ODC`** (`434`) | Surrogate (Glaucoma) | `28.94±0.37` / **`73.31±0.78`** | `28.92±2.10` / `73.23±1.45` | `30.59±8.10` / `72.36±1.93` | `31.54±3.23` / `71.90±1.87` | **`33.93±1.06`** / `73.02±0.97` |
| **`MYA`** (`167`) | Conditional | `33.96±9.73` / `76.15±5.41` | `32.51±8.42` / `79.70±5.55` | **`37.42±2.78`** / `79.34±2.59` | `34.70±2.72` / **`82.15±1.16`** | `33.37±4.45` / `80.90±2.71` |
| **`RP`** (`10`) | Exploratory | `59.47±7.33` / `97.79±1.15` | **`65.81±9.00`** / **`99.50±0.10`** | `61.02±7.67` / `98.89±0.94` | `54.41±20.60` / `99.15±0.48` | `64.36±7.94` / `99.16±0.14` |

## 3. Observations on Domain Shift & Architectural Behavior

1. **Multi-Label vs Single-Label Reality:** RFMiD images can carry multiple co-occurring conditions, whereas V10 models output a 9-class mutually exclusive softmax. Consequently, raw AP values are lower than EDID internal values, especially for subtle/co-occurring classes like Macular Scar (`MS`, `n=27`, AP `11.30–15.85%` despite AUROC `85.5–87.8%`).
2. **CSR Stabilization by MFG:** `orig_convnext` exhibited severe seed instability on `CSR` (`14.35%` to `46.18%`, SD `16.12 pp`), whereas `orig_mfg` remained consistent (`43.79%` to `50.70%`, SD `3.49 pp`).
3. **Hybrid DR Strength vs ODE Weakness:** `selective_hybrid` achieved the highest `DR` AP (`67.80%` vs `60.26%` for `orig_mfg`, `+7.54 pp [+5.27, +9.58]`), but lost `-6.09 pp [-10.66, -0.39]` on `ODE` and `-4.05 pp [-7.39, -0.66]` on `MYA`, resulting in a neutral overall Primary Macro-AP (`50.15%` vs `50.42%`).
