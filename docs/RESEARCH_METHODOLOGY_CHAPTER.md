# Chapter: Research Methodology

## Multi-Class Retinal Disease Classification from Color Fundus Photography

---

### 1. Overview of the Methodological Framework

The overarching objective of this research is to design, formulate, and rigorously evaluate an end-to-end, clinically viable deep learning methodology for multi-class eye disease classification from digital Color Fundus Photography (CFP). Conventional automated screening pipelines frequently suffer from:
1. **Severe illumination variance and low contrast**, causing microaneurysms, hemorrhages, and subretinal neurosensory fluid accumulations to be lost during downsampling.
2. **Morphological and pathological overlap**, particularly concerning the Optic Cup-to-Disc Ratio (CDR) between Glaucoma, Pathological Myopia, and Physiological Normal fundi.
3. **Inductive bias constraints in single backbones**, where pure Convolutional Neural Networks (CNNs) prioritize localized high-frequency edge textures but lack long-range anatomical context, while Vision Transformers (ViTs) excel at global self-attention but dilute fine microvascular boundary gradients.
4. **Benchmark confounding & modality mixing**, such as anterior-segment photography (e.g., Pterygium) mixed into posterior retinal datasets.

To resolve these challenges, the research methodology encompasses a multi-stage pipeline:

```
                                  END-TO-END SYSTEM PIPELINE
                                  
    Raw Color Fundus Image (CFP)
                 │
                 ▼
  ┌──────────────────────────────┐
  │ Stage 1: Data Curation &     │ ──► Duplicate hashing & leak-free stratified splits
  │          Modality Isolation  │ ──► Segregation: 10-Class Benchmark vs. 9-Class Posterior
  └──────────────┬───────────────┘
                 │
                 ▼
  ┌──────────────────────────────┐
  │ Stage 2: Adaptive Clinical   │ ──► Circular Field-of-View (FOV) boundary mask & crop
  │          Preprocessing       │ ──► Contrast-Limited Adaptive Histogram Equalization (CLAHE)
  └──────────────┬───────────────┘ ──► High-resolution interpolation (384 × 384)
                 │
                 ▼
  ┌──────────────────────────────┐
  │ Stage 3: Deep Feature        │ ──► Paradigm A: Multi-Architecture Heterogeneous Synergy
  │          Representation      │     (ConvNeXt, EfficientNet-B3, ResNet-50d, BiomedCLIP-CBAM)
  │                              │ ──► Paradigm B: Bespoke Novel Architecture (Retina-DualNet)
  └──────────────┬───────────────┘     (High-Res CNN Stem + Swin Stem + ACAB Cross-Attention Bridge)
                 │
                 ▼
  ┌──────────────────────────────┐
  │ Stage 4: Training & Loss     │ ──► Label-Smoothed Cross-Entropy Loss
  │          Formulation         │ ──► Disease-Confusion-Aware Margin Loss (DCML)
  └──────────────┬───────────────┘ ──► AdamW Optimizer + Cosine Annealing Learning Rate Schedule
                 │
                 ▼
  ┌──────────────────────────────┐
  │ Stage 5: Inference,          │ ──► Multi-Scale Test-Time Augmentation (MS-TTA)
  │          Ensembling & Triage │ ──► Optimal Simplex Probability Fusion
  └──────────────┬───────────────┘ ──► Normalized Shannon Entropy Uncertainty Flagging (H > 0.50)
                 │
                 ▼
  ┌──────────────────────────────┐
  │ Stage 6: Interpretability &  │ ──► Anatomical Grad-CAM Visual Attributions (Disc/Macula/Vessels)
  │          Statistical Defense │ ──► McNemar Paired Discordance Significance Tests & 95% Bootstrap CI
  └──────────────────────────────┘
```

---

### 2. Dataset Curation, Integrity Audit & Benchmark Formulation

#### 2.1 Dataset Provenance & Characteristics
The primary dataset investigated is the **Eye Disease Image Dataset** (Sharmin et al.), comprising color fundus photographs acquired across multiple clinical centers using Topcon fundus camera systems (TRC-NW400 and NW8F). In addition, external validation and benchmark comparisons are evaluated against the **4-Class Kaggle Retinal Dataset** (Cataract, Diabetic Retinopathy, Glaucoma, Normal) and the **Retinal Fundus Multi-Disease Image Dataset (RFMiD)** for domain generalization testing.

The complete target pathology space spans:
1. **Normal / Healthy Fundus (NO)**: Clear retinal media, distinct optic disc with physiological cup-to-disc ratio ($CDR \le 0.4$), intact foveal avascular zone.
2. **Diabetic Retinopathy (DR)**: Presence of microaneurysms, intraretinal dot-and-blot hemorrhages, hard/soft exudates, and neovascularization.
3. **Glaucoma (GL)**: Pathological optic disc excavation, neural rim thinning, elevated cup-to-disc ratio ($CDR \ge 0.6$), peripapillary atrophy.
4. **Cataract (CO)**: Generalized blurring, haziness, and contrast attenuation caused by crystalline lens opacification.
5. **Age-Related Macular Degeneration / Macular Scar (MS)**: Drusen accumulation, choroidal neovascular scarring, geographic atrophy at the macula.
6. **Pathological Myopia (MY)**: Posterior staphyloma, temporal crescents, tessellated fundus appearance, chorioretinal thinning.
7. **Central Serous Chorioretinopathy (CSCR)**: Localized neurosensory retinal detachment at the macula driven by subretinal fluid accumulation.
8. **Optic Disc Edema / Papilledema (ODE)**: Blurring and elevation of optic disc margins with venous engorgement.
9. **Retinal Detachment (RD)**: Apparent neurosensory retinal detachment wrinkles, vitreoretinal traction folds, and fluid bullae.
10. **Retinitis Pigmentosa (RP)**: Peripheral intraretinal bone-spicule hyperpigmentation and attenuated retinal arterioles.
11. **Pterygium (PTY)**: Non-retinal, fibrovascular conjunctival overgrowth extending onto the cornea.

#### 2.2 Leakage Prevention and Perceptual De-duplication
A rigorous integrity audit was conducted across the image corpus. Identical or near-identical image duplicates sharing identical perceptual hashes ($p\text{-Hash}$ Hamming distance $\le 2$) were pruned to prevent train-validation-test data leakage. The dataset was split using **Stratified Patient-Level Partitioning** (70% Training, 15% Validation, 15% Untouched Held-Out Test Set), preserving class proportion balance across all cohorts.

#### 2.3 The Modality Segregation Protocol (10-Class vs. 9-Class Posterior Fundus)
A critical methodological distinction introduced in this work addresses the **Pterygium Dilemma**:
* **Modality Discrepancy**: Nine of the classes represent **posterior pole retinal fundus imaging**, while Pterygium is exclusively an **anterior-segment corneal photograph**. Standard deep neural networks achieve near-perfect classification on Pterygium simply by learning macroscopic anterior camera cues (sclera, iris, eyelids) rather than ophthalmic disease features.
* **Dual-Cohort Evaluation**:
  - **Cohort A (Official 10-Class Benchmark)**: Evaluated to enable direct, apples-to-apples comparison against published literature (Sharmin et al., Rieck et al., IEEE Access 2026).
  - **Cohort B (Purified 9-Class Posterior Fundus Benchmark)**: Formulated by discarding anterior segment images, guaranteeing that all performance metrics reflect authentic posterior retinal diagnostic learning.

---

### 3. Image Preprocessing & Contrast Enhancement Pipeline

Raw fundus images exhibit significant variation in peripheral illumination, camera sensor noise, and black border margins. To standardize inputs while preserving microscopic lesion features, a three-step preprocessing pipeline is implemented:

```
Raw CFP Input ──► [Circular FOV Mask & Crop] ──► [CLAHE Contrast Enhancement] ──► [Resolution Rescaling & Normalization]
```

#### 3.1 Circular Field-of-View (FOV) Boundary Cropping
Fundus cameras introduce dark rectangular margins that vary by device manufacturer. To eliminate uninformative borders:
1. The grayscale intensity profile $I_{\text{gray}}(x, y)$ is thresholded via Otsu's binarization to generate a circular field-of-view binary mask $\mathcal{M}(x, y)$.
2. The bounding box coordinates $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$ circumscribing the non-zero region of $\mathcal{M}$ are computed.
3. The image is cropped to this bounding box, standardizing the visual area across diverse camera systems.

#### 3.2 Contrast-Limited Adaptive Histogram Equalization (CLAHE)
Standard global histogram equalization amplifies sensor noise in homogenous retinal regions. We employ CLAHE in the green channel or CIELAB lightness space ($L^*$), where fine microaneurysms and vessel bifurcations display peak optical contrast:
$$\mathcal{T}_{\text{CLAHE}}(L^*(x, y); \beta, \mathcal{W})$$
* **Clip Limit ($\beta = 2.0$)**: Caps the local histogram slope, preventing over-amplification of background noise.
* **Local Context Grid ($\mathcal{W} = 8 \times 8$)**: Computes localized transfer functions with bilinear interpolation across tile boundaries to eliminate blocking artifacts.

#### 3.3 High-Resolution Rescaling and Tensor Normalization
Images are rescaled to a high spatial resolution of **$384 \times 384 \times 3$** (with select transformer comparisons at $224 \times 224$). Unlike conventional downsampling to $224 \times 224$ (which destroys early microvascular lesions smaller than $3 \times 3$ pixels), the $384 \times 384$ grid retains subretinal fluid margins and fine vascular branching. Input tensors are normalized using standard ImageNet parameters:
$$\mathbf{X}_{\text{norm}} = \frac{\mathbf{X} - \boldsymbol{\mu}}{\boldsymbol{\sigma}}, \quad \boldsymbol{\mu} = [0.485, 0.456, 0.406], \; \boldsymbol{\sigma} = [0.229, 0.224, 0.225]$$

#### 3.4 Data Augmentation Strategy
To prevent overfitting on clinical training subsets, stochastic geometric and photometric augmentations are applied dynamically during training via Albumentations:
* Random horizontal and vertical flips ($p = 0.5$)
* Affine shifts and random rotations ($\pm 15^\circ$, $p = 0.5$)
* Random brightness and contrast scaling ($\pm 10\%$, $p = 0.3$)
* Coarse dropout / Cutout (up to 4 small masks of size $16 \times 16$, $p = 0.2$)

---

### 4. Proposed Architectural Methodologies

We formulate two complementary deep learning paradigms:
1. **The Unified Multi-Architecture Heterogeneous Ensemble**: Fusing distinct inductive biases from four foundation and convolutional backbones.
2. **Retina-DualNet (Novel Dual-Stream Cross-Attention Network)**: A unified model explicitly designed to resolve clinical diagnostic confusion.

---

#### 4.1 Paradigm 1: Unified Heterogeneous Multi-Architecture Ensemble
Single-family architectures exhibit fundamental diagnostic blindspots. To establish multi-view representation synergy, four distinct architectural streams are trained and ensembled:

```
                               QUAD-ARCHITECTURAL ENSEMBLE
                               
                               Preprocessed Input (384x384)
                                             │
        ┌───────────────────┬────────────────┴───────────────────┬───────────────────┐
        ▼                   ▼                                    ▼                   ▼
┌───────────────┐   ┌───────────────┐                    ┌───────────────┐   ┌───────────────────┐
│ ConvNeXt-S    │   │ EfficientNet  │                    │ ResNet-50d    │   │ BiomedCLIP-CBAM   │
│ (Modern Conv) │   │ B3 (Compound) │                    │ (Anti-Aliased)│   │ (Vision-Language) │
└───────┬───────┘   └───────┬───────┘                    └───────┬───────┘   └─────────┬─────────┘
        │                   │                                    │                     │
        ▼                   ▼                                    ▼                     ▼
   Logits P_1          Logits P_2                           Logits P_3            Logits P_4
        │                   │                                    │                     │
        └───────────────────┴────────────────┬───────────────────┴─────────────────────┘
                                             │
                                             ▼
                             ┌───────────────────────────────┐
                             │ Simplex Convex Fusion:        │
                             │ P_ens = sum(w_m * P_m)        │
                             └───────────────┬───────────────┘
                                             │
                                             ▼
                                  Unified Class Prediction
```

1. **ConvNeXt-Small ($384 \times 384$)**: A modernized pure convolutional architecture incorporating $7 \times 7$ depthwise convolutions, inverted bottleneck blocks, LayerNorm, and Gaussian Error Linear Units (GELU), delivering high-resolution inductive bias over retinal textures.
2. **EfficientNet-B3 ($384 \times 384$)**: A compound-scaled mobile inverted bottleneck network (MBConv) leveraging Squeeze-and-Excitation (SE) channel recalibration to highlight salient spectral channels.
3. **ResNet-50d ($384 \times 384$)**: An anti-aliased deep residual model with modified downsampling stems to eliminate spatial feature degradation.
4. **BiomedCLIP-CBAM ($224 \times 224$)**: A domain-specific biomedical foundation Vision Transformer (pretrained on PubMed image-text pairs) augmented with the **Convolutional Block Attention Module (CBAM)**:
   * **Channel Attention**:
     $$\mathbf{M}_c(\mathbf{F}) = \sigma\left(\text{MLP}(\text{AvgPool}(\mathbf{F})) + \text{MLP}(\text{MaxPool}(\mathbf{F}))\right)$$
   * **Spatial Attention**:
     $$\mathbf{M}_s(\mathbf{F}) = \sigma\left(f^{7 \times 7}\left(\left[\text{AvgPool}(\mathbf{F}); \text{MaxPool}(\mathbf{F})\right]\right)\right)$$

---

#### 4.2 Paradigm 2: Retina-DualNet (Novel Dual-Stream Cross-Attention Network)

To overcome the specific clinical error archetypes revealed during empirical audits (e.g., Glaucoma $\leftrightarrow$ Normal cup-to-disc confusion, Myopia $\leftrightarrow$ Glaucoma, and CSCR $\leftrightarrow$ Macular Scar), we formulate **Retina-DualNet**:

```
                              RETINA-DUALNET DETAILED TOPOLOGY
                              
                                Preprocessed Fundus (384x384)
                                              │
                      ┌───────────────────────┴───────────────────────┐
                      ▼                                               ▼
         Stream 1: Local Detail                          Stream 2: Global Context
         ConvNeXt High-Res Path                          Swin Hierarchical Path
         (Preserves Microvasculature)                    (Preserves Global Topology)
                      │                                               │
                      ▼                                               ▼
          F_local ∈ ℝ^(512 × 24 × 24)                     F_global ∈ ℝ^(512 × 12 × 12)
                      │                                               │
                      │       ┌───────────────────────────────┐       │
                      │       │  Anatomical Cross-Attention   │       │
                      ├──────►│  Bridge (ACAB):               │◄──────┤
                      │       │  Q = Linear(F_global)         │       │
                      │       │  K, V = Linear(F_local)       │       │
                      │       │  A_cross = Softmax(QKᵀ/√d + B)V│       │
                      │       └───────────────┬───────────────┘       │
                      │                       │                       │
                      ▼                       ▼                       ▼
              F_local [Pooled]           A_cross [768]        F_global [Pooled]
                      │                       │                       │
                      └───────────────────────┼───────────────────────┘
                                              ▼
                             ┌─────────────────────────────────┐
                             │ Confusion-Aware Feature Fusion  │
                             │ (CAFF Gated Projection)         │
                             └────────────────┬────────────────┘
                                              ▼
                             ┌─────────────────────────────────┐
                             │ Diagnostic Classifier Head      │
                             │ + DCML Margin Regularization    │
                             └─────────────────────────────────┘
```

##### 4.2.1 Mathematical Formulation of Retina-DualNet
1. **Multi-Scale Feature Extraction**:
   * Given input fundus $\mathbf{X} \in \mathbb{R}^{384 \times 384 \times 3}$:
     $$\mathbf{F}_{\text{local}} = \Phi_{\text{ConvNeXt}}(\mathbf{X}) \in \mathbb{R}^{C_1 \times H_1 \times W_1} \quad (C_1=512, H_1=W_1=24)$$
     $$\mathbf{F}_{\text{global}} = \Psi_{\text{Swin}}(\mathbf{X}) \in \mathbb{R}^{C_2 \times H_2 \times W_2} \quad (C_2=512, H_2=W_2=12)$$
2. **Anatomical Cross-Attention Bridge (ACAB)**:
   Global anatomical tokens (optic disc boundaries, macula position) act as the Query $\mathbf{Q}$, interrogating local high-resolution feature maps containing microaneurysms and hemorrhages as Keys $\mathbf{K}$ and Values $\mathbf{V}$:
   $$\mathbf{Q} = \mathbf{F}_{\text{global}}\mathbf{W}_Q, \quad \mathbf{K} = \mathbf{F}_{\text{local}}\mathbf{W}_K, \quad \mathbf{V} = \mathbf{F}_{\text{local}}\mathbf{W}_V$$
   The cross-attention tensor across $h$ attention heads is formulated as:
   $$\mathbf{A}_{\text{cross}} = \text{Softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}} + \mathbf{B}_{\text{rel}}\right)\mathbf{V}$$
   where $\mathbf{B}_{\text{rel}}$ denotes a learnable 2D relative position bias preserving anatomical fundus geometry.
3. **Confusion-Aware Feature Fusion (CAFF)**:
   To adaptively balance local texture against global anatomical geometry, a learned gating mechanism computes dynamic channel weights:
   $$\mathbf{g} = \sigma\left(\mathbf{W}_g \cdot [\text{GAP}(\mathbf{F}_{\text{local}}), \text{GAP}(\mathbf{F}_{\text{global}})]\right)$$
   $$\mathbf{F}_{\text{fused}} = \mathbf{g} \odot \text{GAP}(\mathbf{F}_{\text{local}}) + (1 - \mathbf{g}) \odot \text{GAP}(\mathbf{F}_{\text{global}}) + \mathbf{W}_c \mathbf{A}_{\text{cross}}$$

---

### 5. Objective Functions & Optimization Strategy

#### 5.1 Label-Smoothed Cross-Entropy Loss
To prevent the model from becoming overconfident on ambiguous retinal boundaries, label smoothing ($\epsilon = 0.1$) is incorporated:
$$\mathcal{L}_{\text{CE}}(\mathbf{y}, \hat{\mathbf{p}}) = -\sum_{c=1}^C \left((1 - \epsilon) y_c + \frac{\epsilon}{C}\right) \log(\hat{p}_c)$$

#### 5.2 Disease-Confusion-Aware Margin Loss (DCML)
Empirical analysis identified persistent confusion between specific clinical pairs:
$$\mathcal{P}_{\text{confused}} = \{(\text{Glaucoma}, \text{Healthy}), (\text{Myopia}, \text{Glaucoma}), (\text{CSCR}, \text{Macular Scar})\}$$
To penalize feature overlap specifically for these disease dyads, DCML imposes a minimum pairwise distance margin $m$ between normalized class prototype vectors $\mathbf{z}_{c_i}$ and $\mathbf{z}_{c_j}$:
$$\mathcal{L}_{\text{DCML}} = \sum_{(c_i, c_j) \in \mathcal{P}_{\text{confused}}} \max\left(0, m - \|\mathbf{z}_{c_i} - \mathbf{z}_{c_j}\|_2^2\right)$$
The total loss is optimized jointly:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda_{\text{margin}} \mathcal{L}_{\text{DCML}}$$

#### 5.3 Training Hyperparameters & Optimization Protocol
* **Optimizer**: AdamW with decoupled weight decay ($\text{weight decay} = 1 \times 10^{-2}$).
* **Learning Rate**: Initial base learning rate $\eta_0 = 3 \times 10^{-5}$ managed via a **Cosine Annealing Schedule** with a 3-epoch linear warm-up.
* **Batch Sizing**: Effective batch size of 16 achieved through 2 micro-batches $\times$ 8 gradient accumulation steps, enabling stable multi-GPU / local VRAM memory constraints ($< 4$ GB).
* **Early Stopping**: Monitored on validation Macro-F1 with a patience threshold of 5 epochs.

---

### 6. Inference Strategies: TTA, Fusion & Clinical Triage

#### 6.1 Multi-Scale Test-Time Augmentation (MS-TTA)
During inference, each test fundus image $\mathbf{X}$ is evaluated across multi-scale zooms $S = \{1.0\times, 1.15\times\}$ and dihedral geometric flips $G = \{\text{Identity}, \text{Horizontal Flip}\}$:
$$\mathbf{P}_m(\mathbf{X}) = \frac{1}{|S| \cdot |G|} \sum_{s \in S} \sum_{g \in G} \text{Softmax}\left(f_m(g(\mathbf{X}; s))\right)$$

#### 6.2 Optimal Simplex Probability Fusion
For the multi-architecture ensemble, individual model probabilities are aggregated via convex combination constrained to the unit simplex:
$$\mathbf{P}_{\text{ens}}(\mathbf{X}) = \sum_{m=1}^M w_m \mathbf{P}_m(\mathbf{X}), \quad \text{where} \quad \sum_{m=1}^M w_m = 1, \quad w_m \ge 0$$
Optimal simplex weights are solved via Sequential Least Squares Programming (SLSQP) on the validation set, yielding:
$$\mathbf{w}^* = [w_{\text{EffNet}}=0.429, \; w_{\text{ResNet}}=0.286, \; w_{\text{ConvNeXt}}=0.143, \; w_{\text{BiomedCLIP}}=0.143]$$

#### 6.3 Uncertainty Quantification via Normalized Shannon Entropy
To protect against false positives in ambiguous screenings, diagnostic uncertainty is computed across predicted class probabilities:
$$H_{\text{norm}}(\mathbf{X}) = -\frac{1}{\log_2(C)} \sum_{c=1}^C \hat{p}_c \log_2(\hat{p}_c + 10^{-12}) \in [0, 1]$$
* **Decision Rule**: Samples exhibiting $H_{\text{norm}}(\mathbf{X}) > 0.50$ are flagged as **High Diagnostic Ambiguity** and routed to human ophthalmologists for secondary manual evaluation.

---

### 7. Interpretability via Anatomical Grad-CAM

To satisfy clinical auditability, model decisions are visually grounded using Gradient-weighted Class Activation Mapping (Grad-CAM). Gradients of the predicted class score $Y^c$ with respect to the final convolutional feature maps $\mathbf{A}^k$ are pooled:
$$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^H \sum_{j=1}^W \frac{\partial Y^c}{\partial A_{i, j}^k}$$
The heatmaps are generated via linear combination followed by rectifier activation:
$$L_{\text{Grad-CAM}}^c(x, y) = \text{ReLU}\left(\sum_k \alpha_k^c \mathbf{A}^k(x, y)\right)$$
* In **Glaucoma**, heatmaps concentrate strictly on the neuroretinal rim and optic cup excavation.
* In **Diabetic Retinopathy**, activations align with microvascular hemorrhages and exudate clusters along the vascular arcades.
* In **Macular Scar / CSCR**, focus is tightly localized on the foveal avascular zone.

---

### 8. Experimental Protocol & Statistical Validation Framework

#### 8.1 Performance Evaluation Metrics
To provide unbiased multi-class performance reporting, evaluation incorporates:
* **Overall Accuracy (Acc)**
* **Macro-Averaged Precision, Recall (Sensitivity), and F1-Score**:
  $$\text{Macro F1} = \frac{1}{C}\sum_{c=1}^C \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$
* **Class-Specific Specificity**:
  $$\text{Specificity}_c = \frac{TN_c}{TN_c + FP_c}$$
* **Cohen's Kappa ($\kappa$)**: Quantifying inter-rater agreement above chance expectation.
* **Area Under the Receiver Operating Characteristic Curve (ROC-AUC)**: Evaluated in a one-vs-rest configuration.

#### 8.2 Multi-Seed Stability Auditing ($N=3$)
To ensure repeatability and guard against lucky random initializations, all models are audited across three independent random seeds:
$$\text{Seeds} \in \{42, 1337, 2026\}$$
Results are reported as $\text{Mean} \pm \text{Standard Deviation}$ alongside **95% Paired Bootstrap Confidence Intervals** (1,000 resamples).

#### 8.3 Formal Hypothesis Testing via McNemar's Test
To prove that model improvements are statistically significant and not stochastic artifacts, **McNemar's Paired Discordance Test** with Edwards' continuity correction is evaluated between the ensemble/proposed model and standalone baselines:
$$\chi^2 = \frac{(|b - c| - 1)^2}{b + c}, \quad p = 1 - F_{\chi^2_1}(\chi^2)$$
where $b$ denotes samples correctly classified by Model A but failed by Model B, and $c$ denotes the converse discordance. A significance threshold of $\alpha = 0.05$ ($p < 0.01$ for decisive superiority) is strictly enforced.

---

### Summary Checklist for Document Integration

| Methodology Component | Description & Specification |
| :--- | :--- |
| **Dataset & Classes** | 10-Class Benchmark + Purified 9-Class Posterior Fundus ($N=3,747$ clean) |
| **Preprocessing** | Circular FOV auto-crop + CLAHE ($\beta=2.0, 8\times 8$) + Rescaling to $384 \times 384$ |
| **Backbone Streams** | ConvNeXt-Small, EfficientNet-B3, ResNet-50d, BiomedCLIP-CBAM |
| **Novel Model (Retina-DualNet)** | ConvNeXt local stem + Swin global stem + ACAB cross-attention + DCML loss |
| **Loss Formulations** | Label-Smoothed Cross-Entropy ($\epsilon=0.1$) + Confusion Margin Loss ($\mathcal{L}_{\text{DCML}}$) |
| **Inference & Triage** | Multi-Scale TTA ($1.0\times, 1.15\times$) + Simplex Fusion + Shannon Entropy ($H > 0.50$) |
| **Explainability** | Anatomical Grad-CAM feature attribution over disc, macula, and vessels |
| **Validation Rigor** | 3-Seed Stability Audits ($N=3$), 95% Bootstrap CIs, McNemar Discordance ($p < 0.001$) |
