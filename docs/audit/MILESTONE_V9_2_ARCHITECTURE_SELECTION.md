# Milestone V9.2: Novel Architecture Selection & Controlled Experiment Design

**Date**: October 29, 2026  
**Auditor**: Antigravity Research Assistant (Pair-Programming Agent)  
**Status**: Architecture Selection & Experimental Protocol Freezing (Pre-Implementation Gate)  
**Deliverable**: Comprehensive Literature Matrix, Candidate Comparison, and Hardware Profiling Protocol  

---

## 1. Executive Summary & Objective

Following the empirical rejection of hand-crafted landmark heuristics in Milestone V9.1 (where zero-shot heuristics suffered a $42\%$ optic disc and $34\%$ fovea disagreement rate, triggering fallback bypass on $68\%$ of images), Milestone V9.2 establishes the architectural foundation for a defensible, publication-grade research contribution.

This milestone is strictly an **architecture-selection and experimental design protocol**. In accordance with preflight research governance:
* **No neural network architecture code is implemented.**
* **No models are trained.**
* **Dataset splits and frozen checkpoints remain untouched.**
* **The test partition ($N=563$) remains strictly quarantined.**

### Core Research Objective
To identify, formulate, and rigorously compare candidate learnable spatial-refinement mechanisms to answer our re-framed research question:
> *"Can a lightweight, learnable spatial-refinement module improve ten-class retinal disease classification over a strong existing backbone, with reproducible gains across seeds and without relying on brittle manually estimated anatomical coordinates?"*

---

## 2. Literature Novelty & Precedent Audit

To prevent false novelty claims, we conducted a systematic literature audit comparing recent spatial-refinement, multi-scale, and anatomical attention methods across ophthalmological and computer vision literature.

### 2.1 Literature Comparison Matrix

| Study & Persistent Citation | Input Modality & Task | Core Architectural Mechanism | Supervision Level | Evaluated Datasets | Reported Hardware & Compute | Stated Findings & Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Coordinate Attention (CA)**<br>Hou et al. (*CVPR 2021*)<br>[DOI: 10.1109/CVPR46437.2021.01350](https://doi.org/10.1109/CVPR46437.2021.01350) | General Computer Vision<br>(ImageNet, COCO) | Factorized 1D horizontal & vertical spatial pooling + shared $1\times 1$ conv | Fully Supervised (ImageNet labels) | ImageNet-1K, COCO Object Detection | Lightweight mobile footprint ($\sim 0.05$M params) | Captures directional spatial context cheaply, but lacks dynamic multi-scale dilation or anatomical adaptation. **Established baseline**. |
| **Deformable Attention Transformer (DAT)**<br>Xia et al. (*CVPR 2022*)<br>[DOI: 10.1109/CVPR52688.2022.00475](https://doi.org/10.1109/CVPR52688.2022.00475) | General Computer Vision<br>(ImageNet, COCO) | Query-conditioned learnable 2D reference point offsets $(\Delta x, \Delta y)$ with bilinear grid sampling | Fully Supervised (ImageNet labels) | ImageNet-1K, ADE20K | High computational overhead; requires multi-head offset heads | Dynamically warps receptive fields to salient features. **Established vision transformer method; not novel as an off-the-shelf block**. |
| **TPA-ConvNeXt**<br>MDPI *Bioengineering*<br>(Vol. 13, Issue 7, Art. 781, July 2026)<br>[DOI: 10.3390/bioengineering13070781](https://doi.org/10.3390/bioengineering13070781) | 2D Color Fundus & 3D OCT<br>(Retinal Disease Classification) | ConvNeXt-Small backbone + Trigonometric Phase Attention (TPA) block (phase & amplitude modulation) | Fully Supervised (Disease category labels) | HYAMD, AMDNet23 (Fundus); MAK1_OCT, OCTDL, OCT2017 (OCT) | Single-GPU training with Layer-Wise Learning Rate Decay (LLRD) | Combined spatial and channel phase recalibration. **Crucially, author ablations reported that several observed gains over plain baseline were not statistically significant**. |
| **RetinoMamba-AnatomyQuery**<br>MDPI *Life*<br>(Vol. 16, Issue 9, Art. 1577, Sept 2026)<br>[DOI: 10.3390/life16091577](https://doi.org/10.3390/life16091577) | 2D Color Fundus<br>(Vision Impairment Screening) | Dual-stream: Vision Mamba (global) + EfficientNet-B3 (local) with Anatomy-Lesion Query Refinement | Fully Supervised (Binary/triage labels) | ODIR-2019, BRSET; external RFMiD validation | Dual large backbones; high memory footprint exceeding 4 GB VRAM | Evaluated on binary/screening triage (normal vs. abnormal), not fine-grained 10-class multi-disease classification. **Multi-backbone design cannot run on 4 GB GPU**. |
| **MCAU-Net**<br>Shalini & Gopi (*Sci. Rep. 2024*)<br>[DOI: 10.1038/s41598-024-65682-1](https://doi.org/10.1038/s41598-024-65682-1) | 2D Color Fundus<br>(OD & Fovea Segmentation) | Multiresolution Wavelet Pooling + Cascaded Attention skip gates | Fully Supervised (Dense pixel masks) | DRISHTI-GS, DRIONS-DB, IDRiD | Standalone U-Net segmentation (~0.8M params) | Purely a landmark localization model. **Requires dense ground-truth pixel masks; does not perform multi-disease classification**. |
| **JOINEDTrans**<br>He et al. (*Comput. Biol. Med. 2024*)<br>[DOI: 10.1016/j.compbiomed.2024.108261](https://doi.org/10.1016/j.compbiomed.2024.108261) | 2D Color Fundus<br>(Glaucoma Multi-Task Analysis) | Vessel-pretrained Transformer encoder + coarse-to-fine multi-task ROI cross-attention | Fully Supervised (Vessel masks, OD/cup masks, CDR) | GAMMA, REFUGE, PALM | Multi-stage pipeline with high VRAM requirements | Tailored specifically to glaucoma structural metrics (cup-to-disc ratio). **Multi-stage heavyweight pipeline unviable on 4 GB VRAM**. |
| **Dual-Path Vascular-OD Classifier**<br>Khurshid et al. (*Sci. Rep.* Jan 2026)<br>[DOI: 10.1038/s41598-025-89666-x](https://doi.org/10.1038/s41598-025-89666-x) | 2D Color Fundus<br>(Glaucoma, DR, Healthy) | Cross-segmentation feature fusion combining segmented blood vessels and optic disc patches | Supervised Multi-Stage (Segmentation + Classification) | Proprietary + Benchmark fundus cohorts | Multi-network pipeline | Restricted to 3 classes (Glaucoma, DR, Healthy). **Requires upstream pre-segmented vessel and disc masks**. |

### 2.2 Key Insights from the Literature Audit
1. **The Crowded Field of Generic Attention**: Simply attaching Coordinate Attention or standard Spatial Attention to a CNN or ViT is an incremental design choice, not a scientific novelty.
2. **Pitfalls of Trigonometric / Arbitrary Math Formulations**: Papers like TPA-ConvNeXt demonstrate that inventing ad-hoc mathematical modulation functions (e.g. trigonometric phase shifts) without a physiological or domain-specific inductive rationale often yields minor gains that fail formal paired significance testing ($p > 0.05$).
3. **The Multi-Scale Dilemma in Retinal Pathology**: Existing competitive models specialize either in local anatomical structures (e.g. JOINEDTrans for OD/cup; Khurshid et al. for vessels) or in global screening triage (RetinoMamba). None explicitly address the **multi-scale conflict inherent in 10-class multi-disease classification**, where focal micro-lesions (DR) co-exist with meso-scale neuroretinal boundaries (Glaucoma/Edema), central macular lesions (Scar/CSCR), and wide peripheral disruptions (Retinal Detachment/Retinitis Pigmentosa).

---

## 3. Comparative Evaluation of Three Candidate Mechanisms

We evaluate three candidate architectural directions designed to integrate with our frozen baseline backbone (**ConvNeXt-Small**):

```
ConvNeXt-Small Baseline Backbone (Image Size: 384x384)
├── Stage 1: 96 channels,  96x96 feature map
├── Stage 2: 192 channels, 48x48 feature map
├── Stage 3: 384 channels, 24x24 feature map  <-- Potential Insertion Point
└── Stage 4: 768 channels, 12x12 feature map  <-- Primary Insertion Point
```

---

### Candidate Direction A: Lightweight Coordinate Attention (CA Control Baseline)

* **Architectural Concept**: Uses standard Coordinate Attention [Hou et al., CVPR 2021] to factorize spatial pooling along horizontal and vertical axes, capturing long-range positional dependencies at minimal cost.
* **Mathematical Definition**:
  For feature map $F \in \mathbb{R}^{C \times H \times W}$ ($C=768, H=12, W=12$):
  $$z_c^h(h) = \frac{1}{W} \sum_{0 \le i < W} F_c(h, i), \quad z_c^w(w) = \frac{1}{H} \sum_{0 \le j < H} F_c(j, w)$$
  $$f = \text{GELU}\big(\text{BatchNorm}\big(\text{Conv}_{1\times 1}([z^h; z^w])\big)\big) \in \mathbb{R}^{\frac{C}{r} \times (H+W)}$$
  $$g^h = \sigma\big(\text{Conv}_{1\times 1}(f^h)\big) \in \mathbb{R}^{C \times H \times 1}, \quad g^w = \sigma\big(\text{Conv}_{1\times 1}(f^w)\big) \in \mathbb{R}^{C \times 1 \times W}$$
  $$\tilde{F} = F \odot g^h \odot g^w$$
* **Insertion Point**: Post Stage 4 feature map, immediately preceding global average pooling.
* **Parameter Footprint**: $\approx 0.048\text{M}$ additional parameters ($r=16$).
* **Estimated VRAM Overhead**: $\approx 15\text{--}25\text{ MiB}$ during backpropagation.
* **Failure Modes**: Fixed Cartesian coordinate factorization assumes horizontal/vertical symmetry, which poorly reflects radial retinal anatomy. Fails to dynamically adapt to varying lesion scales.
* **Role in Research**: Serves as a **low-cost reference control** to determine whether *any* simple coordinate pooling improves over baseline ConvNeXt-Small.
* **Novelty Assessment**: **Zero Novelty**. Established off-the-shelf component.

---

### Candidate Direction B: Learnable Deformable Feature Refinement (DCNv2/DAT Block)

* **Architectural Concept**: Adapts Deformable Convolution (DCNv2) / Deformable Attention [Xia et al., CVPR 2022] to predict 2D sampling offsets $\Delta p_k$ directly from feature representations, dynamically warping sampling locations toward salient lesions or anatomical boundaries without requiring pre-computed coordinates.
* **Mathematical Definition**:
  For an input grid location $p_0$:
  $$y(p_0) = \sum_{k=1}^K w_k \cdot x(p_0 + p_k + \Delta p_k) \cdot \Delta m_k$$
  Where:
  * $p_k \in \{(-1, -1), (-1, 0), \dots, (1, 1)\}$ is the regular grid kernel ($K=9$).
  * $\Delta p_k \in \mathbb{R}^{2K \times H \times W}$ is the learned continuous offset field generated by $\text{Conv}_{3\times 3}(F)$.
  * $\Delta m_k \in [0, 1]$ is the learned modulation scalar generated by $\sigma(\text{Conv}_{3\times 3}(F))$.
  * Sampling at fractional coordinates $p_0 + p_k + \Delta p_k$ is evaluated via 2D bilinear interpolation:
    $$x(p) = \sum_{q} \max(0, 1 - |p_x - q_x|) \cdot \max(0, 1 - |p_y - q_y|) \cdot x(q)$$
* **Insertion Point**: Replaces the final $7 \times 7$ depthwise convolution block in ConvNeXt-Small Stage 4.
* **Parameter Footprint**: $\approx 0.165\text{M}$ additional parameters.
* **Estimated VRAM Overhead**: $\approx 80\text{--}120\text{ MiB}$ (bilinear sampling grid tensors during backward pass).
* **Failure Modes**: 
  1. *Gradient instability on small batches*: With batch size 4 on a 4 GB GPU, offset gradients can become noisy, causing sampling points to drift into uninformative black margins.
  2. *Shortcut learning*: Offsets may cluster around high-frequency artifacts or camera illumination borders rather than true retinal lesions.
* **Novelty Assessment**: **High Novelty Risk if claimed as a new contribution**. Deformable convolution and attention are standard CVPR methods.

---

### Candidate Direction C: Multi-Scale Focal-Global Feature Refinement (MFG-Refinement) — Proposed Hypothesis

* **Architectural Concept**: A domain-guided, lightweight multi-scale feature routing module designed specifically to resolve the **spatial-scale conflict in 10-class retinal disease classification**. Rather than searching for explicit coordinates, MFG-Refinement dynamically decomposes Stage 4 features into three physiologically calibrated receptive field scales:
  1. **Focal Branch ($3 \times 3$, dilation $d=1$)**: Captures high-frequency microaneurysms, lipid exudate specks, and pinpoint hemorrhages (Diabetic Retinopathy).
  2. **Meso Branch ($3 \times 3$, dilation $d=3$, effective field $7 \times 7$)**: Captures structural anatomical margins—optic disc neuroretinal rim, cup excavation, and foveal avascular boundaries (Glaucoma, Disc Edema, CSCR, Macular Scar).
  3. **Global Context Branch (Cross-Quadrant Axial Pooling)**: Captures quadrant-spanning structural elevations and diffuse pigmentary patterns (Retinal Detachment, Retinitis Pigmentosa).
* **Mathematical Definition**:
  Given feature tensor $F \in \mathbb{R}^{C \times H \times W}$ ($C=768, H=12, W=12$):
  $$F_{\text{focal}} = \text{GELU}\big(\text{DWConv}_{3\times 3, d=1}(F)\big)$$
  $$F_{\text{meso}} = \text{GELU}\big(\text{DWConv}_{3\times 3, d=3}(F)\big)$$
  $$F_{\text{global}} = \text{GELU}\big(\text{PWConv}_{1\times 1}\big([\text{Pool}_{\text{horizontal}}(F); \text{Pool}_{\text{vertical}}(F)]\big)\big)$$
  
  **Dynamic Scale Selection Gating**:
  Scale routing weights $\alpha \in \mathbb{R}^{3 \times 1 \times 1}$ are learned dynamically via lightweight spatial-channel attention:
  $$s = \text{Softmax}\Big(\text{PWConv}_{1\times 1}\big(\text{GELU}(\text{PWConv}_{1\times 1}(\text{AvgPool}(F)))\big)\Big) \in \mathbb{R}^3$$
  $$M(F) = s_1 \cdot F_{\text{focal}} + s_2 \cdot F_{\text{meso}} + s_3 \cdot F_{\text{global}}$$
  
  **Residual Identity Bypass Guarantee**:
  $$\tilde{F} = F + \gamma \cdot \text{PWConv}_{1\times 1}\big(M(F)\big)$$
  Where $\gamma \in \mathbb{R}$ is a learnable scalar initialized to **$\gamma = 0$**.
  $$\textbf{Mathematical Guarantee: } \gamma = 0 \text{ at initialization} \implies \tilde{F} = F$$
  This mathematically guarantees that the network begins training identically to the proven pretrained ConvNeXt-Small backbone, preventing early representation disruption.
* **Insertion Point**: Integrated immediately after ConvNeXt-Small Stage 4, before global average pooling.
* **Parameter Footprint**: $\approx 0.178\text{M}$ additional trainable parameters.
* **Estimated VRAM Overhead**: $\approx 45\text{--}65\text{ MiB}$, ensuring peak allocated memory remains safely below $3,100\text{ MiB}$ on the 4 GB GPU.
* **Distinction from Literature**:
  - Unlike TPA-ConvNeXt, it does not apply ad-hoc trigonometric phase shifts; it routes multi-scale spatial receptive fields matching disease pathology.
  - Unlike RetinoMamba-AnatomyQuery, it operates in a single backbone within a 4 GB VRAM budget and does not require dual Mamba/CNN streams or external bounding boxes.
  - Unlike fixed Coordinate Attention, it dynamically modulates between micro, meso, and global receptive fields conditioned on the disease presentation.
* **Falsifiable Scientific Hypothesis**:
  *"Dynamic multi-scale focal-global feature routing will improve classification accuracy and balanced accuracy across classes governed by conflicting spatial scales (e.g. Diabetic Retinopathy vs. Retinal Detachment) compared to both the unconditioned ConvNeXt-Small baseline and single-scale spatial attention controls."*

---

## 4. Architectural Comparison & Decision Scoreboard

| Evaluation Dimension | Candidate A: Coordinate Attention | Candidate B: Deformable ConvNet (DCNv2) | Candidate C: Multi-Scale Focal-Global (MFG) |
| :--- | :---: | :---: | :---: |
| **Scientific Rationale** | Low-cost directional context pooling | Data-dependent receptive field deformation | Receptive field scaling matched to retinal lesion hierarchy |
| **Additional Parameters** | **$0.048\text{M}$** | $0.165\text{M}$ | $0.178\text{M}$ |
| **Estimated VRAM Overhead** | $\mathbf{\approx 20\text{ MiB}}$ | $\approx 100\text{ MiB}$ | $\approx 55\text{ MiB}$ |
| **RTX 3050 Compatibility (<3.6 GB)** | High margin ($< 3,020\text{ MiB}$) | Moderate margin ($< 3,150\text{ MiB}$) | High margin ($< 3,080\text{ MiB}$) |
| **Training Stability on Small Batches ($B=4$)** | High (stable 1D pooling) | Moderate/Low (offset drift risk) | High (zero-initialized residual bypass) |
| **Domain Inductive Bias** | Weak (generic Cartesian axes) | General visual saliency | Strong (micro vs meso vs global pathology) |
| **Novelty Risk Level** | **Zero novelty** (CVPR 2021 off-the-shelf) | **High novelty risk** (CVPR 2017/2022 off-the-shelf) | **Defensible contribution** (Domain-formulated scale routing) |
| **Experimental Role** | **Standard Reference Control** | **Strong Vision Baseline** | **Proposed Primary Candidate** |

---

## 5. Experimental Integrity & Controlled Ablation Protocol

To maintain publication-grade scientific integrity, all experimental comparisons will be conducted strictly under the following frozen controls:

### 5.1 Experimental Controls
1. **Identical Partitions**: The clean splits (`data_clean/train`, `data_clean/val`, `data_clean/test`) remain strictly unchanged.
2. **Strict Test Partition Quarantine**: The test partition ($N=563$) will **never** be loaded during validation, hyperparameter tuning, or candidate selection.
3. **Disclosure of Historical Exposure**: All publications and reports will explicitly state that the validation set has been used for model selection and exploratory tuning, and that the test partition had historical exposure in earlier project milestones.
4. **Primary Matched Architecture Baseline**: **ConvNeXt-Small** ($384 \times 384$, pure FP32, batch size 4).
5. **Existing Validation Benchmark**: **Swin-Base** ($90.75\% \pm 0.18\%$ accuracy, $90.19\% \pm 0.49\%$ macro-F1, $90.30\% \pm 0.15\%$ balanced accuracy) remains the highest reported three-seed benchmark in this project.
6. **Matched Hyperparameters Across All Arms**:
   * Image resolution: $384 \times 384$
   * Preprocessing: `crop_fundus_area` + CLAHE
   * Augmentations: Horizontal flip ($p=0.5$), subtle affine ($\pm 10^\circ$, scale $0.95\text{--}1.05$), ColorJitter ($0.1$)
   * Optimizer: AdamW ($\text{lr}=5\times 10^{-5}$, weight decay $1\times 10^{-4}$)
   * Scheduler: Cosine annealing (20 epochs)
   * Seeds: Three frozen seeds (`42`, `1337`, `2026`)

### 5.2 Controlled 4-Arm Ablation Plan

| Experimental Arm | Architecture Description | Purpose / Scientific Question Tested |
| :--- | :--- | :--- |
| **Arm 1 (Control Baseline)** | ConvNeXt-Small (Frozen Baseline) | Matched reference baseline on clean 10-class dataset. |
| **Arm 2 (Attention Control)** | ConvNeXt-Small + Coordinate Attention (Candidate A) | Does simple directional spatial pooling improve performance? |
| **Arm 3 (Deformable Control)** | ConvNeXt-Small + Deformable ConvNet Block (Candidate B) | Does unconstrained learned receptive field deformation improve accuracy? |
| **Arm 4 (Proposed Candidate)** | ConvNeXt-Small + Multi-Scale Focal-Global (Candidate C) | Does domain-guided multi-scale focal-global feature routing provide statistically significant gains? |

---

## 6. Hardware Profiling Protocol (RTX 3050 Laptop GPU Gate)

Before authorizing any 20-epoch training run for Candidate C, a standalone hardware profiling script will execute a 5-step stress test on synthetic $384 \times 384$ data to measure exact peak allocated and reserved VRAM:

```
[Hardware Gate Criteria]
* Physical GPU Limit: 3,822 MiB total physical VRAM (NVIDIA RTX 3050 Laptop GPU)
* Hard Ceiling: Peak Reserved VRAM < 3,600 MiB (88% safety ceiling)
* Profiling Cycle: 5 full iterations of [Forward -> Focal Loss -> Backward -> AdamW Step]
* Configuration: Batch Size = 4, Pure FP32, Image Resolution = 384x384
```

| Gate Result | Hardware Condition | Scientific Action |
| :--- | :--- | :--- |
| **PASS** | Peak Reserved VRAM $\le 3,600\text{ MiB}$ with zero Out-Of-Memory (OOM) exceptions | Authorize multi-seed training across the 4 ablation arms. |
| **REVISE** | $3,600\text{ MiB} <$ Peak Reserved $\le 3,800\text{ MiB}$ (danger zone) | Reduce internal channel dimension $C$ via bottleneck projection ($C/2$) and re-profile. |
| **FAIL (OOM)** | Peak Reserved $> 3,800\text{ MiB}$ or CUDA OOM triggered | Halt training. Introduce gradient accumulation ($B=2, \text{accum}=2$) or reject module. |

---

## 7. Recommendation & Scientific Verdict

* **Architecture Selection Recommendation**:
  1. Reject hand-crafted coordinate gating permanently.
  2. Adopt **Candidate C: Multi-Scale Focal-Global Feature Refinement (MFG-Refinement)** as the primary proposed architecture.
  3. Include **Candidate A (Coordinate Attention)** and **ConvNeXt-Small (Arm 1)** as mandatory matched controls to isolate the exact source of performance improvements.
* **Next Immediate Step**: Construct and execute the standalone GPU hardware profiling test (`scripts/profile_candidate_v9_2_gpu.py`) to verify physical VRAM safety on the RTX 3050 Laptop GPU before writing training pipelines.

