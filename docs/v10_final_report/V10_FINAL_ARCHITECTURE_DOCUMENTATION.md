# V10 Final Architecture Documentation — `ConvNeXt-Small + MFG Stage 4` (`V10_FINAL_ARCHITECTURE_DOCUMENTATION.md`)

**Source Implementation:** [`src/models/refinement.py`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/src/models/refinement.py) (`MultiScaleFocalGlobalRefinement` lines `141–236`, `RefinedConvNeXt` lines `238–338`), wrapped by `FundusClassifier` in [`src/models/backbone.py`](file:///home/silentbyte/Documents/GitHub/eye-disease-classification/src/models/backbone.py).

---

## 1. Exact Implementation-Derived Architecture Diagram

```mermaid
flowchart TD
    X["Input Fundus Image (B, 3, 224, 224)"] --> ST["ConvNeXt Stem (4x4, s=4) -> (B, 96, 56, 56)"]
    ST --> S0["Stage 0 (3 blocks) -> (B, 96, 56, 56)"]
    S0 --> S1["Stage 1 (3 blocks) -> (B, 192, 28, 28)"]
    S1 --> S2["Stage 2 (27 blocks) -> (B, 384, 14, 14)"]
    S2 --> S3["Stage 3 (3 blocks) -> x_in (B, 768, 7, 7)"]

    S3 --> IN["1x1 Conv + BN + GELU (768 -> 96) -> z (B, 96, 7, 7)"]
    IN --> FB["Focal: DWConv 3x3 (d=1, p=1) + BN + GELU -> (B, 96, 7, 7)"]
    IN --> MB["Meso: DWConv 3x3 (d=3, p=3) + BN + GELU -> (B, 96, 7, 7)"]
    IN --> GB["Global: (mean_W + mean_H) -> 1x1 Conv + BN + GELU -> (B, 96, 7, 7)"]
    IN --> GT["Dynamic Gate: GAP -> 1x1 Conv(96->24) + GELU -> 1x1 Conv(24->3) -> Softmax"]

    FB --> RT["Weighted Sum: w0*f_focal + w1*f_meso + w2*f_global"]
    MB --> RT
    GB --> RT
    GT --> RT

    RT --> OUT["1x1 Conv + BN (96 -> 768) -> out"]
    S3 --> RES["Residual Add: x_ref = x_in + gamma * out (gamma_0 = 0.0)"]
    OUT --> RES
    RES --> HD["norm_pre -> GlobalAvgPool -> LayerNorm2d(768) -> Drop(0.3) -> Linear(768->9)"]
```

---

## 2. Exact Mathematical Formulation (`refinement_stage="stage4"`, `C=768`, `r=8`, `C_m=96`)

Given Stage 4 output feature map $x \in \mathbb{R}^{B \times 768 \times 7 \times 7}$:
1. **Bottleneck Projection:** $z = \mathrm{GELU}(\mathrm{BN}(\mathrm{Conv}_{1\times 1}(x))) \in \mathbb{R}^{B \times 96 \times 7 \times 7}$.
2. **Parallel Multi-Scale Branches:**
   - **Focal:** $f_{\text{focal}} = \mathrm{GELU}(\mathrm{BN}(\mathrm{DWConv}_{3\times 3,\,d=1,\,p=1}(z)))$
   - **Meso:** $f_{\text{meso}} = \mathrm{GELU}(\mathrm{BN}(\mathrm{DWConv}_{3\times 3,\,d=3,\,p=3}(z)))$
   - **Global Axial Strip Context:** $p_h = \frac{1}{W}\sum_{w=1}^{W} z_{:,:,:,w} \in \mathbb{R}^{B\times 96\times 7\times 1}$, $p_w = \frac{1}{H}\sum_{h=1}^{H} z_{:,:,h,:} \in \mathbb{R}^{B\times 96\times 1\times 7}$, broadcasted sum $f_{\text{global}} = \mathrm{GELU}(\mathrm{BN}(\mathrm{Conv}_{1\times 1}(p_h + p_w)))$.
3. **Dynamic Scale Routing & Residual Scaling:**
   $$w = \mathrm{Softmax}\!\left(\mathrm{Conv}_{1\times 1}^{24\to 3}\!\left(\mathrm{GELU}\!\left(\mathrm{Conv}_{1\times 1}^{96\to 24}(\mathrm{GAP}(z))\right)\right)\right) \in \Delta^2$$
   $$f_{\text{routed}} = w_0 f_{\text{focal}} + w_1 f_{\text{meso}} + w_2 f_{\text{global}}, \quad y = x + \gamma \cdot \mathrm{BN}(\mathrm{Conv}_{1\times 1}^{96\to 768}(f_{\text{routed}}))$$
   with scalar $\gamma \in \mathbb{R}$ initialized to `0.0` so pretrained Stage 4 representations pass unchanged at $t=0$.

---

## 3. Parameter & Overhead Summary + Novelty Boundary

- **Exact Parameter Counts:** Base ConvNeXt-Small (9 classes): `49,461,609`; **`MultiScaleFocalGlobalRefinement` (`Stage 4`, `mid=96`):** **`163,084` parameters (`+0.330%` overhead)**; **Total `RefinedConvNeXt`:** **`49,624,693`** (`49.62M`).
- **Two-Stage Selective Variant (`Selective_MFG`):** Replaces `head.fc` (`6,921`) with `SingleBranchMatchedHead` (`402,465`), totaling `50,027,158` (`50.03M`) parameters.
- **Prior-Art & Novelty Boundary:** Individual building blocks — ConvNeXt-Small (`timm`), bottleneck depthwise dilated convolutions, axial strip pooling (`pool_h + pool_w`), Squeeze-and-Excitation style softmax branch gating, and zero-initialized residual scalars (`gamma`, cf. LayerScale/ReZero) — are established architectural operations. The proposed integration is their specific lightweight Stage-4 insertion (`+0.33%` params) preserving pretrained initialization; formal literature novelty requires a dedicated prior-art survey and controlled branch-ablation study (not claimed here, especially given negative test-set replication of `Orig MFG` over `Orig ConvNeXt`).
