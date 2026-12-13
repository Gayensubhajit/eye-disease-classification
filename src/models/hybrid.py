"""AMCT-Fusion hybrid architecture and lightweight heads for Milestone M5 (Phase A).

Implements:
  - Pre-classifier feature extraction helpers for frozen ConvNeXt-Small (Base/MFG) and Swin-Tiny
  - Shared 256-d normalized projection modules
  - Single-branch controls (H01-H03)
  - Simple concatenation fusion (H04-H05)
  - Parameter-matched MLP concatenation control (H06-H07)
  - Adaptive vector-gated feature fusion: g = sigmoid(MLP([z_c; z_s])), z = g*z_c + (1-g)*z_s (H08-H09)
  - Frozen dual-encoder wrapper AMCTFusionClassifier enforcing permanent eval() on encoders
"""

from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from src.models.refinement import RefinedConvNeXt


def extract_pre_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Extract exact pre-classifier (B, 768) embedding before head.drop and head.fc.

    Supports FundusClassifier wrapping timm models (ConvNeXt, Swin) or RefinedConvNeXt.
    """
    backbone = getattr(model, "backbone", model)
    feats = backbone.forward_features(x)
    if hasattr(backbone, "forward_head"):
        return backbone.forward_head(feats, pre_logits=True)
    if isinstance(backbone, RefinedConvNeXt) or hasattr(backbone, "head"):
        h = backbone.head
        pooled = h.global_pool(feats)
        normed = h.norm(pooled)
        flat = h.flatten(normed)
        return h.pre_logits(flat)
    raise RuntimeError(f"Unsupported backbone type for pre-logit extraction: {type(backbone)}")


def classify_from_pre_logits(model: nn.Module, pre_logits: torch.Tensor) -> torch.Tensor:
    """Apply saved classifier linear head to extracted pre-logits (eval parity check)."""
    backbone = getattr(model, "backbone", model)
    h = backbone.head
    return h.fc(h.drop(pre_logits))


class SharedProjection(nn.Module):
    """Normalized nonlinear projection from backbone embedding dim into shared space."""

    def __init__(self, in_dim: int = 768, proj_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SingleBranchClassifierHead(nn.Module):
    """Single-branch control head (H01-H03) matching shared projection capacity."""

    def __init__(self, in_dim: int = 768, proj_dim: int = 256, num_classes: int = 9, dropout: float = 0.3):
        super().__init__()
        self.proj = SharedProjection(in_dim=in_dim, proj_dim=proj_dim, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, num_classes),
        )

    def forward(self, z_single: torch.Tensor) -> torch.Tensor:
        z = self.proj(z_single)
        return self.classifier(z)


class ConcatFusionHead(nn.Module):
    """Two-branch simple feature concatenation head (H04-H05)."""

    def __init__(
        self,
        cnn_dim: int = 768,
        trans_dim: int = 768,
        proj_dim: int = 256,
        num_classes: int = 9,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.proj_cnn = SharedProjection(in_dim=cnn_dim, proj_dim=proj_dim, dropout=dropout)
        self.proj_trans = SharedProjection(in_dim=trans_dim, proj_dim=proj_dim, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.LayerNorm(2 * proj_dim),
            nn.Dropout(dropout),
            nn.Linear(2 * proj_dim, num_classes),
        )

    def forward(self, emb_cnn: torch.Tensor, emb_trans: torch.Tensor) -> torch.Tensor:
        zc = self.proj_cnn(emb_cnn)
        zs = self.proj_trans(emb_trans)
        return self.classifier(torch.cat([zc, zs], dim=-1))


class MatchedMLPConcatHead(nn.Module):
    """Parameter-matched MLP concatenation control (H06-H07) matching AdaptiveGatedFusionHead capacity."""

    def __init__(
        self,
        cnn_dim: int = 768,
        trans_dim: int = 768,
        proj_dim: int = 256,
        mlp_hidden: int = 194,
        num_classes: int = 9,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.proj_cnn = SharedProjection(in_dim=cnn_dim, proj_dim=proj_dim, dropout=dropout)
        self.proj_trans = SharedProjection(in_dim=trans_dim, proj_dim=proj_dim, dropout=dropout)
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(2 * proj_dim),
            nn.Linear(2 * proj_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(mlp_hidden),
            nn.Linear(mlp_hidden, num_classes),
        )

    def forward(self, emb_cnn: torch.Tensor, emb_trans: torch.Tensor) -> torch.Tensor:
        zc = self.proj_cnn(emb_cnn)
        zs = self.proj_trans(emb_trans)
        fused = self.fusion_mlp(torch.cat([zc, zs], dim=-1))
        return self.classifier(fused)


class AdaptiveGatedFusionHead(nn.Module):
    """Adaptive vector-gated feature fusion head (H08-H09).

    Computes:
      z_c = proj_cnn(emb_cnn), z_s = proj_trans(emb_trans)
      g = sigmoid(MLP([z_c; z_s])) in (0, 1)^{B x proj_dim}
      z = g * z_c + (1 - g) * z_s
    """

    def __init__(
        self,
        cnn_dim: int = 768,
        trans_dim: int = 768,
        proj_dim: int = 256,
        gate_hidden: int = 128,
        num_classes: int = 9,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.proj_dim = proj_dim
        self.proj_cnn = SharedProjection(in_dim=cnn_dim, proj_dim=proj_dim, dropout=dropout)
        self.proj_trans = SharedProjection(in_dim=trans_dim, proj_dim=proj_dim, dropout=dropout)
        self.gate_mlp = nn.Sequential(
            nn.LayerNorm(2 * proj_dim),
            nn.Linear(2 * proj_dim, gate_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, proj_dim),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(proj_dim),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, num_classes),
        )

    def forward_with_details(
        self,
        emb_cnn: torch.Tensor,
        emb_trans: torch.Tensor,
        branch_mode: str = "both",
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        zc = self.proj_cnn(emb_cnn)
        zs = self.proj_trans(emb_trans)
        g = torch.sigmoid(self.gate_mlp(torch.cat([zc, zs], dim=-1)))
        if branch_mode == "both":
            z = g * zc + (1.0 - g) * zs
        elif branch_mode == "cnn_only":
            z = zc
        elif branch_mode == "trans_only":
            z = zs
        elif branch_mode == "equal_half":
            z = 0.5 * zc + 0.5 * zs
        else:
            raise ValueError(f"Unknown branch_mode: {branch_mode}")
        logits = self.classifier(z)
        return logits, {"g": g, "zc": zc, "zs": zs, "z": z}

    def forward(self, emb_cnn: torch.Tensor, emb_trans: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_details(emb_cnn, emb_trans, branch_mode="both")
        return logits


class AMCTFusionClassifier(nn.Module):
    """End-to-end frozen dual-encoder + fusion classifier wrapper for inference & validation."""

    def __init__(
        self,
        cnn_encoder: nn.Module,
        trans_encoder: Optional[nn.Module],
        fusion_head: nn.Module,
        branch_target: str = "dual",
    ):
        super().__init__()
        self.cnn_encoder = cnn_encoder
        self.trans_encoder = trans_encoder
        self.fusion_head = fusion_head
        self.branch_target = branch_target

        # Freeze all encoder parameters permanently in Phase A
        for enc in (self.cnn_encoder, self.trans_encoder):
            if enc is not None:
                enc.eval()
                for p in enc.parameters():
                    p.requires_grad = False

    def train(self, mode: bool = True):
        """Train fusion head while locking encoders permanently in eval() mode."""
        super().train(mode)
        if self.cnn_encoder is not None:
            self.cnn_encoder.eval()
        if self.trans_encoder is not None:
            self.trans_encoder.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if self.branch_target == "cnn_only":
                emb = extract_pre_logits(self.cnn_encoder, x)
                return self.fusion_head(emb)
            elif self.branch_target == "trans_only":
                emb = extract_pre_logits(self.trans_encoder, x)
                return self.fusion_head(emb)
            emb_c = extract_pre_logits(self.cnn_encoder, x)
            emb_s = extract_pre_logits(self.trans_encoder, x)
        return self.fusion_head(emb_c, emb_s)


def build_hybrid_head(cfg: Dict[str, Any]) -> Tuple[nn.Module, str]:
    """Instantiate an H01-H09 head from configuration dict."""
    mcfg = cfg["model"]
    htype = str(mcfg["hybrid_type"]).lower().strip()
    num_classes = int(cfg["data"]["num_classes"])
    proj_dim = int(mcfg.get("proj_dim", 256))
    dropout = float(mcfg.get("dropout", 0.3))
    cnn_dim = int(mcfg.get("cnn_dim", 768))
    trans_dim = int(mcfg.get("trans_dim", 768))

    if htype == "single_cnn":
        return SingleBranchClassifierHead(cnn_dim, proj_dim, num_classes, dropout), "cnn_only"
    if htype == "single_trans":
        return SingleBranchClassifierHead(trans_dim, proj_dim, num_classes, dropout), "trans_only"
    if htype == "concat":
        return ConcatFusionHead(cnn_dim, trans_dim, proj_dim, num_classes, dropout), "dual"
    if htype == "mlp_concat":
        mlp_hidden = int(mcfg.get("mlp_hidden", 194))
        return MatchedMLPConcatHead(cnn_dim, trans_dim, proj_dim, mlp_hidden, num_classes, dropout), "dual"
    if htype == "gated":
        gate_hidden = int(mcfg.get("gate_hidden", 128))
        return AdaptiveGatedFusionHead(cnn_dim, trans_dim, proj_dim, gate_hidden, num_classes, dropout), "dual"
    if htype == "single_cnn_matched":
        matched_hidden = int(mcfg.get("matched_hidden", 514))
        return SingleBranchMatchedHead(cnn_dim, matched_hidden, num_classes, dropout), "cnn_only"
    if htype == "single_trans_matched":
        matched_hidden = int(mcfg.get("matched_hidden", 514))
        return SingleBranchMatchedHead(trans_dim, matched_hidden, num_classes, dropout), "trans_only"
    raise ValueError(f"Unsupported hybrid_type: {htype}")


class SingleBranchMatchedHead(nn.Module):
    """Parameter-matched single-branch classifier head (~402.5K params vs ConcatFusionHead's 402,441)."""

    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 514,
        num_classes: int = 9,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SelectiveCoAdaptationClassifier(nn.Module):
    """M5-C Stage-4 selective co-adaptation wrapper keeping Stages 0..2 frozen in eval+no_grad."""

    VALID_MODES = ("cnn_base", "swin", "cnn_mfg", "dual_concat")

    def __init__(
        self,
        mode: str,
        head: nn.Module,
        cnn_encoder: Optional[nn.Module] = None,
        trans_encoder: Optional[nn.Module] = None,
    ):
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid SelectiveCoAdaptationClassifier mode: {mode}")
        if mode in ("cnn_base", "cnn_mfg", "dual_concat") and cnn_encoder is None:
            raise ValueError(f"mode={mode} requires cnn_encoder")
        if mode in ("swin", "dual_concat") and trans_encoder is None:
            raise ValueError(f"mode={mode} requires trans_encoder")

        self.mode = mode
        self.cnn_encoder = cnn_encoder
        self.trans_encoder = trans_encoder
        self.head = head

        self._configure_freeze_rules()
        self.train(True)

    @staticmethod
    def _set_requires_grad(module: nn.Module, flag: bool) -> None:
        for p in module.parameters():
            p.requires_grad = flag

    def _configure_freeze_rules(self) -> None:
        """Freeze Stages 0..2 and unused encoder fc heads; unfreeze Stage 4 (+ MFG) + final norm + head."""
        if self.cnn_encoder is not None:
            self._set_requires_grad(self.cnn_encoder, False)
            bb = self.cnn_encoder.backbone
            self._set_requires_grad(bb.stages[3], True)
            if getattr(bb, "refinement_stage", None) == "stage4" and getattr(bb, "refinement_module", None) is not None:
                self._set_requires_grad(bb.refinement_module, True)
            if hasattr(bb, "norm_pre") and bb.norm_pre is not None:
                self._set_requires_grad(bb.norm_pre, True)
            if hasattr(bb.head, "norm") and bb.head.norm is not None:
                self._set_requires_grad(bb.head.norm, True)

        if self.trans_encoder is not None:
            self._set_requires_grad(self.trans_encoder, False)
            bb = self.trans_encoder.backbone
            self._set_requires_grad(bb.layers[3], True)
            if hasattr(bb, "norm") and bb.norm is not None:
                self._set_requires_grad(bb.norm, True)

        self._set_requires_grad(self.head, True)

    def train(self, mode: bool = True):
        """Enforce permanent eval mode on frozen Stages 0..2 and bypassed backbone fc/drop."""
        super().train(mode)
        if self.cnn_encoder is not None:
            bb = self.cnn_encoder.backbone
            bb.stem.eval()
            for idx in range(3):
                bb.stages[idx].eval()
            if getattr(bb, "refinement_stage", None) == "stage3" and getattr(bb, "refinement_module", None) is not None:
                bb.refinement_module.eval()
            if hasattr(bb.head, "drop"):
                bb.head.drop.eval()
            if hasattr(bb.head, "fc"):
                bb.head.fc.eval()

        if self.trans_encoder is not None:
            bb = self.trans_encoder.backbone
            bb.patch_embed.eval()
            for idx in range(3):
                bb.layers[idx].eval()
            if hasattr(bb.head, "drop"):
                bb.head.drop.eval()
            if hasattr(bb.head, "fc"):
                bb.head.fc.eval()
        return self

    def forward_cnn_pre_logits(self, x: torch.Tensor) -> torch.Tensor:
        bb = self.cnn_encoder.backbone
        with torch.no_grad():
            feat = bb.stem(x)
            feat = bb.stages[0](feat)
            feat = bb.stages[1](feat)
            feat = bb.stages[2](feat)
            if getattr(bb, "refinement_stage", None) == "stage3" and getattr(bb, "refinement_module", None) is not None:
                feat = bb.refinement_module(feat)
        feat = bb.stages[3](feat)
        if getattr(bb, "refinement_stage", None) == "stage4" and getattr(bb, "refinement_module", None) is not None:
            feat = bb.refinement_module(feat)
        feat = bb.norm_pre(feat)
        return bb.head(feat, pre_logits=True)

    def forward_trans_pre_logits(self, x: torch.Tensor) -> torch.Tensor:
        bb = self.trans_encoder.backbone
        with torch.no_grad():
            feat = bb.patch_embed(x)
            feat = bb.layers[0](feat)
            feat = bb.layers[1](feat)
            feat = bb.layers[2](feat)
        feat = bb.layers[3](feat)
        feat = bb.norm(feat)
        return bb.head(feat, pre_logits=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode in ("cnn_base", "cnn_mfg"):
            return self.head(self.forward_cnn_pre_logits(x))
        if self.mode == "swin":
            return self.head(self.forward_trans_pre_logits(x))
        feat_cnn = self.forward_cnn_pre_logits(x)
        feat_trans = self.forward_trans_pre_logits(x)
        return self.head(feat_cnn, feat_trans)

    def get_optimizer_param_groups(
        self,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-4,
        weight_decay: float = 1e-4,
    ) -> List[Dict[str, Any]]:
        """Build differential LR AdamW param groups and verify exact trainable parameter accounting."""
        backbone_params: List[torch.nn.Parameter] = []
        if self.cnn_encoder is not None:
            backbone_params.extend([p for p in self.cnn_encoder.parameters() if p.requires_grad])
        if self.trans_encoder is not None:
            backbone_params.extend([p for p in self.trans_encoder.parameters() if p.requires_grad])
        head_params = [p for p in self.head.parameters() if p.requires_grad]

        total_grouped = sum(p.numel() for p in backbone_params) + sum(p.numel() for p in head_params)
        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if total_grouped != total_trainable:
            raise AssertionError(f"Param group accounting mismatch: {total_grouped} vs {total_trainable}")

        return [
            {
                "params": backbone_params,
                "lr": float(backbone_lr),
                "weight_decay": float(weight_decay),
                "group_name": "stage4_backbone",
            },
            {
                "params": head_params,
                "lr": float(head_lr),
                "weight_decay": float(weight_decay),
                "group_name": "classifier_head",
            },
        ]

    def parameter_audit(self) -> Dict[str, Any]:
        """Return detailed module-level total, trainable, and frozen parameter counts."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        trainable_modules = sorted(
            {
                name.rsplit(".", 1)[0] if "." in name else name
                for name, p in self.named_parameters()
                if p.requires_grad
            }
        )
        frozen_modules = sorted(
            {
                name.rsplit(".", 1)[0] if "." in name else name
                for name, p in self.named_parameters()
                if not p.requires_grad
            }
        )
        return {
            "mode": self.mode,
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "frozen_params": int(frozen_params),
            "backbone_trainable_params": int(
                sum(p.numel() for p in self.parameters() if p.requires_grad)
                - sum(p.numel() for p in self.head.parameters() if p.requires_grad)
            ),
            "head_trainable_params": int(sum(p.numel() for p in self.head.parameters() if p.requires_grad)),
            "trainable_leaf_modules": trainable_modules,
            "frozen_leaf_modules_count": len(frozen_modules),
        }

