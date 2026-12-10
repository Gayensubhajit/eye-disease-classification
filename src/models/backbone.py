"""Model architecture module supporting timm backbones, BiomedCLIP, and novel CBAM + Multi-Scale Feature Pyramid Fusion."""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import timm


class ChannelAttention(nn.Module):
    """Channel Attention Module (CAM) for CBAM."""

    def __init__(self, in_planes: int, ratio: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        hidden_planes = max(1, in_planes // ratio)
        self.fc1 = nn.Conv2d(in_planes, hidden_planes, 1, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv2d(hidden_planes, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        # Use torch.amax across spatial dims (2, 3) for deterministic backward on CUDA
        max_out = self.fc2(self.relu(self.fc1(torch.amax(x, dim=(2, 3), keepdim=True))))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """Spatial Attention Module (SAM) for CBAM."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        scale = torch.cat([avg_out, max_out], dim=1)
        scale = self.conv(scale)
        return self.sigmoid(scale)


class CBAMModule(nn.Module):
    """Convolutional Block Attention Module combining CAM and SAM."""

    def __init__(self, in_planes: int, ratio: int = 16, kernel_size: int = 7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class BiomedCLIPCBAMFusionClassifier(nn.Module):
    """Novel Hybrid Architecture: Microsoft BiomedCLIP + CBAM Dual Attention + Multi-Scale Feature Pyramid Fusion."""

    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        import open_clip

        model_name = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        if pretrained:
            clip_model, _, _ = open_clip.create_model_and_transforms(model_name)
        else:
            clip_model = open_clip.create_model(model_name)

        self.visual = clip_model.visual
        trunk = getattr(self.visual, "trunk", None)
        self.trunk = trunk

        embed_dim = 768
        if hasattr(trunk, "embed_dim"):
            embed_dim = trunk.embed_dim

        # CBAM Attention Module operating on spatial patch grid
        self.cbam = CBAMModule(in_planes=embed_dim, ratio=16, kernel_size=7)

        # Multi-scale projection
        fused_dim = embed_dim * 2  # CLS global token + CBAM spatial pooled features
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass extracting multi-scale token maps, applying CBAM attention, and delivering 10-class logits."""
        if self.trunk is not None and hasattr(self.trunk, "forward_features"):
            feats = self.trunk.forward_features(x)  # (B, 197, 768)
            cls_token = feats[:, 0, :]  # Global semantic view (B, 768)
            patch_tokens = feats[:, 1:, :]  # Spatial patch tokens (B, 196, 768)

            B, N, C = patch_tokens.shape
            H = W = int(N ** 0.5)
            spatial_map = patch_tokens.permute(0, 2, 1).reshape(B, C, H, W)

            # Apply CBAM Channel + Spatial Attention
            attended_map = self.cbam(spatial_map)
            pooled_spatial = torch.mean(attended_map, dim=(2, 3))  # (B, 768)

            # Multi-scale feature fusion
            fused_features = torch.cat([cls_token, pooled_spatial], dim=1)  # (B, 1536)
            return self.classifier(fused_features)
        else:
            raise RuntimeError(
                "BiomedCLIPCBAMFusionClassifier requires a visual trunk with forward_features "
                "to extract spatial token grids for CBAM attention."
            )

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial feature map for Grad-CAM visualization."""
        if self.trunk is not None and hasattr(self.trunk, "forward_features"):
            feats = self.trunk.forward_features(x)
            patch_tokens = feats[:, 1:, :]
            B, N, C = patch_tokens.shape
            H = W = int(N ** 0.5)
            spatial_map = patch_tokens.permute(0, 2, 1).reshape(B, C, H, W)
            return self.cbam(spatial_map)
        return self.visual(x)


class BiomedCLIPClassifier(nn.Module):
    """Fundus image classification wrapper around Microsoft's BiomedCLIP vision encoder."""

    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        import open_clip

        model_name = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        if pretrained:
            clip_model, _, _ = open_clip.create_model_and_transforms(model_name)
        else:
            clip_model = open_clip.create_model(model_name)

        self.visual = clip_model.visual
        in_features = getattr(self.visual, "output_dim", None)
        if in_features is None:
            if hasattr(self.visual, "proj") and self.visual.proj is not None:
                in_features = self.visual.proj.shape[1] if len(self.visual.proj.shape) > 1 else 512
            else:
                in_features = 512

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass delivering logits tensor of shape (batch_size, num_classes)."""
        features = self.visual(x)
        if isinstance(features, (list, tuple)):
            features = features[0]
        return self.classifier(features)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract intermediate features for interpretability."""
        return self.visual(x)


class RETFoundClassifier(nn.Module):
    """Authentic RETFound-MAE (CFP) ViT-Large/16 classifier with fail-closed checkpoint loading.

    Requires an explicit local `checkpoint_path` (e.g., official `RETFound_mae_natureCFP.pth`).
    Never silently falls back to generic ImageNet pretrained weights.
    """

    @staticmethod
    def _interpolate_pos_embed(model: nn.Module, checkpoint_model: Dict[str, torch.Tensor]) -> None:
        """Bicubic interpolation of ViT positional embeddings when input resolution changes."""
        if "pos_embed" not in checkpoint_model:
            return
        pos_embed_checkpoint = checkpoint_model["pos_embed"]
        if pos_embed_checkpoint.ndim != 3:
            raise ValueError(f"Invalid checkpoint pos_embed ndim={pos_embed_checkpoint.ndim}; expected 3.")
        embedding_size = pos_embed_checkpoint.shape[-1]
        num_patches = model.patch_embed.num_patches
        num_extra_tokens = model.pos_embed.shape[-2] - num_patches
        orig_size_float = (pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5
        orig_size = int(round(orig_size_float))
        new_size = int(round(num_patches ** 0.5))
        if orig_size * orig_size != (pos_embed_checkpoint.shape[-2] - num_extra_tokens):
            raise ValueError(
                f"Non-square pos_embed token grid in checkpoint: shape {tuple(pos_embed_checkpoint.shape)}"
            )
        if model.pos_embed.shape[-1] != embedding_size:
            raise ValueError(
                f"pos_embed embedding_dim mismatch: checkpoint={embedding_size}, model={model.pos_embed.shape[-1]}"
            )
        if orig_size != new_size:
            extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
            pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
            pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2)
            pos_tokens = torch.nn.functional.interpolate(
                pos_tokens, size=(new_size, new_size), mode="bicubic", align_corners=False
            )
            pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
            checkpoint_model["pos_embed"] = torch.cat((extra_tokens, pos_tokens), dim=1)

    @staticmethod
    def _extract_state_dict(ckpt_obj: Any) -> Dict[str, torch.Tensor]:
        """Extract and normalize tensor dictionary from RETFound MAE checkpoint."""
        if not isinstance(ckpt_obj, dict):
            raise ValueError(f"Invalid RETFound checkpoint object type: {type(ckpt_obj).__name__}; expected dict.")
        state_dict = ckpt_obj.get("model", ckpt_obj.get("state_dict", ckpt_obj))
        if not isinstance(state_dict, dict) or len(state_dict) == 0:
            raise ValueError("RETFound checkpoint contains an empty or non-dict state_dict.")

        normalized: Dict[str, torch.Tensor] = {}
        for raw_key, value in state_dict.items():
            if not isinstance(value, torch.Tensor):
                continue
            key = raw_key.replace("backbone.", "").replace("mlp.w12.", "mlp.fc1.").replace("mlp.w3.", "mlp.fc2.")
            normalized[key] = value
        if len(normalized) == 0:
            raise ValueError("RETFound checkpoint contains zero tensor weights.")
        return normalized

    def __init__(
        self,
        num_classes: int = 9,
        pretrained: bool = True,
        dropout: float = 0.2,
        checkpoint_path: Optional[str] = None,
        freeze_mode: str = "linear_probe",
        unfreeze_last_n_blocks: int = 4,
        global_pool: bool = True,
        img_size: int = 224,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.freeze_mode = freeze_mode.lower().strip()
        self.unfreeze_last_n_blocks = int(unfreeze_last_n_blocks)
        self.global_pool = bool(global_pool)

        if not pretrained:
            raise ValueError(
                "RETFoundClassifier requires pretrained=True with a verified local checkpoint_path; "
                "use vit_large_imagenet_* only when explicitly benchmarking ImageNet ViT-Large/16."
            )
        if not checkpoint_path or not str(checkpoint_path).strip():
            raise ValueError(
                "Authentic RETFound requires an explicit local 'checkpoint_path' (e.g. RETFound_mae_natureCFP.pth). "
                "Silent fallback to generic ImageNet pretrained weights is prohibited."
            )

        from pathlib import Path
        import hashlib
        from timm.layers import trunc_normal_

        ckpt_file = Path(str(checkpoint_path))
        if not ckpt_file.exists() or not ckpt_file.is_file():
            raise FileNotFoundError(
                f"Authentic RETFound checkpoint not found at '{ckpt_file}'. "
                "Download official RETFound_mae_natureCFP.pth before running."
            )

        pool_type = "avg" if self.global_pool else "token"
        self.trunk = timm.create_model(
            "vit_large_patch16_224",
            pretrained=False,
            num_classes=num_classes,
            drop_rate=dropout,
            drop_path_rate=float(drop_path_rate),
            global_pool=pool_type,
            fc_norm=self.global_pool,
            img_size=int(img_size),
        )

        ckpt_bytes = ckpt_file.read_bytes()
        ckpt_sha256 = hashlib.sha256(ckpt_bytes).hexdigest()
        ckpt_obj = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        checkpoint_model = self._extract_state_dict(ckpt_obj)

        model_state = self.trunk.state_dict()
        filtered: Dict[str, torch.Tensor] = {}
        discarded_decoder_keys = []
        discarded_head_keys = []
        for k, v in checkpoint_model.items():
            if k.startswith("decoder") or k.startswith("mask_token"):
                discarded_decoder_keys.append(k)
                continue
            if k in ("head.weight", "head.bias") and (k not in model_state or v.shape != model_state[k].shape):
                discarded_head_keys.append(k)
                continue
            filtered[k] = v

        self._interpolate_pos_embed(self.trunk, filtered)

        # Fail-closed validation of shape compatibility and core ViT-Large encoder coverage
        required_prefixes = ("patch_embed.proj.weight", "patch_embed.proj.bias", "cls_token", "pos_embed")
        for req_key in required_prefixes:
            if req_key not in filtered:
                raise ValueError(f"Incompatible RETFound checkpoint '{ckpt_file}': missing required key '{req_key}'.")

        shape_mismatches = []
        for k, v in filtered.items():
            if k in model_state and v.shape != model_state[k].shape:
                shape_mismatches.append((k, tuple(v.shape), tuple(model_state[k].shape)))
        if shape_mismatches:
            raise ValueError(
                f"Incompatible tensor shapes in RETFound checkpoint '{ckpt_file}': {shape_mismatches[:5]}"
            )

        msg = self.trunk.load_state_dict(filtered, strict=False)
        allowed_missing = {"head.weight", "head.bias", "fc_norm.weight", "fc_norm.bias", "norm.weight", "norm.bias"}
        unexpected_missing = [k for k in msg.missing_keys if k not in allowed_missing]
        if unexpected_missing:
            raise RuntimeError(
                f"RETFound checkpoint '{ckpt_file}' failed to populate core encoder weights: {unexpected_missing[:10]}"
            )

        # Re-initialize classification head cleanly (matches official RETFound main_finetune.py)
        if hasattr(self.trunk, "head") and hasattr(self.trunk.head, "weight"):
            trunc_normal_(self.trunk.head.weight, std=2e-5)
            if self.trunk.head.bias is not None:
                nn.init.zeros_(self.trunk.head.bias)

        self._apply_freeze_policy()
        total_params = sum(p.numel() for p in self.trunk.parameters())
        trainable_params = sum(p.numel() for p in self.trunk.parameters() if p.requires_grad)
        self.load_report = {
            "checkpoint_path": str(ckpt_file),
            "checkpoint_sha256": ckpt_sha256,
            "global_pool": self.global_pool,
            "missing_keys": list(msg.missing_keys),
            "unexpected_keys": list(msg.unexpected_keys),
            "discarded_decoder_keys_count": len(discarded_decoder_keys),
            "discarded_head_keys": discarded_head_keys,
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
        }

    def _apply_freeze_policy(self) -> None:
        if self.freeze_mode in ["linear_probe", "frozen", "head_only"]:
            for name, param in self.trunk.named_parameters():
                param.requires_grad = name.startswith("head") or name.startswith("fc_norm") or name.startswith("norm")
        elif self.freeze_mode in ["partial", "partial_ft"]:
            total_blocks = len(getattr(self.trunk, "blocks", []))
            cutoff = max(0, total_blocks - self.unfreeze_last_n_blocks)
            for name, param in self.trunk.named_parameters():
                if name.startswith("head") or name.startswith("fc_norm") or name.startswith("norm"):
                    param.requires_grad = True
                elif name.startswith("blocks."):
                    blk_idx = int(name.split(".")[1])
                    param.requires_grad = blk_idx >= cutoff
                else:
                    param.requires_grad = False
        else:
            for param in self.trunk.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk.forward_features(x)


class ViTLargeImageNetClassifier(nn.Module):
    """Explicit ImageNet-pretrained ViT-Large/16 classifier (corrected identity for B07a/B07b)."""

    def __init__(
        self,
        num_classes: int = 9,
        pretrained: bool = True,
        dropout: float = 0.2,
        freeze_mode: str = "linear_probe",
        unfreeze_last_n_blocks: int = 4,
    ):
        super().__init__()
        self.freeze_mode = freeze_mode.lower().strip()
        self.unfreeze_last_n_blocks = int(unfreeze_last_n_blocks)
        self.trunk = timm.create_model(
            "vit_large_patch16_224.augreg_in21k_ft_in1k",
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout,
        )
        self._apply_freeze_policy()

    def _apply_freeze_policy(self) -> None:
        if self.freeze_mode in ["linear_probe", "frozen", "head_only"]:
            for name, param in self.trunk.named_parameters():
                param.requires_grad = name.startswith("head") or name.startswith("fc_norm") or name.startswith("norm")
        elif self.freeze_mode in ["partial", "partial_ft"]:
            total_blocks = len(getattr(self.trunk, "blocks", []))
            cutoff = max(0, total_blocks - self.unfreeze_last_n_blocks)
            for name, param in self.trunk.named_parameters():
                if name.startswith("head") or name.startswith("fc_norm") or name.startswith("norm"):
                    param.requires_grad = True
                elif name.startswith("blocks."):
                    blk_idx = int(name.split(".")[1])
                    param.requires_grad = blk_idx >= cutoff
                else:
                    param.requires_grad = False
        else:
            for param in self.trunk.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk.forward_features(x)


class FundusClassifier(nn.Module):
    """Fundus image classification neural network wrapping timm, BiomedCLIP, RETFound, or CBAM-Fusion backbones."""

    def __init__(
        self,
        model_name: str = "efficientnet_b0",
        num_classes: int = 10,
        pretrained: bool = True,
        dropout: float = 0.2,
        refinement_cfg: Optional[Dict[str, Any]] = None,
        extra_cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        extra_cfg = extra_cfg or {}

        # Check for ConvNeXt refinement module variants (Milestone V9.3A)
        refinement_info = self._parse_refinement_config(model_name, refinement_cfg)

        if refinement_info is not None:
            from src.models.refinement import RefinedConvNeXt
            self.backbone = RefinedConvNeXt(
                backbone_name=refinement_info.get("backbone_name", "convnext_small"),
                pretrained=pretrained,
                num_classes=num_classes,
                drop_rate=dropout,
                refinement_type=refinement_info.get("type", "none"),
                refinement_stage=refinement_info.get("stage", "stage4"),
                reduction=refinement_info.get("reduction", None),
                meso_dilation=refinement_info.get("meso_dilation", None),
            )
            self.is_biomedclip = False
        elif model_name.lower() in [
            "retfound",
            "retfound_frozen",
            "retfound_partial",
            "vit_large_retfound",
            "retfound_cfp",
            "retfound_cfp_frozen",
            "retfound_cfp_partial",
            "authentic_retfound_cfp",
            "authentic_retfound_cfp_frozen",
            "authentic_retfound_cfp_partial",
        ]:
            default_mode = "partial_ft" if "partial" in model_name.lower() else "linear_probe"
            self.backbone = RETFoundClassifier(
                num_classes=num_classes,
                pretrained=pretrained,
                dropout=dropout,
                checkpoint_path=extra_cfg.get("checkpoint_path", None),
                freeze_mode=extra_cfg.get("freeze_mode", default_mode),
                unfreeze_last_n_blocks=int(extra_cfg.get("unfreeze_last_n_blocks", 4)),
                global_pool=bool(extra_cfg.get("global_pool", True)),
                img_size=int(extra_cfg.get("img_size", 224)),
                drop_path_rate=float(extra_cfg.get("drop_path_rate", 0.0)),
            )
            self.is_biomedclip = False
        elif model_name.lower() in [
            "vit_large_imagenet",
            "vit_large_imagenet_frozen",
            "vit_large_imagenet_partial",
        ]:
            default_mode = "partial_ft" if "partial" in model_name.lower() else "linear_probe"
            self.backbone = ViTLargeImageNetClassifier(
                num_classes=num_classes,
                pretrained=pretrained,
                dropout=dropout,
                freeze_mode=extra_cfg.get("freeze_mode", default_mode),
                unfreeze_last_n_blocks=int(extra_cfg.get("unfreeze_last_n_blocks", 4)),
            )
            self.is_biomedclip = False
        elif model_name.lower() in [
            "biomedclip_cbam_fusion",
            "cbam_biomedclip",
            "biomedclip_fusion",
        ]:
            self.backbone = BiomedCLIPCBAMFusionClassifier(
                num_classes=num_classes,
                pretrained=pretrained,
                dropout=dropout,
            )
            self.is_biomedclip = True
        elif model_name.lower() in ["biomedclip", "biomed_clip", "microsoft/biomedclip"]:
            self.backbone = BiomedCLIPClassifier(
                num_classes=num_classes,
                pretrained=pretrained,
                dropout=dropout,
            )
            self.is_biomedclip = True
        else:
            self.backbone = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=num_classes,
                drop_rate=dropout,
            )
            self.is_biomedclip = False

    @staticmethod
    def _parse_refinement_config(
        model_name: str,
        refinement_cfg: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Parse refinement configuration from dict or composite model name."""
        name_lower = model_name.lower().strip()

        # 1. Explicit refinement config dict provided
        if refinement_cfg is not None and isinstance(refinement_cfg, dict):
            enabled = refinement_cfg.get("enabled", True)
            ref_type = str(refinement_cfg.get("type", "none")).lower().strip()
            if enabled and ref_type not in ["none", "identity", "baseline"]:
                base_name = refinement_cfg.get(
                    "backbone",
                    name_lower.split("_mfg")[0].split("_ca")[0].split("_dcn")[0]
                )
                return {
                    "backbone_name": base_name if base_name else "convnext_small",
                    "type": ref_type,
                    "stage": refinement_cfg.get("stage", "stage4"),
                    "reduction": refinement_cfg.get("reduction", None),
                    "meso_dilation": refinement_cfg.get("meso_dilation", None),
                }

        # 2. Refinement encoded in convenience model_name string
        name_mapping = {
            "convnext_small_ca": {"backbone_name": "convnext_small", "type": "ca", "stage": "stage4"},
            "convnext_small_dcnv2": {"backbone_name": "convnext_small", "type": "dcnv2", "stage": "stage4"},
            "convnext_small_dcn": {"backbone_name": "convnext_small", "type": "dcnv2", "stage": "stage4"},
            "convnext_small_mfg_stage4": {"backbone_name": "convnext_small", "type": "mfg", "stage": "stage4"},
            "convnext_small_mfg_stage3": {"backbone_name": "convnext_small", "type": "mfg", "stage": "stage3"},
            "convnext_small_mfg": {"backbone_name": "convnext_small", "type": "mfg", "stage": "stage4"},
        }
        if name_lower in name_mapping:
            return name_mapping[name_lower]

        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass delivering logits tensor of shape (batch_size, num_classes)."""
        return self.backbone(x)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial feature map before pooling for Grad-CAM."""
        if hasattr(self.backbone, "forward_features"):
            return self.backbone.forward_features(x)
        elif hasattr(self.backbone, "get_features"):
            return self.backbone.get_features(x)
        return self.backbone(x)


def build_model(config: Dict[str, Any]) -> nn.Module:
    """Build model instance from configuration dictionary."""
    model_cfg = config["model"]
    num_classes = config["data"]["num_classes"]
    extra = dict(model_cfg)
    if "img_size" not in extra:
        extra["img_size"] = config.get("data", {}).get("image_size", 224)

    return FundusClassifier(
        model_name=model_cfg.get("name", "efficientnet_b0"),
        num_classes=num_classes,
        pretrained=model_cfg.get("pretrained", True),
        dropout=float(model_cfg.get("dropout", 0.2)),
        refinement_cfg=model_cfg.get("refinement", None),
        extra_cfg=extra,
    )
