"""Refinement modules and architectures for fundus eye disease classification (Milestone V9.3A).

This module implements the candidate feature refinement architectures audited and verified
in Milestones V9.2.1 and V9.2.2:
  1. Coordinate Attention (CA) - Hou et al., CVPR 2021
  2. Bottleneck Modulated Deformable Convolution v2 (DCNv2) - Zhu et al., CVPR 2019
  3. Multi-Scale Focal-Global Feature Refinement (MFG-Refinement) - Candidate C
  4. RefinedConvNeXt - Modular ConvNeXt wrapper with zero-initialized residual gating
"""

from typing import Dict, Any, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d
import timm


class CoordinateAttention(nn.Module):
    """Coordinate Attention for Efficient Mobile Network Design (Hou et al., CVPR 2021).

    Captures direction-aware and position-sensitive information via 1D horizontal and
    vertical adaptive pooling, preserving precise positional features with zero-initialized
    residual scaling.
    """

    def __init__(self, in_channels: int = 768, reduction: int = 16):
        super().__init__()
        self.in_channels = in_channels
        mid_channels = max(16, in_channels // reduction)

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.GELU()

        self.conv_h = nn.Conv2d(mid_channels, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_w = nn.Conv2d(mid_channels, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        b, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))

        x_h_mid, x_w_mid = torch.split(y, [h, w], dim=2)
        x_w_mid = x_w_mid.permute(0, 1, 3, 2)

        a_h = torch.sigmoid(self.conv_h(x_h_mid))
        a_w = torch.sigmoid(self.conv_w(x_w_mid))

        out = identity * a_h * a_w
        return identity + self.gamma * (out - identity)


class BottleneckDeformableConvBlock(nn.Module):
    """Bottleneck Modulated Deformable Convolution v2 Block (Zhu et al., CVPR 2019).

    Uses a bottleneck ratio to bound parameter overhead and activation memory.
    Predicts 2D spatial sampling offsets and modulation masks via mid-channel features,
    applying torchvision.ops.deform_conv2d with zero-initialized residual expansion.
    """

    def __init__(
        self,
        in_channels: int = 768,
        reduction: int = 8,
        kernel_size: int = 3,
        padding: int = 1,
    ):
        super().__init__()
        self.in_channels = in_channels
        mid_channels = in_channels // reduction
        self.mid_channels = mid_channels
        self.kernel_size = kernel_size
        self.padding = padding

        # 1. Bottleneck input projection
        self.in_proj = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn_in = nn.BatchNorm2d(mid_channels)
        self.act = nn.GELU()

        # 2. Offset and modulation mask generator for DCNv2
        # For 3x3 kernel: 18 offset channels + 9 mask channels = 27 channels
        self.offset_mask_conv = nn.Conv2d(
            mid_channels,
            3 * kernel_size * kernel_size,
            kernel_size=kernel_size,
            padding=padding,
            bias=True,
        )
        nn.init.zeros_(self.offset_mask_conv.weight)
        nn.init.zeros_(self.offset_mask_conv.bias)

        # 3. Deformable convolution weights and bias on mid_channels
        self.weight = nn.Parameter(torch.empty(mid_channels, mid_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.empty(mid_channels))
        nn.init.kaiming_uniform_(self.weight, a=1)
        nn.init.zeros_(self.bias)
        self.bn_dcn = nn.BatchNorm2d(mid_channels)

        # 4. Output expansion projection
        self.out_proj = nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False)
        self.bn_out = nn.BatchNorm2d(in_channels)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        b, c, h, w = x.shape

        z = self.act(self.bn_in(self.in_proj(x)))

        # Predict offsets and masks
        out = self.offset_mask_conv(z)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        mask = torch.sigmoid(mask)

        deformed = deform_conv2d(
            z,
            offset,
            self.weight,
            self.bias,
            stride=(1, 1),
            padding=(self.padding, self.padding),
            dilation=(1, 1),
            mask=mask,
        )
        deformed = self.act(self.bn_dcn(deformed))

        out = self.bn_out(self.out_proj(deformed))
        return identity + self.gamma * out


class MultiScaleFocalGlobalRefinement(nn.Module):
    """Multi-Scale Focal-Global Feature Refinement (MFG-Refinement).

    Routes feature representations across 3 physiologically calibrated spatial scales:
      1. Focal branch (DWConv 3x3, d=1): local micro-lesion and punctate signatures
      2. Meso branch (DWConv 3x3, d=meso_dilation): optic cup/disc rim and macular margins
      3. Global branch (Axial horizontal + vertical strip pooling): broad retinal disruptions
    Dynamic scale selection gating predicts image-dependent softmax routing weights.
    Zero-initialized residual scalar gamma preserves identity pass-through at initialization.
    """

    def __init__(
        self,
        in_channels: int,
        reduction: int = 8,
        meso_dilation: int = 3,
    ):
        super().__init__()
        self.in_channels = in_channels
        mid_channels = in_channels // reduction
        self.mid_channels = mid_channels
        self.meso_dilation = meso_dilation

        # 1. Bottleneck input projection
        self.in_proj = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn_in = nn.BatchNorm2d(mid_channels)
        self.act = nn.GELU()

        # 2. Parallel Multi-Scale Branches
        # Focal branch: 3x3 depthwise, dilation=1
        self.focal_branch = nn.Conv2d(
            mid_channels,
            mid_channels,
            kernel_size=3,
            padding=1,
            dilation=1,
            groups=mid_channels,
            bias=False,
        )
        self.bn_focal = nn.BatchNorm2d(mid_channels)

        # Meso branch: 3x3 depthwise, dilation=meso_dilation
        self.meso_branch = nn.Conv2d(
            mid_channels,
            mid_channels,
            kernel_size=3,
            padding=meso_dilation,
            dilation=meso_dilation,
            groups=mid_channels,
            bias=False,
        )
        self.bn_meso = nn.BatchNorm2d(mid_channels)

        # Global context branch: axial strip pooling + 1x1 conv
        self.global_proj = nn.Conv2d(mid_channels, mid_channels, kernel_size=1, bias=False)
        self.bn_global = nn.BatchNorm2d(mid_channels)

        # 3. Dynamic Scale Selection Gating (learned softmax routing weights)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid_channels, max(8, mid_channels // 4), kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(max(8, mid_channels // 4), 3, kernel_size=1, bias=True),
        )

        # 4. Output expansion projection
        self.out_proj = nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False)
        self.bn_out = nn.BatchNorm2d(in_channels)

        # 5. Residual identity scaling factor gamma (initialized to 0.0)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        b, c, h, w = x.shape

        z = self.act(self.bn_in(self.in_proj(x)))

        f_focal = self.act(self.bn_focal(self.focal_branch(z)))
        f_meso = self.act(self.bn_meso(self.meso_branch(z)))

        pool_h = z.mean(dim=3, keepdim=True)
        pool_w = z.mean(dim=2, keepdim=True)
        f_global = self.act(self.bn_global(self.global_proj(pool_h + pool_w)))

        scale_logits = self.gate(z)
        scale_weights = F.softmax(scale_logits, dim=1)
        w_focal = scale_weights[:, 0:1, :, :]
        w_meso = scale_weights[:, 1:2, :, :]
        w_global = scale_weights[:, 2:3, :, :]

        f_routed = w_focal * f_focal + w_meso * f_meso + w_global * f_global
        out = self.bn_out(self.out_proj(f_routed))

        return identity + self.gamma * out


class RefinedConvNeXt(nn.Module):
    """Refined ConvNeXt classifier wrapping timm ConvNeXt-Small.

    Exposes the exact submodule hierarchy (stem, stages, norm_pre, head) to preserve
    direct checkpoint loading compatibility while supporting modular insertion of
    refinement modules at Stage 3 or Stage 4.
    """

    def __init__(
        self,
        backbone_name: str = "convnext_small",
        pretrained: bool = True,
        num_classes: int = 10,
        drop_rate: float = 0.3,
        refinement_type: str = "none",
        refinement_stage: str = "stage4",
        reduction: Optional[int] = None,
        meso_dilation: Optional[int] = None,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.refinement_type = str(refinement_type).lower().strip()
        self.refinement_stage = str(refinement_stage).lower().strip()

        # Build base timm ConvNeXt
        base = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )

        # Directly alias submodules to keep exact state_dict key matching with timm
        self.stem = base.stem
        self.stages = base.stages
        self.norm_pre = getattr(base, "norm_pre", nn.Identity())
        self.head = base.head

        # Determine stage channels
        stage_channels = {
            "stage1": 96,
            "stage2": 192,
            "stage3": 384,
            "stage4": 768,
        }
        in_channels = stage_channels.get(self.refinement_stage, 768)

        # Instantiate refinement module
        if self.refinement_type in ["none", "identity", "baseline"]:
            self.refinement_module = None
        elif self.refinement_type in ["ca", "coordinate_attention"]:
            r = reduction if reduction is not None else 16
            self.refinement_module = CoordinateAttention(in_channels=in_channels, reduction=r)
        elif self.refinement_type in ["dcnv2", "deformable_conv", "dcn"]:
            r = reduction if reduction is not None else 8
            self.refinement_module = BottleneckDeformableConvBlock(in_channels=in_channels, reduction=r)
        elif self.refinement_type in ["mfg", "mfg_refinement", "focal_global"]:
            if self.refinement_stage == "stage3":
                r = reduction if reduction is not None else 4
                md = meso_dilation if meso_dilation is not None else 2
            else:
                r = reduction if reduction is not None else 8
                md = meso_dilation if meso_dilation is not None else 3
            self.refinement_module = MultiScaleFocalGlobalRefinement(
                in_channels=in_channels,
                reduction=r,
                meso_dilation=md,
            )
        else:
            raise ValueError(
                f"Unknown refinement_type '{self.refinement_type}'. "
                f"Supported types: 'none', 'ca', 'dcnv2', 'mfg'"
            )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial feature map through stem, stages, and refinement."""
        x = self.stem(x)
        x = self.stages[0](x)
        x = self.stages[1](x)

        x = self.stages[2](x)
        if self.refinement_stage == "stage3" and self.refinement_module is not None:
            x = self.refinement_module(x)

        x = self.stages[3](x)
        if self.refinement_stage == "stage4" and self.refinement_module is not None:
            x = self.refinement_module(x)

        x = self.norm_pre(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass delivering classification logits of shape (B, num_classes)."""
        x = self.forward_features(x)
        x = self.head(x)
        return x

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial feature map before classification head for Grad-CAM."""
        return self.forward_features(x)
