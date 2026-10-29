"""
Script: profile_candidate_v9_2_gpu.py
Milestone: V9.2.1 Hardware Profiling Gate

Profiles the training-time GPU memory consumption and latency of:
  - Arm 1: ConvNeXt-Small Baseline (frozen baseline)
  - Arm 2: ConvNeXt-Small + Coordinate Attention (Candidate A, Stage 4)
  - Arm 3: ConvNeXt-Small + Bottleneck Deformable Conv v2 (DCNv2, Candidate B, Stage 4)
  - Arm 4a: ConvNeXt-Small + Multi-Scale Focal-Global Refinement (MFG, Stage 4, C=768, r=8)
  - Arm 4b: ConvNeXt-Small + Multi-Scale Focal-Global Refinement (MFG, Stage 3, C=384, r=4)

Configuration:
  - Hardware: NVIDIA GeForce RTX 3050 Laptop GPU (3,822 MiB total physical VRAM)
  - Hard Ceiling: Peak Reserved VRAM < 3,600 MiB (88% safety margin)
  - Input: Batch Size = 4, Resolution = 384x384, Pure FP32 (no AMP, matching baseline)
  - Criterion: nn.CrossEntropyLoss() (matching baseline)
  - Optimizer: torch.optim.AdamW(lr=5e-5, weight_decay=1e-4)
  - Protocol: 2 warmup iterations + 5 timed measurement iterations of full [Forward -> Loss -> Backward -> Step]
"""

import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d
import timm

# -------------------------------------------------------------
# Module Definitions
# -------------------------------------------------------------

class CoordinateAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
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

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        
        x_h_mid, x_w_mid = torch.split(y, [h, w], dim=2)
        x_w_mid = x_w_mid.permute(0, 1, 3, 2)
        
        a_h = torch.sigmoid(self.conv_h(x_h_mid))
        a_w = torch.sigmoid(self.conv_w(x_w_mid))
        
        out = identity * a_h * a_w
        return identity + self.gamma * (out - identity)


class BottleneckDeformableConvBlock(nn.Module):
    """
    Bottleneck Deformable Convolution v2 (DCNv2) Block.
    Paper: Zhu et al., CVPR 2019 (Deformable ConvNets v2).
    Operator: torchvision.ops.deform_conv2d
    """
    def __init__(self, in_channels, reduction=8, kernel_size=3, padding=1):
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
        
        # 2. Offset and mask generator for DCNv2
        # For 3x3 kernel: 18 offsets + 9 masks = 27 channels
        self.offset_mask_conv = nn.Conv2d(mid_channels, 3 * kernel_size * kernel_size, 
                                          kernel_size=kernel_size, padding=padding, bias=True)
        nn.init.zeros_(self.offset_mask_conv.weight)
        nn.init.zeros_(self.offset_mask_conv.bias)
        
        # 3. Deformable convolution weights on mid_channels
        self.weight = nn.Parameter(torch.empty(mid_channels, mid_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.empty(mid_channels))
        nn.init.kaiming_uniform_(self.weight, a=1)
        nn.init.zeros_(self.bias)
        self.bn_dcn = nn.BatchNorm2d(mid_channels)
        
        # 4. Output expansion projection
        self.out_proj = nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False)
        self.bn_out = nn.BatchNorm2d(in_channels)
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x):
        identity = x
        b, c, h, w = x.shape
        
        z = self.act(self.bn_in(self.in_proj(x)))
        
        # Predict offsets and masks
        out = self.offset_mask_conv(z)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        mask = torch.sigmoid(mask)
        
        deformed = deform_conv2d(z, offset, self.weight, self.bias, 
                                 stride=(1, 1), padding=(self.padding, self.padding), 
                                 dilation=(1, 1), mask=mask)
        deformed = self.act(self.bn_dcn(deformed))
        
        out = self.bn_out(self.out_proj(deformed))
        return identity + self.gamma * out


class MultiScaleFocalGlobalRefinement(nn.Module):
    """
    Multi-Scale Focal-Global Feature Refinement (MFG-Refinement) Module.
    Routes feature representations across 3 physiologically calibrated spatial scales:
      1. Focal branch (DWConv 3x3, d=1): local micro-lesion signatures
      2. Meso branch (DWConv 3x3, d=meso_dilation): structural rim/foveal margins
      3. Global branch (Axial horizontal + vertical strip pooling): wide retinal disruptions
    """
    def __init__(self, in_channels, reduction=8, meso_dilation=3):
        super().__init__()
        self.in_channels = in_channels
        mid_channels = in_channels // reduction
        self.mid_channels = mid_channels
        
        # 1. Bottleneck input projection
        self.in_proj = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn_in = nn.BatchNorm2d(mid_channels)
        self.act = nn.GELU()
        
        # 2. Parallel Multi-Scale Branches
        # Focal branch: 3x3 depthwise, d=1
        self.focal_branch = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, 
                                      dilation=1, groups=mid_channels, bias=False)
        self.bn_focal = nn.BatchNorm2d(mid_channels)
        
        # Meso branch: 3x3 depthwise, d=meso_dilation
        self.meso_branch = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=meso_dilation, 
                                     dilation=meso_dilation, groups=mid_channels, bias=False)
        self.bn_meso = nn.BatchNorm2d(mid_channels)
        
        # Global context branch: axial strip pooling + 1x1 conv
        self.global_proj = nn.Conv2d(mid_channels, mid_channels, kernel_size=1, bias=False)
        self.bn_global = nn.BatchNorm2d(mid_channels)
        
        # 3. Dynamic Scale Selection Gating (learned softmax routing weights)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid_channels, max(8, mid_channels // 4), kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(max(8, mid_channels // 4), 3, kernel_size=1, bias=True)
        )
        
        # 4. Output expansion projection
        self.out_proj = nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False)
        self.bn_out = nn.BatchNorm2d(in_channels)
        
        # 5. Residual identity scaling factor gamma (initialized to 0.0)
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x):
        identity = x
        b, c, h, w = x.shape
        
        z = self.act(self.bn_in(self.in_proj(x)))
        
        f_focal = self.act(self.bn_focal(self.focal_branch(z)))
        f_meso  = self.act(self.bn_meso(self.meso_branch(z)))
        
        pool_h = F.adaptive_avg_pool2d(z, (h, 1))
        pool_w = F.adaptive_avg_pool2d(z, (1, w))
        f_global = self.act(self.bn_global(self.global_proj(pool_h + pool_w)))
        
        scale_logits = self.gate(z)
        scale_weights = F.softmax(scale_logits, dim=1)
        w_focal = scale_weights[:, 0:1, :, :]
        w_meso  = scale_weights[:, 1:2, :, :]
        w_global= scale_weights[:, 2:3, :, :]
        
        f_routed = w_focal * f_focal + w_meso * f_meso + w_global * f_global
        out = self.bn_out(self.out_proj(f_routed))
        
        return identity + self.gamma * out


# -------------------------------------------------------------
# Model Wrapper Helpers for Insertion at Specific Stages
# -------------------------------------------------------------

class ModifiedConvNeXt(nn.Module):
    def __init__(self, insertion_stage="stage4", module_type="none", num_classes=10):
        super().__init__()
        self.backbone = timm.create_model("convnext_small", pretrained=True, num_classes=num_classes)
        self.insertion_stage = insertion_stage
        self.module_type = module_type
        
        if module_type == "none":
            self.refinement_module = None
        elif module_type == "ca":
            # Coordinate attention at stage 4
            self.refinement_module = CoordinateAttention(in_channels=768, reduction=16)
        elif module_type == "dcnv2":
            # Bottleneck DCNv2 at stage 4
            self.refinement_module = BottleneckDeformableConvBlock(in_channels=768, reduction=8)
        elif module_type == "mfg_stage4":
            # MFG-Refinement at stage 4 (C=768, r=8, meso dilation=3)
            self.refinement_module = MultiScaleFocalGlobalRefinement(in_channels=768, reduction=8, meso_dilation=3)
        elif module_type == "mfg_stage3":
            # MFG-Refinement at stage 3 (C=384, r=4, meso dilation=2)
            self.refinement_module = MultiScaleFocalGlobalRefinement(in_channels=384, reduction=4, meso_dilation=2)
        else:
            raise ValueError(f"Unknown module type: {module_type}")

    def forward(self, x):
        # ConvNeXt forward through stages:
        # stem
        x = self.backbone.stem(x)
        # stage 1 (96 ch, 96x96)
        x = self.backbone.stages[0](x)
        # stage 2 (192 ch, 48x48)
        x = self.backbone.stages[1](x)
        
        # stage 3 (384 ch, 24x24)
        x = self.backbone.stages[2](x)
        if self.insertion_stage == "stage3" and self.refinement_module is not None:
            x = self.refinement_module(x)
            
        # stage 4 (768 ch, 12x12)
        x = self.backbone.stages[3](x)
        if self.insertion_stage == "stage4" and self.refinement_module is not None:
            x = self.refinement_module(x)
            
        # head
        x = self.backbone.head(x)
        return x


# -------------------------------------------------------------
# Profiling Execution
# -------------------------------------------------------------

def profile_model_configuration(name, model, device="cuda"):
    model = model.to(device)
    model.train()
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Optimizer & loss matching baseline config
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    batch_size = 4
    image_size = 384
    
    # Synthetic tensors matching training input shape
    inputs = torch.randn(batch_size, 3, image_size, image_size, device=device, dtype=torch.float32)
    targets = torch.randint(0, 10, (batch_size,), device=device, dtype=torch.long)
    
    # Reset memory tracking
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    # 2 warmup iterations
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    
    # 5 measurement iterations
    latencies = []
    for _ in range(5):
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        latencies.append((time.time() - t0) * 1000.0) # in ms
        
    peak_allocated_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024.0 ** 2)
    mean_latency_ms = sum(latencies) / len(latencies)
    
    # Check against ceiling: 3600 MiB
    ceiling_mib = 3600.0
    passed_gate = (peak_reserved_mib <= ceiling_mib)
    
    # Clean up
    del model, optimizer, inputs, targets, outputs, loss
    torch.cuda.empty_cache()
    
    return {
        "name": name,
        "total_parameters": total_params,
        "total_parameters_M": round(total_params / 1e6, 4),
        "module_overhead_M": round((total_params - 50.223688e6) / 1e6, 4),
        "peak_allocated_mib": round(peak_allocated_mib, 2),
        "peak_reserved_mib": round(peak_reserved_mib, 2),
        "mean_step_latency_ms": round(mean_latency_ms, 2),
        "passed_ceiling_3600_mib": passed_gate,
        "margin_mib": round(ceiling_mib - peak_reserved_mib, 2)
    }

def run_hardware_profiling():
    print("=" * 75)
    print("MILESTONE V9.2.1: GPU HARDWARE PROFILING GATE (RTX 3050 LAPTOP GPU)")
    print("=" * 75)
    
    device_name = torch.cuda.get_device_name(0)
    total_gpu_mem_mib = torch.cuda.get_device_properties(0).total_memory / (1024**2)
    print(f"Active Device: {device_name}")
    print(f"Total Physical VRAM: {total_gpu_mem_mib:.2f} MiB")
    print(f"Predeclared Safety Ceiling: 3,600.00 MiB (< 88% capacity)")
    print(f"Configuration: Batch Size = 4, Resolution = 384x384, Precision = Pure FP32")
    print(f"Optimizer: AdamW (lr=5e-5, wd=1e-4), Loss = CrossEntropyLoss()\n")
    
    candidates = [
        ("Arm 1: Baseline ConvNeXt-Small", ModifiedConvNeXt("stage4", "none")),
        ("Arm 2: ConvNeXt-Small + CA (Stage 4)", ModifiedConvNeXt("stage4", "ca")),
        ("Arm 3: ConvNeXt-Small + DCNv2 (Stage 4)", ModifiedConvNeXt("stage4", "dcnv2")),
        ("Arm 4a: ConvNeXt-Small + MFG-Refinement (Stage 4)", ModifiedConvNeXt("stage4", "mfg_stage4")),
        ("Arm 4b: ConvNeXt-Small + MFG-Refinement (Stage 3)", ModifiedConvNeXt("stage3", "mfg_stage3")),
    ]
    
    results = []
    for label, model in candidates:
        print(f"Profiling {label}...")
        try:
            res = profile_model_configuration(label, model)
            results.append(res)
            status = "PASS" if res["passed_ceiling_3600_mib"] else "FAIL (EXCEEDS CEILING)"
            print(f"  -> Params: {res['total_parameters_M']}M (+{res['module_overhead_M']}M)")
            print(f"  -> Peak Allocated: {res['peak_allocated_mib']} MiB | Peak Reserved: {res['peak_reserved_mib']} MiB")
            print(f"  -> Latency: {res['mean_step_latency_ms']:.1f} ms/step | Safety Margin: {res['margin_mib']:.1f} MiB")
            print(f"  -> Hardware Gate Verdict: {status}\n")
        except torch.cuda.OutOfMemoryError as e:
            print(f"  -> CRITICAL OOM EXCEPTION: {e}\n")
            results.append({
                "name": label,
                "passed_ceiling_3600_mib": False,
                "error": "CUDA Out Of Memory"
            })
            
    # Save results to json
    out_path = "outputs/v9_2_hardware_profiling_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Profiling results successfully saved to: {out_path}")

if __name__ == "__main__":
    run_hardware_profiling()

