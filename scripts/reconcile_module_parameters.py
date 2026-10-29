"""
Script: reconcile_module_parameters.py
Milestone: V9.2.2 Exact Parameter Count Reconciliation

Audits and prints the exact parameter breakdown of:
  1. ConvNeXt-Small Baseline (frozen baseline backbone)
  2. Coordinate Attention (CA, Stage 4, C=768, r=16)
  3. Bottleneck Modulated DCNv2 (Stage 4, C=768, r=8, C_mid=96)
  4. Multi-Scale Focal-Global Refinement (Stage 4, C=768, r=8, C_mid=96)
  5. Multi-Scale Focal-Global Refinement (Stage 3, C=384, r=4, C_mid=96)

Resolves:
  - Exact breakdown of weights vs biases vs normalization layers.
  - The 2,305 parameter discrepancy in Stage 4 MFG.
  - The parameter count discrepancy in Coordinate Attention (0.048M estimate vs 0.112M actual).
"""

import torch
import torch.nn as nn
from scripts.profile_candidate_v9_2_gpu import (
    CoordinateAttention,
    BottleneckDeformableConvBlock,
    MultiScaleFocalGlobalRefinement,
    ModifiedConvNeXt
)
import timm

def audit_module_parameters(module_name, module):
    total_params = 0
    trainable_params = 0
    weight_params = 0
    bias_params = 0
    bn_params = 0
    
    print(f"\n{'='*70}")
    print(f"MODULE AUDIT: {module_name}")
    print(f"{'='*70}")
    print(f"{'Layer Name':<35} | {'Shape':<20} | {'Type':<10} | {'Count':<8}")
    print("-" * 75)
    
    for name, p in module.named_parameters():
        cnt = p.numel()
        total_params += cnt
        if p.requires_grad:
            trainable_params += cnt
            
        p_type = "Weight"
        if "bias" in name:
            bias_params += cnt
            p_type = "Bias"
        elif "bn" in name:
            bn_params += cnt
            p_type = "BN"
        elif "gamma" in name:
            p_type = "Scalar"
        else:
            weight_params += cnt
            
        print(f"{name:<35} | {str(list(p.shape)):<20} | {p_type:<10} | {cnt:<8,}")
        
    print("-" * 75)
    print(f"Total Parameters:      {total_params:,} ({total_params/1e6:.6f}M)")
    print(f"Trainable Parameters:  {trainable_params:,} ({trainable_params/1e6:.6f}M)")
    print(f"  - Conv/Linear Weights: {weight_params:,}")
    print(f"  - Biases:              {bias_params:,}")
    print(f"  - BatchNorm Params:    {bn_params:,}")
    return total_params

def main():
    print("RECONCILING EXACT INSTANTIATED MODULE PARAMETERS")
    
    # Baseline
    base_model = timm.create_model("convnext_small", pretrained=False, num_classes=10)
    base_p = sum(p.numel() for p in base_model.parameters())
    print(f"\nBaseline ConvNeXt-Small (num_classes=10): {base_p:,} ({base_p/1e6:.6f}M)")
    
    # 1. Coordinate Attention
    ca = CoordinateAttention(in_channels=768, reduction=16)
    ca_p = audit_module_parameters("Coordinate Attention (Stage 4, C=768, r=16)", ca)
    
    # 2. Bottleneck DCNv2
    dcn = BottleneckDeformableConvBlock(in_channels=768, reduction=8)
    dcn_p = audit_module_parameters("Bottleneck DCNv2 (Stage 4, C=768, r=8)", dcn)
    
    # 3. Stage 4 MFG
    mfg4 = MultiScaleFocalGlobalRefinement(in_channels=768, reduction=8, meso_dilation=3)
    mfg4_p = audit_module_parameters("MFG-Refinement (Stage 4, C=768, r=8)", mfg4)
    
    # 4. Stage 3 MFG
    mfg3 = MultiScaleFocalGlobalRefinement(in_channels=384, reduction=4, meso_dilation=2)
    mfg3_p = audit_module_parameters("MFG-Refinement (Stage 3, C=384, r=4)", mfg3)
    
    print("\n" + "=" * 70)
    print("SUMMARY COMPARISON ACROSS ALL CANDIDATE MODULES")
    print("=" * 70)
    print(f"{'Module Name':<38} | {'Module Params':<14} | {'Model Total':<14} | {'Added Overhead':<14}")
    print("-" * 85)
    for name, p_mod in [
        ("Arm 1: Baseline ConvNeXt-Small", 0),
        ("Arm 2: Coordinate Attention (Stage 4)", ca_p),
        ("Arm 3: Bottleneck DCNv2 (Stage 4)", dcn_p),
        ("Arm 4: MFG-Refinement (Stage 4)", mfg4_p),
        ("Arm 5: MFG-Refinement (Stage 3)", mfg3_p)
    ]:
        tot = base_p + p_mod
        print(f"{name:<38} | {p_mod:>10,} ({p_mod/1e6:>5.3f}M) | {tot:>10,} | +{p_mod/1e6:>5.3f}M")

if __name__ == "__main__":
    main()
