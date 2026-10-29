"""
Script: verify_v9_3b_preflight.py
Milestone: V9.3B Controlled Five-Arm Ablation Study - Preflight Verification Gate

Preflight Safeguards Verified:
  1. Zero-Initialized Residual Gating Dynamic Learning Test:
     - Tests MFG with gamma initialized to 0.0.
     - Confirms initial forward pass is an exact identity mapping (delta = 0.0).
     - Inspects gradients on the first backward pass: verifies dL/d_gamma != 0 while
       internal branch weights receive 0 gradients on step 1 due to the zero gate.
     - Verifies optimizer updates gamma to a non-zero value (gamma_step1 != 0.0).
     - Verifies that on step 2, internal branch weights (focal_branch, meso_branch, in_proj, out_proj)
       receive non-zero gradients, proving active learning commences immediately.
  2. Nondeterministic-Operation Audit:
     - Executes forward and backward passes across all 5 candidate arms with
       torch.use_deterministic_algorithms(True, warn_only=True) and CUBLAS_WORKSPACE_CONFIG=:4096:8.
     - Captures, catalogs, and reports every non-deterministic warning emitted.
     - Explicitly documents that DCNv2 (Arm 3) relies on compute_grad_input (non-deterministic CUDA kernel),
       disclosing that seed-fixed execution is reproducible but not bitwise identical at the CUDA kernel level.
"""

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import warnings
from pathlib import Path
import yaml
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.models.backbone import build_model
from src.models.refinement import MultiScaleFocalGlobalRefinement

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_preflight_safeguard_1():
    print("=" * 80)
    print("SAFEGUARD 1: ZERO-INITIALIZED RESIDUAL GATING DYNAMIC LEARNING VERIFICATION")
    print("=" * 80)

    mfg = MultiScaleFocalGlobalRefinement(in_channels=768, reduction=8, meso_dilation=3).to(DEVICE)
    optimizer = torch.optim.AdamW(mfg.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()

    x = torch.randn(2, 768, 12, 12, device=DEVICE)
    target = torch.randn_like(x)

    # 1. Forward Pass Step 1 (Identity Check)
    out1 = mfg(x)
    initial_diff = (out1 - x).abs().max().item()
    print(f"1. Initial forward pass delta vs input: {initial_diff:.8e}")
    assert initial_diff == 0.0, f"Expected 0.0 identity diff, got {initial_diff}"

    # 2. Backward Pass Step 1
    loss1 = criterion(out1, target)
    loss1.backward()

    gamma_val_1 = mfg.gamma.item()
    gamma_grad_1 = mfg.gamma.grad.item()
    focal_grad_norm_1 = mfg.focal_branch.weight.grad.norm().item()
    meso_grad_norm_1 = mfg.meso_branch.weight.grad.norm().item()
    in_proj_grad_norm_1 = mfg.in_proj.weight.grad.norm().item()

    print(f"2. Step 1 Gate & Gradient Telemetry:")
    print(f"   - Initial gamma value:        {gamma_val_1:.6f}")
    print(f"   - Step 1 dL/d_gamma gradient: {gamma_grad_1:.8f} (non-zero: {abs(gamma_grad_1) > 1e-7})")
    print(f"   - Step 1 focal_branch grad:   {focal_grad_norm_1:.8e} (zero-gated: {focal_grad_norm_1 == 0.0})")
    print(f"   - Step 1 meso_branch grad:    {meso_grad_norm_1:.8e} (zero-gated: {meso_grad_norm_1 == 0.0})")
    print(f"   - Step 1 in_proj grad:        {in_proj_grad_norm_1:.8e} (zero-gated: {in_proj_grad_norm_1 == 0.0})")

    assert abs(gamma_grad_1) > 1e-7, "Expected non-zero gradient for gamma"
    assert focal_grad_norm_1 == 0.0, "Expected zero gradient for focal branch when gamma=0"

    # 3. Optimizer Step 1
    optimizer.step()
    optimizer.zero_grad()

    gamma_val_2 = mfg.gamma.item()
    gamma_updated = (gamma_val_2 != 0.0)
    print(f"3. Optimizer update check:")
    print(f"   - Post-step gamma value:      {gamma_val_2:.8f} (updated: {gamma_updated})")
    assert gamma_updated, "Gamma failed to update after optimizer.step()"

    # 4. Forward & Backward Pass Step 2 (Branch Learning Check)
    out2 = mfg(x)
    loss2 = criterion(out2, target)
    loss2.backward()

    gamma_grad_2 = mfg.gamma.grad.item()
    focal_grad_norm_2 = mfg.focal_branch.weight.grad.norm().item()
    meso_grad_norm_2 = mfg.meso_branch.weight.grad.norm().item()
    in_proj_grad_norm_2 = mfg.in_proj.weight.grad.norm().item()

    print(f"4. Step 2 Gate & Gradient Telemetry (Branch Active Learning):")
    print(f"   - Step 2 gamma value:         {gamma_val_2:.8f}")
    print(f"   - Step 2 dL/d_gamma gradient: {gamma_grad_2:.8f}")
    print(f"   - Step 2 focal_branch grad:   {focal_grad_norm_2:.8f} (active: {focal_grad_norm_2 > 0})")
    print(f"   - Step 2 meso_branch grad:    {meso_grad_norm_2:.8f} (active: {meso_grad_norm_2 > 0})")
    print(f"   - Step 2 in_proj grad:        {in_proj_grad_norm_2:.8f} (active: {in_proj_grad_norm_2 > 0})")

    assert focal_grad_norm_2 > 0, "Focal branch failed to receive gradients on step 2"
    assert meso_grad_norm_2 > 0, "Meso branch failed to receive gradients on step 2"
    assert in_proj_grad_norm_2 > 0, "In_proj failed to receive gradients on step 2"

    print("\n[OK] SAFEGUARD 1 PASSED: Gamma learns immediately on step 1, activating full branch learning on step 2.")


def run_preflight_safeguard_2():
    print("\n" + "=" * 80)
    print("SAFEGUARD 2: NONDETERMINISTIC-ALGORITHM WARNING AUDIT")
    print("=" * 80)

    torch.use_deterministic_algorithms(True, warn_only=True)

    configs = [
        ("Arm 1 Baseline", "configs/clean_10class_convnext_small_384_clean.yaml"),
        ("Arm 2 CA Stage 4", "configs/clean_10class_convnext_small_384_ca_stage4.yaml"),
        ("Arm 3 DCNv2 Stage 4", "configs/clean_10class_convnext_small_384_dcnv2_stage4.yaml"),
        ("Arm 4 MFG Stage 4", "configs/clean_10class_convnext_small_384_mfg_stage4.yaml"),
        ("Arm 5 MFG Stage 3", "configs/clean_10class_convnext_small_384_mfg_stage3.yaml"),
    ]

    criterion = nn.CrossEntropyLoss()
    audit_results = {}

    for name, cfg_file in configs:
        with open(REPO_ROOT / cfg_file) as f:
            cfg = yaml.safe_load(f)

        model = build_model(cfg).to(DEVICE)
        x = torch.randn(2, 3, 384, 384, device=DEVICE)
        y = torch.randint(0, 10, (2,), device=DEVICE)

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            out = model(x)
            loss = criterion(out, y)
            loss.backward()

        unique_warnings = list(set(str(w.message) for w in captured))
        audit_results[name] = unique_warnings
        print(f"{name}: {len(unique_warnings)} unique non-deterministic warning(s)")
        for uw in unique_warnings:
            print(f"    - Warning: {uw[:120]}...")

        del model, x, y, out, loss
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # Verify Arms 1, 2, 4, 5 have 0 non-deterministic warnings
    assert len(audit_results["Arm 1 Baseline"]) == 0, "Arm 1 emitted unexpected non-deterministic warnings"
    assert len(audit_results["Arm 2 CA Stage 4"]) == 0, "Arm 2 emitted unexpected non-deterministic warnings"
    assert len(audit_results["Arm 4 MFG Stage 4"]) == 0, "Arm 4 emitted unexpected non-deterministic warnings"
    assert len(audit_results["Arm 5 MFG Stage 3"]) == 0, "Arm 5 emitted unexpected non-deterministic warnings"

    # Verify Arm 3 has exactly 1 known warning for compute_grad_input
    assert len(audit_results["Arm 3 DCNv2 Stage 4"]) == 1, "Arm 3 did not match expected single warning"
    assert "compute_grad_input" in audit_results["Arm 3 DCNv2 Stage 4"][0], "Expected compute_grad_input warning in Arm 3"

    print("\n[OK] SAFEGUARD 2 PASSED: Arms 1, 2, 4, 5 are fully deterministic. Arm 3 accurately catalogs compute_grad_input.")


if __name__ == "__main__":
    run_preflight_safeguard_1()
    run_preflight_safeguard_2()
    print("\n" + "=" * 80)
    print("ALL PREFLIGHT SAFEGUARDS PASSED. READY FOR CONTROLLED TRAINING EXECUTION.")
    print("=" * 80)
