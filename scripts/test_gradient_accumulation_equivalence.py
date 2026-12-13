"""
Script: test_gradient_accumulation_equivalence.py
Milestone: V9.2.2 Gradient Accumulation Equivalence Test

Deterministically verifies the numerical relationship between:
  - Path A: Full batch of 4 samples (B=4, pure FP32, single forward-backward)
  - Path B: Gradient accumulation of 2 microbatches of 2 samples (B=2, accum=2, pure FP32)

Also tests the incomplete final accumulation window edge case:
  - Training dataset: N = 2,622 images -> 1,311 microbatches of size 2.
  - 1,311 microbatches % 2 = 1 final partial microbatch.
  - Verifies dynamic loss scaling (w_actual) ensures proper gradient magnitude for partial windows.
"""

import torch
import torch.nn as nn
import timm
import numpy as np

def run_equivalence_test():
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("=" * 70)
    print("GRADIENT ACCUMULATION NUMERICAL EQUIVALENCE TEST")
    print(f"Device: {device} | PyTorch: {torch.__version__}")
    print("=" * 70)
    
    # Instantiate identical models
    model_a = timm.create_model("convnext_small", pretrained=False, num_classes=10, drop_path_rate=0.0).to(device)
    model_b = timm.create_model("convnext_small", pretrained=False, num_classes=10, drop_path_rate=0.0).to(device)
    
    # Ensure exact identical initial weights
    model_b.load_state_dict(model_a.state_dict())
    
    # Set to eval mode or keep BatchNorm in eval mode so running statistics 
    # don't differ due to batch statistics between batch 4 and batch 2
    model_a.eval()
    model_b.eval()
    
    criterion = nn.CrossEntropyLoss(reduction="mean")
    
    # 4 fixed samples
    torch.manual_seed(1337)
    X = torch.randn(4, 3, 384, 384, device=device, dtype=torch.float32)
    Y = torch.tensor([1, 4, 3, 8], device=device, dtype=torch.long)
    
    # -------------------------------------------------------------
    # PATH A: Full Batch Size 4
    # -------------------------------------------------------------
    model_a.zero_grad(set_to_none=True)
    out_a = model_a(X)
    loss_a = criterion(out_a, Y)
    loss_a.backward()
    
    grads_a = {}
    for name, param in model_a.named_parameters():
        if param.requires_grad and param.grad is not None:
            grads_a[name] = param.grad.detach().clone()
            
    # -------------------------------------------------------------
    # PATH B: Accumulated Microbatches (2 batches of 2)
    # -------------------------------------------------------------
    model_b.zero_grad(set_to_none=True)
    accum_steps = 2
    
    # Microbatch 1: samples 0 and 1
    out_b1 = model_b(X[0:2])
    loss_b1 = criterion(out_b1, Y[0:2]) / accum_steps
    loss_b1.backward()
    
    # Microbatch 2: samples 2 and 3 (without zero_grad!)
    out_b2 = model_b(X[2:4])
    loss_b2 = criterion(out_b2, Y[2:4]) / accum_steps
    loss_b2.backward()
    
    grads_b = {}
    for name, param in model_b.named_parameters():
        if param.requires_grad and param.grad is not None:
            grads_b[name] = param.grad.detach().clone()
            
    # -------------------------------------------------------------
    # Metric Analysis: Compare grads_a vs grads_b
    # -------------------------------------------------------------
    max_abs_diff = 0.0
    max_rel_diff = 0.0
    total_elements = 0
    cosine_sims = []
    
    param_reports = []
    
    for name in grads_a:
        ga = grads_a[name]
        gb = grads_b[name]
        
        abs_diff = (ga - gb).abs()
        max_abs = abs_diff.max().item()
        
        rel_diff = abs_diff / (ga.abs() + 1e-7)
        max_rel = rel_diff.max().item()
        
        if max_abs > max_abs_diff:
            max_abs_diff = max_abs
        if max_rel > max_rel_diff:
            max_rel_diff = max_rel
            
        total_elements += ga.numel()
        
        # Cosine similarity
        cos_sim = torch.cosine_similarity(ga.view(-1), gb.view(-1), dim=0).item()
        cosine_sims.append(cos_sim)
        
        param_reports.append((name, max_abs, max_rel, cos_sim))
        
    mean_cos_sim = np.mean(cosine_sims)
    min_cos_sim = np.min(cosine_sims)
    
    print("\n--- RESULTS: BATCH 4 vs ACCUMULATED (2 x 2) ---")
    print(f"Total Tensors Compared: {len(grads_a)}")
    print(f"Total Gradient Elements: {total_elements:,}")
    print(f"Loss A (Batch 4):       {loss_a.item():.6f}")
    print(f"Loss B (Sum of Halves): {(loss_b1.item() + loss_b2.item()) * accum_steps / accum_steps:.6f}")
    print(f"Max Absolute Gradient Difference: {max_abs_diff:.6e}")
    print(f"Max Relative Gradient Difference: {max_rel_diff:.6e}")
    print(f"Mean Gradient Cosine Similarity:  {mean_cos_sim:.8f}")
    print(f"Min Gradient Cosine Similarity:   {min_cos_sim:.8f}")
    
    # -------------------------------------------------------------
    # PART 2: Edge Case Test - Incomplete Final Microbatch
    # -------------------------------------------------------------
    print("\n--- TESTING INCOMPLETE FINAL ACCUMULATION WINDOW ---")
    # In an epoch with 1,311 microbatches of size 2, the final window has only 1 microbatch.
    # Proper scaling: loss should be divided by actual_microbatches (1.0), NOT static accum_steps (2.0).
    X_single = X[0:2]
    Y_single = Y[0:2]
    
    # Correct handling
    model_b.zero_grad(set_to_none=True)
    loss_single_correct = criterion(model_b(X_single), Y_single) / 1.0
    loss_single_correct.backward()
    grad_norm_correct = torch.nn.utils.clip_grad_norm_(model_b.parameters(), 1000.0).item()
    
    # Flawed handling (dividing single batch by 2.0)
    model_b.zero_grad(set_to_none=True)
    loss_single_flawed = criterion(model_b(X_single), Y_single) / 2.0
    loss_single_flawed.backward()
    grad_norm_flawed = torch.nn.utils.clip_grad_norm_(model_b.parameters(), 1000.0).item()
    
    print(f"Single-batch true gradient norm:        {grad_norm_correct:.6f}")
    print(f"Static /2 flawed gradient norm:         {grad_norm_flawed:.6f} (attenuated by exactly 50%!)")
    print("Conclusion: Dynamic scaling by actual window size (w_actual) is mandatory for epoch integrity.")
    
    # Verdict
    tolerance = 1e-5
    is_equivalent = (max_abs_diff < tolerance)
    print(f"\nVerification Verdict (tolerance={tolerance}): {'VERIFIED NUMERICALLY EQUIVALENT' if is_equivalent else 'DISCREPANCY DETECTED'}")
    
    return {
        "max_abs_diff": max_abs_diff,
        "max_rel_diff": max_rel_diff,
        "mean_cos_sim": mean_cos_sim,
        "min_cos_sim": min_cos_sim,
        "is_equivalent": is_equivalent
    }

if __name__ == "__main__":
    run_equivalence_test()
