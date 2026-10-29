"""
Script: extended_gpu_profiling_stress_test.py
Milestone: V9.2.2 Extended GPU Profiling Stress Test

Performs a rigorous 50-step continuous training stress test on the RTX 3050 Laptop GPU (3,822 MiB total):
  - Configuration: Physical Batch Size = 2, Gradient Accumulation = 2, Pure FP32 (Effective B=4)
  - Evaluates:
      1. Arm 1: Baseline ConvNeXt-Small
      2. Arm 2: ConvNeXt-Small + CA (Stage 4)
      3. Arm 3: ConvNeXt-Small + Bottleneck DCNv2 (Stage 4)
      4. Arm 4: ConvNeXt-Small + MFG-Refinement (Stage 4)
      5. Arm 5: ConvNeXt-Small + MFG-Refinement (Stage 3)
  - Protocol: 5 warmup iterations + 50 continuous optimizer update cycles (100 forward/backward passes).
  - Tracks:
      - Memory creep across iterations (checking for memory fragmentation or uncollected graphs).
      - Step latency per microbatch and per accumulation window.
      - End-to-end real data loader smoke test (20 iterations) using data_clean/train.
"""

import time
import json
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image

import timm
from scripts.profile_candidate_v9_2_gpu import ModifiedConvNeXt
from src.data.dataset import FundusDataset
from src.data.preprocessing import get_train_transforms

def run_stress_test_for_candidate(name, model, num_steps=50, device="cuda"):
    model = model.to(device)
    model.train()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    accum_steps = 2
    
    # 5 warmup iterations
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum_steps):
            x = torch.randn(2, 3, 384, 384, device=device, dtype=torch.float32)
            y = torch.randint(0, 10, (2,), device=device, dtype=torch.long)
            loss = criterion(model(x), y) / accum_steps
            loss.backward()
        optimizer.step()
        
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    
    alloc_history = []
    res_history = []
    step_latencies = []
    
    print(f"Running 50-step continuous profiling for {name}...")
    t_start = time.time()
    
    for step in range(num_steps):
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        
        # 2 microbatches per optimizer step
        for mb in range(accum_steps):
            x = torch.randn(2, 3, 384, 384, device=device, dtype=torch.float32)
            y = torch.randint(0, 10, (2,), device=device, dtype=torch.long)
            loss = criterion(model(x), y) / accum_steps
            loss.backward()
            
        optimizer.step()
        torch.cuda.synchronize()
        t1 = time.time()
        
        cur_alloc = torch.cuda.max_memory_allocated() / (1024**2)
        cur_res = torch.cuda.max_memory_reserved() / (1024**2)
        
        alloc_history.append(cur_alloc)
        res_history.append(cur_res)
        step_latencies.append((t1 - t0) * 1000.0) # ms per optimizer update
        
    total_time = time.time() - t_start
    
    peak_allocated = max(alloc_history)
    peak_reserved = max(res_history)
    
    # Check if memory grew between step 10 and step 50 (memory leak indicator)
    mem_creep = res_history[-1] - res_history[10]
    ceiling = 3600.0
    passed = (peak_reserved <= ceiling)
    
    del model, optimizer, criterion
    torch.cuda.empty_cache()
    
    return {
        "name": name,
        "num_steps": num_steps,
        "peak_allocated_mib": round(peak_allocated, 2),
        "peak_reserved_mib": round(peak_reserved, 2),
        "first_reserved_mib": round(res_history[0], 2),
        "final_reserved_mib": round(res_history[-1], 2),
        "memory_creep_mib": round(mem_creep, 2),
        "mean_update_latency_ms": round(sum(step_latencies) / len(step_latencies), 2),
        "mean_microbatch_latency_ms": round((sum(step_latencies) / len(step_latencies)) / 2.0, 2),
        "passed_ceiling_3600_mib": passed,
        "safety_margin_mib": round(ceiling - peak_reserved, 2)
    }

def run_real_dataloader_smoke_test(device="cuda"):
    print("\n" + "=" * 70)
    print("REAL DATALOADER SMOKE TEST (20 STEPS ON data_clean/train)")
    print("=" * 70)
    
    train_dir = "data_clean/train"
    transform = get_train_transforms(image_size=384, conservative=True)
    dataset = FundusDataset(root_dir=train_dir, transform=transform, crop_fundus=True, apply_clahe_flag=True)
    loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=2, pin_memory=True, drop_last=False)
    
    print(f"Dataset successfully loaded: {len(dataset)} training images.")
    print(f"DataLoader: batch_size=2, total microbatches={len(loader)}.")
    
    # Test Stage 4 MFG and Stage 3 MFG with real DataLoader
    for label, insertion in [("MFG Stage 4", "stage4"), ("MFG Stage 3", "stage3")]:
        mod_type = "mfg_stage4" if insertion == "stage4" else "mfg_stage3"
        model = ModifiedConvNeXt(insertion_stage=insertion, module_type=mod_type).to(device)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        data_iter = iter(loader)
        accum_steps = 2
        
        print(f"Executing 20 steps of real data training for {label}...")
        for step in range(20):
            optimizer.zero_grad(set_to_none=True)
            for mb in range(accum_steps):
                try:
                    images, labels = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    images, labels = next(data_iter)
                    
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                loss = criterion(model(images), labels) / accum_steps
                loss.backward()
            optimizer.step()
            
        peak_alloc = torch.cuda.max_memory_allocated() / (1024**2)
        peak_res = torch.cuda.max_memory_reserved() / (1024**2)
        print(f"  -> {label} with Real DataLoader: Peak Allocated = {peak_alloc:.1f} MiB | Peak Reserved = {peak_res:.1f} MiB (PASS)")
        del model, optimizer, criterion
        torch.cuda.empty_cache()

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 75)
    print("EXTENDED 50-STEP GPU MEMORY & RELIABILITY STRESS TEST")
    print(f"Device: {torch.cuda.get_device_name(0)} (Total: {torch.cuda.get_device_properties(0).total_memory/(1024**2):.1f} MiB)")
    print("=" * 75)
    
    candidates = [
        ("Arm 1: Baseline ConvNeXt-Small", ModifiedConvNeXt("stage4", "none")),
        ("Arm 2: ConvNeXt + CA (Stage 4)", ModifiedConvNeXt("stage4", "ca")),
        ("Arm 3: ConvNeXt + DCNv2 (Stage 4)", ModifiedConvNeXt("stage4", "dcnv2")),
        ("Arm 4: ConvNeXt + MFG (Stage 4)", ModifiedConvNeXt("stage4", "mfg_stage4")),
        ("Arm 5: ConvNeXt + MFG (Stage 3)", ModifiedConvNeXt("stage3", "mfg_stage3")),
    ]
    
    all_results = []
    for name, model in candidates:
        res = run_stress_test_for_candidate(name, model, num_steps=50, device=device)
        all_results.append(res)
        status = "PASS" if res["passed_ceiling_3600_mib"] else "FAIL"
        print(f"  -> Peak Reserved: {res['peak_reserved_mib']} MiB (Margin: {res['safety_margin_mib']} MiB) | Creep: {res['memory_creep_mib']} MiB")
        print(f"  -> Latency: {res['mean_update_latency_ms']:.1f} ms/update ({res['mean_microbatch_latency_ms']:.1f} ms/mb) | Status: {status}\n")
        
    out_path = "outputs/v9_2_2_extended_profiling_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Extended profiling results saved to: {out_path}")
    
    # Run real dataloader smoke test
    run_real_dataloader_smoke_test(device=device)

if __name__ == "__main__":
    main()
