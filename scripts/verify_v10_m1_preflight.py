"""Project V10 — Milestone M1 Dataset & Real Training-Step GPU Memory Preflight Verification."""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
import yaml

from src.data.dataset import FundusDataset, create_dataloaders
from src.losses.focal_loss import get_loss_function
from src.models.backbone import build_model
from src.train import set_seed


def verify_dataset_and_quarantine(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Track all FundusDataset root paths instantiated
    instantiated_roots = []
    orig_init = FundusDataset.__init__

    def tracked_init(self, root_dir, *args, **kwargs):
        instantiated_roots.append(str(root_dir))
        return orig_init(self, root_dir, *args, **kwargs)

    FundusDataset.__init__ = tracked_init
    try:
        evaluate_test = bool(config.get("training", {}).get("evaluate_test", False))
        train_loader, val_loader, test_loader = create_dataloaders(config, load_test=evaluate_test)
    finally:
        FundusDataset.__init__ = orig_init

    assert not evaluate_test, "evaluate_test must be False!"
    assert test_loader is None, "test_loader must be None when evaluate_test is False!"
    assert all("test" not in r.lower() for r in instantiated_roots), (
        f"VIOLATION: test directory accessed during create_dataloaders: {instantiated_roots}"
    )

    train_ds = train_loader.dataset
    val_ds = val_loader.dataset

    assert train_ds.class_names == val_ds.class_names, "Class ordering mismatch between train and val!"
    assert train_ds.class_to_idx == val_ds.class_to_idx, "Class-to-idx mismatch between train and val!"
    assert len(train_ds.class_names) == 9, f"Expected 9 classes, got {len(train_ds.class_names)}"
    assert "Pterygium" not in train_ds.class_to_idx, "Pterygium found in class_to_idx!"

    train_pterygium = sum(1 for p, _ in train_ds.samples if "pterygium" in str(p).lower())
    val_pterygium = sum(1 for p, _ in val_ds.samples if "pterygium" in str(p).lower())
    assert train_pterygium == 0, f"Found {train_pterygium} Pterygium images in train_ds!"
    assert val_pterygium == 0, f"Found {val_pterygium} Pterygium images in val_ds!"

    train_counts = np.bincount(train_ds.labels, minlength=9)
    val_counts = np.bincount(val_ds.labels, minlength=9)

    assert int(train_counts.sum()) == 2612, f"Expected 2612 train images, got {int(train_counts.sum())}"
    assert int(val_counts.sum()) == 560, f"Expected 560 val images, got {int(val_counts.sum())}"

    class_breakdown = []
    print("\n" + "=" * 80)
    print(f"DATASET VERIFICATION: {config_path}")
    print("=" * 80)
    print(f"{'Idx':<5} {'Class Name':<50} {'Train':>8} {'Val':>8}")
    print("-" * 80)
    for idx, cname in enumerate(train_ds.class_names):
        tc = int(train_counts[idx])
        vc = int(val_counts[idx])
        print(f"{idx:<5} {cname:<50} {tc:>8} {vc:>8}")
        class_breakdown.append({"class_index": idx, "class_name": cname, "train_count": tc, "val_count": vc})
    print("-" * 80)
    print(f"{'TOTAL':<56} {int(train_counts.sum()):>8} {int(val_counts.sum()):>8}")
    print(f"Pterygium images loaded: {train_pterygium + val_pterygium}")
    print(f"Instantiated dataset roots: {instantiated_roots} (Test accessed: False)")

    return {
        "config_path": config_path,
        "instantiated_roots": instantiated_roots,
        "test_accessed": False,
        "pterygium_loaded": 0,
        "total_train": int(train_counts.sum()),
        "total_val": int(val_counts.sum()),
        "class_ordering": class_breakdown,
    }


def profile_real_training_steps(config_path: str, num_steps: int = 6) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    set_seed(config.get("seed", 42))
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    # 1. Build real dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(config, load_test=False)
    train_labels = train_loader.dataset.labels
    class_counts = np.bincount(train_labels, minlength=len(config["data"]["class_names"]))

    # 2. Load pretrained weights onto GPU
    model = build_model(config).to(device)
    mem_after_weights_alloc = torch.cuda.memory_allocated(device) / (1024 ** 2)
    mem_after_weights_resv = torch.cuda.memory_reserved(device) / (1024 ** 2)

    # 3. Create optimizer and loss
    criterion = get_loss_function(config, class_counts=class_counts).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    use_amp = bool(config["training"].get("use_amp", False))
    accum_steps = int(config["training"].get("gradient_accumulation_steps", 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 4. Run actual DataLoader batches through forward, backward, grad clipping, and optimizer.step()
    model.train()
    optimizer.zero_grad()
    step_losses = []
    mem_after_opt_state_alloc = 0.0
    mem_after_opt_state_resv = 0.0

    for step, (images, targets) in enumerate(train_loader):
        if step >= num_steps:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss_scaled = loss / max(accum_steps, 1)

        assert torch.isfinite(loss), f"Non-finite loss {loss.item()} at step {step} in {config_path}!"
        scaler.scale(loss_scaled).backward()

        if (step + 1) % max(accum_steps, 1) == 0:
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0))
            assert np.isfinite(grad_norm), f"Non-finite grad_norm at step {step} in {config_path}!"
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            mem_after_opt_state_alloc = torch.cuda.memory_allocated(device) / (1024 ** 2)
            mem_after_opt_state_resv = torch.cuda.memory_reserved(device) / (1024 ** 2)

        step_losses.append(float(loss.item()))

    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    peak_resv = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    res = {
        "config_path": config_path,
        "model_name": config["model"]["name"],
        "image_size": config["data"]["image_size"],
        "batch_size": config["training"]["batch_size"],
        "grad_accum_steps": accum_steps,
        "use_amp": use_amp,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "mem_after_pretrained_weights_mib": {
            "allocated": round(mem_after_weights_alloc, 2),
            "reserved": round(mem_after_weights_resv, 2),
        },
        "mem_after_optimizer_states_mib": {
            "allocated": round(mem_after_opt_state_alloc, 2),
            "reserved": round(mem_after_opt_state_resv, 2),
        },
        "peak_training_vram_mib": {
            "allocated": round(peak_alloc, 2),
            "reserved": round(peak_resv, 2),
        },
        "step_losses": [round(x, 4) for x in step_losses],
        "within_3600mib_ceiling": bool(peak_resv <= 3600.0),
    }
    print(f"\n[GPU PREFLIGHT] {config_path}:")
    print(json.dumps(res, indent=2))

    del model, optimizer, criterion, scaler, train_loader, val_loader
    torch.cuda.empty_cache()
    return res


def main() -> int:
    ds_224 = verify_dataset_and_quarantine("configs/clean_9class_convnext_small_224.yaml")
    ds_384 = verify_dataset_and_quarantine("configs/clean_9class_convnext_small_384.yaml")

    gpu_224 = profile_real_training_steps("configs/clean_9class_convnext_small_224.yaml", num_steps=6)
    gpu_384 = profile_real_training_steps("configs/clean_9class_convnext_small_384.yaml", num_steps=6)

    out_path = ROOT / "outputs/v10_m1_preflight_verification.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_verification": {"224": ds_224, "384": ds_384},
                "gpu_training_preflight": {"224": gpu_224, "384": gpu_384},
            },
            f,
            indent=2,
        )
    print(f"\nSaved full M1 preflight verification to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
