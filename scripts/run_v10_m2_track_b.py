import sys
import os
import json
import time
import subprocess
import hashlib
from pathlib import Path
import torch

CONFIG_PATH = "configs/clean_9class_b06_swin_base_384.yaml"
OUTPUT_DIR = Path("outputs/clean_9class_b06_swin_base_384_seed42")

def sha256_file(filepath):
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def main():
    print("=" * 70)
    print("PROJECT V10 — MILESTONE M2: TRACK B (SWIN-BASE 384x384)")
    print("Candidate B06: Swin-Base-384 | Seed 42 | 20 Epochs | Pure FP32")
    print("=" * 70)

    # 1. Preflight GPU Check
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available!")
    gpu_name = torch.cuda.get_device_name(0)
    total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**2)
    print(f"GPU: {gpu_name} (Total: {total_mem:.1f} MiB)")

    best_ckpt = OUTPUT_DIR / "best_model.pth"
    val_summary_path = OUTPUT_DIR / "val_evaluation_summary.json"
    val_preds_path = OUTPUT_DIR / "val_predictions.csv"

    if best_ckpt.exists() and val_summary_path.exists() and val_preds_path.exists():
        print("Candidate B06 is already completed! Skipping execution.")
        return

    print(f"\n--> Launching training for B06 (Swin-Base 384)...")
    t_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = "."

    latest_ckpt = OUTPUT_DIR / "latest_checkpoint.pth"

    cmd = [sys.executable, "-u", "src/train.py", "--config", CONFIG_PATH]
    if latest_ckpt.exists():
        print(f"Found existing checkpoint: {latest_ckpt}. Resuming from epoch 18...")
        cmd.extend(["--resume", str(latest_ckpt)])

    result = subprocess.run(cmd, env=env)

    elapsed_min = (time.perf_counter() - t_start) / 60.0

    if result.returncode != 0:
        print(f"\nERROR: Candidate B06 failed with exit code {result.returncode}!")
        sys.exit(result.returncode)

    if not best_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found after run: {best_ckpt}")
    if not val_summary_path.exists():
        raise FileNotFoundError(f"Validation summary not found: {val_summary_path}")
    if not val_preds_path.exists():
        raise FileNotFoundError(f"Validation predictions not found: {val_preds_path}")

    # Verify exactly 560 predictions
    with open(val_preds_path) as f:
        lines = [l for l in f if l.strip()]
    val_samples_count = len(lines) - 1
    if val_samples_count != 560:
        raise ValueError(f"Expected 560 validation predictions, got {val_samples_count}!")

    ckpt_sha256 = sha256_file(best_ckpt)
    with open(val_summary_path) as f:
        val_metrics = json.load(f)

    # Attach peak memory & duration into summary
    peak_alloc = torch.cuda.max_memory_allocated() / (1024**2)
    peak_res = torch.cuda.max_memory_reserved() / (1024**2)
    val_metrics["peak_memory_allocated_mib"] = peak_alloc
    val_metrics["peak_memory_reserved_mib"] = peak_res
    val_metrics["training_time_minutes"] = elapsed_min
    val_metrics["checkpoint_sha256"] = ckpt_sha256

    with open(val_summary_path, "w") as f:
        json.dump(val_metrics, f, indent=2)

    best_m = val_metrics.get("val_metrics_at_best_epoch", {})
    print(f"\n[DONE] Candidate B06 (Swin-Base 384) completed in {elapsed_min:.2f} minutes.")
    print(f"  Best Epoch: {val_metrics.get('best_epoch')}")
    print(f"  Val Macro-F1: {best_m.get('macro_f1', 0)*100:.2f}% | Val Acc: {best_m.get('accuracy', 0)*100:.2f}%")
    print(f"  Balanced Acc: {best_m.get('balanced_accuracy', 0)*100:.2f}% | Macro-AUPRC: {best_m.get('macro_auprc', 0)*100:.2f}%")
    print(f"  Peak VRAM: {peak_alloc:.1f} MiB allocated, {peak_res:.1f} MiB reserved")
    print(f"  Checkpoint SHA-256: {ckpt_sha256}")
    print("=" * 70)

if __name__ == "__main__":
    main()
