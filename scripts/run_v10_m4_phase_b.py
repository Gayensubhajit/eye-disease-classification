#!/usr/bin/env python3
"""
scripts/run_v10_m4_phase_b.py

Sequential Lean M4 Phase B Runner & Disposable GPU Preflight Gate.

Preserves:
  - M4-03: ConvNeXt-Small + MFG Stage 4, Seed 42 (Completed: 88.62% Macro-F1)

Executes sequentially on a single GPU in offline Hugging Face cache mode:
  1. M4-04: ConvNeXt-Small + MFG (Stage 4), Seed 1337, 25 epochs, FP32
  2. M4-05: ConvNeXt-Small + MFG (Stage 4), Seed 2026, 25 epochs, FP32

Enforces:
  - 2,612 train / 560 val lossless cache samples, 9 classes, 0 Pterygium
  - evaluate_test: false and strict test quarantine (no test loader created)
  - 3,600 MiB GPU safety ceiling on actual peak CUDA allocated/reserved memory
  - Zero numerical instability events
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

VRAM_CEILING_MIB = 3600.0
PREFLIGHT_FILE = PROJECT_ROOT / "outputs/v10_m4_phase_b_preflight.json"
SCOREBOARD_FILE = PROJECT_ROOT / "outputs/v10_m4_phase_b_scoreboard.json"

EXPECTED_CLASSES = [
    "Central Serous Chorioretinopathy [Color Fundus]",
    "Diabetic Retinopathy",
    "Disc Edema",
    "Glaucoma",
    "Healthy",
    "Macular Scar",
    "Myopia",
    "Retinal Detachment",
    "Retinitis Pigmentosa",
]

PRESERVED_M4_03 = {
    "run_id": 0,
    "queue_order": "Preserved",
    "matrix_id": "M4-03",
    "module_id": "A03",
    "name": "ConvNeXt-Small + MFG (Stage 4)",
    "refinement_type": "mfg",
    "seed": 42,
    "config_path": "configs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42.yaml",
    "output_dir": "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42",
}

M4_PHASE_B_QUEUE = [
    {
        "run_id": 1,
        "queue_order": "1 / 2",
        "matrix_id": "M4-04",
        "module_id": "A03",
        "name": "ConvNeXt-Small + MFG (Stage 4)",
        "refinement_type": "mfg",
        "seed": 1337,
        "config_path": "configs/m4_clean_9class_convnext_small_mfg_stage4_224_seed1337.yaml",
        "output_dir": "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed1337",
    },
    {
        "run_id": 2,
        "queue_order": "2 / 2",
        "matrix_id": "M4-05",
        "module_id": "A03",
        "name": "ConvNeXt-Small + MFG (Stage 4)",
        "refinement_type": "mfg",
        "seed": 2026,
        "config_path": "configs/m4_clean_9class_convnext_small_mfg_stage4_224_seed2026.yaml",
        "output_dir": "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed2026",
    },
]


def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def get_git_info() -> dict:
    try:
        branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=PROJECT_ROOT, text=True).strip()
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
        status = subprocess.check_output(["git", "status", "--short"], cwd=PROJECT_ROOT, text=True).strip()
        return {"branch": branch, "commit": commit, "working_tree_dirty": bool(status)}
    except Exception as exc:
        return {"error": str(exc)}


def is_run_completed(run: dict) -> bool:
    out_dir = PROJECT_ROOT / run["output_dir"]
    ckpt = out_dir / "best_model.pth"
    summary = out_dir / "val_evaluation_summary.json"
    preds = out_dir / "val_predictions.csv"
    hist = out_dir / "training_history.json"
    cfg_res = out_dir / "config_resolved.yaml"
    if not all(p.exists() for p in (ckpt, summary, preds, hist, cfg_res)):
        return False
    try:
        lines = [line for line in preds.read_text().splitlines() if line.strip()]
        if len(lines) - 1 != 560:
            return False
        h_data = json.loads(hist.read_text())
        if len(h_data) != 25:
            return False
        s_data = json.loads(summary.read_text())
        if s_data.get("test_evaluated") is not False:
            return False
        return True
    except Exception:
        return False


def load_run_results(run: dict, git_info: dict = None) -> dict:
    out_dir = PROJECT_ROOT / run["output_dir"]
    ckpt = out_dir / "best_model.pth"
    summary = json.loads((out_dir / "val_evaluation_summary.json").read_text())
    m = summary.get("val_metrics_at_best_epoch", {})
    return {
        "run_id": run["run_id"],
        "queue_order": run["queue_order"],
        "matrix_id": run["matrix_id"],
        "module_id": run["module_id"],
        "name": run["name"],
        "refinement_type": run["refinement_type"],
        "seed": run["seed"],
        "best_epoch": summary.get("best_epoch", 0),
        "macro_f1": float(summary.get("val_macro_f1_at_best_epoch") or m.get("macro_f1", 0.0)),
        "accuracy": float(m.get("accuracy", 0.0)),
        "balanced_accuracy": float(m.get("balanced_accuracy", 0.0)),
        "macro_auprc": float(m.get("macro_auprc", 0.0)),
        "macro_auc": float(m.get("macro_auc", 0.0)),
        "nominal_kappa": float(m.get("nominal_cohen_kappa", 0.0)),
        "training_time_minutes": float(summary.get("training_time_minutes", 0.0)),
        "train_duration_minutes": summary.get("train_duration_minutes"),
        "val_duration_minutes": summary.get("val_duration_minutes"),
        "peak_cuda_allocated_mib": summary.get("peak_cuda_allocated_mib"),
        "peak_cuda_reserved_mib": summary.get("peak_cuda_reserved_mib"),
        "device_total_memory_mib": summary.get("device_total_memory_mib"),
        "numerical_instability_events": summary.get("numerical_instability_events"),
        "checkpoint_sha256": summary.get("checkpoint_sha256") or sha256_file(ckpt),
        "test_evaluated": summary.get("test_evaluated", False),
        "git_info": git_info or {},
        "status": "COMPLETED",
    }


def run_single_preflight(matrix_id: str) -> dict:
    """Run an isolated disposable CUDA preflight with optimizer init and real batches."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["HF_HUB_OFFLINE"] = "1"

    from src.data.dataset import create_dataloaders
    from src.models.backbone import build_model
    from src.train import get_cuda_memory_stats, set_seed

    matches = [r for r in M4_PHASE_B_QUEUE if r["matrix_id"] == matrix_id]
    if not matches:
        raise ValueError(f"Unknown matrix_id: {matrix_id}")
    run = matches[0]
    cfg_path = PROJECT_ROOT / run["config_path"]
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    assert int(cfg["seed"]) == run["seed"]
    assert cfg["data"]["class_names"] == EXPECTED_CLASSES, "Class mapping mismatch!"
    assert "Pterygium" not in cfg["data"]["class_names"], "Pterygium found in class_names!"
    assert bool(cfg["training"]["evaluate_test"]) is False, "evaluate_test must be False!"
    assert bool(cfg["training"]["use_amp"]) is False, "use_amp must be False (FP32 locked)!"

    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for M4 Phase B GPU preflight.")

    train_loader, val_loader, test_loader = create_dataloaders(cfg, load_test=False)
    assert test_loader is None, "test_loader must remain None!"
    assert len(train_loader.dataset) == 2612, f"Expected 2612 train samples, got {len(train_loader.dataset)}"
    assert len(val_loader.dataset) == 560, f"Expected 560 val samples, got {len(val_loader.dataset)}"

    train_paths = [p for p, _ in train_loader.dataset.samples]
    val_paths = [p for p, _ in val_loader.dataset.samples]
    assert all("Pterygium" not in str(p) for p in train_paths + val_paths), "Pterygium sample detected!"
    assert train_loader.dataset.cache_dir is not None and val_loader.dataset.cache_dir is not None, (
        "Expected FundusDataset.cache_dir to resolve to data_clean_lossless_cache!"
    )
    using_cache = all(
        (ds.cache_dir / p.parent.name / f"{p.stem}.png").exists()
        for ds in (train_loader.dataset, val_loader.dataset)
        for p, _ in ds.samples
    )
    assert using_cache, "Missing one or more lossless cache PNG files!"

    model = build_model(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss()

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline_alloc_mib = torch.cuda.memory_allocated(device) / (1024 ** 2)

    gamma_initial = float(model.backbone.refinement_module.gamma.item())
    assert gamma_initial == 0.0, f"Expected initial gamma == 0.0, got {gamma_initial}"

    model.train()
    losses = []
    step0_gamma_grad = None
    step1_refinement_grad_norm = None
    train_iter = iter(train_loader)

    for step in range(3):
        imgs, labels = next(train_iter)
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at preflight step {step}: {loss.item()}")
        loss.backward()
        for pname, param in model.named_parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                raise RuntimeError(f"Non-finite grad in {pname} at step {step}")
        if step == 0:
            step0_gamma_grad = float(model.backbone.refinement_module.gamma.grad.abs().item())
        if step == 1:
            sq_sum = sum(
                float((p.grad.detach() ** 2).sum().item())
                for p in model.backbone.refinement_module.parameters()
                if p.grad is not None
            )
            step1_refinement_grad_norm = sq_sum ** 0.5
        optimizer.step()
        losses.append(float(loss.item()))

    gamma_after_3_steps = float(model.backbone.refinement_module.gamma.item())
    assert abs(gamma_after_3_steps) > 0.0, "Refinement gamma did not move from 0.0 after 3 optimizer steps!"

    model.eval()
    with torch.no_grad():
        val_imgs, val_labels = next(iter(val_loader))
        val_logits = model(val_imgs.to(device, non_blocking=True))
        val_loss = float(criterion(val_logits, val_labels.to(device, non_blocking=True)).item())

    torch.cuda.synchronize(device)
    mem_stats = get_cuda_memory_stats(device)
    alloc_mib = float(mem_stats["peak_cuda_allocated_mib"])
    resv_mib = float(mem_stats["peak_cuda_reserved_mib"])
    dev_total_mib = float(mem_stats["device_total_memory_mib"])
    headroom_mib = VRAM_CEILING_MIB - resv_mib

    passed = (alloc_mib <= VRAM_CEILING_MIB) and (resv_mib <= VRAM_CEILING_MIB)
    return {
        "matrix_id": run["matrix_id"],
        "module_id": run["module_id"],
        "name": run["name"],
        "seed": run["seed"],
        "device_name": torch.cuda.get_device_name(device),
        "device_total_memory_mib": round(dev_total_mib, 2),
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "lossless_cache_active": using_cache,
        "test_evaluated": False,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "gamma_initial": gamma_initial,
        "step0_gamma_abs_grad": step0_gamma_grad,
        "step1_refinement_grad_norm": step1_refinement_grad_norm,
        "gamma_after_3_steps": gamma_after_3_steps,
        "train_step_losses": [round(v, 5) for v in losses],
        "val_sample_loss": round(val_loss, 5),
        "post_init_allocated_mib": round(baseline_alloc_mib, 2),
        "peak_cuda_allocated_mib": round(alloc_mib, 2),
        "peak_cuda_reserved_mib": round(resv_mib, 2),
        "safety_ceiling_mib": VRAM_CEILING_MIB,
        "headroom_below_ceiling_mib": round(headroom_mib, 2),
        "passed": passed,
    }


def run_all_preflights() -> list:
    results = []
    python_bin = sys.executable
    for run in M4_PHASE_B_QUEUE:
        cmd = [python_bin, str(__file__), "--preflight-one", run["matrix_id"]]
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            raise RuntimeError(f"Preflight failed for {run['matrix_id']} (exit={proc.returncode})")
        marker = "PREFLIGHT_JSON:"
        json_line = [ln for ln in proc.stdout.splitlines() if ln.startswith(marker)]
        if not json_line:
            raise RuntimeError(f"Missing preflight JSON output for {run['matrix_id']}:\n{proc.stdout}")
        res = json.loads(json_line[-1][len(marker):])
        results.append(res)
        print(
            f"[PREFLIGHT PASS={res['passed']}] {res['matrix_id']} (Seed {res['seed']}): "
            f"alloc={res['peak_cuda_allocated_mib']:.2f} MiB, res={res['peak_cuda_reserved_mib']:.2f} MiB "
            f"(headroom={res['headroom_below_ceiling_mib']:.2f} MiB), gamma3={res['gamma_after_3_steps']:.3e}, "
            f"step1_grad_norm={res['step1_refinement_grad_norm']:.3e}"
        )
        if not res["passed"]:
            raise RuntimeError(f"VRAM ceiling violated for {run['matrix_id']}!")

    PREFLIGHT_FILE.parent.mkdir(parents=True, exist_ok=True)
    PREFLIGHT_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved preflight report to {PREFLIGHT_FILE}")
    return results


def main():
    parser = argparse.ArgumentParser(description="V10 M4 Phase B Runner & Preflight")
    parser.add_argument("--preflight", action="store_true", help="Run isolated GPU preflight for M4-04 & M4-05.")
    parser.add_argument("--preflight-one", type=str, default=None, help="Internal helper to run 1 preflight cleanly.")
    parser.add_argument("--dry-run", action="store_true", help="Print queue status and exit.")
    args = parser.parse_args()

    if args.preflight_one:
        res = run_single_preflight(args.preflight_one)
        print("PREFLIGHT_JSON:" + json.dumps(res))
        sys.exit(0 if res["passed"] else 2)

    if args.preflight:
        run_all_preflights()
        return

    if not is_run_completed(PRESERVED_M4_03):
        raise RuntimeError("Preserved M4-03 failed verification!")

    SCOREBOARD_FILE.parent.mkdir(parents=True, exist_ok=True)
    git_info = get_git_info()

    if args.dry_run:
        print("V10 M4 Phase B Dry Run:")
        print(f"  Git Branch: {git_info.get('branch')} | Commit: {git_info.get('commit')} | Dirty: {git_info.get('working_tree_dirty')}")
        m403 = load_run_results(PRESERVED_M4_03)
        print(f"  Preserved M4-03 (Seed 42): COMPLETED | F1={m403['macro_f1']*100:.2f}%")
        for r in M4_PHASE_B_QUEUE:
            st = "COMPLETED" if is_run_completed(r) else "QUEUED"
            print(f"  Order {r['queue_order']} | {r['matrix_id']} | {r['name']} | Seed {r['seed']} | Status={st}")
        return

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    python_bin = sys.executable

    print("=" * 78)
    print("STARTING V10 M4 PHASE B SEQUENTIAL QUEUE (2 RUNS: SEEDS 1337 & 2026, FP32)")
    print(f"Git Branch: {git_info.get('branch')} | Commit: {git_info.get('commit')}")
    print("=" * 78)

    records = [load_run_results(PRESERVED_M4_03, git_info={"note": "Preserved M4 Phase A run (def00d51)"})]

    for run in M4_PHASE_B_QUEUE:
        out_dir = PROJECT_ROOT / run["output_dir"]
        if is_run_completed(run):
            print(f"[SKIP] {run['matrix_id']} (Seed {run['seed']}) already completed.")
            records.append(load_run_results(run, git_info=git_info))
            continue

        print("\n" + "#" * 78)
        print(f"LAUNCHING M4 PHASE B RUN {run['queue_order']}: {run['matrix_id']} | {run['name']} | Seed {run['seed']}")
        print(f"Config: {run['config_path']} -> Output: {run['output_dir']}")
        print("#" * 78 + "\n", flush=True)

        resume_arg = []
        latest_ckpt = out_dir / "latest_checkpoint.pth"
        if latest_ckpt.exists():
            print(f"Found intermediate checkpoint {latest_ckpt}; resuming offline...", flush=True)
            resume_arg = ["--resume", str(latest_ckpt)]

        cmd = [python_bin, "src/train.py", "--config", run["config_path"], "--no-test-eval"] + resume_arg
        t0 = time.perf_counter()
        result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
        wall_min = (time.perf_counter() - t0) / 60.0

        if result.returncode != 0 or not is_run_completed(run):
            print(f"\nERROR: {run['matrix_id']} failed (returncode={result.returncode})!", flush=True)
            sys.exit(result.returncode or 1)

        res = load_run_results(run, git_info=git_info)
        res["runner_wall_minutes"] = wall_min

        alloc = res.get("peak_cuda_allocated_mib")
        resv = res.get("peak_cuda_reserved_mib")
        if (alloc is not None and alloc > VRAM_CEILING_MIB) or (resv is not None and resv > VRAM_CEILING_MIB):
            print(f"PROTOCOL VIOLATION: VRAM exceeded {VRAM_CEILING_MIB} MiB (alloc={alloc}, res={resv})", flush=True)
            sys.exit(2)
        if res.get("numerical_instability_events", 0) != 0:
            print(f"PROTOCOL VIOLATION: Non-finite events={res.get('numerical_instability_events')}", flush=True)
            sys.exit(3)

        records.append(res)
        SCOREBOARD_FILE.write_text(json.dumps(records, indent=2), encoding="utf-8")

        print(
            f"\n[DONE] {run['matrix_id']} (Seed {run['seed']}) in {wall_min:.2f} min | "
            f"Macro-F1: {res['macro_f1']*100:.2f}% | Peak VRAM alloc/res: {alloc:.1f}/{resv:.1f} MiB | "
            f"SHA-256: {res['checkpoint_sha256'][:16]}...",
            flush=True,
        )

    SCOREBOARD_FILE.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("\n" + "=" * 78)
    print("ALL M4 PHASE B RUNS COMPLETED SUCCESSFULLY!")
    print(f"Scoreboard saved: {SCOREBOARD_FILE}")
    print("=" * 78)


if __name__ == "__main__":
    main()
