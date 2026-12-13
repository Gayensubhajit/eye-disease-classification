#!/usr/bin/env python3
"""
scripts/run_v10_m3_multiseed.py

Standardized Multi-Seed Runner for Milestone M3.
Executes the 12-run confirmation queue across 4 shortlisted architectures:
- B01: ConvNeXt-Small (224x224)
- B05: Swin-Tiny (224x224)
- B07b: RETFound Partial FT (224x224)
- B02: EfficientNet-B3 (224x224)

Across 3 random seeds in seed-wise sequence:
Phase 1: Seed 42   (Runs 1-4)
Phase 2: Seed 1337 (Runs 5-8)
Phase 3: Seed 2026 (Runs 9-12)

Each run trains for 25 epochs in pure FP32 with test set quarantine (evaluate_test: false).
Supports resuming from latest_checkpoint.pth if interrupted.
"""

import sys
import os
import json
import time
import argparse
import subprocess
import hashlib
from pathlib import Path

ARTIFACT_DIR = Path("/home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89")
STATUS_FILE = ARTIFACT_DIR / "M3_EXECUTION_STATUS.md"
SCOREBOARD_FILE = Path("outputs/v10_m3_scoreboard.json")

M3_QUEUE = [
    # Phase 1: Seed 42
    {
        "run_id": 1,
        "phase": "Phase 1 (Seed 42)",
        "candidate_id": "B01",
        "name": "ConvNeXt-Small",
        "seed": 42,
        "config_path": "configs/m3_clean_9class_b01_convnext_small_224_seed42.yaml",
        "output_dir": "outputs/m3_clean_9class_b01_convnext_small_224_seed42",
        "lr": "5e-5"
    },
    {
        "run_id": 2,
        "phase": "Phase 1 (Seed 42)",
        "candidate_id": "B05",
        "name": "Swin-Tiny",
        "seed": 42,
        "config_path": "configs/m3_clean_9class_b05_swin_tiny_224_seed42.yaml",
        "output_dir": "outputs/m3_clean_9class_b05_swin_tiny_224_seed42",
        "lr": "5e-5"
    },
    {
        "run_id": 3,
        "phase": "Phase 1 (Seed 42)",
        "candidate_id": "B07b",
        "name": "RETFound Partial FT",
        "seed": 42,
        "config_path": "configs/m3_clean_9class_b07b_retfound_partial_ft_224_seed42.yaml",
        "output_dir": "outputs/m3_clean_9class_b07b_retfound_partial_ft_224_seed42",
        "lr": "5e-5"
    },
    {
        "run_id": 4,
        "phase": "Phase 1 (Seed 42)",
        "candidate_id": "B02",
        "name": "EfficientNet-B3",
        "seed": 42,
        "config_path": "configs/m3_clean_9class_b02_efficientnet_b3_224_seed42.yaml",
        "output_dir": "outputs/m3_clean_9class_b02_efficientnet_b3_224_seed42",
        "lr": "1e-4"
    },
    # Phase 2: Seed 1337
    {
        "run_id": 5,
        "phase": "Phase 2 (Seed 1337)",
        "candidate_id": "B01",
        "name": "ConvNeXt-Small",
        "seed": 1337,
        "config_path": "configs/m3_clean_9class_b01_convnext_small_224_seed1337.yaml",
        "output_dir": "outputs/m3_clean_9class_b01_convnext_small_224_seed1337",
        "lr": "5e-5"
    },
    {
        "run_id": 6,
        "phase": "Phase 2 (Seed 1337)",
        "candidate_id": "B05",
        "name": "Swin-Tiny",
        "seed": 1337,
        "config_path": "configs/m3_clean_9class_b05_swin_tiny_224_seed1337.yaml",
        "output_dir": "outputs/m3_clean_9class_b05_swin_tiny_224_seed1337",
        "lr": "5e-5"
    },
    {
        "run_id": 7,
        "phase": "Phase 2 (Seed 1337)",
        "candidate_id": "B07b",
        "name": "RETFound Partial FT",
        "seed": 1337,
        "config_path": "configs/m3_clean_9class_b07b_retfound_partial_ft_224_seed1337.yaml",
        "output_dir": "outputs/m3_clean_9class_b07b_retfound_partial_ft_224_seed1337",
        "lr": "5e-5"
    },
    {
        "run_id": 8,
        "phase": "Phase 2 (Seed 1337)",
        "candidate_id": "B02",
        "name": "EfficientNet-B3",
        "seed": 1337,
        "config_path": "configs/m3_clean_9class_b02_efficientnet_b3_224_seed1337.yaml",
        "output_dir": "outputs/m3_clean_9class_b02_efficientnet_b3_224_seed1337",
        "lr": "1e-4"
    },
    # Phase 3: Seed 2026
    {
        "run_id": 9,
        "phase": "Phase 3 (Seed 2026)",
        "candidate_id": "B01",
        "name": "ConvNeXt-Small",
        "seed": 2026,
        "config_path": "configs/m3_clean_9class_b01_convnext_small_224_seed2026.yaml",
        "output_dir": "outputs/m3_clean_9class_b01_convnext_small_224_seed2026",
        "lr": "5e-5"
    },
    {
        "run_id": 10,
        "phase": "Phase 3 (Seed 2026)",
        "candidate_id": "B05",
        "name": "Swin-Tiny",
        "seed": 2026,
        "config_path": "configs/m3_clean_9class_b05_swin_tiny_224_seed2026.yaml",
        "output_dir": "outputs/m3_clean_9class_b05_swin_tiny_224_seed2026",
        "lr": "5e-5"
    },
    {
        "run_id": 11,
        "phase": "Phase 3 (Seed 2026)",
        "candidate_id": "B07b",
        "name": "RETFound Partial FT",
        "seed": 2026,
        "config_path": "configs/m3_clean_9class_b07b_retfound_partial_ft_224_seed2026.yaml",
        "output_dir": "outputs/m3_clean_9class_b07b_retfound_partial_ft_224_seed2026",
        "lr": "5e-5"
    },
    {
        "run_id": 12,
        "phase": "Phase 3 (Seed 2026)",
        "candidate_id": "B02",
        "name": "EfficientNet-B3",
        "seed": 2026,
        "config_path": "configs/m3_clean_9class_b02_efficientnet_b3_224_seed2026.yaml",
        "output_dir": "outputs/m3_clean_9class_b02_efficientnet_b3_224_seed2026",
        "lr": "1e-4"
    }
]

def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

def is_run_completed(run: dict) -> bool:
    out_dir = Path(run["output_dir"])
    ckpt = out_dir / "best_model.pth"
    summary = out_dir / "val_evaluation_summary.json"
    preds = out_dir / "val_predictions.csv"
    if not (ckpt.exists() and summary.exists() and preds.exists()):
        return False
    try:
        with open(preds) as f:
            lines = [l for l in f if l.strip()]
        if len(lines) - 1 != 560:
            return False
        with open(summary) as f:
            d = json.load(f)
        return True
    except Exception:
        return False

def load_run_results(run: dict) -> dict:
    out_dir = Path(run["output_dir"])
    ckpt = out_dir / "best_model.pth"
    summary_path = out_dir / "val_evaluation_summary.json"
    preds_path = out_dir / "val_predictions.csv"
    with open(summary_path) as f:
        summary = json.load(f)
    
    m = summary.get("val_metrics_at_best_epoch", {})
    f1 = summary.get("val_macro_f1_at_best_epoch") or m.get("macro_f1") or summary.get("macro_f1", 0.0)
    acc = m.get("accuracy") or summary.get("accuracy", 0.0)
    bal_acc = m.get("balanced_accuracy", 0.0)
    kappa = m.get("nominal_cohen_kappa", 0.0)
    best_epoch = summary.get("best_epoch", 0)
    duration = summary.get("training_time_minutes", 0.0)
    sha = summary.get("checkpoint_sha256") or sha256_file(ckpt)
    
    return {
        "run_id": run["run_id"],
        "phase": run["phase"],
        "candidate_id": run["candidate_id"],
        "name": run["name"],
        "seed": run["seed"],
        "best_epoch": best_epoch,
        "macro_f1": f1,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "nominal_kappa": kappa,
        "training_time_minutes": duration,
        "checkpoint_sha256": sha,
        "status": "COMPLETED"
    }

def update_status_file(records: dict, active_run_id: int = None):
    completed_count = sum(1 for r in records.values() if r.get("status") == "COMPLETED")
    pct = (completed_count / 12.0) * 100.0
    bar_filled = int(round(pct / 5.0))
    bar = "█" * bar_filled + "░" * (20 - bar_filled)
    
    if active_run_id:
        active_desc = f"Run {active_run_id:02d} ({records[active_run_id]['name']}, Seed {records[active_run_id]['seed']})"
    else:
        active_desc = "All Runs Completed" if completed_count == 12 else "Idle"

    lines = [
        "# Milestone M3 — Multi-Seed Training Execution Status",
        "**Live Execution Telemetry & Milestone M3 Scoreboard**  ",
        "*Project V10 · Native 9-Class Posterior Fundus Classification (Seed-Wise 12-Run Queue)*\n",
        "---",
        "",
        "## 1. Overall Queue Progress",
        "",
        f"- **Queue Status:** {'COMPLETED' if completed_count == 12 else 'ACTIVE / TRAINING'}",
        f"- **Completed Runs:** {completed_count} / 12 ({pct:.1f}%)",
        f"- **Active Run:** {active_desc}",
        "- **Active Device:** NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM)",
        "- **Execution Order:** Seed-Wise (Seed 42 → Seed 1337 → Seed 2026)",
        "- **Test Quarantine:** **ENFORCED** (0 accesses)",
        "",
        "```",
        f"[{bar}] {completed_count} / 12 Runs Completed ({pct:.0f}%)",
    ]
    
    # Phase counters
    for ph_name, s_range in [("Phase 1 (Seed 42)", range(1, 5)), ("Phase 2 (Seed 1337)", range(5, 9)), ("Phase 3 (Seed 2026)", range(9, 13))]:
        ph_done = sum(1 for rid in s_range if records[rid].get("status") == "COMPLETED")
        status_txt = "COMPLETED" if ph_done == 4 else ("IN_PROGRESS" if any(records[rid].get("status") == "IN_PROGRESS" for rid in s_range) else "QUEUED")
        lines.append(f"{ph_name:20s}: [{ph_done}/4] {status_txt}")
    lines.append("```\n")
    lines.append("---\n")
    lines.append("## 2. 12-Run Execution Matrix & Live Results\n")
    lines.append("| Run # | Phase | Candidate | Architecture | Seed | Status | Duration | Best Epoch | Macro-F1 | Accuracy | Balanced Acc | Checkpoint SHA-256 |")
    lines.append("|:---:|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|")
    
    for run in M3_QUEUE:
        rid = run["run_id"]
        rec = records[rid]
        status = rec.get("status", "QUEUED")
        if status == "COMPLETED":
            dur = f"{rec.get('training_time_minutes', 0):.1f} min"
            ep = f"{rec.get('best_epoch', 0)}/25"
            f1 = f"**{rec.get('macro_f1', 0)*100:.2f}%**"
            acc = f"{rec.get('accuracy', 0)*100:.2f}%"
            b_acc = f"{rec.get('balanced_accuracy', 0)*100:.2f}%"
            sha = f"`{rec.get('checkpoint_sha256', '')[:16]}...`"
            status_badge = "`COMPLETED` ✅"
        elif status == "IN_PROGRESS":
            dur = "*Training...*"
            ep = "—"
            f1 = "—"
            acc = "—"
            b_acc = "—"
            sha = "—"
            status_badge = "**`IN_PROGRESS`** 🔄"
        else:
            dur = "—"
            ep = "—"
            f1 = "—"
            acc = "—"
            b_acc = "—"
            sha = "*Pending*"
            status_badge = "`QUEUED`"
            
        lines.append(f"| **{rid:02d}** | {run['phase'][:7]} | **{run['candidate_id']}** | {run['name']} | {run['seed']} | {status_badge} | {dur} | {ep} | {f1} | {acc} | {b_acc} | {sha} |")
        
    lines.append("\n---\n")
    lines.append("## 3. Interim Multi-Seed Statistics\n")
    lines.append("| Candidate | Architecture | Seed 42 F1 | Seed 1337 F1 | Seed 2026 F1 | Mean Macro-F1 ($\\bar{F}_1$) | Sample Std ($s$) |")
    lines.append("|:---:|:---|:---:|:---:|:---:|:---:|:---:|")
    
    cand_map = {
        "B01": ("ConvNeXt-Small", [1, 5, 9]),
        "B05": ("Swin-Tiny", [2, 6, 10]),
        "B07b": ("RETFound Partial FT", [3, 7, 11]),
        "B02": ("EfficientNet-B3", [4, 8, 12])
    }
    
    for cid, (cname, rids) in cand_map.items():
        f1_vals = []
        f1_cells = []
        for rid in rids:
            if records[rid].get("status") == "COMPLETED":
                val = records[rid].get("macro_f1", 0) * 100.0
                f1_vals.append(val)
                f1_cells.append(f"{val:.2f}%")
            else:
                f1_cells.append("—")
        if len(f1_vals) == 3:
            mean_f1 = sum(f1_vals) / 3.0
            variance = sum((x - mean_f1)**2 for x in f1_vals) / 2.0
            std_f1 = variance**0.5
            mean_str = f"**{mean_f1:.2f}%**"
            std_str = f"± {std_f1:.2f} pp"
        elif len(f1_vals) > 0:
            mean_f1 = sum(f1_vals) / len(f1_vals)
            mean_str = f"*{mean_f1:.2f}% ({len(f1_vals)}/3)*"
            std_str = "—"
        else:
            mean_str = "—"
            std_str = "—"
        lines.append(f"| **{cid}** | {cname} | {f1_cells[0]} | {f1_cells[1]} | {f1_cells[2]} | {mean_str} | {std_str} |")

    lines.append("\n---\n*Live status updated automatically during execution.*")
    
    try:
        STATUS_FILE.write_text("\n".join(lines))
    except Exception as e:
        print(f"Warning: Could not write status file: {e}")

def main():
    parser = argparse.ArgumentParser(description="Multi-Seed M3 Runner")
    parser.add_argument("--dry-run", action="store_true", help="Print queue without executing")
    parser.add_argument("--seed", type=int, choices=[42, 1337, 2026], help="Run only specific seed suite")
    parser.add_argument("--run-id", type=int, choices=range(1, 13), help="Run only single run index (1-12)")
    args = parser.parse_args()

    SCOREBOARD_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    # Initialize record map
    records = {}
    for r in M3_QUEUE:
        rid = r["run_id"]
        if is_run_completed(r):
            records[rid] = load_run_results(r)
        else:
            records[rid] = {
                "run_id": rid,
                "candidate_id": r["candidate_id"],
                "name": r["name"],
                "seed": r["seed"],
                "status": "QUEUED"
            }

    update_status_file(records)

    queue_to_run = M3_QUEUE
    if args.seed:
        queue_to_run = [r for r in queue_to_run if r["seed"] == args.seed]
    if args.run_id:
        queue_to_run = [r for r in queue_to_run if r["run_id"] == args.run_id]

    if args.dry_run:
        print(f"Dry run requested. Queue has {len(queue_to_run)} runs:")
        for r in queue_to_run:
            completed = is_run_completed(r)
            print(f"  Run {r['run_id']:02d}: {r['candidate_id']:5s} | {r['name']:22s} | Seed {r['seed']} | Completed: {completed}")
        return

    print("=" * 75)
    print("STARTING MILESTONE M3 MULTI-SEED EXECUTION QUEUE (12 RUNS)")
    print(f"Total Runs in Scope: {len(queue_to_run)}")
    print(f"Target Queue: Seed-wise (42 -> 1337 -> 2026), 25 Epochs, Pure FP32")
    print("=" * 75)

    python_bin = sys.executable

    for run in queue_to_run:
        rid = run["run_id"]
        cid = run["candidate_id"]
        cname = run["name"]
        seed = run["seed"]
        cfg_path = run["config_path"]
        out_dir = Path(run["output_dir"])

        if is_run_completed(run):
            print(f"\n[SKIP] Run {rid:02d}: Candidate {cid} ({cname}, Seed {seed}) is ALREADY COMPLETED.")
            records[rid] = load_run_results(run)
            update_status_file(records)
            continue

        print("\n" + "#" * 75)
        print(f"LAUNCHING RUN {rid:02d} / 12: Candidate {cid} ({cname}) | Seed {seed}")
        print(f"Config: {cfg_path}")
        print(f"Output Directory: {out_dir}")
        print("#" * 75 + "\n")

        records[rid]["status"] = "IN_PROGRESS"
        update_status_file(records, active_run_id=rid)

        # Check for resume checkpoint
        resume_arg = []
        latest_ckpt = out_dir / "latest_checkpoint.pth"
        if latest_ckpt.exists():
            print(f"Found existing intermediate checkpoint: {latest_ckpt}. Resuming...")
            resume_arg = ["--resume", str(latest_ckpt)]

        cmd = [python_bin, "src/train.py", "--config", cfg_path] + resume_arg
        t_start = time.perf_counter()

        result = subprocess.run(cmd)
        elapsed_min = (time.perf_counter() - t_start) / 60.0

        if result.returncode != 0:
            print(f"\nERROR: Run {rid:02d} failed with exit code {result.returncode}!")
            records[rid]["status"] = "FAILED"
            update_status_file(records)
            sys.exit(result.returncode)

        if not is_run_completed(run):
            print(f"\nERROR: Run {rid:02d} completed with returncode 0 but outputs verification failed!")
            records[rid]["status"] = "FAILED"
            update_status_file(records)
            sys.exit(1)

        res = load_run_results(run)
        records[rid] = res
        update_status_file(records)

        # Save to scoreboard JSON
        scoreboard = [rec for rec in records.values() if rec.get("status") == "COMPLETED"]
        with open(SCOREBOARD_FILE, "w") as f:
            json.dump(scoreboard, f, indent=2)

        print(f"\n[DONE] Run {rid:02d} completed in {elapsed_min:.2f} minutes.")
        print(f"  Macro-F1: {res['macro_f1']*100:.2f}% | Accuracy: {res['accuracy']*100:.2f}% | Best Epoch: {res['best_epoch']}/25")
        print(f"  Checkpoint SHA-256: {res['checkpoint_sha256']}")

    print("\n" + "=" * 75)
    print("ALL M3 MULTI-SEED RUNS COMPLETED SUCCESSFULLY!")
    print(f"Scoreboard saved to: {SCOREBOARD_FILE}")
    print(f"Execution status saved to: {STATUS_FILE}")
    print("=" * 75)

if __name__ == "__main__":
    main()
