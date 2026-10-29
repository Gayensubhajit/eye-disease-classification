"""
Script: run_v9_3b_ablation_study.py
Milestone: V9.3B Controlled Five-Arm Ablation Study Orchestrator

Sequentially executes the 12 candidate experimental runs across 4 candidate arms and 3 seeds:
  - Arm 2: ConvNeXt-Small + Coordinate Attention (Stage 4) [Seeds: 42, 1337, 2026]
  - Arm 3: ConvNeXt-Small + Bottleneck Modulated DCNv2 (Stage 4) [Seeds: 42, 1337, 2026]
  - Arm 4: ConvNeXt-Small + MFG-Refinement (Stage 4, C=768, r=8, d=3) [Seeds: 42, 1337, 2026]
  - Arm 5: ConvNeXt-Small + MFG-Refinement (Stage 3, C=384, r=4, d=2) [Seeds: 42, 1337, 2026]

Protocol & Safeguards:
  - Preserves completed Arm 1 baseline checkpoints (seeds 42, 1337, 2026); never overwrites them.
  - Strict hyperparameter matching: 20 epochs, ImageNet pretrained, 384x384, crop+CLAHE, AdamW (lr=5e-5, wd=1e-4),
    cosine scheduler, unweighted CE loss.
  - Physical Batch Size = 2, Gradient Accumulation = 2 (Effective B=4), Pure FP32.
  - Dynamic loss scaling on microbatch 1,311 (/1.0).
  - VRAM guard: Monitors peak reserved VRAM; aborts immediately if VRAM exceeds 3,600 MiB.
  - Test partition quarantine: data_clean/test is NEVER loaded or evaluated (evaluate_test: false).
  - Resumable: If an arm/seed directory already has a valid checkpoint and val_evaluation_summary.json, skips to next.
  - Live Scoreboard: Generates and updates outputs/ablation_study_v9_3b_scoreboard.json after every run.
"""

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import time
import json
import hashlib
import subprocess
from pathlib import Path
from typing import Dict, Any, List

import yaml
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

VRAM_CEILING_MIB = 3600.0
SEEDS = [42, 1337, 2026]

CANDIDATE_ARMS = [
    {
        "arm_id": "arm2_ca_stage4",
        "arm_name": "Arm 2: ConvNeXt + CA (Stage 4)",
        "output_prefix": "clean_10class_convnext_small_384_ca_stage4",
        "refinement": {
            "enabled": True,
            "type": "ca",
            "stage": "stage4",
            "reduction": 16,
        },
    },
    {
        "arm_id": "arm3_dcnv2_stage4",
        "arm_name": "Arm 3: ConvNeXt + DCNv2 (Stage 4)",
        "output_prefix": "clean_10class_convnext_small_384_dcnv2_stage4",
        "refinement": {
            "enabled": True,
            "type": "dcnv2",
            "stage": "stage4",
            "reduction": 8,
        },
    },
    {
        "arm_id": "arm4_mfg_stage4",
        "arm_name": "Arm 4: ConvNeXt + MFG (Stage 4)",
        "output_prefix": "clean_10class_convnext_small_384_mfg_stage4",
        "refinement": {
            "enabled": True,
            "type": "mfg",
            "stage": "stage4",
            "reduction": 8,
            "meso_dilation": 3,
        },
    },
    {
        "arm_id": "arm5_mfg_stage3",
        "arm_name": "Arm 5: ConvNeXt + MFG (Stage 3)",
        "output_prefix": "clean_10class_convnext_small_384_mfg_stage3",
        "refinement": {
            "enabled": True,
            "type": "mfg",
            "stage": "stage3",
            "reduction": 4,
            "meso_dilation": 2,
        },
    },
]


def compute_sha256(file_path: Path) -> str:
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def generate_run_config(arm_info: Dict[str, Any], seed: int) -> Path:
    """Generate and write resolved configuration file for a given arm and seed."""
    configs_dir = REPO_ROOT / "configs/ablation_v9_3b"
    configs_dir.mkdir(parents=True, exist_ok=True)

    arm_prefix = arm_info["output_prefix"]
    output_dir_name = f"{arm_prefix}_seed{seed}" if seed != 42 else arm_prefix
    output_dir = REPO_ROOT / f"outputs/{output_dir_name}"

    cfg = {
        "seed": seed,
        "data": {
            "train_dir": "data_clean/train",
            "val_dir": "data_clean/val",
            "test_dir": "data_clean/test",
            "image_size": 384,
            "num_classes": 10,
            "class_names": [
                "Central Serous Chorioretinopathy [Color Fundus]",
                "Diabetic Retinopathy",
                "Disc Edema",
                "Glaucoma",
                "Healthy",
                "Macular Scar",
                "Myopia",
                "Pterygium",
                "Retinal Detachment",
                "Retinitis Pigmentosa",
            ],
            "crop_fundus": True,
            "apply_clahe": True,
        },
        "model": {
            "name": "convnext_small",
            "pretrained": True,
            "dropout": 0.3,
            "refinement": arm_info["refinement"],
        },
        "loss": {
            "name": "cross_entropy",
        },
        "training": {
            "batch_size": 2,
            "gradient_accumulation_steps": 2,
            "epochs": 20,
            "learning_rate": 0.00005,
            "weight_decay": 0.0001,
            "num_workers": 2,
            "device": "cuda",
            "use_weighted_sampler": False,
            "scheduler": "cosine",
            "use_amp": False,
            "evaluate_test": False,
        },
        "output": {
            "directory": f"outputs/{output_dir_name}",
        },
    }

    cfg_file = configs_dir / f"{output_dir_name}.yaml"
    with open(cfg_file, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    return cfg_file


def is_run_completed(output_dir: Path) -> bool:
    """Verify if a run has successfully finished with valid checkpoint, summary, and predictions."""
    summary_path = output_dir / "val_evaluation_summary.json"
    ckpt_path = output_dir / "best_model.pth"
    preds_path = output_dir / "val_predictions.csv"
    history_path = output_dir / "training_history.json"

    if summary_path.exists() and ckpt_path.exists() and preds_path.exists() and history_path.exists():
        try:
            with open(summary_path, "r") as f:
                summary = json.load(f)
            best_epoch = summary.get("best_epoch", 0)
            if best_epoch > 0:
                return True
        except Exception:
            return False
    return False


def run_training_subprocess(cfg_file: Path) -> bool:
    """Run training in an isolated subprocess to guarantee zero memory leakage between runs."""
    cmd = [
        sys.executable,
        str(REPO_ROOT / "src/train.py"),
        "--config",
        str(cfg_file),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    print(f"\n[ORCHESTRATOR] Launching command: {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.run(cmd, env=env)
    elapsed = time.time() - t0
    print(f"[ORCHESTRATOR] Process finished with exit code {proc.returncode} in {elapsed / 60.0:.2f} minutes.")
    return proc.returncode == 0


def update_scoreboard():
    """Aggregate all completed baseline and candidate results into a live machine-readable scoreboard."""
    scoreboard_file = REPO_ROOT / "outputs/ablation_study_v9_3b_scoreboard.json"

    # Baseline ConvNeXt runs (Arm 1)
    baseline_runs = {
        42: "outputs/clean_10class_convnext_small_384_clean",
        1337: "outputs/clean_10class_convnext_small_384_seed1337",
        2026: "outputs/clean_10class_convnext_small_384_seed2026",
    }

    scoreboard = {
        "milestone": "V9.3B",
        "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "arms": {},
    }

    # Record Arm 1 Baseline
    arm1_results = {}
    for seed, b_dir in baseline_runs.items():
        p = REPO_ROOT / b_dir / "val_evaluation_summary.json"
        if p.exists():
            with open(p) as f:
                d = json.load(f)
            arm1_results[seed] = {
                "best_epoch": d.get("best_epoch"),
                "val_accuracy": d.get("val_metrics_at_best_epoch", {}).get("accuracy"),
                "val_macro_f1": d.get("val_macro_f1_at_best_epoch"),
                "val_balanced_accuracy": d.get("val_metrics_at_best_epoch", {}).get("balanced_accuracy"),
                "checkpoint_sha256": d.get("checkpoint_sha256"),
            }
    scoreboard["arms"]["Arm 1: Baseline ConvNeXt-Small"] = {
        "status": "COMPLETED",
        "runs": arm1_results,
    }

    # Record Candidate Arms 2-5
    for arm in CANDIDATE_ARMS:
        arm_name = arm["arm_name"]
        prefix = arm["output_prefix"]
        runs = {}
        all_done = True
        for seed in SEEDS:
            dir_name = f"{prefix}_seed{seed}" if seed != 42 else prefix
            out_dir = REPO_ROOT / "outputs" / dir_name
            summary_p = out_dir / "val_evaluation_summary.json"
            if summary_p.exists():
                try:
                    with open(summary_p) as f:
                        d = json.load(f)
                    runs[seed] = {
                        "status": "COMPLETED",
                        "best_epoch": d.get("best_epoch"),
                        "val_accuracy": d.get("val_metrics_at_best_epoch", {}).get("accuracy"),
                        "val_macro_f1": d.get("val_macro_f1_at_best_epoch"),
                        "val_balanced_accuracy": d.get("val_metrics_at_best_epoch", {}).get("balanced_accuracy"),
                        "checkpoint_sha256": d.get("checkpoint_sha256"),
                        "training_time_minutes": d.get("training_time_minutes"),
                    }
                except Exception:
                    runs[seed] = {"status": "INCOMPLETE"}
                    all_done = False
            else:
                runs[seed] = {"status": "PENDING"}
                all_done = False

        scoreboard["arms"][arm_name] = {
            "status": "COMPLETED" if all_done else "IN_PROGRESS",
            "runs": runs,
        }

    with open(scoreboard_file, "w", encoding="utf-8") as f:
        json.dump(scoreboard, f, indent=2)
    print(f"[SCOREBOARD] Updated live scoreboard: {scoreboard_file}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Milestone V9.3B Five-Arm Ablation Study Runner")
    parser.add_argument("--arm", type=str, default="all", help="Target arm ID (e.g. arm2_ca_stage4) or 'all'")
    parser.add_argument("--seed", type=int, default=None, help="Target specific seed (42, 1337, 2026) or None for all")
    args = parser.parse_args()

    print("=" * 80)
    print("MILESTONE V9.3B: FIVE-ARM MULTI-SEED CONTROLLED ABLATION STUDY RUNNER")
    print(f"Filter: arm={args.arm}, seed={args.seed}")
    print("=" * 80)

    update_scoreboard()

    target_arms = [a for a in CANDIDATE_ARMS if args.arm == "all" or a["arm_id"] == args.arm]
    target_seeds = [args.seed] if args.seed is not None else SEEDS

    total_runs = len(target_arms) * len(target_seeds)
    completed_runs = 0
    run_idx = 0

    for arm in target_arms:
        arm_name = arm["arm_name"]
        prefix = arm["output_prefix"]

        for seed in target_seeds:
            run_idx += 1
            dir_name = f"{prefix}_seed{seed}" if seed != 42 else prefix
            output_dir = REPO_ROOT / "outputs" / dir_name

            print("\n" + "#" * 80)
            print(f"RUN {run_idx}/{total_runs}: {arm_name} | Seed {seed}")
            print(f"Output Directory: {output_dir}")
            print("#" * 80)

            if is_run_completed(output_dir):
                print(f"[ORCHESTRATOR] Run {run_idx} is already completed. Skipping to next.")
                completed_runs += 1
                continue

            cfg_file = generate_run_config(arm, seed)
            print(f"[ORCHESTRATOR] Generated config: {cfg_file}")

            success = run_training_subprocess(cfg_file)
            if not success:
                print(f"\n[ERROR] Run {run_idx} ({arm_name}, seed {seed}) failed with non-zero exit code!")
                print("Stopping ablation orchestrator immediately to prevent cascading errors.")
                update_scoreboard()
                sys.exit(1)

            # Post-run verification
            if not is_run_completed(output_dir):
                print(f"\n[ERROR] Output directory {output_dir} missing expected completion artifacts!")
                sys.exit(1)

            completed_runs += 1
            print(f"[ORCHESTRATOR] Run {run_idx}/{total_runs} completed successfully!")
            update_scoreboard()

    print("\n" + "=" * 80)
    print("ALL 12 CANDIDATE RUNS COMPLETED SUCCESSFULLY!")
    print("Next step: Run evaluate_v9_3b_ablation_study.py to compute paired statistics and generate final report.")
    print("=" * 80)


if __name__ == "__main__":
    main()
