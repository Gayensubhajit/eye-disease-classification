import sys
import os
import json
import time
import subprocess
import hashlib
from pathlib import Path

TRACK_A_MODELS = [
    {
        "candidate_id": "B02",
        "name": "EfficientNet-B3",
        "config_path": "configs/clean_9class_b02_efficientnet_b3_224.yaml",
        "output_dir": "outputs/clean_9class_b02_efficientnet_b3_224_seed42",
        "backbone": "tf_efficientnet_b3.ns_jft_in1k",
        "params": "10.71M",
        "lr": "1e-4"
    },
    {
        "candidate_id": "B03",
        "name": "DenseNet-121",
        "config_path": "configs/clean_9class_b03_densenet121_224.yaml",
        "output_dir": "outputs/clean_9class_b03_densenet121_224_seed42",
        "backbone": "densenet121.ra_in1k",
        "params": "6.96M",
        "lr": "1e-4"
    },
    {
        "candidate_id": "B04",
        "name": "ResNet-50d",
        "config_path": "configs/clean_9class_b04_resnet50d_224.yaml",
        "output_dir": "outputs/clean_9class_b04_resnet50d_224_seed42",
        "backbone": "resnet50d.ra2_in1k",
        "params": "23.55M",
        "lr": "1e-4"
    },
    {
        "candidate_id": "B05",
        "name": "Swin-Tiny",
        "config_path": "configs/clean_9class_b05_swin_tiny_224.yaml",
        "output_dir": "outputs/clean_9class_b05_swin_tiny_224_seed42",
        "backbone": "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
        "params": "27.53M",
        "lr": "5e-5"
    },
    {
        "candidate_id": "B07a",
        "name": "RETFound (Frozen Probe)",
        "config_path": "configs/clean_9class_b07a_retfound_frozen_224.yaml",
        "output_dir": "outputs/clean_9class_b07a_retfound_frozen_224_seed42",
        "backbone": "RETFound ViT-Large (linear probe)",
        "params": "303.31M (10.25K trainable)",
        "lr": "5e-4"
    },
    {
        "candidate_id": "B07b",
        "name": "RETFound (Partial FT)",
        "config_path": "configs/clean_9class_b07b_retfound_partial_ft_224.yaml",
        "output_dir": "outputs/clean_9class_b07b_retfound_partial_ft_224_seed42",
        "backbone": "RETFound ViT-Large (top 4 blocks)",
        "params": "303.31M (50.39M trainable)",
        "lr": "5e-5"
    }
]

SCOREBOARD_FILE = Path("outputs/v10_m2_track_a_scoreboard.json")

def sha256_file(filepath):
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def main():
    print("=" * 70)
    print("PROJECT V10 — MILESTONE M2: TRACK A SEQUENTIAL SCREENING RUNNER")
    print("Screening common resolution: 224x224 | Seed 42 | 20 Epochs | Pure FP32")
    print(f"Total models to train: {len(TRACK_A_MODELS)}")
    print("=" * 70)

    # Load existing scoreboard if present
    scoreboard = []
    if SCOREBOARD_FILE.exists():
        try:
            with open(SCOREBOARD_FILE) as f:
                scoreboard = json.load(f)
        except Exception:
            scoreboard = []

    completed_ids = {item["candidate_id"] for item in scoreboard}

    for idx, model_info in enumerate(TRACK_A_MODELS, 1):
        cid = model_info["candidate_id"]
        cname = model_info["name"]
        cfg_path = model_info["config_path"]
        out_dir = Path(model_info["output_dir"])
        best_ckpt = out_dir / "best_model.pth"
        val_summary_path = out_dir / "val_evaluation_summary.json"
        val_preds_path = out_dir / "val_predictions.csv"

        print(f"\n[{idx}/{len(TRACK_A_MODELS)}] Staging Candidate {cid}: {cname}")
        print(f"  Config: {cfg_path}")
        print(f"  Target Output: {out_dir}")

        if cid in completed_ids and best_ckpt.exists() and val_summary_path.exists():
            print(f"  --> Candidate {cid} is already completed. Skipping to next.")
            continue

        print(f"  --> Launching training for {cid}...")
        t_start = time.perf_counter()
        
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = "."
        
        cmd = [sys.executable, "-u", "src/train.py", "--config", cfg_path]
        result = subprocess.run(cmd, env=env)
        
        elapsed_min = (time.perf_counter() - t_start) / 60.0

        if result.returncode != 0:
            print(f"\nERROR: Candidate {cid} failed with exit code {result.returncode}!")
            sys.exit(result.returncode)

        # Verification of outputs
        if not best_ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found after run: {best_ckpt}")
        if not val_summary_path.exists():
            raise FileNotFoundError(f"Validation summary not found: {val_summary_path}")
        if not val_preds_path.exists():
            raise FileNotFoundError(f"Validation predictions not found: {val_preds_path}")

        # Verify predictions count
        with open(val_preds_path) as f:
            lines = [l for l in f if l.strip()]
        val_samples_count = len(lines) - 1 # minus header
        if val_samples_count != 560:
            raise ValueError(f"Expected 560 validation predictions, got {val_samples_count}!")

        ckpt_sha256 = sha256_file(best_ckpt)
        with open(val_summary_path) as f:
            val_metrics = json.load(f)

        record = {
            "candidate_id": cid,
            "name": cname,
            "backbone": model_info["backbone"],
            "params": model_info["params"],
            "learning_rate": model_info["lr"],
            "resolution": 224,
            "seed": 42,
            "epochs": 20,
            "training_time_minutes": elapsed_min,
            "checkpoint_path": str(best_ckpt),
            "checkpoint_sha256": ckpt_sha256,
            "val_samples_evaluated": val_samples_count,
            "test_evaluated": False,
            "val_metrics": val_metrics
        }

        # Update scoreboard
        scoreboard = [item for item in scoreboard if item["candidate_id"] != cid]
        scoreboard.append(record)
        with open(SCOREBOARD_FILE, "w") as f:
            json.dump(scoreboard, f, indent=2)

        print(f"\n[DONE] Candidate {cid} ({cname}) completed in {elapsed_min:.2f} minutes.")
        print(f"  Val Macro-F1: {val_metrics.get('macro_f1', 0)*100:.2f}% | Val Acc: {val_metrics.get('accuracy', 0)*100:.2f}%")
        print(f"  Checkpoint SHA-256: {ckpt_sha256}")

    print("\n" + "=" * 70)
    print("ALL TRACK A CANDIDATES COMPLETED SUCCESSFULLY!")
    print(f"Scoreboard saved to: {SCOREBOARD_FILE}")
    print("=" * 70)

if __name__ == "__main__":
    main()
