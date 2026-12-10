"""Sequential runner for Project V10 Milestone M1: Native 9-Class ConvNeXt-Small (224x224 and 384x384, Seed 42)."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON_BIN = str(ROOT / ".venv/bin/python")

RUNS = [
    {
        "id": "M1_B01_convnext_small_224_seed42",
        "config": "configs/clean_9class_convnext_small_224.yaml",
        "output_dir": "outputs/clean_9class_convnext_small_224_seed42",
        "resolution": 224,
    },
    {
        "id": "M1_convnext_small_384_seed42",
        "config": "configs/clean_9class_convnext_small_384.yaml",
        "output_dir": "outputs/clean_9class_convnext_small_384_seed42",
        "resolution": 384,
    },
]


def main() -> int:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["NO_ALBUMENTATIONS_UPDATE"] = "1"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    scoreboard = []
    for run in RUNS:
        out_dir = ROOT / run["output_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_file = out_dir / "val_evaluation_summary.json"
        log_file = out_dir / "train.log"

        if summary_file.exists() and (out_dir / "best_model.pth").exists():
            print(f"[SKIP] {run['id']} already completed: {summary_file}")
        else:
            print(f"\n[START] {run['id']} ({run['config']}) -> logging to {log_file}", flush=True)
            t0 = time.time()
            cmd = [
                PYTHON_BIN,
                str(ROOT / "src/train.py"),
                "--config",
                str(ROOT / run["config"]),
                "--no-test-eval",
            ]
            with open(log_file, "w", encoding="utf-8") as lf:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    lf.write(line)
                    lf.flush()
                ret = proc.wait()
            elapsed_min = (time.time() - t0) / 60.0
            if ret != 0:
                print(f"[ERROR] {run['id']} exited with code {ret} after {elapsed_min:.2f} min", flush=True)
                return ret
            print(f"[DONE] {run['id']} finished in {elapsed_min:.2f} min", flush=True)

        with open(summary_file, "r", encoding="utf-8") as sf:
            summary = json.load(sf)
        scoreboard.append({"run_id": run["id"], "resolution": run["resolution"], "summary": summary})
        with open(ROOT / "outputs/v10_m1_training_scoreboard.json", "w", encoding="utf-8") as scf:
            json.dump(scoreboard, scf, indent=2)

    print("\n=== ALL V10 M1 RUNS COMPLETED SUCCESSFULLY ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
