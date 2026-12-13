#!/usr/bin/env python3
"""
scripts/run_v10_m3_option_b.py

Option B Sequential Multi-Seed Runner for Milestone M3.
Preserves:
  - Completed M3-01 (B01 ConvNeXt-Small, Seed 42, 88.35% Macro-F1)
  - Interrupted M3-02 (B05 Swin-Tiny, Seed 42, Ep 18/25 archived separately)
  - B08a / B08b authentic RETFound CFP (pending gated HF download)

Executes 8 approved 25-epoch FP32 runs sequentially using one GPU in offline HF cache mode:
  1. B05 Swin-Tiny       | Seed 42 (fresh 25-epoch restart)
  2. B02 EfficientNet-B3 | Seed 42
  3. B01 ConvNeXt-Small  | Seed 1337
  4. B05 Swin-Tiny       | Seed 1337
  5. B02 EfficientNet-B3 | Seed 1337
  6. B01 ConvNeXt-Small  | Seed 2026
  7. B05 Swin-Tiny       | Seed 2026
  8. B02 EfficientNet-B3 | Seed 2026
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ARTIFACT_DIR = Path("/home/silentbyte/.gemini/antigravity/brain/4633d2a9-a207-4554-9380-a64e0b507f89")
STATUS_FILE = ARTIFACT_DIR / "M3_EXECUTION_STATUS.md"
SCOREBOARD_FILE = Path("outputs/v10_m3_option_b_scoreboard.json")
VRAM_CEILING_MIB = 3600.0

PRESERVED_M3_01 = {
    "run_id": 0,
    "queue_order": "Preserved",
    "matrix_id": "M3-01",
    "candidate_id": "B01",
    "name": "ConvNeXt-Small",
    "seed": 42,
    "config_path": "configs/m3_clean_9class_b01_convnext_small_224_seed42.yaml",
    "output_dir": "outputs/m3_clean_9class_b01_convnext_small_224_seed42",
}

OPTION_B_QUEUE = [
    {
        "run_id": 1,
        "queue_order": "1 / 8",
        "matrix_id": "M3-02",
        "candidate_id": "B05",
        "name": "Swin-Tiny",
        "seed": 42,
        "config_path": "configs/m3_clean_9class_b05_swin_tiny_224_seed42.yaml",
        "output_dir": "outputs/m3_clean_9class_b05_swin_tiny_224_seed42",
    },
    {
        "run_id": 2,
        "queue_order": "2 / 8",
        "matrix_id": "M3-04",
        "candidate_id": "B02",
        "name": "EfficientNet-B3",
        "seed": 42,
        "config_path": "configs/m3_clean_9class_b02_efficientnet_b3_224_seed42.yaml",
        "output_dir": "outputs/m3_clean_9class_b02_efficientnet_b3_224_seed42",
    },
    {
        "run_id": 3,
        "queue_order": "3 / 8",
        "matrix_id": "M3-05",
        "candidate_id": "B01",
        "name": "ConvNeXt-Small",
        "seed": 1337,
        "config_path": "configs/m3_clean_9class_b01_convnext_small_224_seed1337.yaml",
        "output_dir": "outputs/m3_clean_9class_b01_convnext_small_224_seed1337",
    },
    {
        "run_id": 4,
        "queue_order": "4 / 8",
        "matrix_id": "M3-06",
        "candidate_id": "B05",
        "name": "Swin-Tiny",
        "seed": 1337,
        "config_path": "configs/m3_clean_9class_b05_swin_tiny_224_seed1337.yaml",
        "output_dir": "outputs/m3_clean_9class_b05_swin_tiny_224_seed1337",
    },
    {
        "run_id": 5,
        "queue_order": "5 / 8",
        "matrix_id": "M3-08",
        "candidate_id": "B02",
        "name": "EfficientNet-B3",
        "seed": 1337,
        "config_path": "configs/m3_clean_9class_b02_efficientnet_b3_224_seed1337.yaml",
        "output_dir": "outputs/m3_clean_9class_b02_efficientnet_b3_224_seed1337",
    },
    {
        "run_id": 6,
        "queue_order": "6 / 8",
        "matrix_id": "M3-09",
        "candidate_id": "B01",
        "name": "ConvNeXt-Small",
        "seed": 2026,
        "config_path": "configs/m3_clean_9class_b01_convnext_small_224_seed2026.yaml",
        "output_dir": "outputs/m3_clean_9class_b01_convnext_small_224_seed2026",
    },
    {
        "run_id": 7,
        "queue_order": "7 / 8",
        "matrix_id": "M3-10",
        "candidate_id": "B05",
        "name": "Swin-Tiny",
        "seed": 2026,
        "config_path": "configs/m3_clean_9class_b05_swin_tiny_224_seed2026.yaml",
        "output_dir": "outputs/m3_clean_9class_b05_swin_tiny_224_seed2026",
    },
    {
        "run_id": 8,
        "queue_order": "8 / 8",
        "matrix_id": "M3-12",
        "candidate_id": "B02",
        "name": "EfficientNet-B3",
        "seed": 2026,
        "config_path": "configs/m3_clean_9class_b02_efficientnet_b3_224_seed2026.yaml",
        "output_dir": "outputs/m3_clean_9class_b02_efficientnet_b3_224_seed2026",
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
        branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output(["git", "status", "--short"], text=True).strip()
        return {"branch": branch, "commit": commit, "working_tree_status": status}
    except Exception as exc:
        return {"error": str(exc)}


def is_run_completed(run: dict) -> bool:
    out_dir = Path(run["output_dir"])
    ckpt = out_dir / "best_model.pth"
    summary = out_dir / "val_evaluation_summary.json"
    preds = out_dir / "val_predictions.csv"
    hist = out_dir / "training_history.json"
    cfg_res = out_dir / "config_resolved.yaml"
    if not all(p.exists() for p in (ckpt, summary, preds, hist, cfg_res)):
        return False
    try:
        lines = [l for l in preds.read_text().splitlines() if l.strip()]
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
    out_dir = Path(run["output_dir"])
    ckpt = out_dir / "best_model.pth"
    summary = json.loads((out_dir / "val_evaluation_summary.json").read_text())
    m = summary.get("val_metrics_at_best_epoch", {})
    return {
        "run_id": run["run_id"],
        "queue_order": run["queue_order"],
        "matrix_id": run["matrix_id"],
        "candidate_id": run["candidate_id"],
        "name": run["name"],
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


def update_status_file(records: dict, active_id: int = None):
    all_runs = [PRESERVED_M3_01] + OPTION_B_QUEUE
    done_new = sum(1 for r in OPTION_B_QUEUE if records[r["run_id"]].get("status") == "COMPLETED")
    total_done = 1 + done_new
    pct = (total_done / 9.0) * 100.0
    bar_filled = int(round(pct / 5.0))
    bar = "█" * bar_filled + "░" * (20 - bar_filled)

    if active_id is not None:
        r_act = records[active_id]
        active_desc = f"Option B Run {r_act['queue_order']} (`{r_act['matrix_id']}` {r_act['name']}, Seed {r_act['seed']})"
        queue_state = "ACTIVE / TRAINING (OPTION B)"
    elif done_new == 8:
        active_desc = "All 9 Option B Runs Completed (8 new + M3-01 preserved)"
        queue_state = "COMPLETED (OPTION B)"
    else:
        active_desc = "Idle / Ready"
        queue_state = "PAUSED"

    lines = [
        "# Milestone M3 — Multi-Seed Training Execution Status (Option B)",
        "**Live Execution Telemetry & Milestone M3 Option B Scoreboard**  ",
        "*Project V10 · Native 9-Class Posterior Fundus Classification (`research/v10-native-9class`)*\n",
        "---",
        "",
        "## 1. Overall Queue Progress",
        "",
        f"- **Queue Status:** **{queue_state}**",
        f"- **Option B Progress:** `{done_new} / 8` approved new runs completed (`{total_done} / 9` total incl. preserved `M3-01`)",
        f"- **Active Run:** {active_desc}",
        "- **Active Device:** `NVIDIA GeForce RTX 3050 Laptop GPU` (`3,600 MiB` VRAM safety ceiling, pure FP32)",
        "- **Archived Interrupted Run:** `outputs/m3_clean_9class_b05_swin_tiny_224_seed42_interrupted_ep18/` (preserved untouched)",
        "- **RETFound (`B08a` / `B08b`):** Pending official gated HF checkpoint access (not blocking Option B)",
        "- **Test Quarantine:** **ENFORCED** (`evaluate_test: false`, `0` test accesses)",
        "",
        "```",
        f"[{bar}] {total_done} / 9 Total Option B Runs Completed ({pct:.1f}%)",
        "```",
        "",
        "---",
        "",
        "## 2. Option B Execution Matrix & Live Results",
        "",
        "| Order | Matrix ID | Candidate | Architecture | Seed | Status | Duration | Best Ep | Macro-F1 | Acc | Bal. Acc | Peak Alloc / Res VRAM | Checkpoint SHA-256 |",
        "|:---:|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|",
    ]

    for run in all_runs:
        rid = run["run_id"]
        rec = records[rid]
        st = rec.get("status", "QUEUED")
        if st == "COMPLETED":
            dur = f"{rec.get('training_time_minutes', 0):.1f} min"
            ep = f"{rec.get('best_epoch', 0)}/25"
            f1 = f"**{rec.get('macro_f1', 0)*100:.2f}%**"
            acc = f"{rec.get('accuracy', 0)*100:.2f}%"
            bacc = f"{rec.get('balanced_accuracy', 0)*100:.2f}%"
            pa = rec.get("peak_cuda_allocated_mib")
            pr = rec.get("peak_cuda_reserved_mib")
            vram = f"{pa:.0f} / {pr:.0f} MiB" if pa is not None else "*Legacy (unlogged)*"
            sha = f"`{rec.get('checkpoint_sha256', '')[:16]}...`"
            badge = "`COMPLETED` ✅"
        elif st == "IN_PROGRESS":
            dur = "*Training...*"
            ep = "—"
            f1 = "—"
            acc = "—"
            bacc = "—"
            vram = "—"
            sha = "—"
            badge = "**`IN_PROGRESS`** 🔄"
        elif st == "FAILED":
            dur = "—"
            ep = "—"
            f1 = "—"
            acc = "—"
            bacc = "—"
            vram = "—"
            sha = "—"
            badge = "**`FAILED`** ❌"
        else:
            dur = "—"
            ep = "—"
            f1 = "—"
            acc = "—"
            bacc = "—"
            vram = "—"
            sha = "*Pending*"
            badge = "`QUEUED`"
        lines.append(
            f"| {run['queue_order']} | **{run['matrix_id']}** | **{run['candidate_id']}** | {run['name']} | {run['seed']} | {badge} | {dur} | {ep} | {f1} | {acc} | {bacc} | {vram} | {sha} |"
        )

    lines.append("\n---\n")
    lines.append("## 3. Interim 3-Seed Statistics (Option B Architectures)\n")
    lines.append("| Candidate | Architecture | Seed 42 F1 | Seed 1337 F1 | Seed 2026 F1 | Mean Macro-F1 | Sample Std ($s$) |")
    lines.append("|:---:|:---|:---:|:---:|:---:|:---:|:---:|")

    cand_runs = {
        "B01": ("ConvNeXt-Small", [0, 3, 6]),
        "B05": ("Swin-Tiny", [1, 4, 7]),
        "B02": ("EfficientNet-B3", [2, 5, 8]),
    }
    for cid, (cname, rids) in cand_runs.items():
        vals = []
        cells = []
        for rid in rids:
            rec = records[rid]
            if rec.get("status") == "COMPLETED":
                v = rec["macro_f1"] * 100.0
                vals.append(v)
                cells.append(f"{v:.2f}%")
            else:
                cells.append("—")
        if len(vals) == 3:
            mean_v = sum(vals) / 3.0
            std_v = (sum((x - mean_v) ** 2 for x in vals) / 2.0) ** 0.5
            m_str = f"**{mean_v:.2f}%**"
            s_str = f"± {std_v:.2f} pp"
        elif vals:
            mean_v = sum(vals) / len(vals)
            m_str = f"*{mean_v:.2f}% ({len(vals)}/3)*"
            s_str = "—"
        else:
            m_str = "—"
            s_str = "—"
        lines.append(f"| **{cid}** | {cname} | {cells[0]} | {cells[1]} | {cells[2]} | {m_str} | {s_str} |")

    lines.append("\n---\n*Live Option B telemetry updated after every completed experiment.*")
    STATUS_FILE.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Option B Multi-Seed Runner")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    SCOREBOARD_FILE.parent.mkdir(parents=True, exist_ok=True)
    git_info = get_git_info()

    records = {}
    if not is_run_completed(PRESERVED_M3_01):
        raise RuntimeError("Preserved M3-01 failed verification!")
    records[0] = load_run_results(PRESERVED_M3_01, git_info={"note": "Historical pre-recovery M3-01 preserved"})

    for run in OPTION_B_QUEUE:
        rid = run["run_id"]
        if is_run_completed(run):
            records[rid] = load_run_results(run, git_info=git_info)
        else:
            records[rid] = {
                "run_id": rid,
                "queue_order": run["queue_order"],
                "matrix_id": run["matrix_id"],
                "candidate_id": run["candidate_id"],
                "name": run["name"],
                "seed": run["seed"],
                "status": "QUEUED",
            }

    update_status_file(records)
    if args.dry_run:
        print("Option B Dry Run:")
        print(f"  Preserved M3-01: COMPLETED (F1={records[0]['macro_f1']*100:.2f}%)")
        for r in OPTION_B_QUEUE:
            print(f"  Order {r['queue_order']} | {r['matrix_id']} | {r['candidate_id']} {r['name']} | Seed {r['seed']} | Status={records[r['run_id']]['status']}")
        return

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    python_bin = sys.executable

    print("=" * 78)
    print("STARTING V10 M3 OPTION B EXECUTION QUEUE (8 APPROVED RUNS, OFFLINE CACHE)")
    print(f"Git Branch: {git_info.get('branch')} | Commit: {git_info.get('commit')}")
    print("=" * 78)

    for run in OPTION_B_QUEUE:
        rid = run["run_id"]
        out_dir = Path(run["output_dir"])
        if is_run_completed(run):
            print(f"[SKIP] {run['matrix_id']} ({run['name']}, Seed {run['seed']}) already completed.")
            records[rid] = load_run_results(run, git_info=git_info)
            update_status_file(records)
            continue

        print("\n" + "#" * 78)
        print(f"LAUNCHING OPTION B RUN {run['queue_order']}: {run['matrix_id']} | {run['candidate_id']} ({run['name']}) | Seed {run['seed']}")
        print(f"Config: {run['config_path']} -> Output: {out_dir}")
        print("#" * 78 + "\n", flush=True)

        records[rid]["status"] = "IN_PROGRESS"
        update_status_file(records, active_id=rid)

        resume_arg = []
        latest_ckpt = out_dir / "latest_checkpoint.pth"
        if latest_ckpt.exists():
            print(f"Found intermediate checkpoint {latest_ckpt}; resuming offline...", flush=True)
            resume_arg = ["--resume", str(latest_ckpt)]

        cmd = [python_bin, "src/train.py", "--config", run["config_path"]] + resume_arg
        t0 = time.perf_counter()
        result = subprocess.run(cmd, env=env)
        wall_min = (time.perf_counter() - t0) / 60.0

        if result.returncode != 0 or not is_run_completed(run):
            print(f"\nERROR: Option B Run {run['queue_order']} ({run['matrix_id']}) failed (returncode={result.returncode})!", flush=True)
            records[rid]["status"] = "FAILED"
            update_status_file(records)
            sys.exit(result.returncode or 1)

        res = load_run_results(run, git_info=git_info)
        res["runner_wall_minutes"] = wall_min

        # Protocol & VRAM safety ceiling check
        alloc = res.get("peak_cuda_allocated_mib")
        resv = res.get("peak_cuda_reserved_mib")
        if (alloc is not None and alloc > VRAM_CEILING_MIB) or (resv is not None and resv > VRAM_CEILING_MIB):
            print(f"PROTOCOL VIOLATION: VRAM exceeded {VRAM_CEILING_MIB} MiB (alloc={alloc}, res={resv})", flush=True)
            records[rid] = res
            records[rid]["status"] = "FAILED"
            update_status_file(records)
            sys.exit(2)
        if res.get("numerical_instability_events", 0) != 0:
            print(f"PROTOCOL VIOLATION: Non-finite events={res.get('numerical_instability_events')}", flush=True)
            records[rid] = res
            records[rid]["status"] = "FAILED"
            update_status_file(records)
            sys.exit(3)

        records[rid] = res
        update_status_file(records)

        scoreboard = [records[r["run_id"]] for r in [PRESERVED_M3_01] + OPTION_B_QUEUE if records[r["run_id"]].get("status") == "COMPLETED"]
        SCOREBOARD_FILE.write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")

        print(
            f"\n[DONE] {run['matrix_id']} ({run['name']}, Seed {run['seed']}) in {wall_min:.2f} min | "
            f"Macro-F1: {res['macro_f1']*100:.2f}% | Peak VRAM alloc/res: {alloc:.1f}/{resv:.1f} MiB | "
            f"SHA-256: {res['checkpoint_sha256'][:16]}...",
            flush=True,
        )

    print("\n" + "=" * 78)
    print("ALL 8 OPTION B EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print(f"Scoreboard: {SCOREBOARD_FILE} | Status: {STATUS_FILE}")
    print("=" * 78)


if __name__ == "__main__":
    main()
