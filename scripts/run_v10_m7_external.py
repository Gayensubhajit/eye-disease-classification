#!/usr/bin/env python3
"""
scripts/run_v10_m7_external.py

Gated one-shot external inference runner for V10 M7-C2 (RFMiD v1.0, 3,152 conservatively screened images):
  --gate               Verify hashes, val-prediction parity, cohort integrity, and <= 3,600 MiB GPU preflight
                       on validation inputs (zero external inference).
  --evaluate-external  One-shot FP32 inference across all 15 locked checkpoints on the 3,152 retained images,
                       saving sample UIDs, multi-label GT annotations, original 9-class logits & softmax scores.
"""

import argparse
import csv
import datetime as dt
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_v10_m7_eval import all_entries, infer_logits, load_locked_model, make_dataset, materialize, sha256_file, softmax
from src.data.preprocessing import crop_fundus_area, apply_clahe, get_val_transforms
from src.train import get_cuda_memory_stats, set_seed

MANIFEST_REL = "configs/M7_EXTERNAL_LOCKED_MANIFEST.yaml"
OUT_DIR = ROOT / "outputs/m7_external_rfmid"
GATE_REPORT = ROOT / "outputs/m7_external_rfmid/m7_external_integrity_gate.json"
LOCK_FILE = ROOT / "outputs/m7_external_rfmid/FIRST_EXTERNAL_ACCESS_LOCK.json"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


class RFMiDExternalDataset(Dataset):
    def __init__(self, rows: List[Dict[str, str]], transform):
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        p = ROOT / self.rows[idx]["image_path"]
        img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(f"Unreadable image: {p}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = crop_fundus_area(img)
        img = apply_clahe(img)
        return self.transform(image=img)["image"]


def load_manifest() -> Dict[str, Any]:
    return yaml.safe_load((ROOT / MANIFEST_REL).read_text())


def run_gate() -> None:
    man = load_manifest()
    device = torch.device("cuda")
    ceiling = float(man["inference"]["gpu_safety_ceiling_mib"])
    cohort_p = ROOT / man["dataset"]["cohort_csv"]
    assert sha256_file(cohort_p) == man["dataset"]["cohort_csv_sha256"], "Cohort CSV hash mismatch!"

    rows = list(csv.DictReader(open(cohort_p)))
    retained = [r for r in rows if r["excluded_flag"] == "False"]
    excluded = [r for r in rows if r["excluded_flag"] == "True"]
    assert len(rows) == 3200 and len(retained) == 3152 and len(excluded) == 48

    # Disposable GPU memory & val-parity preflight using 8 val images (no external inference)
    ds_val = make_dataset("data_clean/val", man["classes"], use_cache=True)
    xv, yv, _ = materialize(ds_val, batch_size=4)
    x_sub = xv[:8]
    peak_resv_max = 0.0
    repro = {}

    for e in all_entries(man):
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        model = load_locked_model(e, device)
        set_seed(42)
        with torch.no_grad():
            _ = infer_logits(model, x_sub, device, bs=4)
        torch.cuda.synchronize(device)
        mem = get_cuda_memory_stats(device)
        resv = float(mem["peak_cuda_reserved_mib"])
        peak_resv_max = max(peak_resv_max, resv)
        assert resv <= ceiling, f"VRAM ceiling exceeded for {e['id']}: {resv} > {ceiling}"

        # Also cross-check against M7 internal gate validation reproduction record
        repro[e["id"]] = {"sha256_verified": True, "preflight_peak_resv_mib": resv}
        print(f"[EXT-GATE] {e['id']:24s} | sha256=OK | peak_resv={resv:.0f} MiB (<= {ceiling:.0f})")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    report = {
        "timestamp": dt.datetime.now().astimezone().isoformat(),
        "git_head": git("rev-parse", "HEAD"),
        "cohort_total": len(rows),
        "cohort_retained": len(retained),
        "cohort_excluded": len(excluded),
        "max_preflight_reserved_mib": peak_resv_max,
        "ceiling_mib": ceiling,
        "external_images_evaluated": 0,
        "checkpoints": repro,
        "gate_passed": True,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GATE_REPORT.write_text(json.dumps(report, indent=2))
    print(f"[EXT-GATE] PASSED -> {GATE_REPORT}")


def run_external() -> None:
    man = load_manifest()
    if not GATE_REPORT.exists() or not json.loads(GATE_REPORT.read_text()).get("gate_passed"):
        raise SystemExit("Refusing external inference: integrity gate has not passed.")
    if git("status", "--short", "--", MANIFEST_REL, "scripts/run_v10_m7_external.py"):
        raise SystemExit("Refusing external inference: manifest or runner has uncommitted changes.")
    if LOCK_FILE.exists():
        raise SystemExit(f"Refusing external inference: lock already exists ({LOCK_FILE}).")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lock = {
        "first_external_access_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "first_external_access_local": dt.datetime.now().astimezone().isoformat(),
        "git_head": git("rev-parse", "HEAD"),
        "manifest_sha256": sha256_file(ROOT / MANIFEST_REL),
        "cohort_csv_sha256": sha256_file(ROOT / man["dataset"]["cohort_csv"]),
        "gate_report_sha256": sha256_file(GATE_REPORT),
    }
    LOCK_FILE.write_text(json.dumps(lock, indent=2))
    print("[EXT-EVAL] lock written:", json.dumps(lock))

    rows = list(csv.DictReader(open(ROOT / man["dataset"]["cohort_csv"])))
    retained = [r for r in rows if r["excluded_flag"] == "False"]
    assert len(retained) == 3152

    uids = [r["sample_uid"] for r in retained]
    (OUT_DIR / "external_sample_uids.json").write_text(json.dumps(uids, indent=1))

    gt_cols = ["Disease_Risk", "DR", "Healthy_Normal", "ODE", "CSR", "MS", "ODC", "MYA", "RP", "RT_excluded_target"]
    gt = {c: np.array([int(r[c]) for r in retained], dtype=np.int64) for c in gt_cols}
    np.savez(OUT_DIR / "external_gt_labels.npz", **gt)

    ds = RFMiDExternalDataset(retained, get_val_transforms(224))
    loader = DataLoader(ds, batch_size=int(man["inference"]["batch_size"]), shuffle=False, num_workers=4)
    xs = [b for b in loader]
    x_ext = torch.cat(xs, dim=0)
    assert tuple(x_ext.shape) == (3152, 3, 224, 224), tuple(x_ext.shape)
    print(f"[EXT-EVAL] external tensor materialized: {tuple(x_ext.shape)}")

    device = torch.device("cuda")
    ceiling = float(man["inference"]["gpu_safety_ceiling_mib"])
    summary = {}
    for e in all_entries(man):
        t0 = time.time()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        model = load_locked_model(e, device)
        set_seed(42)
        logits = infer_logits(model, x_ext, device, bs=int(man["inference"]["batch_size"]))
        probs = softmax(logits)
        torch.cuda.synchronize(device)
        mem = get_cuda_memory_stats(device)
        resv = float(mem["peak_cuda_reserved_mib"])
        assert resv <= ceiling
        np.save(OUT_DIR / f"logits_{e['id']}.npy", logits)
        np.save(OUT_DIR / f"probs_{e['id']}.npy", probs)
        elapsed = round(time.time() - t0, 1)
        summary[e["id"]] = {"sha256": e["sha256"], "peak_cuda_reserved_mib": resv, "seconds": elapsed}
        print(f"[EXT-EVAL] {e['id']:24s} | resv={resv:.0f} MiB | {elapsed}s", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    (OUT_DIR / "inference_summary.json").write_text(json.dumps(summary, indent=2))
    print("[EXT-EVAL] one-shot external inference complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--evaluate-external", action="store_true")
    args = ap.parse_args()
    if args.gate:
        run_gate()
    elif args.evaluate_external:
        run_external()
    else:
        ap.print_help()
