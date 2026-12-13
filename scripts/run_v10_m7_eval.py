#!/usr/bin/env python3
"""
scripts/run_v10_m7_eval.py

V10 M7 locked evaluation runner.

  --gate           Integrity gate. NEVER touches test images. Verifies checkpoint hashes, reloads every locked model
                   and reproduces its saved VALIDATION predictions, verifies on-the-fly preprocessing equals the
                   lossless cache, and checks the audited split manifest against the test directory by file path
                   listing only (no image decode).
  --evaluate-test  One-shot locked internal test inference. Refuses to run unless the locked manifest is committed
                   and unchanged, the gate report passed, and no previous first-access lock exists.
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
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import yaml

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_v10_m5c import build_m5c_model, load_manifest as load_m5c_manifest
from scripts.run_v10_m6 import build_m6_model, load_manifest as load_m6_manifest
from src.data.dataset import FundusDataset
from src.data.preprocessing import get_val_transforms
from src.models.backbone import build_model
from src.train import set_seed

MANIFEST_REL = "configs/M7_LOCKED_EVALUATION_MANIFEST.yaml"
OUT_DIR = ROOT / "outputs/m7_internal_test"
GATE_REPORT = ROOT / "outputs/m7_integrity_gate.json"
LOCK_FILE = OUT_DIR / "FIRST_ACCESS_LOCK.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_locked_manifest() -> Dict[str, Any]:
    return yaml.safe_load((ROOT / MANIFEST_REL).read_text())


def all_entries(man: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [e for fam in man["families"].values() for e in fam]


def load_locked_model(entry: Dict[str, Any], device: torch.device) -> torch.nn.Module:
    """Rebuild the exact architecture, verify checkpoint SHA-256, and load weights strictly."""
    ck_path = ROOT / entry["checkpoint"]
    actual = sha256_file(ck_path)
    if actual != entry["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {entry['id']}: {actual} != {entry['sha256']}")
    ckpt = torch.load(ck_path, map_location="cpu", weights_only=False)
    if entry["kind"] == "e2e":
        cfg = yaml.safe_load((ROOT / entry["config_resolved"]).read_text())
        cfg["model"]["pretrained"] = False
        model = build_model(cfg)
    else:
        if entry["kind"] == "selective_m5c":
            man = load_m5c_manifest()
            cond = [c for c in man["conditions"] if c["id"] == entry["builder_condition_id"]][0]
            model, _ = build_m5c_model(cond, man, torch.device("cpu"))
        else:
            man = load_m6_manifest()
            cond = [c for c in man["conditions"] if c["id"] == entry["builder_condition_id"]][0]
            model, _ = build_m6_model(cond, man, torch.device("cpu"))
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def make_dataset(split_dir: str, class_names: List[str], use_cache: bool = True) -> FundusDataset:
    ds = FundusDataset(
        ROOT / split_dir,
        class_names=class_names,
        transform=get_val_transforms(224),
        crop_fundus=True,
        apply_clahe_flag=True,
    )
    if not use_cache:
        ds.cache_dir = None
    return ds


def materialize(ds: FundusDataset, batch_size: int = 4) -> Tuple[torch.Tensor, np.ndarray, List[str]]:
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    paths = [str(p.relative_to(ROOT)) for p, _ in ds.samples]
    return torch.cat(xs), torch.cat(ys).numpy(), paths


@torch.no_grad()
def infer_logits(model: torch.nn.Module, x: torch.Tensor, device: torch.device, bs: int = 4) -> np.ndarray:
    out = []
    for i in range(0, len(x), bs):
        out.append(model(x[i : i + bs].to(device)).float().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def run_gate() -> None:
    man = load_locked_manifest()
    classes = man["classes"]
    device = torch.device("cuda")
    report: Dict[str, Any] = {"timestamp": dt.datetime.now().astimezone().isoformat(), "git_head": git("rev-parse", "HEAD"), "test_images_decoded": 0}

    # 1. val data + preprocessing equivalence (cache vs on-the-fly)
    ds_cached = make_dataset(man["dataset"]["val_dir"], classes, use_cache=True)
    ds_live = make_dataset(man["dataset"]["val_dir"], classes, use_cache=False)
    assert ds_cached.cache_dir is not None and ds_live.cache_dir is None
    assert len(ds_cached) == 560
    idxs = list(range(0, 560, 14))
    max_diff = 0.0
    for i in idxs:
        a, la = ds_cached[i]
        b, lb = ds_live[i]
        assert la == lb
        max_diff = max(max_diff, float((a - b).abs().max()))
    report["preprocessing_cache_vs_live"] = {"n_checked": len(idxs), "max_abs_tensor_diff": max_diff}
    print(f"[GATE] cache vs on-the-fly preprocessing: {len(idxs)} val images, max abs diff = {max_diff}")

    xv, yv, vpaths = materialize(ds_cached)
    report["val_class_order"] = classes
    report["val_n"] = int(len(yv))

    # 2. Reproduce saved val predictions for every locked checkpoint
    repro = {}
    for e in all_entries(man):
        t0 = time.time()
        model = load_locked_model(e, device)
        set_seed(42)
        logits = infer_logits(model, xv, device)
        probs = softmax(logits)
        pred = probs.argmax(1)
        rows = list(csv.DictReader(open(ROOT / e["val_predictions"])))
        saved_pred = np.array([int(r["predicted_label_idx"]) for r in rows])
        saved_true = np.array([int(r["true_label_idx"]) for r in rows])
        saved_paths = [r["image_path"] for r in rows]
        saved_prob = np.array([[float(r[f"prob_{c}"]) for c in classes] for r in rows])
        repro[e["id"]] = {
            "sha256_verified": True,
            "labels_match": bool(np.array_equal(saved_true, yv)),
            "paths_match": saved_paths == [p for p in vpaths],
            "argmax_agreement": float((pred == saved_pred).mean()),
            "n_disagree": int((pred != saved_pred).sum()),
            "max_abs_prob_diff": float(np.abs(probs - saved_prob).max()),
            "params": int(sum(p.numel() for p in model.parameters())),
        }
        print(f"[GATE] {e['id']:24s} agree={repro[e['id']]['argmax_agreement']*100:.2f}% maxdProb={repro[e['id']]['max_abs_prob_diff']:.2e} paths={repro[e['id']]['paths_match']} ({time.time()-t0:.0f}s)")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    report["val_reproduction"] = repro

    # 3. test directory vs audited split manifest by FILE LISTING only (no image decode)
    rows = list(csv.DictReader(open(ROOT / man["dataset"]["audited_split_manifest"])))
    mtest = {r["clean_image_path"] for r in rows if r["split"] == "test"}
    disk = set()
    for cdir in (ROOT / man["dataset"]["test_dir"]).iterdir():
        for f in cdir.iterdir():
            disk.add(f"{cdir.name}/{f.name}")
    native = {p for p in disk if not p.startswith("Pterygium/")}
    sup = {c: sum(1 for p in native if p.startswith(c + "/")) for c in classes}
    report["test_listing"] = {
        "manifest_test_rows": len(mtest),
        "disk_files": len(disk),
        "listing_equal_manifest": disk == mtest,
        "native_nine_class_files": len(native),
        "class_support": sup,
        "support_matches_locked_manifest": sup == man["dataset"]["expected_class_support"],
        "pterygium_files_excluded": len(disk) - len(native),
    }
    print("[GATE] test listing:", json.dumps(report["test_listing"]))

    ok = (
        max_diff == 0.0
        and all(v["labels_match"] and v["paths_match"] for v in repro.values())
        and all(v["n_disagree"] <= 2 for v in repro.values())
        and report["test_listing"]["listing_equal_manifest"]
        and report["test_listing"]["support_matches_locked_manifest"]
        and report["test_listing"]["native_nine_class_files"] == 561
    )
    report["gate_passed"] = bool(ok)
    GATE_REPORT.write_text(json.dumps(report, indent=2))
    print("[GATE] PASSED" if ok else "[GATE] FAILED", f"-> {GATE_REPORT}")
    if not ok:
        sys.exit(1)


def run_test() -> None:
    man = load_locked_manifest()
    classes = man["classes"]
    # --- hard preconditions
    if not GATE_REPORT.exists() or not json.loads(GATE_REPORT.read_text()).get("gate_passed"):
        raise SystemExit("Refusing test access: integrity gate has not passed.")
    if git("status", "--short", "--", MANIFEST_REL, "scripts/run_v10_m7_eval.py"):
        raise SystemExit("Refusing test access: manifest/eval code not committed or modified.")
    if git("log", "-1", "--format=%H", "--", MANIFEST_REL) == "":
        raise SystemExit("Refusing test access: manifest has no commit.")
    if LOCK_FILE.exists():
        raise SystemExit(f"Refusing test access: first-access lock already exists ({LOCK_FILE}). Single-shot protocol.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    lock = {
        "first_m7_test_access_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "first_m7_test_access_local": dt.datetime.now().astimezone().isoformat(),
        "git_head": git("rev-parse", "HEAD"),
        "git_manifest_commit": git("log", "-1", "--format=%H", "--", MANIFEST_REL),
        "manifest_sha256": sha256_file(ROOT / MANIFEST_REL),
        "gate_report_sha256": sha256_file(GATE_REPORT),
    }
    LOCK_FILE.write_text(json.dumps(lock, indent=2))  # written BEFORE any test image is decoded
    print("[M7] first-access lock written:", json.dumps(lock))

    ds = make_dataset(man["dataset"]["test_dir"], classes, use_cache=True)
    assert ds.cache_dir is None, "unexpected cache for test split"
    assert len(ds) == 561, f"expected 561 native test images, got {len(ds)}"
    x, y, paths = materialize(ds)
    sup = {classes[i]: int((y == i).sum()) for i in range(9)}
    assert sup == man["dataset"]["expected_class_support"], sup
    np.save(OUT_DIR / "test_labels.npy", y)
    (OUT_DIR / "test_sample_ids.json").write_text(json.dumps(paths, indent=1))
    print(f"[M7] test tensors materialized: {tuple(x.shape)}; support={sup}")

    summary = {}
    for e in all_entries(man):
        t0 = time.time()
        model = load_locked_model(e, device)
        set_seed(42)
        logits = infer_logits(model, x, device)
        np.save(OUT_DIR / f"logits_{e['id']}.npy", logits)
        probs = softmax(logits)
        pred = probs.argmax(1)
        acc = float((pred == y).mean())
        summary[e["id"]] = {"accuracy": acc, "sha256": e["sha256"], "seconds": round(time.time() - t0, 1)}
        print(f"[M7] {e['id']:24s} acc={acc*100:.2f}% ({time.time()-t0:.0f}s)")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    (OUT_DIR / "inference_summary.json").write_text(json.dumps(summary, indent=2))
    print("[M7] one-shot inference complete; no further model inference is permitted.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--evaluate-test", action="store_true")
    a = ap.parse_args()
    if a.gate:
        run_gate()
    elif a.evaluate_test:
        run_test()
    else:
        ap.print_help()
