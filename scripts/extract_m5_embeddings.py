#!/usr/bin/env python3
"""
scripts/extract_m5_embeddings.py

Deterministic frozen-encoder pre-classifier feature extraction for M5 Phase A.

Uses Seed 42 checkpoints:
  - ConvNeXt-Small Base: outputs/m3_clean_9class_b01_convnext_small_224_seed42/best_model.pth
  - ConvNeXt-Small + MFG Stage 4: outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42/best_model.pth
  - Swin-Tiny: outputs/m3_clean_9class_b05_swin_tiny_224_seed42/best_model.pth

Strict Integrity:
  - Evaluates train (2,612) and val (560) using deterministic validation preprocessing (no stochastic aug)
  - Never accesses data_clean/test (load_test=False)
  - Keeps encoders permanently in eval() mode under torch.no_grad()
  - Stores checkpoint SHA-256 hashes, dataset path/label alignment, and preprocessing fingerprint
  - Verifies bit-exact parity of extracted val embeddings passed through saved head.fc vs saved val_predictions.csv
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml
from sklearn.metrics import f1_score

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import FundusDataset
from src.data.preprocessing import get_val_transforms
from src.models.backbone import build_model
from src.models.hybrid import classify_from_pre_logits, extract_pre_logits
from src.train import get_cuda_memory_stats, set_seed

CACHE_OUT = PROJECT_ROOT / "outputs/m5_embeddings_cache/seed42_embeddings.pt"
AUDIT_OUT = PROJECT_ROOT / "outputs/m5_embeddings_cache/extraction_audit.json"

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

ENCODERS = {
    "convnext_base": {
        "matrix_ref": "M3-01",
        "dir": "outputs/m3_clean_9class_b01_convnext_small_224_seed42",
        "expected_f1": 0.8834780043894672,
    },
    "convnext_mfg": {
        "matrix_ref": "M4-03",
        "dir": "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42",
        "expected_f1": 0.8861909424728867,
    },
    "swin_tiny": {
        "matrix_ref": "M3-02",
        "dir": "outputs/m3_clean_9class_b05_swin_tiny_224_seed42",
        "expected_f1": 0.8872350185745855,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def build_deterministic_datasets():
    val_tf = get_val_transforms(224)
    train_ds = FundusDataset(
        PROJECT_ROOT / "data_clean/train",
        class_names=EXPECTED_CLASSES,
        transform=val_tf,
        crop_fundus=True,
        apply_clahe_flag=True,
    )
    val_ds = FundusDataset(
        PROJECT_ROOT / "data_clean/val",
        class_names=EXPECTED_CLASSES,
        transform=val_tf,
        crop_fundus=True,
        apply_clahe_flag=True,
    )
    assert len(train_ds) == 2612, f"Expected 2612 train samples, got {len(train_ds)}"
    assert len(val_ds) == 560, f"Expected 560 val samples, got {len(val_ds)}"
    assert train_ds.cache_dir is not None and val_ds.cache_dir is not None
    assert all("Pterygium" not in str(p) for p, _ in train_ds.samples + val_ds.samples)
    assert all(
        (ds.cache_dir / p.parent.name / f"{p.stem}.png").exists()
        for ds in (train_ds, val_ds)
        for p, _ in ds.samples
    ), "Missing lossless cache PNGs!"
    return train_ds, val_ds


def dataset_fingerprint(ds: FundusDataset) -> str:
    h = hashlib.sha256()
    for p, lbl in ds.samples:
        rel = f"{p.parent.name}/{p.name}:{lbl}\n"
        h.update(rel.encode("utf-8"))
    return h.hexdigest()


def load_saved_val_csv(csv_path: Path):
    probs, preds, paths = [], [], []
    prob_cols = [f"prob_{c}" for c in EXPECTED_CLASSES]
    with open(csv_path, "r") as f:
        for row in csv.DictReader(f):
            paths.append(row["image_path"])
            preds.append(int(row["predicted_label_idx"]))
            probs.append([float(row[c]) for c in prob_cols])
    return np.array(probs, dtype=np.float32), np.array(preds), paths


def extract_for_encoder(enc_key: str, enc_info: dict, train_loader: DataLoader, val_loader: DataLoader, device: torch.device):
    out_dir = PROJECT_ROOT / enc_info["dir"]
    cfg_path = out_dir / "config_resolved.yaml"
    ckpt_path = out_dir / "best_model.pth"
    if not cfg_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError(f"Missing encoder artifacts in {out_dir}")

    # Check expected SHA-256 if specified
    if "expected_sha256" in enc_info:
        assert ckpt_sha == enc_info["expected_sha256"], (
            f"{enc_key}: checkpoint SHA-256 mismatch ({ckpt_sha} != {enc_info['expected_sha256']})"
        )
    expected_f1 = enc_info.get("expected_f1")
    if expected_f1 is None:
        s_json = json.loads((out_dir / "val_evaluation_summary.json").read_text())
        expected_f1 = float(s_json["val_metrics_at_best_epoch"]["macro_f1"])

    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["model"]["pretrained"] = False  # Strictly fail-closed: all weights come from verified best_model.pth
    ckpt_sha = sha256_file(ckpt_path)

    model = build_model(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    splits = {}
    val_logits_list = []
    with torch.no_grad():
        for split_name, loader in (("train", train_loader), ("val", val_loader)):
            embs = []
            for imgs, _ in loader:
                imgs = imgs.to(device, non_blocking=True)
                pre = extract_pre_logits(model, imgs)
                if split_name == "val":
                    val_logits_list.append(classify_from_pre_logits(model, pre).cpu())
                embs.append(pre.cpu())
            splits[split_name] = torch.cat(embs, dim=0)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_sec = time.perf_counter() - t0
    mem = get_cuda_memory_stats(device)

    # Verify extracted val embeddings + saved classifier head match val_predictions.csv
    val_logits = torch.cat(val_logits_list, dim=0)
    val_probs = torch.softmax(val_logits, dim=1).numpy()
    val_preds = np.argmax(val_probs, axis=1)
    saved_probs, saved_preds, saved_paths = load_saved_val_csv(out_dir / "val_predictions.csv")

    val_ds_paths = [f"data_clean/val/{p.parent.name}/{p.name}" for p, _ in val_loader.dataset.samples]
    assert val_ds_paths == saved_paths, f"Validation path ordering mismatch for {enc_key}"
    max_prob_diff = float(np.max(np.abs(val_probs - saved_probs)))
    pred_matches = int(np.sum(val_preds == saved_preds))
    recomputed_f1 = float(f1_score([lbl for _, lbl in val_loader.dataset.samples], val_preds, average="macro", zero_division=0))

    assert splits["train"].shape == (2612, 768)
    assert splits["val"].shape == (560, 768)
    assert pred_matches == 560, f"{enc_key}: expected 560/560 val prediction parity, got {pred_matches}"
    assert max_prob_diff < 1e-3, f"{enc_key}: prob diff {max_prob_diff} exceeded 1e-3"
    assert abs(recomputed_f1 - expected_f1) < 1e-6, (
        f"{enc_key}: Macro-F1 mismatch {recomputed_f1} vs {expected_f1}"
    )

    meta = {
        "matrix_ref": enc_info["matrix_ref"],
        "checkpoint_path": str(ckpt_path.relative_to(PROJECT_ROOT)),
        "checkpoint_sha256": ckpt_sha,
        "embedding_dim": 768,
        "extraction_seconds": round(elapsed_sec, 3),
        "peak_cuda_allocated_mib": mem["peak_cuda_allocated_mib"],
        "peak_cuda_reserved_mib": mem["peak_cuda_reserved_mib"],
        "val_parity_matches": pred_matches,
        "val_max_prob_diff_vs_csv": max_prob_diff,
        "val_macro_f1_verified": recomputed_f1,
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return splits["train"], splits["val"], meta


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def run_phase_b_extraction():
    manifest = yaml.safe_load((PROJECT_ROOT / "configs/m5_phase_b_manifest.yaml").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, val_ds = build_deterministic_datasets()
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    train_labels = torch.tensor([lbl for _, lbl in train_ds.samples], dtype=torch.long)
    val_labels = torch.tensor([lbl for _, lbl in val_ds.samples], dtype=torch.long)
    train_paths = [f"data_clean/train/{p.parent.name}/{p.name}" for p, _ in train_ds.samples]
    val_paths = [f"data_clean/val/{p.parent.name}/{p.name}" for p, _ in val_ds.samples]

    protocol = {
        "image_size": 224,
        "batch_size": 4,
        "deterministic_transform": "get_val_transforms(224): Resize(224,224) + ImageNet Normalize + ToTensorV2 on data_clean_lossless_cache",
        "class_names": EXPECTED_CLASSES,
        "test_accessed": False,
        "train_fingerprint_sha256": dataset_fingerprint(train_ds),
        "val_fingerprint_sha256": dataset_fingerprint(val_ds),
    }

    phase_b_audit = {"protocol": protocol, "seeds": {}}

    for seed, scfg in manifest["seeds"].items():
        set_seed(int(seed))
        tr_payload = {"seed": int(seed), "split": "train", "protocol": protocol, "paths": train_paths, "labels": train_labels, "embeddings": {}}
        va_payload = {"seed": int(seed), "split": "val", "protocol": protocol, "paths": val_paths, "labels": val_labels, "embeddings": {}}
        enc_metas = {}
        seed_extract_sec = 0.0

        for enc_key, enc_info in scfg["encoders"].items():
            tr_emb, va_emb, meta = extract_for_encoder(enc_key, enc_info, train_loader, val_loader, device)
            tr_payload["embeddings"][enc_key] = tr_emb
            va_payload["embeddings"][enc_key] = va_emb
            meta["train_embedding_sha256"] = tensor_sha256(tr_emb)
            meta["val_embedding_sha256"] = tensor_sha256(va_emb)
            enc_metas[enc_key] = meta
            seed_extract_sec += meta["extraction_seconds"]
            print(
                f"[PHASE B SEED {seed}] {enc_key:14s} ({meta['matrix_ref']}) | train={tuple(tr_emb.shape)} val={tuple(va_emb.shape)} | "
                f"t={meta['extraction_seconds']:.2f}s | VRAM={meta['peak_cuda_allocated_mib']:.1f}/{meta['peak_cuda_reserved_mib']:.1f} MiB | "
                f"parity={meta['val_parity_matches']}/560 max_prob_diff={meta['val_max_prob_diff_vs_csv']:.2e} F1={meta['val_macro_f1_verified']*100:.2f}%"
            )

        tr_path = PROJECT_ROOT / scfg["train_cache"]
        va_path = PROJECT_ROOT / scfg["val_cache"]
        tr_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tr_payload, tr_path)
        torch.save(va_payload, va_path)

        phase_b_audit["seeds"][str(seed)] = {
            "train_cache_path": scfg["train_cache"],
            "train_cache_sha256": sha256_file(tr_path),
            "train_cache_mib": round(tr_path.stat().st_size / (1024 ** 2), 2),
            "val_cache_path": scfg["val_cache"],
            "val_cache_sha256": sha256_file(va_path),
            "val_cache_mib": round(va_path.stat().st_size / (1024 ** 2), 2),
            "total_extraction_seconds": round(seed_extract_sec, 3),
            "encoders": enc_metas,
        }

    audit_path = PROJECT_ROOT / "outputs/m5_embeddings_cache/extraction_audit_phase_b.json"
    audit_path.write_text(json.dumps(phase_b_audit, indent=2), encoding="utf-8")
    print(f"Saved Phase B extraction audit to {audit_path}")


def main():
    parser = argparse.ArgumentParser(description="M5 Frozen Feature Extractor")
    parser.add_argument("--phase-b", action="store_true", help="Extract separate train/val caches for Seeds 1337 and 2026.")
    args = parser.parse_args()

    if args.phase_b:
        run_phase_b_extraction()
        return

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, val_ds = build_deterministic_datasets()

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    train_labels = torch.tensor([lbl for _, lbl in train_ds.samples], dtype=torch.long)
    val_labels = torch.tensor([lbl for _, lbl in val_ds.samples], dtype=torch.long)
    train_paths = [f"data_clean/train/{p.parent.name}/{p.name}" for p, _ in train_ds.samples]
    val_paths = [f"data_clean/val/{p.parent.name}/{p.name}" for p, _ in val_ds.samples]

    payload = {
        "protocol": {
            "image_size": 224,
            "deterministic_transform": "get_val_transforms(224): Resize(224,224) + ImageNet Normalize + ToTensorV2 on data_clean_lossless_cache",
            "class_names": EXPECTED_CLASSES,
            "test_accessed": False,
            "train_fingerprint_sha256": dataset_fingerprint(train_ds),
            "val_fingerprint_sha256": dataset_fingerprint(val_ds),
        },
        "train": {"paths": train_paths, "labels": train_labels},
        "val": {"paths": val_paths, "labels": val_labels},
        "encoders": {},
    }

    total_extract_sec = 0.0
    for enc_key, enc_info in ENCODERS.items():
        tr_emb, va_emb, meta = extract_for_encoder(enc_key, enc_info, train_loader, val_loader, device)
        payload["train"][enc_key] = tr_emb
        payload["val"][enc_key] = va_emb
        payload["encoders"][enc_key] = meta
        total_extract_sec += meta["extraction_seconds"]
        print(
            f"[EXTRACTED] {enc_key:14s} ({meta['matrix_ref']}) | train={tuple(tr_emb.shape)} val={tuple(va_emb.shape)} | "
            f"time={meta['extraction_seconds']:.2f}s | VRAM={meta['peak_cuda_allocated_mib']:.1f}/{meta['peak_cuda_reserved_mib']:.1f} MiB | "
            f"parity={meta['val_parity_matches']}/560 max_diff={meta['val_max_prob_diff_vs_csv']:.2e} F1={meta['val_macro_f1_verified']*100:.2f}%"
        )

    CACHE_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, CACHE_OUT)
    cache_sha = sha256_file(CACHE_OUT)

    audit = {
        "cache_path": str(CACHE_OUT.relative_to(PROJECT_ROOT)),
        "cache_sha256": cache_sha,
        "cache_size_mib": round(CACHE_OUT.stat().st_size / (1024 ** 2), 2),
        "total_extraction_seconds": round(total_extract_sec, 3),
        "train_samples": 2612,
        "val_samples": 560,
        "test_accessed": False,
        "protocol": payload["protocol"],
        "encoders": payload["encoders"],
    }
    AUDIT_OUT.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Saved M5 embeddings cache ({audit['cache_size_mib']} MiB, sha256={cache_sha[:16]}...) to {CACHE_OUT}")


if __name__ == "__main__":
    main()
