#!/usr/bin/env python3
"""
scripts/run_v10_m5_phase_b.py

Runner & Disposable GPU Preflight for M5 Phase B Multi-Seed Hybrid Confirmation.
Executes H01, H02, H03, H04, H06, and H08 across Seeds 1337 and 2026 (12 new runs),
using separate training & validation frozen embedding caches and matched head seeds.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
import yaml

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import create_dataloaders
from src.metrics import compute_metrics
from src.models.backbone import build_model
from src.models.hybrid import AMCTFusionClassifier, AdaptiveGatedFusionHead, build_hybrid_head
from src.train import get_cuda_memory_stats, set_seed

MANIFEST_PATH = PROJECT_ROOT / "configs/m5_phase_b_manifest.yaml"
PREFLIGHT_OUT = PROJECT_ROOT / "outputs/v10_m5_phase_b_preflight.json"
SCOREBOARD_OUT = PROJECT_ROOT / "outputs/v10_m5_phase_b_scoreboard.json"
VRAM_CEILING_MIB = 3600.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    return yaml.safe_load(MANIFEST_PATH.read_text())


def run_gpu_preflight(manifest: dict) -> list:
    """Verify frozen dual-encoder + H08 gated head memory & invariants for Seeds 1337 & 2026."""
    results = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for M5 Phase B preflight.")

    sa = manifest["shared_architecture"]
    for seed_key, scfg in manifest["seeds"].items():
        seed = int(seed_key)
        set_seed(seed)

        cnn_info = scfg["encoders"]["convnext_base"]
        swin_info = scfg["encoders"]["swin_tiny"]
        cnn_dir = PROJECT_ROOT / cnn_info["dir"]
        swin_dir = PROJECT_ROOT / swin_info["dir"]

        assert sha256_file(cnn_dir / "best_model.pth") == cnn_info["expected_sha256"]
        assert sha256_file(swin_dir / "best_model.pth") == swin_info["expected_sha256"]

        cnn_cfg = yaml.safe_load((cnn_dir / "config_resolved.yaml").read_text())
        swin_cfg = yaml.safe_load((swin_dir / "config_resolved.yaml").read_text())
        cnn_cfg["model"]["pretrained"] = False
        swin_cfg["model"]["pretrained"] = False

        train_loader, val_loader, test_loader = create_dataloaders(cnn_cfg, load_test=False)
        assert test_loader is None
        assert len(train_loader.dataset) == 2612
        assert len(val_loader.dataset) == 560

        cnn_enc = build_model(cnn_cfg)
        cnn_enc.load_state_dict(
            torch.load(cnn_dir / "best_model.pth", map_location="cpu", weights_only=False)["model_state_dict"],
            strict=True,
        )
        swin_enc = build_model(swin_cfg)
        swin_enc.load_state_dict(
            torch.load(swin_dir / "best_model.pth", map_location="cpu", weights_only=False)["model_state_dict"],
            strict=True,
        )

        head = AdaptiveGatedFusionHead(
            cnn_dim=int(sa["cnn_dim"]),
            trans_dim=int(sa["trans_dim"]),
            proj_dim=int(sa["proj_dim"]),
            gate_hidden=int(sa["gate_hidden"]),
            num_classes=int(manifest["data"]["num_classes"]),
            dropout=float(manifest["training"]["dropout"]),
        )
        hybrid = AMCTFusionClassifier(cnn_enc, swin_enc, head, branch_target="dual").to(device)
        hybrid.train(True)

        assert not cnn_enc.training and not swin_enc.training
        assert all(not p.requires_grad for p in cnn_enc.parameters())
        assert all(not p.requires_grad for p in swin_enc.parameters())

        optimizer = AdamW(
            [p for p in hybrid.parameters() if p.requires_grad],
            lr=float(manifest["training"]["learning_rate"]),
            weight_decay=float(manifest["training"]["weight_decay"]),
        )
        criterion = nn.CrossEntropyLoss()

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        post_init_alloc = torch.cuda.memory_allocated(device) / (1024 ** 2)

        losses = []
        tr_iter = iter(train_loader)
        for _ in range(3):
            imgs, labels = next(tr_iter)
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(hybrid(imgs), labels)
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        hybrid.eval()
        with torch.no_grad():
            vimgs, _ = next(iter(val_loader))
            _ = hybrid(vimgs.to(device, non_blocking=True))

        torch.cuda.synchronize(device)
        mem = get_cuda_memory_stats(device)
        alloc_mib = float(mem["peak_cuda_allocated_mib"])
        resv_mib = float(mem["peak_cuda_reserved_mib"])
        dev_total = float(mem["device_total_memory_mib"])
        passed = (alloc_mib <= VRAM_CEILING_MIB) and (resv_mib <= VRAM_CEILING_MIB)

        res = {
            "seed": seed,
            "cnn_ref": cnn_info["matrix_ref"],
            "swin_ref": swin_info["matrix_ref"],
            "device_name": torch.cuda.get_device_name(device),
            "device_total_memory_mib": round(dev_total, 2),
            "post_init_allocated_mib": round(post_init_alloc, 2),
            "peak_cuda_allocated_mib": round(alloc_mib, 2),
            "peak_cuda_reserved_mib": round(resv_mib, 2),
            "safety_ceiling_mib": VRAM_CEILING_MIB,
            "headroom_below_ceiling_mib": round(VRAM_CEILING_MIB - resv_mib, 2),
            "losses": [round(x, 5) for x in losses],
            "test_evaluated": False,
            "passed": passed,
        }
        results.append(res)
        print(
            f"[PHASE B PREFLIGHT PASS={passed}] Seed {seed} ({cnn_info['matrix_ref']}+{swin_info['matrix_ref']}): "
            f"alloc={alloc_mib:.2f} MiB, res={resv_mib:.2f} MiB (headroom={VRAM_CEILING_MIB - resv_mib:.2f} MiB)"
        )
        del hybrid, cnn_enc, swin_enc, head, optimizer
        torch.cuda.empty_cache()
        if not passed:
            raise RuntimeError(f"VRAM safety ceiling exceeded for seed {seed}")

    PREFLIGHT_OUT.parent.mkdir(parents=True, exist_ok=True)
    PREFLIGHT_OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def save_val_predictions(csv_path: Path, val_paths: list, y_true: np.ndarray, probs: np.ndarray, class_names: list):
    preds = np.argmax(probs, axis=1)
    header = [
        "sample_index",
        "image_path",
        "true_label_idx",
        "true_label_name",
        "predicted_label_idx",
        "predicted_label_name",
        "is_correct",
        "confidence",
        "true_class_score",
    ] + [f"prob_{c}" for c in class_names]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, path in enumerate(val_paths):
            ti, pi = int(y_true[i]), int(preds[i])
            row = [
                i, path, ti, class_names[ti], pi, class_names[pi],
                bool(ti == pi), float(probs[i, pi]), float(probs[i, ti]),
            ] + [float(probs[i, c]) for c in range(len(class_names))]
            w.writerow(row)


def train_condition(
    seed: int,
    cond: dict,
    manifest: dict,
    tr_cache: dict,
    va_cache: dict,
    device: torch.device,
    git_info: dict,
) -> dict:
    set_seed(seed)
    tcfg = manifest["training"]
    sa = manifest["shared_architecture"]
    class_names = manifest["data"]["class_names"]

    slug = cond["name"].lower()
    out_dir_rel = f"outputs/m5_phase_b_{cond['id'].lower()}_{slug}_seed{seed}"
    out_dir = PROJECT_ROOT / out_dir_rel
    out_dir.mkdir(parents=True, exist_ok=True)

    c_cfg = {
        "seed": seed,
        "data": manifest["data"],
        "model": {**sa, **cond, "dropout": float(tcfg["dropout"])},
        "training": tcfg,
        "output": {"directory": out_dir_rel},
    }
    (out_dir / "config_resolved.yaml").write_text(yaml.safe_dump(c_cfg, sort_keys=False))

    head, branch_target = build_hybrid_head(c_cfg)
    head = head.to(device)
    trainable_params = sum(p.numel() for p in head.parameters() if p.requires_grad)

    y_tr = tr_cache["labels"]
    y_va = va_cache["labels"]
    tr_embs = tr_cache["embeddings"]
    va_embs = va_cache["embeddings"]

    if branch_target == "cnn_only":
        x_tr, x_va = tr_embs[cond["cnn_branch"]], va_embs[cond["cnn_branch"]]
        tr_ds, va_ds = TensorDataset(x_tr, y_tr), TensorDataset(x_va, y_va)
    elif branch_target == "trans_only":
        x_tr, x_va = tr_embs[cond["trans_branch"]], va_embs[cond["trans_branch"]]
        tr_ds, va_ds = TensorDataset(x_tr, y_tr), TensorDataset(x_va, y_va)
    else:
        xc_tr, xs_tr = tr_embs[cond["cnn_branch"]], tr_embs[cond["trans_branch"]]
        xc_va, xs_va = va_embs[cond["cnn_branch"]], va_embs[cond["trans_branch"]]
        tr_ds, va_ds = TensorDataset(xc_tr, xs_tr, y_tr), TensorDataset(xc_va, xs_va, y_va)

    g = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=int(tcfg["batch_size"]), shuffle=True, generator=g)
    va_loader = DataLoader(va_ds, batch_size=int(tcfg["batch_size"]), shuffle=False)

    optimizer = AdamW(
        head.parameters(),
        lr=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    epochs = int(tcfg["epochs"])
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    best_f1 = -1.0
    best_epoch = 0
    best_probs = None
    best_metrics = None
    best_state = None
    history = []
    instability_events = 0

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        head.train()
        tr_loss_sum = 0.0
        for batch in tr_loader:
            optimizer.zero_grad()
            if len(batch) == 2:
                logits = head(batch[0].to(device))
                by = batch[1].to(device)
            else:
                logits = head(batch[0].to(device), batch[1].to(device))
                by = batch[2].to(device)
            loss = criterion(logits, by)
            if not torch.isfinite(loss):
                instability_events += 1
                raise RuntimeError(f"Non-finite loss in {cond['id']} seed {seed} epoch {ep}")
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(by)
        scheduler.step()
        tr_loss = tr_loss_sum / len(tr_ds)

        head.eval()
        va_loss_sum = 0.0
        va_probs_list = []
        with torch.no_grad():
            for batch in va_loader:
                if len(batch) == 2:
                    logits = head(batch[0].to(device))
                    by = batch[1].to(device)
                else:
                    logits = head(batch[0].to(device), batch[1].to(device))
                    by = batch[2].to(device)
                loss = criterion(logits, by)
                va_loss_sum += float(loss.item()) * len(by)
                va_probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())

        va_loss = va_loss_sum / len(va_ds)
        va_probs = np.concatenate(va_probs_list, axis=0)
        va_preds = np.argmax(va_probs, axis=1)
        m = compute_metrics(y_va.numpy(), va_preds, va_probs, class_names=class_names)
        macro_f1 = float(m["macro_f1"])

        history.append(
            {
                "epoch": ep,
                "learning_rate": float(scheduler.get_last_lr()[0]),
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "val_metrics": m,
            }
        )

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_epoch = ep
            best_probs = va_probs
            best_metrics = m
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0
    mem = get_cuda_memory_stats(device)

    # Save epoch-50 snapshot for post-hoc learning-dynamics gap analysis (zero training impact)
    ep50_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    torch.save({"epoch": epochs, "model_state_dict": ep50_state}, out_dir / "epoch50_model.pth")

    # Restore best state and save gate activations if gated
    head.load_state_dict(best_state)
    head.eval()
    if cond["hybrid_type"] == "gated":
        with torch.no_grad():
            _, details = head.forward_with_details(xc_va.to(device), xs_va.to(device), branch_mode="both")
            torch.save(
                {
                    "g": details["g"].cpu(),
                    "zc_norm": torch.linalg.vector_norm(details["zc"], dim=1).cpu(),
                    "zs_norm": torch.linalg.vector_norm(details["zs"], dim=1).cpu(),
                    "g_zc_norm": torch.linalg.vector_norm(details["g"] * details["zc"], dim=1).cpu(),
                    "1mg_zs_norm": torch.linalg.vector_norm((1.0 - details["g"]) * details["zs"], dim=1).cpu(),
                    "labels": y_va.cpu(),
                },
                out_dir / "val_gate_activations.pt",
            )

    ckpt_path = out_dir / "best_model.pth"
    torch.save({"epoch": best_epoch, "model_state_dict": best_state, "val_macro_f1": best_f1, "config": c_cfg}, ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    save_val_predictions(out_dir / "val_predictions.csv", va_cache["paths"], y_va.numpy(), best_probs, class_names)
    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    summary = {
        "matrix_id": cond["id"],
        "name": cond["name"],
        "hybrid_type": cond["hybrid_type"],
        "cnn_branch": cond["cnn_branch"],
        "trans_branch": cond["trans_branch"],
        "seed": seed,
        "best_epoch": best_epoch,
        "val_macro_f1_at_best_epoch": best_f1,
        "val_metrics_at_best_epoch": best_metrics,
        "head_trainable_params": trainable_params,
        "head_train_seconds": round(train_sec, 3),
        "peak_cuda_allocated_mib": mem["peak_cuda_allocated_mib"],
        "peak_cuda_reserved_mib": mem["peak_cuda_reserved_mib"],
        "numerical_instability_events": instability_events,
        "checkpoint_sha256": ckpt_sha,
        "test_evaluated": False,
        "git_info": git_info,
    }
    (out_dir / "val_evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="M5 Phase B Multi-Seed Runner & Preflight")
    parser.add_argument("--preflight", action="store_true", help="Run disposable GPU preflight for Seeds 1337 & 2026.")
    parser.add_argument("--dry-run", action="store_true", help="Print M5 Phase B matrix and exit.")
    args = parser.parse_args()

    manifest = load_manifest()
    if args.preflight:
        run_gpu_preflight(manifest)
        return

    git_info = {
        "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=PROJECT_ROOT, text=True).strip(),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
    }

    if args.dry_run:
        print("V10 M5 Phase B Dry Run (12 runs: Seeds 1337, 2026):")
        print(f"  Git: {git_info['branch']} @ {git_info['commit']}")
        for seed in manifest["seeds"]:
            for c in manifest["conditions"]:
                print(f"  Seed {seed} | {c['id']} | {c['name']}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 78)
    print("STARTING V10 M5 PHASE B MULTI-SEED HEAD TRAINING (12 RUNS, FP32)")
    print(f"Git: {git_info['branch']} @ {git_info['commit']}")
    print("=" * 78)

    records = []
    for seed_key, scfg in manifest["seeds"].items():
        seed = int(seed_key)
        tr_path = PROJECT_ROOT / scfg["train_cache"]
        va_path = PROJECT_ROOT / scfg["val_cache"]
        if not tr_path.exists() or not va_path.exists():
            raise FileNotFoundError(f"Missing separate train/val caches for seed {seed}. Run extract_m5_embeddings.py --phase-b")
        tr_cache = torch.load(tr_path, map_location="cpu", weights_only=False)
        va_cache = torch.load(va_path, map_location="cpu", weights_only=False)
        assert tr_cache["split"] == "train" and va_cache["split"] == "val"
        assert tr_cache["protocol"]["test_accessed"] is False and va_cache["protocol"]["test_accessed"] is False
        assert len(tr_cache["labels"]) == 2612 and len(va_cache["labels"]) == 560

        for cond in manifest["conditions"]:
            res = train_condition(seed, cond, manifest, tr_cache, va_cache, device, git_info)
            m = res["val_metrics_at_best_epoch"]
            records.append(res)
            print(
                f"[s{seed} {cond['id']}] {cond['name']:32s} | ep={res['best_epoch']:2d}/50 | "
                f"F1={m['macro_f1']*100:.2f}% | Acc={m['accuracy']*100:.2f}% | BAcc={m['balanced_accuracy']*100:.2f}% | "
                f"AUPRC={m['macro_auprc']*100:.2f}% | AUROC={m['macro_auc']*100:.2f}% | t={res['head_train_seconds']:.2f}s"
            )

    SCOREBOARD_OUT.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Saved M5 Phase B scoreboard to {SCOREBOARD_OUT}")


if __name__ == "__main__":
    main()
