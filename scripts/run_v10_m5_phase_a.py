#!/usr/bin/env python3
"""
scripts/run_v10_m5_phase_a.py

Runner and GPU Preflight Gate for M5 Phase A (H01-H09).
Supports:
  - --preflight: Tests frozen dual-encoder (ConvNeXt+MFG & Swin-Tiny) extraction on real images
                 plus AMCTFusionClassifier head optimization on GPU, enforcing <= 3,600 MiB VRAM.
  - --dry-run: Prints locked H01-H09 protocol and status.
  - Default execution: Trains H01..H09 sequentially on cached training embeddings (2,612 train)
    under identical locked FP32 hyperparameters, saving predictions, metrics, gate diagnostics,
    inference latency, and scoreboard.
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

MANIFEST_PATH = PROJECT_ROOT / "configs/m5_phase_a_manifest.yaml"
PREFLIGHT_OUT = PROJECT_ROOT / "outputs/v10_m5_phase_a_preflight.json"
SCOREBOARD_OUT = PROJECT_ROOT / "outputs/v10_m5_phase_a_scoreboard.json"
VRAM_CEILING_MIB = 3600.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    return yaml.safe_load(MANIFEST_PATH.read_text())


def run_gpu_preflight(manifest: dict) -> dict:
    """Verify end-to-end dual-encoder + adaptive gated fusion memory & invariants on GPU."""
    set_seed(int(manifest["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for M5 Phase A preflight.")

    cnn_cfg = yaml.safe_load(
        (PROJECT_ROOT / "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42/config_resolved.yaml").read_text()
    )
    swin_cfg = yaml.safe_load(
        (PROJECT_ROOT / "outputs/m3_clean_9class_b05_swin_tiny_224_seed42/config_resolved.yaml").read_text()
    )
    cnn_cfg["model"]["pretrained"] = False
    swin_cfg["model"]["pretrained"] = False

    train_loader, val_loader, test_loader = create_dataloaders(cnn_cfg, load_test=False)
    assert test_loader is None
    assert len(train_loader.dataset) == 2612
    assert len(val_loader.dataset) == 560

    cnn_enc = build_model(cnn_cfg)
    cnn_ckpt = torch.load(
        PROJECT_ROOT / "outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42/best_model.pth",
        map_location="cpu",
        weights_only=False,
    )
    cnn_enc.load_state_dict(cnn_ckpt["model_state_dict"], strict=True)

    swin_enc = build_model(swin_cfg)
    swin_ckpt = torch.load(
        PROJECT_ROOT / "outputs/m3_clean_9class_b05_swin_tiny_224_seed42/best_model.pth",
        map_location="cpu",
        weights_only=False,
    )
    swin_enc.load_state_dict(swin_ckpt["model_state_dict"], strict=True)

    sa = manifest["shared_architecture"]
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
    assert all(p.requires_grad for p in head.parameters())

    trainable_params = sum(p.numel() for p in hybrid.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in hybrid.parameters())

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
    t0 = time.perf_counter()
    for step in range(3):
        imgs, labels = next(tr_iter)
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = hybrid(imgs)
        loss = criterion(logits, labels)
        assert torch.isfinite(loss)
        loss.backward()
        for pname, p in head.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {pname}"
        optimizer.step()
        losses.append(float(loss.item()))

    hybrid.eval()
    val_times = []
    with torch.no_grad():
        val_iter = iter(val_loader)
        for _ in range(5):
            vimgs, _ = next(val_iter)
            vimgs = vimgs.to(device, non_blocking=True)
            torch.cuda.synchronize(device)
            ts = time.perf_counter()
            _ = hybrid(vimgs)
            torch.cuda.synchronize(device)
            val_times.append((time.perf_counter() - ts) * 1000.0)

    mem = get_cuda_memory_stats(device)
    alloc_mib = float(mem["peak_cuda_allocated_mib"])
    resv_mib = float(mem["peak_cuda_reserved_mib"])
    dev_total = float(mem["device_total_memory_mib"])

    # Also record exact parameter counts for all 5 head types
    param_table = {}
    for cond in manifest["conditions"]:
        c_cfg = {"data": manifest["data"], "model": {**sa, **cond, "dropout": manifest["training"]["dropout"]}}
        h_mod, _ = build_hybrid_head(c_cfg)
        param_table[cond["id"]] = sum(p.numel() for p in h_mod.parameters())

    passed = (alloc_mib <= VRAM_CEILING_MIB) and (resv_mib <= VRAM_CEILING_MIB)
    result = {
        "device_name": torch.cuda.get_device_name(device),
        "device_total_memory_mib": round(dev_total, 2),
        "safety_ceiling_mib": VRAM_CEILING_MIB,
        "dual_encoder_total_params": int(total_params),
        "head_trainable_params": int(trainable_params),
        "head_params_by_condition": param_table,
        "post_init_allocated_mib": round(post_init_alloc, 2),
        "peak_cuda_allocated_mib": round(alloc_mib, 2),
        "peak_cuda_reserved_mib": round(resv_mib, 2),
        "headroom_below_ceiling_mib": round(VRAM_CEILING_MIB - resv_mib, 2),
        "end_to_end_dual_latency_ms_per_batch4": round(float(np.mean(val_times)), 3),
        "end_to_end_dual_latency_ms_per_image": round(float(np.mean(val_times) / 4.0), 3),
        "preflight_train_losses": [round(x, 5) for x in losses],
        "encoders_permanently_eval_and_frozen": True,
        "test_evaluated": False,
        "passed": passed,
    }
    PREFLIGHT_OUT.parent.mkdir(parents=True, exist_ok=True)
    PREFLIGHT_OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[M5 PREFLIGHT PASS={passed}] Dual Frozen AMCT-Fusion: "
        f"total={total_params:,} | head={trainable_params:,} | "
        f"alloc={alloc_mib:.2f} MiB, res={resv_mib:.2f} MiB (headroom={VRAM_CEILING_MIB - resv_mib:.2f} MiB) | "
        f"dual_latency={result['end_to_end_dual_latency_ms_per_image']:.2f} ms/img"
    )
    if not passed:
        raise RuntimeError("VRAM safety ceiling exceeded during M5 preflight!")
    return result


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
            ti = int(y_true[i])
            pi = int(preds[i])
            row = [
                i,
                path,
                ti,
                class_names[ti],
                pi,
                class_names[pi],
                bool(ti == pi),
                float(probs[i, pi]),
                float(probs[i, ti]),
            ] + [float(probs[i, c]) for c in range(len(class_names))]
            w.writerow(row)


def train_single_condition(cond: dict, manifest: dict, cache: dict, device: torch.device, git_info: dict) -> dict:
    seed = int(manifest["seed"])
    set_seed(seed)

    tcfg = manifest["training"]
    sa = manifest["shared_architecture"]
    class_names = manifest["data"]["class_names"]
    out_dir = PROJECT_ROOT / cond["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    c_cfg = {
        "seed": seed,
        "data": manifest["data"],
        "model": {**sa, **cond, "dropout": float(tcfg["dropout"])},
        "training": tcfg,
        "output": {"directory": cond["output_dir"]},
    }
    (out_dir / "config_resolved.yaml").write_text(yaml.safe_dump(c_cfg, sort_keys=False))

    head, branch_target = build_hybrid_head(c_cfg)
    head = head.to(device)
    trainable_params = sum(p.numel() for p in head.parameters() if p.requires_grad)

    y_tr = cache["train"]["labels"]
    y_va = cache["val"]["labels"]
    if branch_target == "cnn_only":
        x_tr = cache["train"][cond["cnn_branch"]]
        x_va = cache["val"][cond["cnn_branch"]]
        tr_ds = TensorDataset(x_tr, y_tr)
        va_ds = TensorDataset(x_va, y_va)
    elif branch_target == "trans_only":
        x_tr = cache["train"][cond["trans_branch"]]
        x_va = cache["val"][cond["trans_branch"]]
        tr_ds = TensorDataset(x_tr, y_tr)
        va_ds = TensorDataset(x_va, y_va)
    else:
        xc_tr = cache["train"][cond["cnn_branch"]]
        xs_tr = cache["train"][cond["trans_branch"]]
        xc_va = cache["val"][cond["cnn_branch"]]
        xs_va = cache["val"][cond["trans_branch"]]
        tr_ds = TensorDataset(xc_tr, xs_tr, y_tr)
        va_ds = TensorDataset(xc_va, xs_va, y_va)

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
                bx, by = batch[0].to(device), batch[1].to(device)
                logits = head(bx)
            else:
                bc, bs, by = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                logits = head(bc, bs)
            loss = criterion(logits, by)
            if not torch.isfinite(loss):
                instability_events += 1
                raise RuntimeError(f"Non-finite loss in {cond['id']} epoch {ep}")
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
                    bx, by = batch[0].to(device), batch[1].to(device)
                    logits = head(bx)
                else:
                    bc, bs, by = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                    logits = head(bc, bs)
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

    # Restore best state, measure head inference latency, and save gate activations if gated
    head.load_state_dict(best_state)
    head.eval()

    latencies_ms = []
    with torch.no_grad():
        for _ in range(20):
            if branch_target in ("cnn_only", "trans_only"):
                inp = x_va.to(device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ts = time.perf_counter()
                _ = head(inp)
            else:
                inpc, inps = xc_va.to(device), xs_va.to(device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ts = time.perf_counter()
                _ = head(inpc, inps)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - ts) * 1000.0)
    head_ms_per_560 = float(np.median(latencies_ms))
    head_ms_per_img = head_ms_per_560 / 560.0

    if cond["hybrid_type"] == "gated":
        with torch.no_grad():
            _, details = head.forward_with_details(xc_va.to(device), xs_va.to(device), branch_mode="both")
            gate_payload = {
                "g": details["g"].cpu(),
                "zc_norm": torch.linalg.vector_norm(details["zc"], dim=1).cpu(),
                "zs_norm": torch.linalg.vector_norm(details["zs"], dim=1).cpu(),
                "g_zc_norm": torch.linalg.vector_norm(details["g"] * details["zc"], dim=1).cpu(),
                "1mg_zs_norm": torch.linalg.vector_norm((1.0 - details["g"]) * details["zs"], dim=1).cpu(),
                "labels": y_va.cpu(),
            }
            torch.save(gate_payload, out_dir / "val_gate_activations.pt")

    ckpt_path = out_dir / "best_model.pth"
    torch.save({"epoch": best_epoch, "model_state_dict": best_state, "val_macro_f1": best_f1, "config": c_cfg}, ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    save_val_predictions(out_dir / "val_predictions.csv", cache["val"]["paths"], y_va.numpy(), best_probs, class_names)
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
        "head_inference_ms_per_560_val": round(head_ms_per_560, 4),
        "head_inference_ms_per_image": round(head_ms_per_img, 6),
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
    parser = argparse.ArgumentParser(description="M5 Phase A Hybrid Runner & Preflight")
    parser.add_argument("--preflight", action="store_true", help="Run disposable dual-encoder + head GPU preflight.")
    parser.add_argument("--dry-run", action="store_true", help="Print M5 Phase A matrix and exit.")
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
        print("V10 M5 Phase A Matrix:")
        print(f"  Git: {git_info['branch']} @ {git_info['commit']}")
        for c in manifest["conditions"]:
            print(f"  {c['id']} | {c['name']:34s} | type={c['hybrid_type']:10s} | cnn={c['cnn_branch']} | trans={c['trans_branch']}")
        return

    cache_path = PROJECT_ROOT / manifest["data"]["embeddings_cache"]
    if not cache_path.exists():
        raise FileNotFoundError(f"Embeddings cache not found: {cache_path}. Run scripts/extract_m5_embeddings.py first.")
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    assert cache["protocol"]["test_accessed"] is False
    assert len(cache["train"]["labels"]) == 2612
    assert len(cache["val"]["labels"]) == 560

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 78)
    print(f"STARTING V10 M5 PHASE A (H01-H09, Seed {manifest['seed']}, 50 Epochs, FP32)")
    print(f"Git: {git_info['branch']} @ {git_info['commit']}")
    print("=" * 78)

    records = []
    for cond in manifest["conditions"]:
        res = train_single_condition(cond, manifest, cache, device, git_info)
        m = res["val_metrics_at_best_epoch"]
        records.append(res)
        print(
            f"[{cond['id']}] {cond['name']:34s} | params={res['head_trainable_params']:7,d} | "
            f"ep={res['best_epoch']:2d}/50 | F1={m['macro_f1']*100:.2f}% | Acc={m['accuracy']*100:.2f}% | "
            f"BAcc={m['balanced_accuracy']*100:.2f}% | AUPRC={m['macro_auprc']*100:.2f}% | "
            f"AUROC={m['macro_auc']*100:.2f}% | t={res['head_train_seconds']:.2f}s"
        )

    SCOREBOARD_OUT.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Saved M5 Phase A scoreboard to {SCOREBOARD_OUT}")


if __name__ == "__main__":
    main()
