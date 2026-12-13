#!/usr/bin/env python3
"""
scripts/run_v10_m5c.py

Runner and Real-Batch GPU Preflight Gate for V10 M5-C Bounded Selective Co-Adaptation:
  - M5C-01: ConvNeXt-Small (Stage 4 + head.norm + Matched 402.5K Head)
  - M5C-02: Swin-Tiny (Stage 4 + norm + Matched 402.5K Head)
  - M5C-03: ConvNeXt-Small + MFG (Stage 4 + MFG + head.norm + Matched 402.5K Head)
  - M5C-04: ConvNeXt-Small + Swin-Tiny H04 Concat (Both Stage 4 + Final Norms + 402.4K Fusion Head)

Enforces:
  - Strict single-GPU sequential execution under FP32, AdamW (backbone 1e-5, head 1e-4),
    CosineAnnealingLR(T_max=10), CrossEntropyLoss, batch_size=4, accum=1, dropout=0.3, wd=1e-4
  - 2,612 train / 560 val lossless cache samples (224x224 stochastic train aug), 9 classes, 0 Pterygium
  - evaluate_test: false (strict test quarantine, test_loader=None)
  - <= 3,600 MiB CUDA peak memory safety ceiling
"""

import argparse
import csv
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import create_dataloaders
from src.models.backbone import build_model
from src.models.hybrid import SelectiveCoAdaptationClassifier, build_hybrid_head
from src.train import evaluate_epoch, get_cuda_memory_stats, set_seed

MANIFEST_PATH = PROJECT_ROOT / "configs/m5c_manifest.yaml"
PREFLIGHT_OUT = PROJECT_ROOT / "outputs/v10_m5c_preflight.json"
SCOREBOARD_OUT = PROJECT_ROOT / "outputs/v10_m5c_scoreboard.json"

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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def get_git_info() -> Dict[str, Any]:
    try:
        branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=PROJECT_ROOT, text=True).strip()
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
        status = subprocess.check_output(["git", "status", "--short"], cwd=PROJECT_ROOT, text=True).strip()
        return {"branch": branch, "commit": commit, "working_tree_dirty": bool(status)}
    except Exception as exc:
        return {"error": str(exc)}


def load_manifest() -> Dict[str, Any]:
    manifest = yaml.safe_load(MANIFEST_PATH.read_text())
    assert int(manifest["seed"]) == 42
    assert manifest["data"]["class_names"] == EXPECTED_CLASSES
    assert "Pterygium" not in manifest["data"]["class_names"]
    assert bool(manifest["training"]["use_amp"]) is False
    assert bool(manifest["training"]["evaluate_test"]) is False
    assert int(manifest["training"]["epochs"]) == 10
    assert int(manifest["data"]["train_samples"]) == 2612
    assert int(manifest["data"]["val_samples"]) == 560
    return manifest


def load_canonical_encoder(source_dir_rel: str, expected_sha: Optional[str] = None) -> Tuple[nn.Module, str]:
    src_dir = PROJECT_ROOT / source_dir_rel
    cfg_path = src_dir / "config_resolved.yaml"
    ckpt_path = src_dir / "best_model.pth"
    if not cfg_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError(f"Missing canonical encoder files in {src_dir}")

    actual_sha = sha256_file(ckpt_path)
    if expected_sha and actual_sha != expected_sha:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch for {ckpt_path}: {actual_sha} != {expected_sha}")

    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["model"]["pretrained"] = False
    model = build_model(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model, actual_sha


def make_loader_config(manifest: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "seed": int(manifest["seed"]),
        "data": dict(manifest["data"]),
        "training": {
            "batch_size": int(manifest["training"]["batch_size"]),
            "num_workers": int(manifest["training"]["num_workers"]),
            "use_amp": False,
            "evaluate_test": False,
        },
    }


def build_m5c_model(
    cond: Dict[str, Any], manifest: Dict[str, Any], device: torch.device
) -> Tuple[SelectiveCoAdaptationClassifier, Dict[str, Optional[str]]]:
    """Instantiate canonical encoder(s), reset seed for fresh matched head, and wrap in M5-C classifier."""
    src_map = manifest["source_encoders"]
    cnn_enc = None
    trans_enc = None
    source_hashes: Dict[str, Optional[str]] = {"cnn_sha256": None, "trans_sha256": None}

    if cond.get("cnn_source_dir"):
        expected_key = "convnext_mfg" if cond["mode"] == "cnn_mfg" else "convnext_base"
        cnn_enc, source_hashes["cnn_sha256"] = load_canonical_encoder(
            cond["cnn_source_dir"], src_map[expected_key]["ckpt_sha256"]
        )
    if cond.get("trans_source_dir"):
        trans_enc, source_hashes["trans_sha256"] = load_canonical_encoder(
            cond["trans_source_dir"], src_map["swin_tiny"]["ckpt_sha256"]
        )

    set_seed(int(manifest["seed"]))
    sa = manifest["shared_architecture"]
    tcfg = manifest["training"]
    head_cfg = {
        "data": manifest["data"],
        "model": {**sa, **cond, "dropout": float(tcfg["dropout"])},
    }
    head, _ = build_hybrid_head(head_cfg)

    model = SelectiveCoAdaptationClassifier(
        mode=cond["mode"],
        head=head,
        cnn_encoder=cnn_enc,
        trans_encoder=trans_enc,
    ).to(device)
    model.train(True)
    return model, source_hashes


def check_freeze_and_grad_invariants(
    model: SelectiveCoAdaptationClassifier,
    frozen_snap: Dict[str, torch.Tensor],
    trainable_snap: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    """Verify frozen stages receive ZERO grads / eval lock / 0 delta, while Stage 4 + norm + head update."""
    frozen_names_with_grad = []
    frozen_max_delta = 0.0
    trainable_zero_grad = []
    trainable_nonfinite_grad = []
    trainable_max_delta = 0.0
    module_deltas: Dict[str, Dict[str, float]] = {}

    for name, p in model.named_parameters():
        cur = p.detach().cpu()
        if not p.requires_grad:
            if p.grad is not None:
                frozen_names_with_grad.append(name)
            delta = float((cur - frozen_snap[name]).abs().max().item())
            frozen_max_delta = max(frozen_max_delta, delta)
        else:
            if p.grad is None:
                trainable_zero_grad.append(name)
            else:
                if not torch.isfinite(p.grad).all():
                    trainable_nonfinite_grad.append(name)
                if float(p.grad.abs().max().item()) == 0.0:
                    trainable_zero_grad.append(name)
            diff = (cur - trainable_snap[name]).float()
            delta = float(diff.abs().max().item())
            trainable_max_delta = max(trainable_max_delta, delta)
            top_group = ".".join(name.split(".")[:3])
            if top_group not in module_deltas:
                module_deltas[top_group] = {"l2_sq_diff": 0.0, "l2_sq_init": 0.0}
            module_deltas[top_group]["l2_sq_diff"] += float((diff ** 2).sum().item())
            module_deltas[top_group]["l2_sq_init"] += float((trainable_snap[name].float() ** 2).sum().item())

    # Check explicit eval mode locks
    eval_violations = []
    if model.cnn_encoder is not None:
        bb = model.cnn_encoder.backbone
        if bb.stem.training:
            eval_violations.append("cnn.stem")
        for idx in range(3):
            if bb.stages[idx].training:
                eval_violations.append(f"cnn.stages.{idx}")
        if bb.head.drop.training or bb.head.fc.training:
            eval_violations.append("cnn.head.drop_or_fc")
        if not bb.stages[3].training:
            eval_violations.append("cnn.stages.3_not_train")
        if not bb.head.norm.training:
            eval_violations.append("cnn.head.norm_not_train")
    if model.trans_encoder is not None:
        bb = model.trans_encoder.backbone
        if bb.patch_embed.training:
            eval_violations.append("trans.patch_embed")
        for idx in range(3):
            if bb.layers[idx].training:
                eval_violations.append(f"trans.layers.{idx}")
        if bb.head.drop.training or bb.head.fc.training:
            eval_violations.append("trans.head.drop_or_fc")
        if not bb.layers[3].training:
            eval_violations.append("trans.layers.3_not_train")
        if not bb.norm.training:
            eval_violations.append("trans.norm_not_train")

    assert not frozen_names_with_grad, f"Frozen params received grads: {frozen_names_with_grad[:5]}"
    assert frozen_max_delta == 0.0, f"Frozen params mutated! max_delta={frozen_max_delta}"
    assert not trainable_nonfinite_grad, f"Non-finite grads: {trainable_nonfinite_grad[:5]}"
    assert not trainable_zero_grad, f"Trainable params got zero/None grad: {trainable_zero_grad[:5]}"
    assert trainable_max_delta > 0.0, "No trainable parameters updated after step!"
    assert not eval_violations, f"Train/eval mode violations: {eval_violations}"

    rel_deltas = {
        k: float((v["l2_sq_diff"] ** 0.5) / max(v["l2_sq_init"] ** 0.5, 1e-12))
        for k, v in module_deltas.items()
    }
    return {
        "frozen_max_abs_delta": frozen_max_delta,
        "trainable_max_abs_delta": trainable_max_delta,
        "eval_lock_verified": True,
        "zero_frozen_grads_verified": True,
        "all_trainable_grads_finite_nonzero": True,
        "module_relative_l2_deltas": rel_deltas,
    }


def run_preflight(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Run disposable isolated real-batch GPU preflight on M5C-01..04 with AdamW states."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for M5-C preflight.")

    ceiling = float(manifest["gpu_safety_ceiling_mib"])
    tcfg = manifest["training"]
    loader_cfg = make_loader_config(manifest)
    results = []

    for cond in manifest["conditions"]:
        set_seed(int(manifest["seed"]))
        train_loader, val_loader, test_loader = create_dataloaders(loader_cfg, load_test=False)
        assert test_loader is None
        assert len(train_loader.dataset) == 2612
        assert len(val_loader.dataset) == 560
        assert train_loader.dataset.cache_dir is not None
        assert val_loader.dataset.cache_dir is not None

        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        model, src_hashes = build_m5c_model(cond, manifest, device)
        audit = model.parameter_audit()

        frozen_snap = {n: p.detach().clone().cpu() for n, p in model.named_parameters() if not p.requires_grad}
        trainable_snap = {n: p.detach().clone().cpu() for n, p in model.named_parameters() if p.requires_grad}

        param_groups = model.get_optimizer_param_groups(
            backbone_lr=float(tcfg["backbone_lr"]),
            head_lr=float(tcfg["head_lr"]),
            weight_decay=float(tcfg["weight_decay"]),
        )
        optimizer = AdamW(param_groups)
        criterion = nn.CrossEntropyLoss()

        losses = []
        tr_iter = iter(train_loader)
        model.train(True)
        for step in range(2):
            imgs, targets = next(tr_iter)
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, targets)
            assert torch.isfinite(loss), f"Non-finite preflight loss in {cond['id']}"
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=float(tcfg["max_grad_norm"]),
            )
            assert torch.isfinite(grad_norm), f"Non-finite grad norm in {cond['id']}"
            if step == 0:
                optimizer.step()
                invariant_check = check_freeze_and_grad_invariants(model, frozen_snap, trainable_snap)
            else:
                optimizer.step()
            losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            v_iter = iter(val_loader)
            for _ in range(2):
                vimgs, _ = next(v_iter)
                _ = model(vimgs.to(device, non_blocking=True))

        torch.cuda.synchronize(device)
        mem = get_cuda_memory_stats(device)
        alloc_mib = float(mem["peak_cuda_allocated_mib"])
        resv_mib = float(mem["peak_cuda_reserved_mib"])
        dev_total = float(mem["device_total_memory_mib"])

        if alloc_mib > ceiling or resv_mib > ceiling:
            raise RuntimeError(
                f"Preflight failed for {cond['id']}: reserved={resv_mib:.1f} MiB > ceiling={ceiling:.1f} MiB"
            )

        entry = {
            "id": cond["id"],
            "name": cond["name"],
            "mode": cond["mode"],
            "source_hashes": src_hashes,
            "parameter_audit": audit,
            "optimizer_groups": [
                {
                    "group_name": g["group_name"],
                    "lr": g["lr"],
                    "weight_decay": g["weight_decay"],
                    "num_tensors": len(g["params"]),
                    "num_params": sum(p.numel() for p in g["params"]),
                }
                for g in optimizer.param_groups
            ],
            "preflight_losses": losses,
            "invariants": invariant_check,
            "peak_cuda_allocated_mib": alloc_mib,
            "peak_cuda_reserved_mib": resv_mib,
            "device_total_memory_mib": dev_total,
            "ceiling_mib": ceiling,
            "status": "PASS",
        }
        results.append(entry)
        print(
            f"[PREFLIGHT PASS] {cond['id']} | train_params={audit['trainable_params']:,} / {audit['total_params']:,} | "
            f"alloc={alloc_mib:.1f} MiB | resv={resv_mib:.1f} / {dev_total:.1f} MiB"
        )

        del model, optimizer, frozen_snap, trainable_snap
        gc.collect()
        torch.cuda.empty_cache()

    report = {
        "git_info": get_git_info(),
        "gpu_safety_ceiling_mib": ceiling,
        "conditions": results,
        "all_passed": all(r["status"] == "PASS" for r in results),
    }
    PREFLIGHT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved preflight report to {PREFLIGHT_OUT}")
    return report


def save_val_predictions_csv(
    csv_path: Path,
    val_loader: torch.utils.data.DataLoader,
    class_names: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> None:
    sample_paths = [str(p) for p, _ in val_loader.dataset.samples]
    assert len(sample_paths) == len(y_true) == 560
    prob_cols = [f"prob_{c}" for c in class_names]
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
    ] + prob_cols

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for idx in range(len(y_true)):
            t_idx = int(y_true[idx])
            p_idx = int(y_pred[idx])
            probs = y_prob[idx]
            writer.writerow(
                [
                    idx,
                    sample_paths[idx],
                    t_idx,
                    class_names[t_idx],
                    p_idx,
                    class_names[p_idx],
                    bool(t_idx == p_idx),
                    float(probs[p_idx]),
                    float(probs[t_idx]),
                ]
                + [float(v) for v in probs]
            )


def is_run_completed(cond: Dict[str, Any], manifest: Dict[str, Any]) -> bool:
    out_dir = PROJECT_ROOT / cond["output_dir"]
    req = [
        out_dir / "best_model.pth",
        out_dir / "val_evaluation_summary.json",
        out_dir / "val_predictions.csv",
        out_dir / "training_history.json",
        out_dir / "config_resolved.yaml",
    ]
    if not all(p.exists() for p in req):
        return False
    try:
        lines = [line for line in (out_dir / "val_predictions.csv").read_text().splitlines() if line.strip()]
        if len(lines) - 1 != 560:
            return False
        hist = json.loads((out_dir / "training_history.json").read_text())
        if len(hist) != int(manifest["training"]["epochs"]):
            return False
        summary = json.loads((out_dir / "val_evaluation_summary.json").read_text())
        if summary.get("test_evaluated") is not False:
            return False
        return True
    except Exception:
        return False


def train_condition(cond: Dict[str, Any], manifest: Dict[str, Any]) -> Dict[str, Any]:
    out_dir = PROJECT_ROOT / cond["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for M5-C training.")

    tcfg = manifest["training"]
    epochs = int(tcfg["epochs"])
    ceiling = float(manifest["gpu_safety_ceiling_mib"])
    class_names = manifest["data"]["class_names"]
    loader_cfg = make_loader_config(manifest)

    set_seed(int(manifest["seed"]))
    train_loader, val_loader, test_loader = create_dataloaders(loader_cfg, load_test=False)
    assert test_loader is None
    assert len(train_loader.dataset) == 2612
    assert len(val_loader.dataset) == 560

    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    model, src_hashes = build_m5c_model(cond, manifest, device)
    audit = model.parameter_audit()
    trainable_init = {n: p.detach().clone().cpu() for n, p in model.named_parameters() if p.requires_grad}

    param_groups = model.get_optimizer_param_groups(
        backbone_lr=float(tcfg["backbone_lr"]),
        head_lr=float(tcfg["head_lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    optimizer = AdamW(param_groups)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=float(tcfg["eta_min"]))
    criterion = nn.CrossEntropyLoss()

    resolved_cfg = {
        "experiment_id": cond["id"],
        "name": cond["name"],
        "mode": cond["mode"],
        "seed": int(manifest["seed"]),
        "git_info": get_git_info(),
        "source_hashes": src_hashes,
        "data": manifest["data"],
        "training": manifest["training"],
        "shared_architecture": manifest["shared_architecture"],
        "output_dir": cond["output_dir"],
    }
    (out_dir / "config_resolved.yaml").write_text(yaml.safe_dump(resolved_cfg, sort_keys=False))

    history = []
    best_f1 = -1.0
    best_epoch = 0
    best_metrics = None
    best_y_true = None
    best_y_pred = None
    best_y_prob = None
    best_state = None
    total_instability = 0

    total_train_sec = 0.0
    total_val_sec = 0.0
    run_start = time.perf_counter()

    print(
        f"\n[START] {cond['id']} | {cond['name']} | "
        f"trainable={audit['trainable_params']:,} / {audit['total_params']:,}"
    )
    for ep in range(1, epochs + 1):
        model.train(True)
        tr_loss_sum = 0.0
        tr_samples = 0
        tr_preds, tr_targets = [], []
        ep_instability = 0

        t_tr0 = time.perf_counter()
        optimizer.zero_grad()
        for step, (imgs, targets) in enumerate(train_loader):
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(imgs)
            loss = criterion(outputs, targets)
            if not torch.isfinite(loss):
                ep_instability += 1
                raise FloatingPointError(f"Non-finite loss in {cond['id']} epoch {ep} step {step}: {loss.item()}")

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=float(tcfg["max_grad_norm"]),
            )
            if not torch.isfinite(grad_norm):
                ep_instability += 1
                raise FloatingPointError(f"Non-finite grad_norm in {cond['id']} epoch {ep} step {step}: {grad_norm}")

            # Verify frozen encoder params never get gradients
            for name, p in model.named_parameters():
                if not p.requires_grad and p.grad is not None:
                    raise AssertionError(f"Frozen parameter {name} accumulated gradient!")

            optimizer.step()
            optimizer.zero_grad()

            tr_loss_sum += float(loss.item()) * len(targets)
            tr_samples += len(targets)
            tr_preds.append(torch.argmax(outputs.detach(), dim=1).cpu().numpy())
            tr_targets.append(targets.detach().cpu().numpy())

        scheduler.step()
        tr_sec = time.perf_counter() - t_tr0
        total_train_sec += tr_sec

        tr_loss = tr_loss_sum / max(tr_samples, 1)
        tr_macro_f1 = float(f1_score(np.concatenate(tr_targets), np.concatenate(tr_preds), average="macro", zero_division=0))

        t_va0 = time.perf_counter()
        va_loss, va_metrics, y_true, y_pred, y_prob = evaluate_epoch(
            model, val_loader, criterion, device, class_names, dry_run=False, use_amp=False
        )
        va_sec = time.perf_counter() - t_va0
        total_val_sec += va_sec

        torch.cuda.synchronize(device)
        mem = get_cuda_memory_stats(device)
        alloc_mib = float(mem["peak_cuda_allocated_mib"])
        resv_mib = float(mem["peak_cuda_reserved_mib"])
        if alloc_mib > ceiling or resv_mib > ceiling:
            raise RuntimeError(f"VRAM ceiling exceeded in {cond['id']} ep {ep}: {resv_mib:.1f} > {ceiling:.1f} MiB")

        val_f1 = float(va_metrics["macro_f1"])
        total_instability += ep_instability
        history.append(
            {
                "epoch": ep,
                "backbone_lr": float(optimizer.param_groups[0]["lr"]),
                "head_lr": float(optimizer.param_groups[1]["lr"]),
                "train_loss": float(tr_loss),
                "train_macro_f1": tr_macro_f1,
                "val_loss": float(va_loss),
                "train_duration_seconds": float(tr_sec),
                "val_duration_seconds": float(va_sec),
                "peak_cuda_allocated_mib": alloc_mib,
                "peak_cuda_reserved_mib": resv_mib,
                "numerical_instability_events": ep_instability,
                "val_metrics": va_metrics,
            }
        )
        print(
            f"  [{cond['id']}] Ep {ep:02d}/{epochs} | tr_loss={tr_loss:.4f} tr_F1={tr_macro_f1*100:.2f}% | "
            f"va_loss={va_loss:.4f} va_F1={val_f1*100:.2f}% | resv={resv_mib:.0f} MiB | {tr_sec+va_sec:.1f}s"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = ep
            best_metrics = va_metrics
            best_y_true = y_true
            best_y_pred = y_pred
            best_y_prob = y_prob
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    total_wall_min = (time.perf_counter() - run_start) / 60.0
    ckpt_path = out_dir / "best_model.pth"
    torch.save(
        {
            "epoch": best_epoch,
            "experiment_id": cond["id"],
            "mode": cond["mode"],
            "model_state_dict": best_state,
            "val_macro_f1": best_f1,
            "val_metrics": best_metrics,
            "source_hashes": src_hashes,
        },
        ckpt_path,
    )
    ckpt_sha = sha256_file(ckpt_path)

    # Parameter drift audit on best checkpoint
    param_drift: Dict[str, Dict[str, float]] = {}
    for name, init_t in trainable_init.items():
        diff = best_state[name].float() - init_t.float()
        top_group = ".".join(name.split(".")[:3])
        if top_group not in param_drift:
            param_drift[top_group] = {"l2_sq_diff": 0.0, "l2_sq_init": 0.0, "max_abs_diff": 0.0}
        param_drift[top_group]["l2_sq_diff"] += float((diff ** 2).sum().item())
        param_drift[top_group]["l2_sq_init"] += float((init_t.float() ** 2).sum().item())
        param_drift[top_group]["max_abs_diff"] = max(
            param_drift[top_group]["max_abs_diff"], float(diff.abs().max().item())
        )
    rel_param_drift = {
        k: {
            "rel_l2_change": float((v["l2_sq_diff"] ** 0.5) / max(v["l2_sq_init"] ** 0.5, 1e-12)),
            "l2_diff": float(v["l2_sq_diff"] ** 0.5),
            "max_abs_diff": v["max_abs_diff"],
        }
        for k, v in param_drift.items()
    }

    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_val_predictions_csv(out_dir / "val_predictions.csv", val_loader, class_names, best_y_true, best_y_pred, best_y_prob)

    mem_final = get_cuda_memory_stats(device)
    summary = {
        "experiment_id": cond["id"],
        "name": cond["name"],
        "mode": cond["mode"],
        "seed": int(manifest["seed"]),
        "best_epoch": best_epoch,
        "val_macro_f1_at_best_epoch": best_f1,
        "val_metrics_at_best_epoch": best_metrics,
        "training_time_minutes": float(total_wall_min),
        "train_duration_minutes": float(total_train_sec / 60.0),
        "val_duration_minutes": float(total_val_sec / 60.0),
        "peak_cuda_allocated_mib": float(mem_final["peak_cuda_allocated_mib"]),
        "peak_cuda_reserved_mib": float(mem_final["peak_cuda_reserved_mib"]),
        "device_total_memory_mib": float(mem_final["device_total_memory_mib"]),
        "numerical_instability_events": total_instability,
        "parameter_audit": audit,
        "best_checkpoint_rel_param_drift": rel_param_drift,
        "checkpoint_sha256": ckpt_sha,
        "source_hashes": src_hashes,
        "git_info": get_git_info(),
        "test_evaluated": False,
        "status": "COMPLETED",
    }
    (out_dir / "val_evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[DONE] {cond['id']} | Best Ep {best_epoch:02d}/10 | Val F1={best_f1*100:.2f}% | "
        f"Acc={best_metrics['accuracy']*100:.2f}% | BAcc={best_metrics['balanced_accuracy']*100:.2f}% | "
        f"Time={total_wall_min:.2f}m | Peak Resv={mem_final['peak_cuda_reserved_mib']:.0f} MiB | sha={ckpt_sha[:16]}"
    )

    del model, optimizer, scheduler, best_state, trainable_init
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="V10 M5-C Selective Co-Adaptation Runner")
    parser.add_argument("--preflight", action="store_true", help="Run disposable real-batch GPU preflight on all 4 models")
    parser.add_argument("--dry-run", action="store_true", help="Print M5-C protocol and run completion status")
    parser.add_argument("--run-id", type=str, default=None, help="Run only a specific condition id (e.g., M5C-01)")
    args = parser.parse_args()

    manifest = load_manifest()

    if args.dry_run:
        print("M5-C Bounded Selective Co-Adaptation Protocol (Locked):")
        print(json.dumps(manifest["training"], indent=2))
        for cond in manifest["conditions"]:
            done = is_run_completed(cond, manifest)
            print(f"  {cond['id']} ({cond['mode']}): {'COMPLETED' if done else 'PENDING'} -> {cond['output_dir']}")
        return

    if args.preflight:
        report = run_preflight(manifest)
        if not report["all_passed"]:
            sys.exit(1)
        return

    summaries = []
    for cond in manifest["conditions"]:
        if args.run_id and cond["id"] != args.run_id:
            continue
        if is_run_completed(cond, manifest):
            print(f"[SKIP] {cond['id']} already completed in {cond['output_dir']}")
            summaries.append(json.loads((PROJECT_ROOT / cond["output_dir"] / "val_evaluation_summary.json").read_text()))
        else:
            summaries.append(train_condition(cond, manifest))

        scoreboard = {
            "git_info": get_git_info(),
            "conditions": summaries,
            "completed_count": len(summaries),
        }
        SCOREBOARD_OUT.write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")

    print(f"\nM5-C execution finished ({len(summaries)} conditions). Scoreboard saved to {SCOREBOARD_OUT}")


if __name__ == "__main__":
    main()
