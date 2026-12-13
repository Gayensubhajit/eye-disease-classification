#!/usr/bin/env python3
"""
scripts/run_v10_m6.py

Runner, Thermal Safety Monitor, and Real-Batch GPU Preflight Gate for V10 M6 (8-Run Multi-Seed Confirmation):
  - Seed 1337: M6-01 (ConvNeXt Base), M6-02 (Swin-Tiny), M6-03 (ConvNeXt+MFG), M6-04 (Hybrid Concat)
  - Seed 2026: M6-05 (ConvNeXt Base), M6-06 (Swin-Tiny), M6-07 (ConvNeXt+MFG), M6-08 (Hybrid Concat)

Preserves M5C-01..04 (Seed 42) untouched. Reuses M5-C model construction and freeze/grad invariant
checks while adding per-epoch GPU temperature, SM clock, power, and throttling telemetry + thermal pause guard.
"""

import argparse
import gc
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

from scripts.run_v10_m5c import (
    EXPECTED_CLASSES,
    check_freeze_and_grad_invariants,
    get_git_info,
    load_canonical_encoder,
    save_val_predictions_csv,
    sha256_file,
)
from src.data.dataset import create_dataloaders
from src.models.hybrid import SelectiveCoAdaptationClassifier, build_hybrid_head
from src.train import evaluate_epoch, get_cuda_memory_stats, set_seed

MANIFEST_PATH = PROJECT_ROOT / "configs/m6_manifest.yaml"
PREFLIGHT_OUT = PROJECT_ROOT / "outputs/v10_m6_preflight.json"
SCOREBOARD_OUT = PROJECT_ROOT / "outputs/v10_m6_scoreboard.json"


def query_gpu_telemetry() -> Dict[str, Any]:
    """Read read-only GPU temperature, SM clock, power draw, and slowdown flags from nvidia-smi."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=temperature.gpu,clocks.sm,power.draw,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,memory.used",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    return {
        "temperature_c": float(parts[0]),
        "sm_clock_mhz": float(parts[1]),
        "power_draw_w": float(parts[2]),
        "hw_thermal_slowdown": parts[3],
        "sw_thermal_slowdown": parts[4],
        "device_memory_used_mib": float(parts[5]),
    }


def parse_thermal_state(telemetry: Dict[str, Any], thermal_policy: Dict[str, Any]) -> str:
    """Classify thermal telemetry into OK, COOLDOWN, or ABORT without changing hardware limits."""
    temp = float(telemetry["temperature_c"])
    hw_slow = str(telemetry["hw_thermal_slowdown"]).lower() == "active"
    if hw_slow or temp >= float(thermal_policy["abort_temp_c"]):
        return "ABORT"
    if temp >= float(thermal_policy["cooldown_trigger_c"]):
        return "COOLDOWN"
    return "OK"


def enforce_thermal_guard(thermal_policy: Dict[str, Any], phase_label: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Check GPU temperature/throttling; pause cleanly if warm, or stop if hardware limits are approached."""
    events: List[Dict[str, Any]] = []
    cycles = 0
    max_cycles = int(thermal_policy.get("max_cooldown_cycles", 2))
    sleep_sec = int(thermal_policy.get("cooldown_sleep_seconds", 60))

    while True:
        tel = query_gpu_telemetry()
        state = parse_thermal_state(tel, thermal_policy)
        if state == "OK":
            return tel, events
        if state == "ABORT":
            raise RuntimeError(
                f"Thermal safety stop triggered at {phase_label}: temp={tel['temperature_c']} C, "
                f"hw_thermal_slowdown={tel['hw_thermal_slowdown']}"
            )
        if cycles >= max_cycles:
            raise RuntimeError(
                f"GPU remained >= {thermal_policy['cooldown_trigger_c']} C after {max_cycles} cooldown pauses "
                f"at {phase_label} (current={tel['temperature_c']} C); pausing M6 cleanly."
            )
        cycles += 1
        events.append({"phase": phase_label, "action": "COOLDOWN_PAUSE", "cycle": cycles, "telemetry": tel})
        print(
            f"[THERMAL COOLDOWN] {phase_label}: GPU at {tel['temperature_c']:.1f} C -> pausing {sleep_sec}s "
            f"(cycle {cycles}/{max_cycles})"
        )
        time.sleep(sleep_sec)


def inter_run_thermal_rest(thermal_policy: Dict[str, Any], next_run_id: str) -> Dict[str, Any]:
    """Allow brief passive cooling between sequential runs if GPU starts warm."""
    target_c = float(thermal_policy.get("inter_run_target_temp_c", 82.0))
    max_wait = int(thermal_policy.get("inter_run_max_wait_seconds", 45))
    tel = query_gpu_telemetry()
    waited = 0
    while float(tel["temperature_c"]) > target_c and waited < max_wait:
        time.sleep(15)
        waited += 15
        tel = query_gpu_telemetry()
    if waited > 0:
        print(f"[INTER-RUN COOLDOWN] Before {next_run_id}: rested {waited}s -> GPU at {tel['temperature_c']:.1f} C")
    return {"waited_seconds": waited, "post_rest_telemetry": tel}


def load_manifest() -> Dict[str, Any]:
    manifest = yaml.safe_load(MANIFEST_PATH.read_text())
    m5c_manifest = yaml.safe_load((PROJECT_ROOT / manifest["parent_manifest"]).read_text())
    assert manifest["data"] == m5c_manifest["data"], "M6 data block drifted from M5-C!"
    assert manifest["training"] == m5c_manifest["training"], "M6 training protocol drifted from M5-C!"
    assert manifest["shared_architecture"] == m5c_manifest["shared_architecture"], "M6 head config drifted from M5-C!"
    assert manifest["data"]["class_names"] == EXPECTED_CLASSES
    assert "Pterygium" not in manifest["data"]["class_names"]
    assert bool(manifest["training"]["use_amp"]) is False
    assert bool(manifest["training"]["evaluate_test"]) is False
    assert int(manifest["training"]["epochs"]) == 10
    assert len(manifest["conditions"]) == 8
    return manifest


def make_m6_loader_config(cond: Dict[str, Any], manifest: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "seed": int(cond["seed"]),
        "data": dict(manifest["data"]),
        "training": {
            "batch_size": int(manifest["training"]["batch_size"]),
            "num_workers": int(manifest["training"]["num_workers"]),
            "use_amp": False,
            "evaluate_test": False,
        },
    }


def build_m6_model(
    cond: Dict[str, Any], manifest: Dict[str, Any], device: torch.device
) -> Tuple[SelectiveCoAdaptationClassifier, Dict[str, Optional[str]]]:
    """Instantiate seed-matched canonical encoders and fresh seed-matched head."""
    cnn_enc = None
    trans_enc = None
    source_hashes: Dict[str, Optional[str]] = {"cnn_sha256": None, "trans_sha256": None}

    if cond.get("cnn_source_dir"):
        cnn_enc, source_hashes["cnn_sha256"] = load_canonical_encoder(
            cond["cnn_source_dir"], cond["cnn_expected_sha256"]
        )
    if cond.get("trans_source_dir"):
        trans_enc, source_hashes["trans_sha256"] = load_canonical_encoder(
            cond["trans_source_dir"], cond["trans_expected_sha256"]
        )

    set_seed(int(cond["seed"]))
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


def run_preflight(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Run disposable real-batch GPU preflight across all 8 M6 confirmation conditions."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for M6 preflight.")

    ceiling = float(manifest["gpu_safety_ceiling_mib"])
    tcfg = manifest["training"]
    tpol = manifest["thermal_policy"]
    results = []

    for cond in manifest["conditions"]:
        set_seed(int(cond["seed"]))
        loader_cfg = make_m6_loader_config(cond, manifest)
        train_loader, val_loader, test_loader = create_dataloaders(loader_cfg, load_test=False)
        assert test_loader is None
        assert len(train_loader.dataset) == 2612
        assert len(val_loader.dataset) == 560
        assert train_loader.dataset.cache_dir is not None and val_loader.dataset.cache_dir is not None

        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        model, src_hashes = build_m6_model(cond, manifest, device)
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
                inv = check_freeze_and_grad_invariants(model, frozen_snap, trainable_snap)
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
            raise RuntimeError(f"VRAM ceiling exceeded in {cond['id']}: {resv_mib:.1f} > {ceiling:.1f} MiB")

        tel, _ = enforce_thermal_guard(tpol, f"preflight_{cond['id']}")
        entry = {
            "id": cond["id"],
            "group": cond["group"],
            "seed": int(cond["seed"]),
            "mode": cond["mode"],
            "source_hashes": src_hashes,
            "parameter_audit": audit,
            "preflight_losses": losses,
            "invariants": inv,
            "peak_cuda_allocated_mib": alloc_mib,
            "peak_cuda_reserved_mib": resv_mib,
            "device_total_memory_mib": dev_total,
            "gpu_telemetry": tel,
            "status": "PASS",
        }
        results.append(entry)
        print(
            f"[PREFLIGHT PASS] {cond['id']} (seed={cond['seed']}) | train_params={audit['trainable_params']:,} | "
            f"alloc={alloc_mib:.1f} resv={resv_mib:.1f} MiB | temp={tel['temperature_c']:.1f} C"
        )

        del model, optimizer, frozen_snap, trainable_snap
        gc.collect()
        torch.cuda.empty_cache()

    report = {
        "git_info": get_git_info(),
        "gpu_safety_ceiling_mib": ceiling,
        "thermal_policy": tpol,
        "conditions": results,
        "all_passed": all(r["status"] == "PASS" for r in results),
    }
    PREFLIGHT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved M6 preflight report to {PREFLIGHT_OUT}")
    return report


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
        if summary.get("test_evaluated") is not False or int(summary.get("seed", -1)) != int(cond["seed"]):
            return False
        return True
    except Exception:
        return False


def train_m6_condition(cond: Dict[str, Any], manifest: Dict[str, Any]) -> Dict[str, Any]:
    out_dir = PROJECT_ROOT / cond["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for M6 training.")

    tcfg = manifest["training"]
    tpol = manifest["thermal_policy"]
    epochs = int(tcfg["epochs"])
    ceiling = float(manifest["gpu_safety_ceiling_mib"])
    class_names = manifest["data"]["class_names"]

    inter_run_info = inter_run_thermal_rest(tpol, cond["id"])
    start_tel, start_events = enforce_thermal_guard(tpol, f"{cond['id']}_start")

    set_seed(int(cond["seed"]))
    loader_cfg = make_m6_loader_config(cond, manifest)
    train_loader, val_loader, test_loader = create_dataloaders(loader_cfg, load_test=False)
    assert test_loader is None
    assert len(train_loader.dataset) == 2612
    assert len(val_loader.dataset) == 560
    assert train_loader.dataset.cache_dir is not None and val_loader.dataset.cache_dir is not None

    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    model, src_hashes = build_m6_model(cond, manifest, device)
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
        "group": cond["group"],
        "name": cond["name"],
        "mode": cond["mode"],
        "seed": int(cond["seed"]),
        "git_info": get_git_info(),
        "source_hashes": src_hashes,
        "data": manifest["data"],
        "training": manifest["training"],
        "shared_architecture": manifest["shared_architecture"],
        "thermal_policy": tpol,
        "output_dir": cond["output_dir"],
    }
    (out_dir / "config_resolved.yaml").write_text(yaml.safe_dump(resolved_cfg, sort_keys=False))

    history = []
    thermal_events = list(start_events)
    ep_temps: List[float] = [float(start_tel["temperature_c"])]
    hw_slowdown_epochs = 0
    sw_slowdown_epochs = 0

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
        f"\n[START] {cond['id']} (seed={cond['seed']}) | {cond['name']} | "
        f"trainable={audit['trainable_params']:,} / {audit['total_params']:,} | temp={start_tel['temperature_c']:.1f} C",
        flush=True,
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
                raise FloatingPointError(f"Non-finite loss in {cond['id']} ep {ep} step {step}: {loss.item()}")

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=float(tcfg["max_grad_norm"]),
            )
            if not torch.isfinite(grad_norm):
                ep_instability += 1
                raise FloatingPointError(f"Non-finite grad_norm in {cond['id']} ep {ep} step {step}: {grad_norm}")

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
        tr_macro_f1 = float(
            f1_score(np.concatenate(tr_targets), np.concatenate(tr_preds), average="macro", zero_division=0)
        )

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

        ep_tel, ep_cool = enforce_thermal_guard(tpol, f"{cond['id']}_ep{ep:02d}")
        thermal_events.extend(ep_cool)
        ep_temps.append(float(ep_tel["temperature_c"]))
        if str(ep_tel["hw_thermal_slowdown"]).lower() == "active":
            hw_slowdown_epochs += 1
        if str(ep_tel["sw_thermal_slowdown"]).lower() == "active":
            sw_slowdown_epochs += 1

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
                "gpu_telemetry": ep_tel,
                "val_metrics": va_metrics,
            }
        )
        print(
            f"  [{cond['id']}] Ep {ep:02d}/{epochs} | tr_F1={tr_macro_f1*100:.2f}% va_F1={val_f1*100:.2f}% | "
            f"resv={resv_mib:.0f} MiB | temp={ep_tel['temperature_c']:.1f} C ({ep_tel['sm_clock_mhz']:.0f} MHz, "
            f"sw_throt={ep_tel['sw_thermal_slowdown']}) | {tr_sec+va_sec:.1f}s",
            flush=True,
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
            "group": cond["group"],
            "seed": int(cond["seed"]),
            "mode": cond["mode"],
            "model_state_dict": best_state,
            "val_macro_f1": best_f1,
            "val_metrics": best_metrics,
            "source_hashes": src_hashes,
        },
        ckpt_path,
    )
    ckpt_sha = sha256_file(ckpt_path)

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
    thermal_summary = {
        "inter_run_cooldown": inter_run_info,
        "start_temp_c": float(ep_temps[0]),
        "min_temp_c": float(min(ep_temps)),
        "max_temp_c": float(max(ep_temps)),
        "mean_temp_c": float(np.mean(ep_temps[1:])),
        "hw_thermal_slowdown_epochs": hw_slowdown_epochs,
        "sw_thermal_slowdown_epochs": sw_slowdown_epochs,
        "cooldown_pause_events": thermal_events,
    }
    summary = {
        "experiment_id": cond["id"],
        "group": cond["group"],
        "name": cond["name"],
        "mode": cond["mode"],
        "seed": int(cond["seed"]),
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
        "thermal_telemetry": thermal_summary,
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
        f"[DONE] {cond['id']} (seed={cond['seed']}) | Best Ep {best_epoch:02d}/10 | Val F1={best_f1*100:.2f}% | "
        f"Acc={best_metrics['accuracy']*100:.2f}% | BAcc={best_metrics['balanced_accuracy']*100:.2f}% | "
        f"Time={total_wall_min:.2f}m | MaxTemp={thermal_summary['max_temp_c']:.1f} C | "
        f"Resv={mem_final['peak_cuda_reserved_mib']:.0f} MiB | sha={ckpt_sha[:16]}",
        flush=True,
    )

    del model, optimizer, scheduler, best_state, trainable_init
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="V10 M6 8-Run Multi-Seed Selective Co-Adaptation Runner")
    parser.add_argument("--preflight", action="store_true", help="Run disposable real-batch GPU preflight on M6-01..08")
    parser.add_argument("--dry-run", action="store_true", help="Print M6 protocol and run completion status")
    parser.add_argument("--run-id", type=str, default=None, help="Optional single condition id (e.g., M6-01)")
    args = parser.parse_args()

    manifest = load_manifest()

    if args.dry_run:
        print("M6 Multi-Seed Confirmation Protocol (Locked to M5-C):")
        print(json.dumps(manifest["training"], indent=2))
        for cond in manifest["conditions"]:
            done = is_run_completed(cond, manifest)
            print(f"  {cond['id']} ({cond['group']}, seed={cond['seed']}): {'COMPLETED' if done else 'PENDING'}")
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
            print(f"[SKIP] {cond['id']} already completed in {cond['output_dir']}", flush=True)
            summaries.append(json.loads((PROJECT_ROOT / cond["output_dir"] / "val_evaluation_summary.json").read_text()))
        else:
            summaries.append(train_m6_condition(cond, manifest))

        scoreboard = {
            "git_info": get_git_info(),
            "conditions": summaries,
            "completed_count": len(summaries),
        }
        SCOREBOARD_OUT.write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")

    print(f"\nM6 execution finished ({len(summaries)}/8 new runs recorded). Scoreboard saved to {SCOREBOARD_OUT}")


if __name__ == "__main__":
    main()
