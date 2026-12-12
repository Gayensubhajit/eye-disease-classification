"""Unit tests for M4 Phase A ConvNeXt-Small refinement modules and configs."""

import os
import sys
import unittest
from pathlib import Path
import yaml
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.backbone import build_model
from src.models.refinement import (
    BottleneckDeformableConvBlock,
    CoordinateAttention,
    MultiScaleFocalGlobalRefinement,
    RefinedConvNeXt,
)


M4_CONFIG_PATHS = {
    "ca": PROJECT_ROOT / "configs/m4_clean_9class_convnext_small_ca_stage4_224_seed42.yaml",
    "dcnv2": PROJECT_ROOT / "configs/m4_clean_9class_convnext_small_dcnv2_stage4_224_seed42.yaml",
    "mfg": PROJECT_ROOT / "configs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42.yaml",
}

M4_PHASE_B_CONFIGS = {
    1337: PROJECT_ROOT / "configs/m4_clean_9class_convnext_small_mfg_stage4_224_seed1337.yaml",
    2026: PROJECT_ROOT / "configs/m4_clean_9class_convnext_small_mfg_stage4_224_seed2026.yaml",
}


class TestM4RefinementModules(unittest.TestCase):
    """Verify M4 refinement config parsing, identity init, parameter counts, and 2-step gradient flow."""

    def test_m4_configs_lock_match_protocol_and_instantiate(self):
        expected_classes = {
            "ca": CoordinateAttention,
            "dcnv2": BottleneckDeformableConvBlock,
            "mfg": MultiScaleFocalGlobalRefinement,
        }
        expected_deltas = {
            "ca": 110689,
            "dcnv2": 255772,
            "mfg": 163084,
        }

        base_model = RefinedConvNeXt(
            backbone_name="convnext_small",
            pretrained=False,
            num_classes=9,
            drop_rate=0.3,
            refinement_type="none",
        )
        base_params = sum(p.numel() for p in base_model.parameters())
        self.assertEqual(base_params, 49461609)

        for mod_key, cfg_path in M4_CONFIG_PATHS.items():
            self.assertTrue(cfg_path.exists(), f"Missing config: {cfg_path}")
            with open(cfg_path, "r") as f:
                cfg = yaml.safe_load(f)

            # Protocol invariants matching M3-01 ConvNeXt-Small Seed 42
            self.assertEqual(cfg["seed"], 42)
            self.assertEqual(cfg["data"]["image_size"], 224)
            self.assertEqual(cfg["data"]["num_classes"], 9)
            self.assertEqual(cfg["training"]["epochs"], 25)
            self.assertEqual(cfg["training"]["batch_size"], 4)
            self.assertEqual(cfg["training"]["gradient_accumulation_steps"], 1)
            self.assertEqual(float(cfg["training"]["learning_rate"]), 5.0e-5)
            self.assertEqual(float(cfg["training"]["weight_decay"]), 1.0e-4)
            self.assertEqual(float(cfg["model"]["dropout"]), 0.3)
            self.assertFalse(bool(cfg["training"]["use_amp"]))
            self.assertFalse(bool(cfg["training"]["evaluate_test"]))
            self.assertEqual(cfg["model"]["refinement"]["stage"], "stage4")

            cfg["model"]["pretrained"] = False
            model = build_model(cfg)
            self.assertIsInstance(model.backbone, RefinedConvNeXt)
            self.assertEqual(model.backbone.refinement_stage, "stage4")
            self.assertIsInstance(model.backbone.refinement_module, expected_classes[mod_key])

            total_params = sum(p.numel() for p in model.parameters())
            self.assertEqual(total_params - base_params, expected_deltas[mod_key])

    def test_identity_initialization_at_t0(self):
        torch.manual_seed(42)
        feat = torch.randn(2, 768, 7, 7)
        for mod_key, cfg_path in M4_CONFIG_PATHS.items():
            with open(cfg_path, "r") as f:
                cfg = yaml.safe_load(f)
            cfg["model"]["pretrained"] = False
            model = build_model(cfg)
            model.eval()
            with torch.no_grad():
                self.assertEqual(float(model.backbone.refinement_module.gamma.item()), 0.0)
                out = model.backbone.refinement_module(feat)
                max_diff = float((out - feat).abs().max().item())
                self.assertEqual(max_diff, 0.0, f"{mod_key} failed exact identity at t=0")

    def test_two_step_gradient_flow_awakens_refinement_branch(self):
        torch.manual_seed(42)
        criterion = nn.CrossEntropyLoss()

        for mod_key, cfg_path in M4_CONFIG_PATHS.items():
            with open(cfg_path, "r") as f:
                cfg = yaml.safe_load(f)
            cfg["model"]["pretrained"] = False
            model = build_model(cfg)
            model.train()

            optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)

            x = torch.randn(2, 3, 224, 224)
            y = torch.tensor([0, 4], dtype=torch.long)

            # Step 0: gamma=0.0 initially, gamma.grad must be non-zero so gamma moves off 0
            optimizer.zero_grad()
            logits = model(x)
            self.assertEqual(logits.shape, (2, 9))
            loss0 = criterion(logits, y)
            loss0.backward()

            gamma_grad = model.backbone.refinement_module.gamma.grad
            self.assertIsNotNone(gamma_grad, f"{mod_key} gamma.grad is None at step 0")
            self.assertGreater(float(gamma_grad.abs().item()), 0.0, f"{mod_key} gamma.grad is zero at step 0")
            optimizer.step()
            self.assertNotEqual(
                float(model.backbone.refinement_module.gamma.item()),
                0.0,
                f"{mod_key} gamma remained zero after step 0",
            )

            # Step 1: once gamma != 0, every trainable parameter in refinement_module receives gradient
            optimizer.zero_grad()
            loss1 = criterion(model(x), y)
            loss1.backward()
            for pname, param in model.backbone.refinement_module.named_parameters():
                self.assertTrue(param.requires_grad)
                self.assertIsNotNone(param.grad, f"{mod_key}.{pname} grad is None at step 1")
                self.assertGreater(
                    float(param.grad.abs().sum().item()),
                    0.0,
                    f"{mod_key}.{pname} grad is zero at step 1",
                )

    def test_m4_phase_b_mfg_configs_match_m4_03_except_seed_and_output(self):
        with open(M4_CONFIG_PATHS["mfg"], "r") as f:
            ref_cfg = yaml.safe_load(f)

        for expected_seed, cfg_path in M4_PHASE_B_CONFIGS.items():
            self.assertTrue(cfg_path.exists(), f"Missing Phase B config: {cfg_path}")
            with open(cfg_path, "r") as f:
                cfg = yaml.safe_load(f)

            self.assertEqual(cfg["seed"], expected_seed)
            self.assertEqual(
                cfg["output"]["directory"],
                f"outputs/m4_clean_9class_convnext_small_mfg_stage4_224_seed{expected_seed}",
            )
            for section in ("data", "model", "loss", "training"):
                self.assertEqual(cfg[section], ref_cfg[section], f"Mismatch in section '{section}' for seed {expected_seed}")


if __name__ == "__main__":
    unittest.main()
