"""Unit tests for M5-C bounded selective co-adaptation wrappers, freeze guards, and parameter matching."""

import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.backbone import build_model
from src.models.hybrid import (
    ConcatFusionHead,
    SelectiveCoAdaptationClassifier,
    SingleBranchMatchedHead,
    build_hybrid_head,
    extract_pre_logits,
)

MANIFEST_PATH = PROJECT_ROOT / "configs/m5c_manifest.yaml"


class TestM5CSelectiveCoAdaptation(unittest.TestCase):
    """Verify M5-C Stage-4 unfreezing, frozen eval locks, gradient flow, head parity, and manifest locks."""

    def _build_dummy_encoders(self):
        cfg_base = yaml.safe_load((PROJECT_ROOT / "configs/m3_clean_9class_b01_convnext_small_224_seed42.yaml").read_text())
        cfg_swin = yaml.safe_load((PROJECT_ROOT / "configs/m3_clean_9class_b05_swin_tiny_224_seed42.yaml").read_text())
        cfg_mfg = yaml.safe_load(
            (PROJECT_ROOT / "configs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42.yaml").read_text()
        )
        for c in (cfg_base, cfg_swin, cfg_mfg):
            c["model"]["pretrained"] = False
        return build_model(cfg_base), build_model(cfg_swin), build_model(cfg_mfg)

    def test_manifest_locks_and_matched_head_capacity(self):
        manifest = yaml.safe_load(MANIFEST_PATH.read_text())
        self.assertEqual(manifest["seed"], 42)
        self.assertEqual(manifest["data"]["train_samples"], 2612)
        self.assertEqual(manifest["data"]["val_samples"], 560)
        self.assertEqual(manifest["data"]["image_size"], 224)
        self.assertEqual(manifest["data"]["train_dir"], "data_clean/train")
        self.assertEqual(manifest["data"]["val_dir"], "data_clean/val")
        self.assertTrue(bool(manifest["data"]["crop_fundus"]))
        self.assertTrue(bool(manifest["data"]["apply_clahe"]))
        self.assertNotIn("Pterygium", manifest["data"]["class_names"])
        self.assertEqual(len(manifest["data"]["class_names"]), 9)
        tcfg = manifest["training"]
        self.assertEqual(int(tcfg["epochs"]), 10)
        self.assertAlmostEqual(float(tcfg["backbone_lr"]), 1e-5)
        self.assertAlmostEqual(float(tcfg["head_lr"]), 1e-4)
        self.assertAlmostEqual(float(tcfg["weight_decay"]), 1e-4)
        self.assertAlmostEqual(float(tcfg["dropout"]), 0.3)
        self.assertEqual(int(tcfg["batch_size"]), 4)
        self.assertEqual(int(tcfg["gradient_accumulation_steps"]), 1)
        self.assertFalse(bool(tcfg["use_amp"]))
        self.assertFalse(bool(tcfg["evaluate_test"]))
        self.assertEqual(len(manifest["conditions"]), 4)

        sa = manifest["shared_architecture"]
        counts = {}
        for cond in manifest["conditions"]:
            hcfg = {"data": manifest["data"], "model": {**sa, **cond, "dropout": tcfg["dropout"]}}
            head, _ = build_hybrid_head(hcfg)
            counts[cond["id"]] = sum(p.numel() for p in head.parameters())

        self.assertEqual(counts["M5C-01"], 402465)
        self.assertEqual(counts["M5C-01"], counts["M5C-02"])
        self.assertEqual(counts["M5C-01"], counts["M5C-03"])
        self.assertEqual(counts["M5C-04"], 402441)
        rel_gap = abs(counts["M5C-01"] - counts["M5C-04"]) / counts["M5C-04"]
        self.assertLess(rel_gap, 0.001, f"Matched single vs concat head gap too large: {rel_gap:.4%}")

    def test_pre_logit_parity_at_init(self):
        torch.manual_seed(42)
        enc_base, enc_swin, enc_mfg = self._build_dummy_encoders()
        x = torch.randn(2, 3, 224, 224)

        m1 = SelectiveCoAdaptationClassifier("cnn_base", SingleBranchMatchedHead(), cnn_encoder=enc_base)
        m2 = SelectiveCoAdaptationClassifier("swin", SingleBranchMatchedHead(), trans_encoder=enc_swin)
        m3 = SelectiveCoAdaptationClassifier("cnn_mfg", SingleBranchMatchedHead(), cnn_encoder=enc_mfg)

        m1.eval()
        m2.eval()
        m3.eval()
        enc_base.eval()
        enc_swin.eval()
        enc_mfg.eval()

        with torch.no_grad():
            self.assertLess((m1.forward_cnn_pre_logits(x) - extract_pre_logits(enc_base, x)).abs().max().item(), 1e-6)
            self.assertLess((m2.forward_trans_pre_logits(x) - extract_pre_logits(enc_swin, x)).abs().max().item(), 1e-6)
            self.assertLess((m3.forward_cnn_pre_logits(x) - extract_pre_logits(enc_mfg, x)).abs().max().item(), 1e-6)

    def test_freeze_eval_locks_and_step_updates_all_4_modes(self):
        torch.manual_seed(42)
        x = torch.randn(2, 3, 224, 224)
        y = torch.tensor([0, 3], dtype=torch.long)

        for mode in ("cnn_base", "swin", "cnn_mfg", "dual_concat"):
            enc_base, enc_swin, enc_mfg = self._build_dummy_encoders()
            if mode == "cnn_base":
                model = SelectiveCoAdaptationClassifier(mode, SingleBranchMatchedHead(), cnn_encoder=enc_base)
                expected_bb_train = 15472128
            elif mode == "swin":
                model = SelectiveCoAdaptationClassifier(mode, SingleBranchMatchedHead(), trans_encoder=enc_swin)
                expected_bb_train = 15368112
            elif mode == "cnn_mfg":
                model = SelectiveCoAdaptationClassifier(mode, SingleBranchMatchedHead(), cnn_encoder=enc_mfg)
                expected_bb_train = 15635212
            else:
                model = SelectiveCoAdaptationClassifier(
                    mode, ConcatFusionHead(), cnn_encoder=enc_base, trans_encoder=enc_swin
                )
                expected_bb_train = 15472128 + 15368112

            audit = model.parameter_audit()
            self.assertEqual(audit["backbone_trainable_params"], expected_bb_train)

            model.train(True)
            if model.cnn_encoder is not None:
                bb = model.cnn_encoder.backbone
                self.assertFalse(bb.stem.training)
                for idx in range(3):
                    self.assertFalse(bb.stages[idx].training)
                self.assertTrue(bb.stages[3].training)
                self.assertTrue(bb.head.norm.training)
                self.assertFalse(bb.head.drop.training)
                self.assertFalse(bb.head.fc.training)
            if model.trans_encoder is not None:
                bb = model.trans_encoder.backbone
                self.assertFalse(bb.patch_embed.training)
                for idx in range(3):
                    self.assertFalse(bb.layers[idx].training)
                self.assertTrue(bb.layers[3].training)
                self.assertTrue(bb.norm.training)
                self.assertFalse(bb.head.drop.training)
                self.assertFalse(bb.head.fc.training)

            frozen_before = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
            trainable_before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

            groups = model.get_optimizer_param_groups(backbone_lr=1e-5, head_lr=1e-4, weight_decay=1e-4)
            self.assertEqual(groups[0]["lr"], 1e-5)
            self.assertEqual(groups[1]["lr"], 1e-4)
            opt = torch.optim.AdamW(groups)

            for _ in range(2):
                opt.zero_grad()
                logits = model(x)
                loss = nn.CrossEntropyLoss()(logits, y)
                loss.backward()

                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        self.assertIsNone(p.grad, f"Frozen param {name} got grad in {mode}")
                    else:
                        self.assertIsNotNone(p.grad, f"Trainable param {name} missing grad in {mode}")
                        self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad on {name} in {mode}")

                opt.step()

            for name, p in model.named_parameters():
                if not p.requires_grad:
                    self.assertEqual((p.detach() - frozen_before[name]).abs().max().item(), 0.0)
                else:
                    self.assertGreater((p.detach() - trainable_before[name]).abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
