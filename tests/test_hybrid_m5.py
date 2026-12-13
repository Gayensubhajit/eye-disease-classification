"""Unit tests for M5 Phase A AMCT-Fusion heads, frozen encoders, and integrity invariants."""

import sys
import unittest
from pathlib import Path
import yaml
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.backbone import build_model
from src.models.hybrid import (
    AMCTFusionClassifier,
    AdaptiveGatedFusionHead,
    ConcatFusionHead,
    MatchedMLPConcatHead,
    SingleBranchClassifierHead,
    build_hybrid_head,
    classify_from_pre_logits,
    extract_pre_logits,
)


MANIFEST_PATH = PROJECT_ROOT / "configs/m5_phase_a_manifest.yaml"
PHASE_B_MANIFEST_PATH = PROJECT_ROOT / "configs/m5_phase_b_manifest.yaml"


class TestM5HybridArchitecture(unittest.TestCase):
    """Verify M5 Phase A fusion heads, parameter matching, frozen encoder guards, and pre-logit parity."""

    def test_manifest_conditions_and_parameter_matching(self):
        manifest = yaml.safe_load(MANIFEST_PATH.read_text())
        self.assertEqual(manifest["seed"], 42)
        self.assertEqual(manifest["data"]["train_samples"], 2612)
        self.assertEqual(manifest["data"]["val_samples"], 560)
        self.assertFalse(bool(manifest["training"]["use_amp"]))
        self.assertFalse(bool(manifest["training"]["evaluate_test"]))
        self.assertEqual(len(manifest["conditions"]), 9)

        sa = manifest["shared_architecture"]
        param_counts = {}
        for cond in manifest["conditions"]:
            cfg = {"data": manifest["data"], "model": {**sa, **cond, "dropout": manifest["training"]["dropout"]}}
            head, target = build_hybrid_head(cfg)
            param_counts[cond["id"]] = sum(p.numel() for p in head.parameters())
            self.assertIn(target, ("cnn_only", "trans_only", "dual"))

        # Check exact parameter counts and <0.1% parity between Matched MLP (H06/H07) and Gated (H08/H09)
        self.assertEqual(param_counts["H01"], param_counts["H02"])
        self.assertEqual(param_counts["H01"], param_counts["H03"])
        self.assertEqual(param_counts["H04"], param_counts["H05"])
        self.assertEqual(param_counts["H06"], param_counts["H07"])
        self.assertEqual(param_counts["H08"], param_counts["H09"])
        rel_gap = abs(param_counts["H06"] - param_counts["H08"]) / param_counts["H08"]
        self.assertLess(rel_gap, 0.001, f"Matched MLP vs Gated parameter gap too large: {rel_gap:.4%}")

    def test_pre_logit_extraction_exact_parity_all_encoders(self):
        torch.manual_seed(42)
        x = torch.randn(2, 3, 224, 224)
        for cfg_rel in (
            "configs/m3_clean_9class_b01_convnext_small_224_seed42.yaml",
            "configs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42.yaml",
            "configs/m3_clean_9class_b05_swin_tiny_224_seed42.yaml",
        ):
            cfg = yaml.safe_load((PROJECT_ROOT / cfg_rel).read_text())
            cfg["model"]["pretrained"] = False
            model = build_model(cfg)
            model.eval()
            with torch.no_grad():
                pre = extract_pre_logits(model, x)
                self.assertEqual(pre.shape, (2, 768))
                logits_split = classify_from_pre_logits(model, pre)
                logits_full = model(x)
                max_diff = float((logits_split - logits_full).abs().max().item())
                self.assertLess(max_diff, 1e-6, f"Split pre-logit mismatch on {cfg_rel}: {max_diff}")

    def test_frozen_encoders_locked_and_head_gradients_flow(self):
        torch.manual_seed(42)
        cnn_cfg = yaml.safe_load((PROJECT_ROOT / "configs/m4_clean_9class_convnext_small_mfg_stage4_224_seed42.yaml").read_text())
        swin_cfg = yaml.safe_load((PROJECT_ROOT / "configs/m3_clean_9class_b05_swin_tiny_224_seed42.yaml").read_text())
        cnn_cfg["model"]["pretrained"] = False
        swin_cfg["model"]["pretrained"] = False

        cnn_enc = build_model(cnn_cfg)
        swin_enc = build_model(swin_cfg)
        head = AdaptiveGatedFusionHead(cnn_dim=768, trans_dim=768, proj_dim=256, gate_hidden=128, num_classes=9, dropout=0.3)

        hybrid = AMCTFusionClassifier(cnn_enc, swin_enc, head, branch_target="dual")
        hybrid.train(True)

        # Even after hybrid.train(True), encoders must stay permanently eval & frozen
        self.assertFalse(hybrid.cnn_encoder.training)
        self.assertFalse(hybrid.trans_encoder.training)
        self.assertTrue(hybrid.fusion_head.training)
        for p in hybrid.cnn_encoder.parameters():
            self.assertFalse(p.requires_grad)
        for p in hybrid.trans_encoder.parameters():
            self.assertFalse(p.requires_grad)

        x = torch.randn(2, 3, 224, 224)
        y = torch.tensor([0, 4], dtype=torch.long)
        logits = hybrid(x)
        self.assertEqual(logits.shape, (2, 9))
        loss = nn.CrossEntropyLoss()(logits, y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        for pname, p in hybrid.fusion_head.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing grad for {pname}")
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().sum().item()), 0.0, f"Zero grad for {pname}")

        for p in list(hybrid.cnn_encoder.parameters()) + list(hybrid.trans_encoder.parameters()):
            self.assertIsNone(p.grad)

    def test_gated_fusion_branch_modes_and_determinism(self):
        torch.manual_seed(42)
        h1 = AdaptiveGatedFusionHead()
        torch.manual_seed(42)
        h2 = AdaptiveGatedFusionHead()
        xc = torch.randn(4, 768)
        xs = torch.randn(4, 768)
        h1.eval()
        h2.eval()
        with torch.no_grad():
            out1, d1 = h1.forward_with_details(xc, xs, branch_mode="both")
            out2, _ = h2.forward_with_details(xc, xs, branch_mode="both")
            self.assertEqual(float((out1 - out2).abs().max().item()), 0.0)
            self.assertEqual(d1["g"].shape, (4, 256))
            self.assertTrue(((d1["g"] > 0.0) & (d1["g"] < 1.0)).all())

            # Inference branch suppression paths execute cleanly
            o_cnn, _ = h1.forward_with_details(xc, xs, branch_mode="cnn_only")
            o_tr, _ = h1.forward_with_details(xc, xs, branch_mode="trans_only")
            o_eq, _ = h1.forward_with_details(xc, xs, branch_mode="equal_half")
            self.assertEqual(o_cnn.shape, (4, 9))
            self.assertEqual(o_tr.shape, (4, 9))
            self.assertEqual(o_eq.shape, (4, 9))

    def test_phase_b_manifest_parity_separate_caches_and_checkpoint_hashes(self):
        import hashlib

        def sha256_file(p: Path) -> str:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while chunk := f.read(1024 * 1024):
                    h.update(chunk)
            return h.hexdigest()

        ma = yaml.safe_load(MANIFEST_PATH.read_text())
        mb = yaml.safe_load(PHASE_B_MANIFEST_PATH.read_text())
        self.assertEqual(mb["data"]["train_samples"], 2612)
        self.assertEqual(mb["data"]["val_samples"], 560)
        self.assertEqual(mb["data"]["class_names"], ma["data"]["class_names"])
        self.assertEqual(mb["shared_architecture"], ma["shared_architecture"])
        for k in ("epochs", "batch_size", "optimizer", "learning_rate", "weight_decay", "dropout", "loss", "scheduler", "use_amp", "evaluate_test"):
            self.assertEqual(mb["training"][k], ma["training"][k], f"Training param mismatch for {k}")

        cond_ids = [c["id"] for c in mb["conditions"]]
        self.assertEqual(cond_ids, ["H01", "H02", "H03", "H04", "H06", "H08"])
        self.assertEqual(set(mb["seeds"].keys()), {1337, 2026})

        for seed, scfg in mb["seeds"].items():
            self.assertNotEqual(scfg["train_cache"], scfg["val_cache"])
            self.assertIn("train", scfg["train_cache"])
            self.assertIn("val", scfg["val_cache"])
            for enc_key, einfo in scfg["encoders"].items():
                ckpt = PROJECT_ROOT / einfo["dir"] / "best_model.pth"
                self.assertTrue(ckpt.exists(), f"Missing encoder checkpoint {ckpt}")
                self.assertEqual(sha256_file(ckpt), einfo["expected_sha256"], f"Hash mismatch for seed {seed} {enc_key}")


if __name__ == "__main__":
    unittest.main()
