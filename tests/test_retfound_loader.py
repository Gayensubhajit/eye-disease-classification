"""Unit tests for fail-closed authentic RETFound CFP loading and explicit ImageNet ViT-Large alias."""

import tempfile
import unittest
from pathlib import Path

import timm
import torch

from src.models.backbone import RETFoundClassifier, ViTLargeImageNetClassifier, build_model


def _make_synthetic_retfound_mae_checkpoint(num_patches: int = 196, embed_dim: int = 1024):
    """Build a synthetic checkpoint matching official RETFound_mae_natureCFP.pth schema."""
    trunk = timm.create_model(
        "vit_large_patch16_224",
        pretrained=False,
        num_classes=1000,
        global_pool="avg",
        fc_norm=True,
    )
    sd = {k: v.clone() for k, v in trunk.state_dict().items() if not k.startswith("fc_norm.")}
    sd["norm.weight"] = torch.ones(embed_dim)
    sd["norm.bias"] = torch.zeros(embed_dim)
    sd["mask_token"] = torch.zeros(1, 1, embed_dim)
    sd["decoder_pos_embed"] = torch.zeros(1, num_patches + 1, 512)
    sd["decoder_pred.weight"] = torch.zeros(768, 512)
    return {"model": sd, "epoch": 800}


class TestRETFoundLoader(unittest.TestCase):
    def test_retfound_fails_closed_when_checkpoint_omitted(self):
        for model_name in [
            "retfound_frozen",
            "retfound_partial",
            "retfound_cfp_frozen",
            "retfound_cfp_partial",
        ]:
            cfg = {
                "data": {"num_classes": 9, "image_size": 224},
                "model": {"name": model_name, "pretrained": True, "dropout": 0.2},
            }
            with self.assertRaisesRegex(ValueError, "explicit local 'checkpoint_path'"):
                build_model(cfg)

    def test_retfound_fails_closed_when_checkpoint_missing_on_disk(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = Path(tmpdir) / "nonexistent_RETFound_mae_natureCFP.pth"
            with self.assertRaisesRegex(FileNotFoundError, "not found"):
                RETFoundClassifier(
                    num_classes=9,
                    pretrained=True,
                    checkpoint_path=str(missing_path),
                    freeze_mode="partial_ft",
                )

    def test_retfound_fails_closed_on_incompatible_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            # Case 1: non-dict checkpoint payload
            bad_type = tmp_path / "bad_type.pth"
            torch.save(["not", "a", "dict"], bad_type)
            with self.assertRaisesRegex(ValueError, "Invalid RETFound checkpoint object type"):
                RETFoundClassifier(num_classes=9, pretrained=True, checkpoint_path=str(bad_type))

            # Case 2: missing core encoder keys
            missing_keys_ckpt = tmp_path / "missing_keys.pth"
            torch.save({"model": {"head.weight": torch.zeros(9, 1024)}}, missing_keys_ckpt)
            with self.assertRaisesRegex(ValueError, "missing required key"):
                RETFoundClassifier(num_classes=9, pretrained=True, checkpoint_path=str(missing_keys_ckpt))

            # Case 3: incompatible tensor shape (e.g., 768-dim instead of ViT-Large 1024-dim)
            bad_shape = _make_synthetic_retfound_mae_checkpoint()
            bad_shape["model"]["patch_embed.proj.weight"] = torch.zeros(768, 3, 16, 16)
            bad_shape_path = tmp_path / "wrong_arch.pth"
            torch.save(bad_shape, bad_shape_path)
            with self.assertRaisesRegex(ValueError, "Incompatible tensor shapes"):
                RETFoundClassifier(num_classes=9, pretrained=True, checkpoint_path=str(bad_shape_path))

    def test_retfound_loads_valid_mae_checkpoint_and_freezes_correctly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "RETFound_mae_natureCFP.pth"
            torch.save(_make_synthetic_retfound_mae_checkpoint(), ckpt_path)

            # Frozen probe (B08a)
            cfg_frozen = {
                "data": {"num_classes": 9, "image_size": 224},
                "model": {
                    "name": "authentic_retfound_cfp_frozen",
                    "pretrained": True,
                    "dropout": 0.2,
                    "checkpoint_path": str(ckpt_path),
                    "freeze_mode": "linear_probe",
                    "global_pool": True,
                },
            }
            m_frozen = build_model(cfg_frozen)
            rep_f = m_frozen.backbone.load_report
            self.assertEqual(rep_f["total_params"], 303_310_857)
            self.assertEqual(rep_f["trainable_params"], 11_273)
            self.assertEqual(rep_f["discarded_decoder_keys_count"], 3)
            self.assertEqual(
                set(rep_f["missing_keys"]),
                {"fc_norm.weight", "fc_norm.bias", "head.weight", "head.bias"},
            )
            self.assertEqual(m_frozen(torch.randn(2, 3, 224, 224)).shape, (2, 9))

            # Partial FT last 4 blocks (B08b)
            cfg_partial = {
                "data": {"num_classes": 9, "image_size": 224},
                "model": {
                    "name": "authentic_retfound_cfp_partial",
                    "pretrained": True,
                    "dropout": 0.2,
                    "checkpoint_path": str(ckpt_path),
                    "freeze_mode": "partial_ft",
                    "unfreeze_last_n_blocks": 4,
                    "global_pool": True,
                },
            }
            m_partial = build_model(cfg_partial)
            rep_p = m_partial.backbone.load_report
            self.assertEqual(rep_p["total_params"], 303_310_857)
            self.assertEqual(rep_p["trainable_params"], 50_396_169)
            self.assertEqual(m_partial(torch.randn(2, 3, 224, 224)).shape, (2, 9))

    def test_retfound_pos_embed_interpolation_to_384(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "RETFound_mae_natureCFP.pth"
            torch.save(_make_synthetic_retfound_mae_checkpoint(), ckpt_path)
            model = RETFoundClassifier(
                num_classes=9,
                pretrained=True,
                checkpoint_path=str(ckpt_path),
                freeze_mode="linear_probe",
                img_size=384,
            )
            self.assertEqual(tuple(model.trunk.pos_embed.shape), (1, 577, 1024))
            self.assertEqual(model(torch.randn(1, 3, 384, 384)).shape, (1, 9))

    def test_explicit_vit_large_imagenet_alias(self):
        model = ViTLargeImageNetClassifier(num_classes=9, pretrained=False, freeze_mode="partial_ft")
        self.assertEqual(model(torch.randn(1, 3, 224, 224)).shape, (1, 9))


if __name__ == "__main__":
    unittest.main()
