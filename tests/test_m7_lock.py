"""Unit tests for the locked M7 evaluation manifest and analysis primitives (no test-set access)."""

import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_v10_m7 import ece_bins, fast_f1, holm, softmax  # noqa: E402

MAN = yaml.safe_load((ROOT / "configs/M7_LOCKED_EVALUATION_MANIFEST.yaml").read_text())


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(1 << 20):
            h.update(c)
    return h.hexdigest()


class TestM7Lock(unittest.TestCase):
    def test_manifest_structure_and_hashes(self):
        ents = [e for fam in MAN["families"].values() for e in fam]
        self.assertEqual(len(ents), 15)
        self.assertEqual(len({e["id"] for e in ents}), 15)
        self.assertEqual(len({e["sha256"] for e in ents}), 15)
        for e in ents:
            self.assertEqual(sha(ROOT / e["checkpoint"]), e["sha256"], e["id"])
        self.assertEqual(MAN["predetermined_deployment_checkpoint"], "orig_mfg_s42")
        self.assertEqual(MAN["dataset"]["expected_native_nine_class_test_images"], 561)
        self.assertEqual(sum(MAN["dataset"]["expected_class_support"].values()), 561)
        self.assertEqual(len(MAN["classes"]), 9)
        self.assertNotIn("Pterygium", " ".join(MAN["classes"]))

    def test_ensembles_equal_fixed_weights(self):
        ids = {e["id"] for fam in MAN["families"].values() for e in fam}
        self.assertEqual(len(MAN["ensembles"]), 3)
        for ens in MAN["ensembles"]:
            self.assertEqual(len(ens["members"]), 3)
            self.assertTrue(set(ens["members"]) <= ids)
            self.assertAlmostEqual(sum(ens["weights"]), 1.0)
            self.assertTrue(all(abs(w - 1 / 3) < 1e-12 for w in ens["weights"]))

    def test_predeclared_family_size_and_members(self):
        fam = MAN["statistics"]["predeclared_family"]
        self.assertEqual(len(fam), 11)
        known = {e["id"] for f in MAN["families"].values() for e in f} | {e["id"] for e in MAN["ensembles"]}
        for c in fam:
            self.assertIn(c["a"], known)
            self.assertIn(c["b"], known)

    def test_primitives(self):
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8])
        self.assertAlmostEqual(float(fast_f1(y, y).mean()), 1.0)
        p = softmax(np.eye(9)[y] * 10.0)
        ece, rows = ece_bins(p, y)
        self.assertLess(ece, 1e-3)
        self.assertEqual(sum(r["n"] for r in rows), 9)


if __name__ == "__main__":
    unittest.main()
