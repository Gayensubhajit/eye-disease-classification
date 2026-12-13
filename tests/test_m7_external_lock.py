"""Unit tests for V10 M7-C external locked manifest, conservative 48-image exclusion, and stats primitives."""

import csv
import hashlib
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_v10_m7_external import holm  # noqa: E402

MAN = yaml.safe_load((ROOT / "configs/M7_EXTERNAL_LOCKED_MANIFEST.yaml").read_text())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(1 << 20):
            h.update(c)
    return h.hexdigest()


class TestM7ExternalLock(unittest.TestCase):
    def test_manifest_and_cohort_exclusion_invariants(self):
        self.assertEqual(MAN["dataset"]["total_acquired_images"], 3200)
        self.assertEqual(MAN["dataset"]["excluded_flagged_images_count"], 48)
        self.assertEqual(MAN["dataset"]["eligible_retained_images_count"], 3152)
        self.assertEqual(len(MAN["dataset"]["excluded_images"]), 48)
        cohort_p = ROOT / MAN["dataset"]["cohort_csv"]
        self.assertEqual(sha256_file(cohort_p), MAN["dataset"]["cohort_csv_sha256"])

        rows = list(csv.DictReader(open(cohort_p)))
        self.assertEqual(len(rows), 3200)
        ret = [r for r in rows if r["excluded_flag"] == "False"]
        excl = [r for r in rows if r["excluded_flag"] == "True"]
        self.assertEqual(len(ret), 3152)
        self.assertEqual(len(excl), 48)
        self.assertEqual(len({r["sample_uid"] for r in rows}), 3200)

        # Verify zero rare-category positive losses from conservative exclusion
        for col, exp_pos in [("ODE", 96), ("CSR", 61), ("MS", 27), ("MYA", 167), ("RP", 10)]:
            self.assertEqual(sum(int(r[col]) for r in ret), exp_pos)

    def test_checkpoint_and_ensemble_lock_match_internal(self):
        internal = yaml.safe_load((ROOT / "configs/M7_LOCKED_EVALUATION_MANIFEST.yaml").read_text())
        self.assertEqual(MAN["families"], internal["families"])
        self.assertEqual(MAN["ensembles"], internal["ensembles"])
        self.assertEqual(MAN["predetermined_deployment_checkpoint"], "orig_mfg_s42")
        self.assertEqual(len(MAN["mappings"]["primary_compatible"]), 5)
        self.assertEqual(MAN["mappings"]["excluded"][0]["rfmid_col"], "RT")

    def test_holm_adjustment(self):
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


if __name__ == "__main__":
    unittest.main()
