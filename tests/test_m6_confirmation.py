"""Unit tests for V10 M6 multi-seed confirmation manifest, checkpoint bindings, and thermal safety guard."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v10_m6 import enforce_thermal_guard, load_manifest, parse_thermal_state

M6_MANIFEST = PROJECT_ROOT / "configs/m6_manifest.yaml"
M5C_MANIFEST = PROJECT_ROOT / "configs/m5c_manifest.yaml"


class TestM6ConfirmationProtocol(unittest.TestCase):
    """Verify M6 8-run matrix parity with M5-C, unique output isolation, and thermal safety limits."""

    def test_manifest_strict_parity_with_m5c_and_unique_outputs(self):
        m6 = load_manifest()
        m5c = yaml.safe_load(M5C_MANIFEST.read_text())

        self.assertEqual(m6["data"], m5c["data"])
        self.assertEqual(m6["training"], m5c["training"])
        self.assertEqual(m6["shared_architecture"], m5c["shared_architecture"])
        self.assertEqual(len(m6["conditions"]), 8)

        # Confirm 4 Seed 1337 + 4 Seed 2026 runs in exact order
        expected_pairs = [
            ("M6-01", "Selective_ConvNeXt", 1337, "cnn_base"),
            ("M6-02", "Selective_Swin", 1337, "swin"),
            ("M6-03", "Selective_MFG", 1337, "cnn_mfg"),
            ("M6-04", "Selective_Hybrid", 1337, "dual_concat"),
            ("M6-05", "Selective_ConvNeXt", 2026, "cnn_base"),
            ("M6-06", "Selective_Swin", 2026, "swin"),
            ("M6-07", "Selective_MFG", 2026, "cnn_mfg"),
            ("M6-08", "Selective_Hybrid", 2026, "dual_concat"),
        ]
        seen_dirs = {r["output_dir"] for r in m6["preserved_seed42_runs"]}
        for cond, (cid, grp, seed, mode) in zip(m6["conditions"], expected_pairs):
            self.assertEqual(cond["id"], cid)
            self.assertEqual(cond["group"], grp)
            self.assertEqual(int(cond["seed"]), seed)
            self.assertEqual(cond["mode"], mode)
            self.assertNotIn(cond["output_dir"], seen_dirs)
            seen_dirs.add(cond["output_dir"])
            if cond["cnn_source_dir"]:
                self.assertIn(f"seed{seed}", cond["cnn_source_dir"])
            if cond["trans_source_dir"]:
                self.assertIn(f"seed{seed}", cond["trans_source_dir"])

    def test_thermal_policy_bounds_and_guard_behavior(self):
        m6 = yaml.safe_load(M6_MANIFEST.read_text())
        tp = m6["thermal_policy"]
        self.assertLess(float(tp["cooldown_trigger_c"]), float(tp["abort_temp_c"]))
        self.assertLess(float(tp["abort_temp_c"]), float(tp["gpu_hw_slowdown_temp_c"]))
        self.assertLess(float(tp["gpu_hw_slowdown_temp_c"]), float(tp["gpu_shutdown_temp_c"]))

        ok_tel = {
            "temperature_c": 85.0,
            "sm_clock_mhz": 1500.0,
            "power_draw_w": 55.0,
            "hw_thermal_slowdown": "Not Active",
            "sw_thermal_slowdown": "Active",
            "device_memory_used_mib": 700.0,
        }
        self.assertEqual(parse_thermal_state(ok_tel, tp), "OK")

        cool_tel = {**ok_tel, "temperature_c": 91.5}
        self.assertEqual(parse_thermal_state(cool_tel, tp), "COOLDOWN")

        abort_temp_tel = {**ok_tel, "temperature_c": 94.5}
        self.assertEqual(parse_thermal_state(abort_temp_tel, tp), "ABORT")

        abort_hw_tel = {**ok_tel, "temperature_c": 82.0, "hw_thermal_slowdown": "Active"}
        self.assertEqual(parse_thermal_state(abort_hw_tel, tp), "ABORT")

        with patch("scripts.run_v10_m6.time.sleep") as mock_sleep, patch(
            "scripts.run_v10_m6.query_gpu_telemetry", side_effect=[cool_tel, ok_tel]
        ):
            tel, events = enforce_thermal_guard({**tp, "cooldown_sleep_seconds": 1}, "unit_test")
            mock_sleep.assert_called_once_with(1)
            self.assertEqual(len(events), 1)
            self.assertEqual(tel["temperature_c"], 85.0)

        with self.assertRaises(RuntimeError), patch(
            "scripts.run_v10_m6.query_gpu_telemetry", return_value=abort_hw_tel
        ):
            enforce_thermal_guard(tp, "unit_test_abort")


if __name__ == "__main__":
    unittest.main()
