"""Registered lcsf val task-family and mechanism regression checks."""
import unittest

from lab import skill_latent_life


class LCSFValRegressionTest(unittest.TestCase):
    def test_lcsf_val_task_family_and_mechanism_checks(self):
        report = skill_latent_life.evaluate_lcsf(
            "val", worlds=4, seeds=(0, 1), ticks=240, max_level=2, budget=512,
            period=4, checks=True, commit="local", dirty="yes",
            image="python:3.13.18-slim")
        calibration = report["calibration"]
        self.assertTrue(calibration["ceiling_separates_controls"])
        self.assertFalse(calibration["ceiling_saturated"])
        self.assertFalse(calibration["floor"])
        self.assertGreaterEqual(calibration["oracle_minus_best_control"], 0.2)
        self.assertAlmostEqual(calibration["oracle"], 0.5)
        self.assertAlmostEqual(calibration["best_control"], 0.25416666666666665)
        mechanism = report["mechanism"]
        for key in ("decision_ok", "budget_ok", "equal_policy", "same_tables",
                    "same_cache", "task_ok", "weight_ok", "progress_terminated",
                    "progress_budget_ok", "progress_restarts_bounded"):
            self.assertTrue(mechanism[key], key)
        self.assertEqual(mechanism["revalue_consequence_recomputed_max"], 0)
        self.assertGreaterEqual(mechanism["cache_task_evictions_min"], 1)
        self.assertGreaterEqual(mechanism["cache_weight_evictions_min"], 1)
        self.assertGreaterEqual(mechanism["progress_forced_finishes_min"], 1)
        self.assertLess(abs(calibration["full_minus_local"]), 0.2)
        self.assertLess(calibration["local_memory_ratio"], 0.01)
        rows = report["rows"]
        self.assertEqual(len(rows), 4 * 2 * 6)
        for row in rows:
            self.assertEqual(row["replays"], 0)
            self.assertEqual(row["privileged"], row["arm"] == "oracle")
            self.assertEqual(row["experiences"], 0 if row["arm"] == "oracle" else 96)
