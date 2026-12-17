"""RET2 contextual-memory vs overwrite benchmark: mechanisms, metrics and refusal."""
from __future__ import annotations

import ctypes
import gc
import tempfile
import unittest
from pathlib import Path

from lab import i1_ret2 as ret2
from lab import i1_retention as ret


class Ret2Test(unittest.TestCase):
    def tearDown(self):
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass

    def test_test_split_is_refused_by_api_and_cli(self):
        with self.assertRaises(ValueError):
            ret2.evaluate(split="test", worlds=1, seeds=(0,), scenarios=("A_B_A",),
                          arms=("minimal",), checkpoints=(0, 4))
        with self.assertRaises(ValueError):
            ret2.run("A_B_A", "minimal", split="test")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forbidden.json"
            code = ret2.main(["--split", "test", "--worlds", "1", "--seeds", "0",
                              "--scenarios", "A_B_A", "--arms", "minimal",
                              "--checkpoints", "0,4", "--out", str(path)])
            self.assertEqual(code, 2)
            self.assertFalse(path.exists())

    def test_validation(self):
        for bad in ("nope", "test", "A_A"):
            with self.assertRaises(ValueError):
                ret2.run(bad, "minimal", checkpoints=(0, 4))
        with self.assertRaises(ValueError):
            ret2.run("A_B_A", "nope", checkpoints=(0, 4))
        for bad in ((1, 2), (0, 0), (0, 4, 2), (-1, 4), (0,)):
            with self.assertRaises(ValueError):
                ret2.run("A_B_A", "minimal", checkpoints=bad)
        self.assertEqual(ret2.SCENARIO_NAMES,
                         ("A_B_A", "A_B_C_A", "A_B_repeat"))
        self.assertEqual(ret2.CHECKPOINTS,
                         (0, 1, 2, 4, 8, 16, 32, 64, 128))

    def test_unseen_vs_seen_rules_curve_metrics_and_auc(self):
        row = ret2.run("A_B_A", "minimal", world=0, seed=0,
                       checkpoints=(0, 1, 2, 4, 8, 16))
        self.assertEqual(len(row["ret2"]["returns"]), 1)
        item = row["ret2"]["returns"][0]
        self.assertEqual(item["after_phase"], "B")
        self.assertEqual(item["position"], 2)
        curve, metrics = item["curve"], item["metrics"]
        self.assertEqual([c["experiences"] for c in curve],
                         [0, 1, 2, 4, 8, 16])
        phase = row["phases"][2]
        self.assertEqual(phase["tag"], "A")
        for entry, point in zip(phase["checkpoints"], curve):
            by_op = entry["probe_by_op"]["A"]
            observed = set(entry["observed_ops"])
            self.assertAlmostEqual(entry["probe"]["A"],
                                   sum(by_op.values()) / len(by_op))
            seen = [v for op, v in by_op.items() if op in observed]
            unseen = [v for op, v in by_op.items() if op not in observed]
            expected_seen = sum(seen) / len(seen) if seen else None
            expected_unseen = sum(unseen) / len(unseen) if unseen else None
            self.assertEqual(point["seen_ops"], len(seen))
            self.assertEqual(point["unseen_ops"], len(unseen))
            if expected_seen is None:
                self.assertIsNone(point["seen_accuracy"])
            else:
                self.assertAlmostEqual(point["seen_accuracy"], expected_seen)
            if expected_unseen is None:
                self.assertIsNone(point["unseen_accuracy"])
            else:
                self.assertAlmostEqual(point["unseen_accuracy"], expected_unseen)
            self.assertAlmostEqual(point["probe_accuracy"], entry["probe"]["A"])
        self.assertEqual(curve[0]["unseen_ops"],
                         len(phase["checkpoints"][0]["probe_by_op"]["A"]))
        self.assertEqual(phase["checkpoints"][0]["observed_ops"], [])
        self.assertEqual(len(phase["checkpoints"][1]["observed_ops"]), 1)
        observed = [set(entry["observed_ops"]) for entry in phase["checkpoints"]]
        for earlier, later in zip(observed, observed[1:]):
            self.assertLessEqual(earlier, later)
        self.assertGreater(curve[3]["seen_ops"], 0)
        self.assertGreater(curve[3]["unseen_ops"], 0)
        self.assertAlmostEqual(
            metrics["unseen_accuracy_4"], curve[3]["unseen_accuracy"])
        self.assertAlmostEqual(
            metrics["seen_accuracy_4"], curve[3]["seen_accuracy"])
        self.assertAlmostEqual(
            metrics["unseen_minus_seen_4"],
            metrics["unseen_accuracy_4"] - metrics["seen_accuracy_4"])
        points = [(c["experiences"], c["probe_accuracy"]) for c in curve]
        expected_auc = sum(
            (b[0] - a[0]) * (a[1] + b[1]) / 2.0
            for a, b in zip(points, points[1:])) / (points[-1][0] - points[0][0])
        self.assertAlmostEqual(metrics["learning_auc"], expected_auc)
        self.assertAlmostEqual(metrics["early_auc"], expected_auc)
        self.assertAlmostEqual(
            metrics["forgetting_accuracy"],
            metrics["baseline_accuracy"] - metrics["return_start_accuracy"])
        self.assertAlmostEqual(
            metrics["return_end_accuracy"], curve[-1]["probe_accuracy"])
        wrong = sum(1 for c in curve if c["context_choice"] == "wrong")
        self.assertEqual(metrics["wrong_context_choices"], wrong)
        self.assertAlmostEqual(
            metrics["wrong_context_share"], wrong / len(curve))

    def test_context_choice_marks_overwrite_without_context(self):
        overwrite = ret2.run("A_B_A", "overwrite", world=0, seed=0,
                             checkpoints=(0, 4, 16))
        metrics = overwrite["ret2"]["returns"][0]["metrics"]
        self.assertIsNone(metrics["wrong_context_choices"])
        self.assertIsNone(metrics["wrong_context_share"])
        row = ret2.run("A_B_A", "current", world=0, seed=0,
                       checkpoints=(0, 8, 16, 32, 64))
        item = row["ret2"]["returns"][0]
        self.assertEqual(item["curve"][-1]["context_choice"], "correct")
        self.assertGreaterEqual(item["metrics"]["switches_delta"], 1)
        self.assertGreater(row["counters"]["replays"], 0)
        self.assertGreaterEqual(item["curve"][-1]["contexts"], 2)
        self.assertGreaterEqual(item["metrics"]["return_end_accuracy"], 0.8)
        points = [(c["experiences"], c["probe_accuracy"]) for c in item["curve"]]
        early = [(x, y) for x, y in points if x <= ret2.EARLY_BUDGET]
        expected_early = sum(
            (b[0] - a[0]) * (a[1] + b[1]) / 2.0
            for a, b in zip(early, early[1:])) / (early[-1][0] - early[0][0])
        self.assertAlmostEqual(item["metrics"]["early_auc"], expected_early)
        expected_full = sum(
            (b[0] - a[0]) * (a[1] + b[1]) / 2.0
            for a, b in zip(points, points[1:])) / (points[-1][0] - points[0][0])
        self.assertAlmostEqual(item["metrics"]["learning_auc"], expected_full)

    def test_evaluate_builds_matched_summary_pairs_strata_and_report(self):
        report = ret2.evaluate(split="val", worlds=1, seeds=(0,),
                               scenarios=("A_B_A",),
                               arms=("minimal", "overwrite", "ceiling"),
                               checkpoints=(0, 4, 16))
        self.assertEqual(report["experiment"], "ret2")
        self.assertEqual(len(report["rows"]), 3)
        self.assertEqual(len(report["ret2"]["summary"]), 3)
        self.assertEqual(report["oracle"], ["ceiling"])
        self.assertIn("minimal_minus_overwrite", report["ret2"]["pairs"])
        names = {entry["pair"] for entry in report["ret2"]["paired_summary"]}
        self.assertIn("minimal_minus_overwrite", names)
        self.assertIn("minimal_minus_ceiling", names)
        self.assertGreaterEqual(len(report["ret2"]["paired_rows"]), 2)
        self.assertIn("return_start_task", ret2.PAIRED_METRICS)
        for paired in report["ret2"]["paired_rows"]:
            self.assertIn("return_start_task", paired["metrics"])
        strata = report["strata_rows"][0]["stratum"]
        block = report["ret2"]["paired_summary"][0]
        self.assertEqual(report["rows"][0]["stratum"], strata)
        self.assertGreaterEqual(
            block["all"]["n"] + sum(part["n"] for part in block["by_stratum"].values()), 1)
        ceiling = next(row for row in report["rows"] if row["arm"] == "ceiling")
        self.assertFalse(ceiling["meta"]["agent"])
        self.assertTrue(ceiling["meta"]["oracle"])
        ceiling_metrics = ceiling["ret2"]["returns"][0]["metrics"]
        self.assertEqual(ceiling_metrics["return_start_accuracy"], 1.0)
        self.assertEqual(ceiling_metrics["forgetting_accuracy"], 0.0)
        self.assertEqual(ceiling_metrics["recovery_experiences"], 0)
        summary = report["ret2"]["summary"][0]
        for key in ("experiences", "updates", "predictions", "replays",
                    "cpu_us", "state_bytes"):
            self.assertIn(key, summary["counters"])
        for key in ("contexts", "causes", "pairs", "log"):
            self.assertIn(key, summary["memory"])
        markdown = ret2.render_report(report)
        self.assertIn("Per-seed return summary", markdown)
        self.assertIn("start_task", markdown)
        self.assertIn("oracle=yes", markdown)
        self.assertIn("minimal", markdown)
        self.assertIn("A_B_A", markdown)

    def test_retention_extension_is_backward_compatible(self):
        row = ret.run("A_B_A", "overwrite", world=0, seed=0,
                      checkpoints=(0, 4, 8))
        self.assertIn("metrics", row)
        self.assertIn("recovery_experiences", row["metrics"])
        for phase in row["phases"]:
            self.assertEqual(phase["stream_hash"], phase["fresh"]["stream_hash"])
            for entry in phase["checkpoints"]:
                self.assertIn("probe_by_op", entry)
                self.assertIn("observed_ops", entry)
                by_op = entry["probe_by_op"]["A"]
                self.assertAlmostEqual(entry["probe"]["A"],
                                       sum(by_op.values()) / len(by_op))
            self.assertEqual(phase["checkpoints"][0]["observed_ops"], [])
        self.assertEqual([c["experiences"] for c in row["phases"][0]["checkpoints"]],
                         [0, 4, 8])


if __name__ == "__main__":
    unittest.main()
