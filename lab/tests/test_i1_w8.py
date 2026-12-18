"""W8 retention robustness benchmark: mechanisms, metrics, calibration and refusal."""
from __future__ import annotations

import ctypes
import gc
import json
import tempfile
import unittest
from pathlib import Path

from lab import i1_retention as ret
from lab import i1_w8 as w8


class W8Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = w8.evaluate(
            split="val", worlds=1, seeds=(0,), phase_length=16, noise=0.2,
            sporadic=2, checkpoints=(0, 8, 16), workers=1,
            commit="test-commit", dirty="no", image="test-image")

    def tearDown(self):
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass

    def test_test_split_is_refused_by_api_and_cli(self):
        with self.assertRaises(ValueError):
            w8.evaluate(split="test", worlds=1, seeds=(0,), phase_length=16)
        with self.assertRaises(ValueError):
            w8.run("return", "minimal", split="test", phase_length=16)
        with self.assertRaises(ValueError):
            w8.calibrate(split="val", worlds=1, seeds=(0,), candidates=(16,))
        with self.assertRaises(ValueError):
            w8.calibrate(split="test", worlds=1, seeds=(0,), candidates=(16,))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forbidden.json"
            code = w8.main(["--split", "test", "--worlds", "1", "--seeds", "0",
                            "--scenarios", "return", "--arms", "minimal",
                            "--phase-length", "16", "--checkpoints", "0,8,16",
                            "--out", str(path)])
            self.assertEqual(code, 2)
            self.assertFalse(path.exists())
            code = w8.main(["--split", "val", "--calibrate", "--worlds", "1",
                            "--seeds", "0", "--candidates", "16",
                            "--out", str(path)])
            self.assertEqual(code, 2)
            self.assertFalse(path.exists())

    def test_validation(self):
        with self.assertRaises(ValueError):
            w8.run("nope", "minimal", phase_length=16)
        with self.assertRaises(ValueError):
            w8.run("return", "nope", phase_length=16)
        for bad in ((1, 2), (0, 0), (0, 8, 4), (-1, 8), (0, 17), (0,)):
            with self.assertRaises(ValueError):
                w8.run("return", "minimal", phase_length=16, checkpoints=bad)
        with self.assertRaises(ValueError):
            w8.run("return", "minimal", phase_length=0)
        with self.assertRaises(ValueError):
            w8.run("return", "minimal", phase_length=16, noise=1.5)
        with self.assertRaises(ValueError):
            w8.run("return", "minimal", phase_length=16, sporadic=-1)
        with self.assertRaises(ValueError):
            w8.calibrate(split="train", worlds=1, seeds=(0,), candidates=(16, 16))
        with self.assertRaises(ValueError):
            w8.calibrate(split="train", worlds=1, seeds=(0,), candidates=(0,))

    def test_streams_identical_across_arms_with_noise_and_sporadic_contradictions(self):
        envs = ret.environments("val", 0)
        env = envs["A"]
        first = w8.observations("val", 0, env, "A", 0, 16)
        self.assertEqual(first, w8.observations("val", 0, env, "A", 0, 16))
        self.assertNotEqual(first, w8.observations("val", 0, env, "A", 1, 16))
        self.assertEqual(len(first), 16)
        clean = w8.observations("val", 0, env, "A", 0, 16, noise=0.0, sporadic=0)
        self.assertTrue(all(result == env.apply(item, op)
                            for item, op, result in clean))
        seeded = w8.observations("val", 0, env, "A", 0, 16, noise=0.0, sporadic=2)
        self.assertEqual(sum(result != env.apply(item, op)
                             for item, op, result in seeded), 2)
        self.assertGreater(sum(result != env.apply(item, op)
                               for item, op, result in first), 0)
        rows = [w8.run("return", arm, world=0, seed=0, phase_length=16,
                       checkpoints=(0, 8, 16))
                for arm in ("minimal", "overwrite", "ceiling")]
        for position in range(3):
            hashes = {row["phases"][position]["stream_hash"] for row in rows}
            self.assertEqual(len(hashes), 1)
            self.assertEqual(rows[0]["phases"][position]["stream_hash"],
                             rows[1]["phases"][position]["stream_hash"])
        ceiling = rows[2]
        self.assertFalse(ceiling["meta"]["agent"])
        self.assertTrue(ceiling["meta"]["oracle"])
        self.assertTrue(ceiling["meta"]["privileged"])
        self.assertEqual(ceiling["metrics"]["return_unseen_accuracy"], 1.0)
        self.assertEqual(ceiling["metrics"]["forgetting_accuracy"], 0.0)
        self.assertEqual(ceiling["metrics"]["false_changes"], 0)
        for phase in ceiling["phases"]:
            for entry in phase["checkpoints"]:
                self.assertEqual(entry["probe"][phase["tag"]], 1.0)
                self.assertEqual(entry["task_success"], 1.0)

    def test_context_mechanisms_and_metric_consistency(self):
        minimal = w8.run("return", "minimal", world=0, seed=0, phase_length=24,
                         checkpoints=(0, 8, 16, 24))
        context = w8.run("return", "context", world=0, seed=0, phase_length=24,
                         checkpoints=(0, 8, 16, 24))
        overwrite = w8.run("return", "overwrite", world=0, seed=0, phase_length=24,
                           checkpoints=(0, 8, 16, 24))
        for row in (minimal, context):
            self.assertIsNotNone(row["metrics"]["context_end_correct_share"])
            self.assertGreaterEqual(row["mechanism"]["contexts"], 1)
        self.assertGreaterEqual(context["mechanism"]["contexts"], 2)
        self.assertIsNone(overwrite["metrics"]["context_end_correct_share"])
        self.assertEqual(overwrite["mechanism"]["contexts"], 1)
        for row in (minimal, context, overwrite):
            m = row["metrics"]
            self.assertAlmostEqual(
                m["forgetting_accuracy"],
                m["baseline_accuracy_a"] - m["return_start_accuracy"])
            self.assertAlmostEqual(m["return_unseen_accuracy"],
                                   m["return_start_accuracy"])
            self.assertGreater(m["contradictions"], 0)
            self.assertGreaterEqual(m["false_changes"], 0)
            return_phase = row["phases"][2]
            self.assertEqual(return_phase["tag"], "A")
            start = return_phase["checkpoints"][0]
            self.assertEqual(start["unseen_ops"], len(start["probe_by_op"]["A"]))
            self.assertEqual(start["observed_ops"], [])
            self.assertAlmostEqual(start["unseen_accuracy"],
                                   start["probe"]["A"])
            mid = return_phase["checkpoints"][1]
            self.assertGreater(mid["seen_ops"], 0)
            by_op = mid["probe_by_op"]["A"]
            observed = set(mid["observed_ops"])
            seen = [v for op, v in by_op.items() if op in observed]
            unseen = [v for op, v in by_op.items() if op not in observed]
            self.assertAlmostEqual(mid["seen_accuracy"], sum(seen) / len(seen))
            self.assertAlmostEqual(mid["unseen_accuracy"], sum(unseen) / len(unseen))
            self.assertEqual(row["counters"]["experiences"], 3 * 24)
            self.assertEqual(row["counters"]["delivered"], 3 * 24)
            self.assertEqual(row["counters"]["own"], 0)
            self.assertGreater(row["counters"]["state_bytes"], 0)
            self.assertEqual(row["counters"]["replays"], 0)
        self.assertGreater(context["mechanism"]["switches"] +
                           context["mechanism"]["creates"], 0)

    def test_evaluate_summary_pairs_strata_and_render(self):
        report = self.report
        self.assertEqual(report["experiment"], "w8")
        self.assertEqual(report["primary"], "return_unseen_accuracy")
        self.assertEqual(len(report["rows"]), 12)
        self.assertEqual(report["oracle"], ["ceiling"])
        self.assertEqual(set(report["agents"]),
                         {"minimal", "context", "window", "belief", "overwrite"})
        self.assertIn("return_unseen_accuracy", w8.PAIRED_METRICS)
        names = {entry["pair"] for entry in report["paired_summary"]}
        for left, right in w8.PAIRS:
            self.assertIn(f"{left}_minus_{right}", names)
        self.assertGreaterEqual(len(report["paired_rows"]),
                                len(w8.PAIRS) * 2)
        for paired in report["paired_rows"]:
            self.assertIn("return_unseen_accuracy", paired["metrics"])
        strata = report["strata_rows"][0]["stratum"]
        self.assertIn(strata, ret.STRATA)
        self.assertEqual(len(report["summary"]), 12)
        summary = report["summary"][0]
        for key in ("experiences", "updates", "predictions", "replays",
                    "cpu_us", "state_bytes"):
            self.assertIn(key, summary["counters"])
        for key in w8.MECH_KEYS:
            self.assertIn(key, summary["mechanism"])
        ceiling = next(row for row in report["rows"]
                       if row["arm"] == "ceiling" and row["scenario"] == "return")
        self.assertFalse(ceiling["meta"]["agent"])
        self.assertTrue(ceiling["meta"]["oracle"])
        self.assertEqual(ceiling["metrics"]["return_unseen_accuracy"], 1.0)
        self.assertEqual(ceiling["metrics"]["final_task_success"], 1.0)
        steady = [row for row in report["rows"] if row["scenario"] == "steady"]
        self.assertTrue(all("current_knowledge_loss" in row["metrics"]
                            for row in steady))
        markdown = w8.render_report(report)
        self.assertIn("split=val", markdown)
        self.assertIn("primary=return_unseen_accuracy", markdown)
        self.assertIn("unseen", markdown)
        self.assertIn("false_ch", markdown)
        self.assertIn("oracle=yes", markdown)
        self.assertIn("ceiling", markdown)
        self.assertEqual(markdown, w8.render_report(report))

    def test_calibration_train_only_selects_and_freezes_phase_length(self):
        result = w8.calibrate(
            split="train", worlds=1, seeds=(0,), candidates=(16, 24),
            noise=0.2, sporadic=2, workers=1)
        self.assertEqual(result["mode"], "calibration")
        self.assertEqual(result["split"], "train")
        self.assertIn(result["selected_phase_length"], (16, 24))
        self.assertEqual(len(result["records"]), 2)
        self.assertEqual(len(result["rows"]), 2)
        self.assertIn("closest to 0.5", result["criterion"])
        for record in result["records"]:
            self.assertEqual(record["runs"], 1)
            self.assertIsNotNone(record["baseline_accuracy_median"])
            self.assertGreater(record["phase_length"], 0)
        for row in result["rows"]:
            self.assertGreater(row["experiences"], 0)
            self.assertGreaterEqual(row["current_knowledge_loss"], 0)

    def test_cli_writes_json_and_optional_markdown(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "w8.json"
            md = Path(directory) / "w8.md"
            code = w8.main(["--split", "val", "--worlds", "1", "--seeds", "0",
                            "--scenarios", "return", "--arms", "minimal,ceiling",
                            "--phase-length", "16", "--checkpoints", "0,8,16",
                            "--out", str(out), "--markdown", str(md)])
            self.assertEqual(code, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["experiment"], "w8")
            self.assertEqual(data["phase_length"], 16)
            self.assertEqual(data["manifest"]["commit"], "unknown")
            self.assertIn("split=val", md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
