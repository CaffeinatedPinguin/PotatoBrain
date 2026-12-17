"""RET1 retention benchmark: mechanisms, matched streams, summaries and refusal."""
from __future__ import annotations

import ctypes
import gc
import tempfile
import unittest
from pathlib import Path

from lab import i1_retention as ret


class RetentionTest(unittest.TestCase):
    def tearDown(self):
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass

    def test_test_split_is_refused_by_api_and_cli(self):
        with self.assertRaises(ValueError):
            ret.evaluate(split="test", worlds=1, seeds=(0,), scenarios=("A_A",),
                         arms=("minimal",))
        with self.assertRaises(ValueError):
            ret.run("A_B_A", "minimal", split="test")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forbidden.json"
            code = ret.main(["--split", "test", "--worlds", "1", "--seeds", "0",
                             "--scenarios", "A_A", "--arms", "minimal",
                             "--checkpoints", "0,4", "--out", str(path)])
            self.assertEqual(code, 2)
            self.assertFalse(path.exists())

    def test_validation_and_strata(self):
        for bad in ((1, 2), (0, 0), (0, 4, 2), (-1, 4), (0,)):
            with self.assertRaises(ValueError):
                ret.run("A_B_A", "minimal", checkpoints=bad)
        for bad in ("nope", "test"):
            with self.assertRaises(ValueError):
                ret.run(bad, "minimal", checkpoints=(0, 4))
        with self.assertRaises(ValueError):
            ret.run("A_B_A", "nope", checkpoints=(0, 4))
        self.assertEqual(ret._stratum(0.0), "floor")
        self.assertEqual(ret._stratum(1.0), "ceiling")
        self.assertEqual(ret._stratum(0.25), "other")
        self.assertEqual(ret._stratum(None), "other")

    def test_streams_are_deterministic_identical_across_arms_and_oracle_is_marked(self):
        envs = ret.environments("val", 0)
        first = ret.observations("val", 0, envs["A"], "A", 0, 16)
        self.assertEqual(first, ret.observations("val", 0, envs["A"], "A", 0, 16))
        self.assertNotEqual(first, ret.observations("val", 0, envs["A"], "A", 1, 16))
        for item, op, result in first:
            self.assertEqual(result, envs["A"].apply(item, op))
        baseline = ret.run("A_B_A", "overwrite", world=0, seed=0,
                           checkpoints=(0, 8))
        ceiling = ret.run("A_B_A", "ceiling", world=0, seed=0,
                          checkpoints=(0, 8))
        self.assertEqual([p["tag"] for p in baseline["phases"]], ["A", "B", "A"])
        self.assertEqual([p["tag"] for p in ceiling["phases"]], ["A", "B", "A"])
        for left, right in zip(baseline["phases"], ceiling["phases"]):
            self.assertEqual(left["stream_hash"], right["stream_hash"])
            self.assertEqual([c["experiences"] for c in left["checkpoints"]],
                             [0, 8])
            self.assertEqual(left["fresh"]["stream_hash"], left["stream_hash"])
        self.assertTrue(baseline["meta"]["agent"])
        self.assertFalse(baseline["meta"]["oracle"])
        self.assertFalse(ceiling["meta"]["agent"])
        self.assertTrue(ceiling["meta"]["oracle"])
        self.assertTrue(ceiling["meta"]["privileged"])
        for phase in ceiling["phases"]:
            for entry in phase["checkpoints"]:
                self.assertEqual(entry["probe"][phase["tag"]], 1.0)
                self.assertEqual(entry["task_success"], 1.0)
        self.assertGreater(baseline["counters"]["updates"], 0)
        self.assertEqual(baseline["counters"]["experiences"], 24)
        self.assertEqual(baseline["counters"]["delivered"], 24)
        self.assertIn("forgetting_accuracy", baseline["metrics"])
        self.assertIsNone(baseline["metrics"]["context_correct_share"])
        self.assertIn(baseline["stratum"], ret.STRATA)

    def test_tracked_context_switches_to_new_context_and_returns(self):
        row = ret.run("A_B_A", "current", world=0, seed=0,
                      checkpoints=(0, 16, 32, 64))
        ends = [phase["checkpoints"][-1]["context_choice"]
                for phase in row["phases"]]
        self.assertEqual(ends, ["correct", "correct", "correct"])
        self.assertGreaterEqual(row["phases"][-1]["checkpoints"][-1]["contexts"], 2)
        self.assertGreaterEqual(row["metrics"]["b_switches_delta"], 1)
        self.assertGreaterEqual(
            row["phases"][2]["checkpoints"][-1]["probe"]["A"], 0.8)
        self.assertGreater(row["metrics"]["context_end_correct_share"], 0.0)
        self.assertGreater(row["metrics"]["context_end_counts"]["correct"], 0)
        self.assertEqual(row["metrics"]["context_end_counts"]["wrong"], 0)
        self.assertGreater(row["counters"]["replays"], 0)

    def test_minimal_latent_cause_switches_and_marks_context(self):
        row = ret.run("A_B_A", "minimal", world=0, seed=0,
                      checkpoints=(0, 32, 64, 96))
        ends = [phase["checkpoints"][-1]["context_choice"]
                for phase in row["phases"]]
        self.assertEqual(ends[0], "correct")
        self.assertEqual(ends[1], "correct")
        self.assertEqual(ends[2], "correct")
        final = row["phases"][-1]["checkpoints"][-1]
        self.assertGreaterEqual(final["contexts"], 2)
        self.assertGreater(row["memory"]["causes"], 1)
        self.assertGreater(row["phases"][1]["checkpoints"][-1]["rejected"], 0)
        self.assertEqual(row["counters"]["replays"], 0)
        self.assertEqual(row["counters"]["experiences"], 3 * 96)

    def test_evaluate_builds_matched_summary_pairs_and_report(self):
        report = ret.evaluate(split="val", worlds=1, seeds=(0,),
                              scenarios=("A_B_A",),
                              arms=("minimal", "overwrite", "ceiling"),
                              checkpoints=(0, 16, 32))
        self.assertEqual(len(report["rows"]), 3)
        self.assertEqual(len(report["summary"]), 3)
        self.assertEqual(report["oracle"], ["ceiling"])
        self.assertEqual(report["agents"], ["minimal", "overwrite"])
        for row in report["rows"]:
            self.assertTrue(row["streams_match"])
            self.assertEqual(row["stratum"],
                             report["strata_rows"][0]["stratum"])
            self.assertIn("recovery_experiences", row["metrics"])
            self.assertIn("fresh", row["phases"][1])
        names = {entry["pair"] for entry in report["paired_summary"]}
        self.assertEqual(names, {"minimal_minus_overwrite",
                                 "minimal_minus_ceiling"})
        self.assertGreaterEqual(len(report["paired_rows"]), 2)
        self.assertTrue(any(entry["by_stratum"]["floor"]["n"] +
                            entry["by_stratum"]["ceiling"]["n"] +
                            entry["by_stratum"]["other"]["n"] >= 1
                            for entry in report["paired_summary"]))
        markdown = ret.render_report(report)
        self.assertIn("Per-seed summary", markdown)
        self.assertIn("oracle=yes", markdown)
        self.assertIn("minimal", markdown)
        self.assertIn("A_B_A", markdown)


if __name__ == "__main__":
    unittest.main()
