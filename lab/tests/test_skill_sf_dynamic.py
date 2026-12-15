"""Tiny tests for dynamic SF priorities: tracker/revaluation mechanism, controls, refusal."""
import json
import tempfile
import unittest
from pathlib import Path

from lab import skill_sf, skill_sf_dynamic as dyn


def _evaluate(**overrides):
    settings = dict(split="val", worlds=1, rollout_seeds=(0,), practice_pairs=16,
                    ticks=24, max_level=3, change_jitter=0)
    settings.update(overrides)
    return dyn.evaluate(**settings)


class MechanismTest(unittest.TestCase):
    def test_tracker_detects_change_from_reward_only(self):
        tracker = dyn.PriorityTracker()
        self.assertEqual(tracker.weights(), dyn.W_BEFORE)
        self.assertFalse(tracker.observe((1, 1, 1), 1.0))  # both alive: uninformative
        self.assertFalse(tracker.observe((0, 0, 0), 0.0))  # both dead: uninformative
        self.assertFalse(tracker.observe((0, 1, 0), 1.0))  # need0 alive, reward weight0
        self.assertTrue(tracker.observe((0, 1, 0), 0.0))   # reward dropped: change seen
        self.assertEqual(tracker.changes, 1)
        self.assertAlmostEqual(tracker.weights()[1], 0.0)
        self.assertAlmostEqual(tracker.weights()[2], 1.0)
        self.assertFalse(tracker.observe((0, 0, 1), 1.0))  # consistent with need1
        self.assertEqual(tracker.changes, 1)

    def test_hidden_change_tick_is_inside_the_middle_window(self):
        ticks = [dyn._change_tick("val", 0, seed, 120, 20) for seed in range(5)]
        self.assertTrue(all(40 <= tick <= 80 for tick in ticks))
        self.assertTrue(all(dyn._phase(tick, 120, 20) in {"early", "middle", "late"}
                            for tick in ticks))
        self.assertEqual(dyn._phase(60, 120, 0), "middle")
        self.assertEqual(dyn._phase(60, 120, 20), "middle")

    def test_scheduled_dp_matches_value_layers_for_a_static_weight(self):
        nexts = [(1, 0), (0, 1)]
        features = [(1.0, 1.0, 1.0), (0.0, 1.0, 0.0)]
        weight = dyn.W_BEFORE
        expected = skill_sf.value_layers(nexts, features, weight, ticks=4)
        got = dyn._scheduled_layers(nexts, features, weight, weight, change_tick=2, ticks=4)
        self.assertEqual([bytes(layer) for layer in got],
                         [bytes(layer) for layer in expected])

    def test_dynamic_sf_revalues_without_retraining_and_beats_ignore(self):
        report = _evaluate()
        rows = {row["strategy"]: row for row in report["results"]}
        self.assertEqual(set(rows), set(dyn.STRATEGIES))
        for row in rows.values():
            self.assertEqual(row["change_tick"], 12)
            self.assertEqual(row["replays"], 0)
            for key in dyn.METRICS:
                self.assertGreaterEqual(float(row[key]), 0.0)
            self.assertEqual(row["privileged"], row["strategy"] == "oracle")
        sf, ignore = rows["sf_dynamic"], rows["ignore"]
        self.assertEqual(sf["detected_changes"], 1)
        self.assertEqual(sf["new_experiences"], 0)
        self.assertEqual(sf["post_change_learning_updates"], 0)
        self.assertEqual(sf["learning_updates"], 0)
        self.assertGreater(sf["successor_cells"], 0)
        self.assertGreater(sf["revalue_cells"], 0)
        self.assertTrue(sf["reacted"])
        self.assertGreaterEqual(sf["reaction_steps"], 1)
        self.assertGreater(sf["preferred_share_after"], 0.5)
        self.assertEqual(ignore["detected_changes"], 0)
        self.assertEqual(ignore["revalue_cells"], 0)
        self.assertFalse(ignore["reacted"])
        self.assertGreater(sf["success_after"], ignore["success_after"] + 0.2)
        replan = rows["replan"]
        self.assertGreater(replan["replan_cells"], 0)
        self.assertEqual(replan["new_experiences"], 0)
        qrow = rows["value_scratch"]
        self.assertGreater(qrow["new_experiences"], 0)
        self.assertGreater(qrow["post_change_learning_updates"], 0)
        oracle = rows["oracle"]
        self.assertEqual(oracle["experiences"], 0)
        self.assertGreaterEqual(oracle["score"] + 1e-9,
                                max(row["score"] for row in rows.values()))
        calibration = report["calibration"]
        self.assertIn("sf_minus_ignore", calibration)
        self.assertIsInstance(calibration["inconclusive_sf_vs_ignore"], bool)
        self.assertEqual(len(report["sensitivity"]), len(dyn.STRATEGIES))

    def test_evaluate_is_deterministic_and_reports_sensitivity(self):
        first = _evaluate(worlds=1, rollout_seeds=(0, 1, 2), ticks=12, max_level=1,
                          practice_pairs=8, change_jitter=2)
        second = _evaluate(worlds=1, rollout_seeds=(0, 1, 2), ticks=12, max_level=1,
                           practice_pairs=8, change_jitter=2)
        fields = ("strategy", "world", "rollout_seed", "change_tick", "score",
                  "success_after", "reaction_steps", "reacted", "preferred_share_after",
                  "new_experiences")
        signature = lambda report: [tuple(row[key] for key in fields)
                                    for row in report["results"]]
        self.assertEqual(signature(first), signature(second))
        by_seed = {}
        for row in first["results"]:
            by_seed.setdefault(row["rollout_seed"], set()).add(row["change_tick"])
        self.assertTrue(all(len(ticks) == 1 for ticks in by_seed.values()))
        self.assertTrue(all(5 <= tick <= 7 for ticks in by_seed.values() for tick in ticks))
        for entry in first["sensitivity"]:
            self.assertIn(entry["phase"], {"early", "middle", "late"})
            self.assertGreater(entry["runs"], 0)


class EvaluateTest(unittest.TestCase):
    def test_cli_writes_report_and_refuses_test(self):
        with tempfile.TemporaryDirectory() as directory:
            output, refused = Path(directory) / "run.json", Path(directory) / "no.json"
            self.assertEqual(dyn.main(["--worlds", "1", "--rollout-seeds", "0",
                                       "--practice", "8", "--ticks", "6",
                                       "--max-level", "1", "--change-jitter", "0",
                                       "--no-isolate-rss", "--out", str(output)]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["split"], "val")
            self.assertEqual(report["ticks"], 6)
            self.assertEqual(report["rollout_seeds"], [0])
            self.assertEqual(report["priorities"]["after"], list(dyn.W_AFTER))
            self.assertFalse(report["isolated_rss"])
            self.assertEqual(dyn.main(["--split", "test", "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())
            with self.assertRaises(ValueError):
                dyn.evaluate("test", 1, rollout_seeds=(0,), ticks=4)

    def test_isolated_rss_runs_each_arm_in_a_worker_process(self):
        report = dyn.evaluate("val", 1, rollout_seeds=(0,), practice_pairs=4,
                              ticks=4, max_level=1, change_jitter=0, isolate_rss=True)
        self.assertTrue(report["isolated_rss"])
        self.assertTrue(all(row["peak_rss_kib"] > 0 for row in report["results"]))
        per_arm = {}
        for row in report["results"]:
            per_arm.setdefault(row["strategy"], set()).add(row["peak_rss_kib"])
        self.assertTrue(all(len(values) == 1 for values in per_arm.values()))


if __name__ == "__main__":
    unittest.main()
