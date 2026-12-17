"""CAL7 partial-credit family: independent gadgets, detour6 diagnosis, criteria and refusal."""
from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from lab import i1_calibration_partial as partial
from lab.skill import composition_ops, composition_world, detour_world
from lab.skill_tasks import (all_shortest_paths_detour, chain_bounds,
                             composition_practice_items, detour_tasks, shortest_path)


class PartialTasksTest(unittest.TestCase):
    def test_partial_tasks_are_two_independent_forced_gadgets(self):
        for split in ("train", "val"):
            for index in (0, 1):
                env = partial.task_world(split, index)
                self.assertEqual(env, composition_world(split, index))
                ops = composition_ops(split, index)
                gadget_ops = (set(ops[:4]), set(ops[4:]))
                self.assertTrue(gadget_ops[0].isdisjoint(gadget_ops[1]))
                practice = composition_practice_items(split, index)
                tasks = partial.tasks_for_level(split, index, 8)
                self.assertEqual(len(tasks), 8)
                gadgets = [partial.task_gadget(task, split, index) for task in tasks]
                self.assertEqual(gadgets, [0, 1] * 4)
                for task, gadget in zip(tasks, gadgets):
                    self.assertEqual(task.depth, partial.DEPTH)
                    self.assertNotEqual(task.start, task.goal)
                    self.assertNotIn(task.start, practice)
                    path = shortest_path(env, task.start, task.goal)
                    self.assertIsNotNone(path)
                    self.assertEqual(len(path), partial.DEPTH)
                    self.assertEqual(set(path), gadget_ops[gadget])
                    self.assertEqual(chain_bounds(env, task.start, task.goal),
                                     (partial.DEPTH, partial.DEPTH))
                    self.assertIs(all_shortest_paths_detour(
                        env, task.start, task.goal), True)
                full = partial.tasks_for_level(split, index, 4)
                self.assertEqual(full, tasks[:4])
                self.assertEqual([partial.task_gadget(t, split, index) for t in full],
                                 [0, 1, 0, 1])
                self.assertEqual(partial.tasks_for_level(split, index, 2),
                                 full[:2])
                self.assertEqual(partial.tasks_for_level(split, index, 0), [])

    def test_detour6_regression_tasks_are_unchanged(self):
        for split in ("train", "val"):
            env = partial.i1_calibration.task_world("detour6", split, 0)
            tasks = partial.i1_calibration.tasks_for_level("detour6", split, 0, 4)
            base = detour_tasks(split, 0, 6, 4)
            self.assertEqual(env, detour_world(split, 0, 6))
            self.assertEqual(tasks[:len(base)], base)
            self.assertTrue(all(task.depth == 6 for task in tasks))
            self.assertNotEqual(env, partial.task_world(split, 0))

    def test_invalid_arguments_and_test_refusal(self):
        calls = [
            lambda: partial.resolve_level("unknown"),
            lambda: partial.task_world("test", 0),
            lambda: partial.task_world("val", -1),
            lambda: partial.tasks_for_level("test", 0, 1),
            lambda: partial.tasks_for_level("val", 0, -1),
            lambda: partial.evaluate(("partial",), "test", 1, (0,)),
            lambda: partial.evaluate(("unknown",), "val", 1, (0,)),
            lambda: partial.evaluate(("partial", "partial"), "val", 1, (0,)),
            lambda: partial.calibrate("val", 1, (0,)),
            lambda: partial.calibrate("test", 1, (0,)),
            lambda: partial.verify("train", 1, (0,)),
            lambda: partial.verify("test", 1, (0,)),
            lambda: partial.diagnose_detour6("test", 1, (0,)),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()


class PartialMechanismTest(unittest.TestCase):
    def test_detour6_diagnostic_shows_shared_chain_and_all_or_nothing(self):
        report = partial.diagnose_detour6("val", worlds=2, seeds=(0,),
                                          commit="abc", dirty="no", image="img")
        self.assertEqual(report["privileged"], ["evaluator_truth_diagnostic"])
        self.assertEqual(report["manifest"]["commit"], "abc")
        rows = {(row["world"], row["seed"]): row for row in report["rows"]}
        self.assertEqual(rows[(0, 0)]["outcomes"], [0, 0, 0, 0])
        self.assertEqual(rows[(1, 0)]["outcomes"], [1, 1, 1, 1])
        for row in rows.values():
            self.assertTrue(row["shared_path_ops"] and row["shared_rule_set"])
            self.assertEqual(len(row["rule_ops"]), 6)
            self.assertEqual(len(row["rule_specs"]), 6)
            self.assertTrue(row["all_or_nothing"])
            self.assertEqual(row["pairwise_agreement"], 1.0)
            self.assertEqual(row["experiences"], partial.NEW_LEARN)
            self.assertGreater(row["updates"], 0)
            self.assertEqual(row["replays"], 0)
        self.assertEqual(report["summary"]["all_or_nothing_fraction"], 1.0)
        self.assertEqual(report["summary"]["mean_pairwise_agreement"], 1.0)
        self.assertEqual(report["summary"]["shared_path_ops_fraction"], 1.0)
        self.assertEqual(report["summary"]["shared_rule_set_fraction"], 1.0)

    def test_evaluate_partial_learns_and_reports_controls(self):
        report = partial.evaluate(("partial",), "val", worlds=1, seeds=(0,),
                                  count=2, commit="abc", dirty="no", image="img")
        self.assertEqual(report["privileged"], ["oracle"])
        self.assertEqual(report["manifest"]["commit"], "abc")
        self.assertEqual(len(report["rows"]), 1)
        row = report["rows"][0]
        self.assertEqual(row["tasks"], 2)
        self.assertEqual(len(row["outcomes"]), 2)
        self.assertEqual(row["gadgets"], [0, 1])
        self.assertEqual(row["solved"], sum(row["outcomes"]))
        self.assertEqual(row["fresh_rate"], row["solved"] / 2)
        self.assertEqual(row["within_std"],
                         math.sqrt((row["solved"] / 2) * (1 - row["solved"] / 2)))
        self.assertEqual(row["reachable"], 2)
        self.assertEqual(row["oracle_rate"], 1.0)
        self.assertTrue(row["oracle_marked"] and row["oracle_privileged"])
        self.assertGreaterEqual(row["scratch_rate"], 0.0)
        self.assertLessEqual(row["scratch_rate"], 1.0)
        self.assertEqual(row["experiences"], partial.NEW_LEARN)
        self.assertEqual(row["own"], partial.NEW_LEARN)
        self.assertEqual(row["delivered"], 0)
        self.assertGreater(row["updates"], 0)
        self.assertGreaterEqual(row["predictions"], 0)
        self.assertEqual(row["replays"], 0)
        self.assertGreater(row["cpu_us"], 0.0)
        self.assertGreater(row["acquire_cpu_us"], 0.0)
        self.assertGreater(row["memory"]["state_bytes"], 0)
        self.assertGreaterEqual(row["memory"]["contexts"], 1)
        self.assertGreater(row["memory"]["observations"], 0)
        entry = report["summary"][0]
        self.assertTrue(entry["complete"] and entry["all_reachable"])
        self.assertEqual(entry["oracle_rate"], 1.0)
        self.assertIn("intermediate_fraction", entry)
        self.assertIn("mean_within_std", entry)
        self.assertIn("mean_within_spread", entry)
        verification = partial.verify("val", worlds=1, seeds=(0,), count=2)
        self.assertEqual(len(verification["rows"]), 1)

    def test_criterion_uses_intermediate_fraction_and_within_spread(self):
        good = {"complete": True, "all_reachable": True, "oracle_rate": 1.0,
                "intermediate_fraction": 0.25, "mean_within_std": 0.10}
        self.assertTrue(partial._criterion_met(good))
        for key, value in (("complete", False), ("all_reachable", False),
                           ("oracle_rate", 0.99), ("intermediate_fraction", 0.24),
                           ("mean_within_std", 0.09)):
            bad = dict(good)
            bad[key] = value
            self.assertFalse(partial._criterion_met(bad), key)

        def row(seed, outcomes):
            solved, tasks = sum(outcomes), len(outcomes)
            p = solved / tasks
            return {
                "level": "partial", "family": partial.FAMILY, "depth": partial.DEPTH,
                "blocks": 2, "split": "train", "world": 0, "seed": seed,
                "tasks": tasks, "solved": solved, "fresh_rate": p,
                "outcomes": outcomes, "gadgets": [0, 1, 0, 1][:tasks],
                "within_std": math.sqrt(p * (1 - p)),
                "within_spread": max(outcomes) - min(outcomes),
                "all_or_nothing": solved in (0, tasks), "reachable": tasks,
                "oracle_solved": tasks, "oracle_rate": 1.0,
                "scratch_solved": 0, "scratch_rate": 0.0,
            }
        rows = [row(0, [1, 0, 1, 0]), row(1, [1, 1, 1, 1]),
                row(2, [0, 0, 0, 0]), row(3, [0, 0, 0, 0])]
        entry = partial._summarize(rows, ("partial",), 4)[0]
        self.assertAlmostEqual(entry["intermediate_fraction"], 0.25)
        self.assertAlmostEqual(entry["mean_within_std"], 0.125)
        self.assertAlmostEqual(entry["all_or_nothing_fraction"], 0.75)
        self.assertTrue(entry["criterion_met"])
        rows[0] = row(0, [0, 0, 0, 0])
        entry = partial._summarize(rows, ("partial",), 4)[0]
        self.assertEqual(entry["intermediate_fraction"], 0.0)
        self.assertFalse(entry["criterion_met"])

    def test_cli_refuses_test_and_writes_report_from_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for mode in ("calibrate", "verify", "screen", "diagnose"):
                output = directory / f"{mode}-refused.json"
                with contextlib.redirect_stderr(io.StringIO()):
                    code = partial.main(["--mode", mode, "--split", "test",
                                         "--out", str(output)])
                self.assertNotEqual(code, 0)
                self.assertFalse(output.exists())
            output = directory / "verify.json"
            code = partial.main(["--mode", "verify", "--split", "val",
                                 "--worlds", "1", "--seeds", "0",
                                 "--out", str(output)])
            self.assertEqual(code, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual((report["split"], report["worlds"]), ("val", 1))
            self.assertEqual(len(report["rows"]), 1)
            text = partial.render_report(report)
            self.assertIn("partial", text)
            self.assertNotIn("pending", text)
            diag = directory / "diagnose.json"
            code = partial.main(["--mode", "diagnose", "--split", "val",
                                 "--worlds", "1", "--seeds", "0",
                                 "--out", str(diag)])
            self.assertEqual(code, 0)
            report = json.loads(diag.read_text(encoding="utf-8"))
            self.assertEqual(report["experiment"], "cal7_detour6_diagnostic")
            self.assertEqual(report["summary"]["shared_path_ops_fraction"], 1.0)
            self.assertIn("all_or_nothing", partial.render_report(report))


if __name__ == "__main__":
    unittest.main()
