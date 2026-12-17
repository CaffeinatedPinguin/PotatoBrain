"""CAL6 difficulty calibration: levels, regression control, counts, oracle and refusal."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from lab import i1_calibration as cal
from lab import i1_env
from lab.skill_tasks import all_shortest_paths_detour, chain_bounds, shortest_path


class CalibrationLevelTest(unittest.TestCase):
    def test_control4_matches_existing_stage6_generator(self):
        for split in ("train", "val"):
            for index in (0, 1):
                self.assertEqual(cal.task_world("control4", split, index),
                                 i1_env.new_problem_world(split, index))
                for count in (2, i1_env.A_TASKS):
                    self.assertEqual(
                        cal.tasks_for_level("control4", split, index, count),
                        i1_env.new_problem_tasks(split, index, count))
        self.assertEqual(tuple(level.name for level in cal.LEVELS), cal.LEVEL_NAMES)
        self.assertTrue(cal.resolve_level("control4").control)

    def test_levels_are_parameterized_prefixes_and_forced_tasks(self):
        for name in cal.LEVEL_NAMES:
            spec = cal.resolve_level(name)
            first, second = cal.task_world(name, "val", 0), cal.task_world(name, "val", 0)
            self.assertEqual(first, second)
            full = cal.tasks_for_level(name, "val", 0, 4)
            self.assertLessEqual(len(full), 4)
            self.assertEqual(cal.tasks_for_level(name, "val", 0, 2), full[:2])
            self.assertEqual(cal.tasks_for_level(name, "val", 0, 0), [])
            for task in full:
                self.assertEqual(task.depth, spec.depth)
                path = shortest_path(first, task.start, task.goal)
                self.assertIsNotNone(path)
                self.assertEqual(len(path), task.depth)
                self.assertNotEqual(task.start, task.goal)
                if spec.family == "detour":
                    self.assertEqual(chain_bounds(first, task.start, task.goal),
                                     (spec.depth, spec.depth))
                    self.assertIs(all_shortest_paths_detour(
                        first, task.start, task.goal), True)
        for name in ("detour6", "detour7"):
            self.assertEqual(len(cal.tasks_for_level(name, "train", 0, 4)), 4)
        self.assertGreaterEqual(len(cal.tasks_for_level("two_block8", "val", 0, 4)), 1)
        self.assertNotEqual(cal.task_world("control4", "val", 0),
                            cal.task_world("detour6", "val", 0))

    def test_invalid_arguments_and_test_refusal(self):
        calls = [
            lambda: cal.resolve_level("unknown"),
            lambda: cal.task_world("control4", "test", 0),
            lambda: cal.task_world("control4", "val", -1),
            lambda: cal.tasks_for_level("control4", "test", 0, 1),
            lambda: cal.tasks_for_level("control4", "val", 0, -1),
            lambda: cal.evaluate(("control4",), "test", 1, (0,)),
            lambda: cal.evaluate(("unknown",), "val", 1, (0,)),
            lambda: cal.calibrate("val", 1, (0,)),
            lambda: cal.calibrate("test", 1, (0,)),
            lambda: cal.verify("control4", "train", 1, (0,)),
            lambda: cal.verify("control4", "test", 1, (0,)),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()


class CalibrationMechanismTest(unittest.TestCase):
    def test_evaluate_learns_marks_oracle_and_reports_counters(self):
        report = cal.evaluate(("control4", "detour6"), "val", worlds=1, seeds=(0,),
                              count=2, commit="abc", dirty="no", image="img")
        self.assertEqual(report["privileged"], ["oracle"])
        self.assertEqual(report["manifest"]["commit"], "abc")
        self.assertEqual(len(report["rows"]), 2)
        for row in report["rows"]:
            self.assertEqual(row["tasks"], 2)
            self.assertGreaterEqual(row["solved"], 0)
            self.assertLessEqual(row["solved"], row["tasks"])
            self.assertEqual(row["oracle_rate"], 1.0)
            self.assertTrue(row["oracle_marked"] and row["oracle_privileged"])
            self.assertEqual(row["reachable"], 2)
            self.assertEqual(row["experiences"], cal.NEW_LEARN)
            self.assertEqual(row["own"], cal.NEW_LEARN)
            self.assertEqual(row["delivered"], 0)
            self.assertGreater(row["updates"], 0)
            self.assertEqual(row["replays"], 0)
            self.assertGreater(row["cpu_us"], 0.0)
            self.assertGreater(row["acquire_cpu_us"], 0.0)
            memory = row["memory"]
            self.assertGreater(memory["state_bytes"], 0)
            self.assertGreaterEqual(memory["contexts"], 1)
            self.assertGreater(memory["observations"], 0)
            self.assertGreaterEqual(row["scratch_rate"], 0.0)
            self.assertLessEqual(row["scratch_rate"], 1.0)
        control = next(row for row in report["rows"] if row["level"] == "control4")
        self.assertEqual((control["solved"], control["fresh_rate"]), (2, 1.0))
        for entry in report["summary"]:
            self.assertTrue(entry["complete"])
            self.assertEqual(entry["oracle_rate"], 1.0)
            self.assertTrue(entry["all_reachable"])
            self.assertEqual(entry["tasks"], 2)
            self.assertIn("0", entry["per_seed"])
            self.assertEqual(len(entry["wilson95"]), 2)
        verification = cal.verify("control4", "val", worlds=1, seeds=(0,), count=2)
        self.assertEqual(len(verification["rows"]), 1)

    def test_selection_uses_complete_passing_level_closest_to_half(self):
        def entry(name, rate, complete=True):
            return {"level": name, "fresh_rate": rate, "complete": complete,
                    "in_range": complete and cal.LOW <= rate <= cal.HIGH}
        selected, calibrated, passing = cal._select_level([
            entry("a", 0.9), entry("b", 0.6), entry("c", 0.4),
            entry("d", 0.1, complete=False)])
        self.assertEqual((selected["level"], calibrated), ("b", True))
        self.assertEqual([item["level"] for item in passing], ["b", "c"])
        selected, calibrated, passing = cal._select_level([
            entry("a", 0.9), entry("b", 0.2), entry("c", 0.5, complete=False)])
        self.assertEqual((selected["level"], calibrated), ("b", False))
        self.assertEqual(passing, [])
        selected, calibrated, _ = cal._select_level([entry("x", 0.5, complete=False)])
        self.assertIsNone(selected)
        self.assertFalse(calibrated)

    def test_cli_refuses_test_and_writes_report_from_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for mode, extra in (("calibrate", []),
                                ("verify", ["--level", "control4"]),
                                ("screen", [])):
                output = directory / f"{mode}-refused.json"
                with contextlib.redirect_stderr(io.StringIO()):
                    code = cal.main(["--mode", mode, "--split", "test",
                                     "--out", str(output), *extra])
                self.assertNotEqual(code, 0)
                self.assertFalse(output.exists())
            output = directory / "verify.json"
            code = cal.main(["--mode", "verify", "--split", "val", "--level",
                             "control4", "--worlds", "1", "--seeds", "0",
                             "--out", str(output)])
            self.assertEqual(code, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual((report["split"], report["worlds"]), ("val", 1))
            self.assertEqual(len(report["rows"]), 1)
            text = cal.render_report(report)
            self.assertIn("control4", text)
            self.assertNotIn("pending", text)


if __name__ == "__main__":
    unittest.main()
