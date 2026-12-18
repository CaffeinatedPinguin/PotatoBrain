"""W10 skills vs matched extra experiences: mechanisms, matched streams and refusal."""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from lab import i1_calibration_partial as partial
from lab import i1_life, i1_w10
from lab.skill import composition_roles
from lab.skill_i0 import I0Agent, TrueRules
from lab.skill_tasks import shortest_path


class W10MechanismTest(unittest.TestCase):
    def test_eval_and_training_slices_are_disjoint_and_reachable(self):
        env, eval_tasks, training = i1_w10.tasks_for_w10("train", 0)
        self.assertEqual(len(eval_tasks), i1_w10.EVAL_TASKS)
        self.assertEqual(len(training), i1_w10.TRAIN_TASKS)
        self.assertEqual(len(set(eval_tasks) | set(training)), 8)
        self.assertFalse(set(eval_tasks) & set(training))
        for task in eval_tasks + training:
            path = shortest_path(env, task.start, task.goal)
            self.assertIsNotNone(path)
            self.assertEqual(len(path), 4)
        roles = composition_roles("train", 0)
        spare_bits = (roles[0][3], roles[1][3])
        eval_spares = {tuple(task.start[bit] for bit in spare_bits)
                       for task in eval_tasks}
        train_spares = {tuple(task.start[bit] for bit in spare_bits)
                        for task in training}
        self.assertEqual(eval_spares, {(0, 0)})
        self.assertEqual(train_spares, {(0, 1), (1, 0), (1, 1)})

    def test_true_options_solve_given_ceiling_and_scratch_is_floor(self):
        env, eval_tasks, _ = i1_w10.tasks_for_w10("val", 0)
        options = i1_w10.true_options("val", 0)
        self.assertEqual(len(options), 2)
        for task in eval_tasks:
            matching = [option for option in options if option.matches(task.start)]
            self.assertTrue(any(option.apply(task.start) == task.goal
                                for option in matching))
        given = i1_life.SkillI0Agent(TrueRules(env), 0)
        given.skills = options
        given_metrics = i1_w10._measure(given, env, eval_tasks)
        self.assertEqual(given_metrics["solved_rate"], 1.0)
        self.assertGreater(given_metrics["skill_uses"], 0)
        self.assertGreater(given_metrics["skill_plan_decisions"], 0)
        ceiling = I0Agent(TrueRules(env), 0)
        self.assertEqual(i1_w10._measure(ceiling, env, eval_tasks)["solved_rate"], 1.0)
        scratch = i1_life._i1e_fresh_transition("minimal", env, 0)
        self.assertEqual(i1_w10._measure(scratch, env, eval_tasks)["solved_rate"], 0.0)

    def test_world_row_matches_streams_and_reports_skill_use(self):
        report = i1_w10.evaluate("train", 1, (0,))
        rows = report["rows"]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(set(row["conditions"]), set(i1_w10.CONDITIONS))
        self.assertTrue(all(row["matched"].values()))
        self.assertEqual(row["conditions"]["minimal_extra"]["skills_library"], 0)
        self.assertEqual(row["conditions"]["minimal"]["verification_experiences"], 0)
        self.assertEqual(row["conditions"]["minimal_extra"]["verification_experiences"],
                         row["conditions"]["with_skills"]["verification_experiences"])
        self.assertEqual(row["conditions"]["minimal_extra"]["experiences"],
                         row["conditions"]["with_skills"]["experiences"])
        self.assertEqual(row["conditions"]["minimal_extra"]["updates"],
                         row["conditions"]["with_skills"]["updates"])
        for name in i1_w10.CONDITIONS:
            item = row["conditions"][name]
            self.assertEqual(item["tasks"], i1_w10.EVAL_TASKS)
            self.assertEqual(item["agent"], name in i1_w10.AGENTS)
            self.assertEqual(item["oracle"], name in i1_w10.PRIVILEGED)
            self.assertIn("state_bytes", item["memory"])
        self.assertGreater(row["conditions"]["with_skills"]["skills_library"], 0)
        self.assertEqual(report["summary"][0]["runs"], 1)
        self.assertIn("skills_minus_extra", report["pooled"]["differences"])
        rendered = i1_w10.render_report(report)
        self.assertIn("experiment=w10", rendered)
        self.assertIn("Decision:", rendered)

    def test_test_split_refused_api_and_cli(self):
        with self.assertRaises(ValueError):
            i1_w10.evaluate("test", 1, (0,))
        with self.assertRaises(ValueError):
            i1_w10.evaluate("val", 0, (0,))
        with self.assertRaises(ValueError):
            i1_w10.evaluate("val", 1, ())
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            refused = directory / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = i1_w10.main(["--split", "test", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
            bad_mode = directory / "bad.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = i1_w10.main(["--mode", "screen", "--split", "train",
                                    "--out", str(bad_mode)])
            self.assertNotEqual(code, 0)
            self.assertFalse(bad_mode.exists())


if __name__ == "__main__":
    unittest.main()
