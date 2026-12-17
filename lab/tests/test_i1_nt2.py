"""NT2 calibrated stage-6 negative-transfer diagnosis: mechanisms and refusal."""
from __future__ import annotations

import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path

from lab import i1_calibration as cal
from lab import i1_life, i1_nt2 as nt2
from lab.skill_i0 import I0Agent, TrueRules
from lab.skill_tasks import shortest_path


class NT2MechanismTest(unittest.TestCase):
    def test_filter_conflicting_and_zero_old_knowledge_work_on_copies_only(self):
        detour = cal.task_world(nt2.LEVEL, "val", 0)
        tasks = cal.tasks_for_level(nt2.LEVEL, "val", 0, i1_life.NEW_TASKS)
        agent = i1_life._i1e_fresh_transition("minimal", detour, 0)
        item, op = tasks[0].start, 0
        truth = detour.apply(item, op)
        wrong = tuple(1 - bit for bit in truth)
        agent.model.observe(item, op, wrong)
        other_item, other_op = tasks[0].goal, 1
        other_truth = detour.apply(other_item, other_op)
        agent.model.observe(other_item, other_op, other_truth)
        self.assertEqual(agent.model.predict(item, op), wrong)
        ablated = copy.deepcopy(agent)
        nt2._filter_conflicting(ablated, detour)
        self.assertNotEqual(ablated.model.predict(item, op), wrong)
        self.assertEqual(agent.model.predict(item, op), wrong)
        self.assertEqual(agent.model.predict(other_item, other_op), other_truth)
        self.assertEqual(len(ablated.model.causes[0].model._results.get(0, {})), 0)
        for cause in ablated.model.causes:
            for op_table in cause.model._results.values():
                for state, result in op_table.items():
                    self.assertEqual(result, detour.apply(state, op))
        observations = [(item, op, truth), (other_item, other_op, other_truth)]
        zero = nt2._zero_old_knowledge(agent, detour, 0, observations)
        self.assertIsNot(zero.model, agent.model)
        self.assertNotEqual(agent.model.predict(item, op), truth)
        for state, op_id, result in observations:
            self.assertEqual(zero.model.predict(state, op_id), result)
        self.assertEqual(agent.model.predict(item, op), wrong)

    def test_diagnostic_metadata_and_measured_usage(self):
        detour = cal.task_world(nt2.LEVEL, "val", 0)
        tasks = cal.tasks_for_level(nt2.LEVEL, "val", 0, i1_life.NEW_TASKS)
        for name in nt2.AGENT_CONDITIONS:
            meta = nt2._meta(name)
            self.assertTrue(meta["agent"])
            self.assertFalse(meta["privileged"])
        for name in nt2.DIAGNOSTIC_CONDITIONS:
            self.assertTrue(nt2._meta(name)["diagnostic"])
            self.assertFalse(nt2._meta(name)["agent"])
        for name in nt2.PRIVILEGED_CONDITIONS:
            self.assertTrue(nt2._meta(name)["privileged"])
        self.assertFalse(nt2._meta("zero_old_knowledge")["privileged"])
        base = i1_life._i1e_fresh_transition("minimal", detour, 0)
        diag = nt2._diagnostic_model(base, detour)
        self.assertIsInstance(diag.model, TrueRules)
        self.assertNotIsInstance(base.model, TrueRules)
        ceiling = I0Agent(TrueRules(detour), 0)
        metrics = nt2._measure(ceiling, detour, tasks)
        self.assertEqual(metrics["solved_rate"], 1.0)
        self.assertEqual(metrics["prediction_mismatch"], 0)
        self.assertEqual(metrics["prediction_missing"], 0)
        self.assertGreater(metrics["nodes"], 0)
        paths = [shortest_path(detour, task.start, task.goal) for task in tasks]
        self.assertTrue(all(path is not None for path in paths))
        path_metrics = nt2._path_metrics(ceiling, detour, tasks, paths)
        self.assertEqual(path_metrics["path_rate"], 1.0)
        self.assertEqual(path_metrics["path_wrong"], 0)

    def test_zero_old_knowledge_replays_observations_like_fresh(self):
        detour = cal.task_world(nt2.LEVEL, "val", 0)
        task = cal.tasks_for_level(nt2.LEVEL, "val", 0, 1)[0]
        observations = [(task.start, 0, detour.apply(task.start, 0))]
        fresh = i1_life._i1e_fresh_transition("minimal", detour, 0)
        for item, op, result in observations:
            fresh.model.observe(item, op, result)
        base = i1_life._i1e_fresh_transition("minimal", detour, 1)
        zero = nt2._zero_old_knowledge(base, detour, 0, observations)
        self.assertEqual(zero.model.predict(task.start, 0),
                         fresh.model.predict(task.start, 0))
        self.assertEqual(len(zero.model.causes), 1)
        self.assertEqual(len(fresh.model.causes), 1)
        self.assertIsNone(base.model.predict(task.start, 0))

    def test_refusal_and_invalid_arguments(self):
        with self.assertRaises(ValueError):
            nt2.evaluate("test", 1, seeds=(0,))
        with self.assertRaises(ValueError):
            nt2.evaluate("val", 0, seeds=(0,))
        with self.assertRaises(ValueError):
            nt2.evaluate("val", 1, seeds=(0,), workers=0)
        with self.assertRaises(ValueError):
            nt2.evaluate("val", 1, seeds=(0,), level="missing_level")
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = nt2.main(["--split", "test", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
            missing = Path(tmp) / "missing.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = nt2.main(["--split", "val", "--level", "missing_level",
                                 "--out", str(missing)])
            self.assertNotEqual(code, 0)
            self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
