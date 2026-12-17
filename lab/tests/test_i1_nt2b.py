"""NT2b frozen partial-family negative-transfer diagnosis: mechanisms and refusal."""
from __future__ import annotations

import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path

from lab import i1_calibration as cal
from lab import i1_calibration_partial as partial
from lab import i1_life, i1_nt2 as nt2, i1_nt2b as nt2b
from lab.skill_i0 import I0Agent, TrueRules
from lab.skill_tasks import shortest_path


class NT2bMechanismTest(unittest.TestCase):
    def test_adapter_exposes_frozen_partial_family(self):
        env = nt2b.ADAPTER.task_world("partial", "val", 0)
        self.assertEqual(env, partial.task_world("val", 0))
        tasks = nt2b.ADAPTER.tasks_for_level("partial", "val", 0, 4)
        self.assertEqual(tasks, partial.tasks_for_level("val", 0, 4))
        self.assertEqual(len(tasks), 4)
        self.assertEqual([partial.task_gadget(task, "val", 0) for task in tasks],
                         [0, 1, 0, 1])
        self.assertEqual(nt2b.ADAPTER.resolve_level("partial"),
                         partial.resolve_level("partial"))
        self.assertEqual((nt2b.ADAPTER.LOW, nt2b.ADAPTER.HIGH),
                         (partial.LOW, partial.HIGH))
        self.assertEqual(nt2b.ADAPTER.task_world("detour6", "val", 0),
                         cal.task_world("detour6", "val", 0))
        self.assertEqual(nt2b.ADAPTER.tasks_for_level("detour6", "val", 0, 4),
                         cal.tasks_for_level("detour6", "val", 0, 4))
        self.assertEqual(nt2b.LEVEL, "partial")
        self.assertEqual(nt2b.CALIBRATION["source"], "cal7")
        self.assertEqual(nt2b.CALIBRATION["frozen"]["depth"], partial.DEPTH)
        self.assertEqual(nt2b.CALIBRATION["range"], [partial.LOW, partial.HIGH])

    def test_partial_tasks_ceiling_and_copy_ablations(self):
        env = partial.task_world("val", 0)
        tasks = partial.tasks_for_level("val", 0, 4)
        paths = [shortest_path(env, task.start, task.goal) for task in tasks]
        self.assertTrue(all(path is not None for path in paths))
        ceiling = I0Agent(TrueRules(env), 0)
        metrics = nt2._measure(ceiling, env, tasks)
        self.assertEqual(metrics["solved_rate"], 1.0)
        self.assertEqual(metrics["prediction_mismatch"], 0)
        self.assertEqual(metrics["prediction_missing"], 0)
        self.assertGreater(metrics["nodes"], 0)
        self.assertEqual(nt2._path_metrics(ceiling, env, tasks, paths)["path_rate"],
                         1.0)
        agent = i1_life._i1e_fresh_transition("minimal", env, 0)
        task = tasks[0]
        item = task.start
        op = next(op_id for op_id in range(8)
                  if env.apply(item, op_id) != item)
        truth = env.apply(item, op)
        wrong = item
        agent.model.observe(item, op, wrong)
        self.assertEqual(agent.model.predict(item, op), wrong)
        ablated = copy.deepcopy(agent)
        nt2._filter_conflicting(ablated, env)
        self.assertNotEqual(ablated.model.predict(item, op), wrong)
        self.assertEqual(agent.model.predict(item, op), wrong)
        observations = [(item, op, truth)]
        zero = nt2._zero_old_knowledge(agent, env, 0, observations)
        self.assertIsNot(zero.model, agent.model)
        self.assertEqual(zero.model.predict(item, op), truth)
        self.assertEqual(agent.model.predict(item, op), wrong)
        diag = nt2._diagnostic_model(agent, env)
        self.assertIsInstance(diag.model, TrueRules)
        self.assertNotIsInstance(agent.model, TrueRules)

    def test_evaluate_wraps_reused_report_and_restores_adapter(self):
        original = nt2.cal
        original_eval = nt2.evaluate
        original_render = nt2.render_report
        seen = {}

        def fake_evaluate(split, worlds, seeds, workers, level, commit, dirty,
                          image):
            seen["cal"] = nt2.cal
            seen["args"] = (split, worlds, tuple(seeds), workers, level, commit,
                            dirty, image)
            return {"settings": {"calibration_range": [0.2, 0.8]},
                    "split": split, "worlds": worlds, "seeds": list(seeds),
                    "level": level}

        nt2.evaluate = fake_evaluate
        try:
            report = nt2b.evaluate("val", 1, (0,), workers=2, commit="abc",
                                   dirty="no", image="img")
        finally:
            nt2.evaluate = original_eval
        self.assertIs(seen["cal"], nt2b.ADAPTER)
        self.assertEqual(seen["args"], ("val", 1, (0,), 2, "partial", "abc",
                                        "no", "img"))
        self.assertIs(nt2.cal, original)
        self.assertEqual(report["experiment"], "nt2b")
        self.assertEqual(report["family"], partial.FAMILY)
        self.assertTrue(report["level_calibrated"])
        self.assertEqual(report["calibration"]["source"], "cal7")
        self.assertEqual(report["calibration"]["frozen"]["depth"], partial.DEPTH)
        self.assertEqual(report["parents"]["runner"], "lab.i1_nt2")
        self.assertEqual(report["parents"]["family"],
                         "lab.i1_calibration_partial")
        self.assertEqual(report["settings"]["family"], partial.FAMILY)
        self.assertEqual(report["settings"]["depth"], partial.DEPTH)
        self.assertEqual(report["settings"]["calibration_source"], "cal7")

        def fail(*args, **kwargs):
            raise RuntimeError("boom")

        nt2.evaluate = fail
        try:
            with self.assertRaises(RuntimeError):
                nt2b.evaluate("val", 1, (0,))
        finally:
            nt2.evaluate = original_eval
        self.assertIs(nt2.cal, original)

        nt2.render_report = lambda data: "TABLES"
        try:
            text = nt2b.render_report(report)
        finally:
            nt2.render_report = original_render
        self.assertIn("experiment=nt2b level=partial", text)
        self.assertIn("calibrated=True", text)
        self.assertTrue(text.endswith("TABLES"))

    def test_refusal_and_invalid_arguments(self):
        for call in (
                lambda: nt2b.evaluate("test", 1, seeds=(0,)),
                lambda: nt2b.evaluate("val", 1, seeds=(0,), level="detour6"),
                lambda: nt2b.evaluate("val", 1, seeds=(0,), level="missing")):
            with self.assertRaises(ValueError):
                call()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            refused = directory / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = nt2b.main(["--split", "test", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
            bad = directory / "bad.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = nt2b.main(["--split", "val", "--worlds", "1",
                                  "--seeds", "0", "--level", "detour6",
                                  "--out", str(bad)])
            self.assertNotEqual(code, 0)
            self.assertFalse(bad.exists())


if __name__ == "__main__":
    unittest.main()
