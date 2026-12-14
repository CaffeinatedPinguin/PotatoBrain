"""I0 screen: one stream, no phase signal, measures and refusals on real test data."""
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from lab import skill_i0
from lab.skill import world
from lab.skill_context import ContextAgent
from lab.skill_tasks import practice, tasks

class I0Test(unittest.TestCase):
    def test_agent_learns_and_has_no_phase_signal(self):
        self.assertEqual(list(inspect.signature(skill_i0.I0Agent.observe).parameters),
                         ["self", "item", "op", "result"])
        env, pairs = world("val", 0), practice("val", 0, skill_i0.LEARN)
        agent = skill_i0.I0Agent(ContextAgent(0), seed=0, budget=skill_i0.BUDGET)
        for item, op in pairs:
            agent.observe(item, op, env.apply(item, op))
        task = tasks("val", 0, 2, 1)[0]
        result = skill_i0._play_task(agent, env, task, skill_i0._reverse(env), True, None)
        self.assertTrue(result["solved"])
        self.assertGreaterEqual(result["experiences"], 1)
        self.assertIsNotNone(result["first_drop"])
        self.assertGreater(skill_i0._memory_stats(agent)["observations"], 0)
        self.assertEqual(list(inspect.signature(skill_i0.I0Agent.start_task).parameters),
                         ["self"])
        twins = [skill_i0.I0Agent(ContextAgent(0), seed=3, budget=skill_i0.BUDGET)
                 for _ in range(2)]
        for twin in twins:
            for item, op in pairs:
                twin.observe(item, op, env.apply(item, op))
            twin.start_task()
        self.assertIs(twins[0].thinker.rng, twins[0].rng)
        self.assertEqual(twins[0].decide(task.start, task.goal),
                         twins[1].decide(task.start, task.goal))
        self.assertEqual(twins[0].rng.getstate(), twins[1].rng.getstate())
    def test_evaluate_reports_measures_and_cli_refuses_test(self):
        report = skill_i0.evaluate("val", 1, seeds=(0,), variants=skill_i0.VARIANTS)
        self.assertEqual([row["variant"] for row in report["summary"]],
                         list(skill_i0.VARIANTS))
        by_variant = {row["variant"]: row for row in report["rows"]}
        for row in report["rows"]:
            self.assertGreater(row["cpu_us_mean"], 0.0)
            self.assertGreaterEqual(row["cpu_us_max"], row["cpu_us_mean"])
            self.assertEqual(set(row["checkpoints"]),
                             {"A_after_learn", "before_B", "after_B", "A_after_B",
                              "A_after_return", "A_after_needs"})
            self.assertIn("alive", row["needs"])
            self.assertIn("contexts", row["memory"])
            self.assertEqual(set(row["accounting"]),
                             {"learn_A", "A1", "learn_B", "B", "learn_A2", "A2", "needs"})
            for phase in row["accounting"].values():
                self.assertEqual(set(phase),
                                 {"lived", "delivered", "updates", "predictions", "cpu_us"})
                self.assertGreaterEqual(phase["lived"], phase["delivered"])
                self.assertGreaterEqual(phase["delivered"], phase["updates"])
                self.assertGreaterEqual(phase["updates"], 0)
            self.assertEqual(row["accounting"]["needs"]["delivered"], 0)
            self.assertEqual(row["accounting"]["needs"]["updates"], 0)
            self.assertGreater(row["accounting"]["needs"]["lived"], 0)
            for phase in ("A1", "B", "A2"):
                self.assertIn("exp_per_task", row["phases"][phase])
                self.assertIn("first_drop_mean", row["phases"][phase])
                self.assertIn("solve_ticks_mean", row["phases"][phase])
            if row["variant"] in ("i0_context", "i0_overwrite"):
                self.assertGreater(row["accounting"]["A1"]["predictions"], 0)
                self.assertGreater(row["accounting"]["needs"]["predictions"], 0)
        ceiling = by_variant["ceiling"]
        for phase in ("A1", "B", "A2"):
            self.assertEqual(ceiling["phases"][phase]["solved"],
                             ceiling["phases"][phase]["tasks"])
        self.assertEqual(ceiling["checkpoints"]["before_B"], 1.0)
        self.assertIsNone(ceiling["further"])
        for name in ("i0_context", "i0_overwrite"):
            self.assertIn("further", by_variant[name])
        with self.assertRaises(ValueError):
            skill_i0.evaluate("test", 1, seeds=(0,))
        with self.assertRaises(ValueError):
            skill_i0.evaluate("val", 1, seeds=(0,), variants=("unknown",))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            code = skill_i0.main(["--split", "val", "--worlds", "1", "--seeds", "0",
                                  "--variants", "ceiling", "--out", str(out)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["split"], "val")
            refused = Path(tmp) / "refused.json"
            code = skill_i0.main(["--split", "test", "--worlds", "1", "--seeds", "0",
                                  "--variants", "ceiling", "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())
if __name__ == "__main__":
    unittest.main()
