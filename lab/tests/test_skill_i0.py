"""I0 screen: one stream, no phase signal, measures and refusals on real test data."""
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from lab import skill_i0
from lab.skill import OPS, items, world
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
    def test_plan_invalidated_after_knowledge_change(self):
        env, pairs = world("val", 0), practice("val", 0, skill_i0.LEARN)
        agent = skill_i0.I0Agent(ContextAgent(0), seed=0, budget=skill_i0.BUDGET)
        for item, op in pairs:
            agent.observe(item, op, env.apply(item, op))
        task = tasks("val", 0, 2, 1)[0]
        agent.start_task()
        agent.decide(task.start, task.goal)
        self.assertTrue(agent.thinker.plan or agent.thinker.search is not None)
        self.assertEqual(agent.invalidations, 0)
        item, op = pairs[0]
        old = env.apply(item, op)
        changed = tuple(1 - bit for bit in old)
        self.assertNotEqual(changed, old)
        agent.observe(item, op, changed)
        self.assertEqual(agent.invalidations, 1)
        self.assertIsNone(agent.thinker.search)
        self.assertEqual(agent.thinker.plan, ())
        self.assertIsNone(agent.thinker.expected)
        agent.decide(task.start, task.goal)
        self.assertEqual(agent.last_path, "new")
    def test_counted_predictions_survive_plan_invalidation(self):
        env, pairs = world("val", 0), practice("val", 0, skill_i0.LEARN)
        agent = skill_i0.I0Agent(ContextAgent(0), seed=0, budget=skill_i0.BUDGET)
        for item, op in pairs:
            skill_i0._observe(agent, item, op, env.apply(item, op))
        task = tasks("val", 0, 2, 1)[0]
        agent.start_task()
        agent.decide(task.start, task.goal)
        self.assertIsInstance(agent.thinker.model, skill_i0._Counted)
        self.assertGreater(agent.stats["predictions"], 0)
        item, op = pairs[0]
        old, delivered = env.apply(item, op), agent.stats["delivered"]
        updates, predictions = agent.stats["updates"], agent.stats["predictions"]
        skill_i0._observe(agent, item, op, tuple(1 - bit for bit in old))
        self.assertEqual(agent.invalidations, 1)
        self.assertEqual(agent.stats["delivered"], delivered + 1)
        self.assertEqual(agent.stats["updates"], updates + 1)
        self.assertEqual(agent.stats["predictions"], predictions)
        self.assertIs(agent.thinker.model.stats, agent.stats)
        self.assertIs(agent.thinker.model.model, agent.model)
        agent.decide(task.start, task.goal)
        self.assertGreater(agent.stats["predictions"], predictions)
    def test_new_observation_does_not_invalidate_old_plan(self):
        env, pairs = world("val", 0), practice("val", 0, skill_i0.LEARN)
        agent = skill_i0.I0Agent(ContextAgent(0), seed=0, budget=skill_i0.BUDGET)
        for item, op in pairs:
            agent.observe(item, op, env.apply(item, op))
        task = tasks("val", 0, 2, 1)[0]
        agent.start_task()
        agent.decide(task.start, task.goal)
        before = agent.thinker.search
        self.assertIsNotNone(before)
        stored = agent.model.models[0]._results
        item, op = next((node, op) for node in items() for op in range(OPS)
                        if node not in stored.get(op, {}))
        agent.observe(item, op, env.apply(item, op))
        self.assertEqual(agent.invalidations, 0)
        self.assertIs(agent.thinker.search, before)
    def test_invalidations_ignore_finished_and_exhausted_plans(self):
        env, pairs = world("val", 0), practice("val", 0, skill_i0.LEARN)
        agent = skill_i0.I0Agent(ContextAgent(0), seed=0, budget=skill_i0.BUDGET)
        for item, op in pairs:
            agent.observe(item, op, env.apply(item, op))
        task = tasks("val", 0, 2, 1)[0]
        skill_i0._play_task(agent, env, task, skill_i0._reverse(env), True, None)
        self.assertIsNone(agent.thinker)
        item, op = pairs[0]
        old = env.apply(item, op)
        changed = tuple(1 - bit for bit in old)
        agent.observe(item, op, changed)
        self.assertEqual(agent.invalidations, 0)
        exhausted = skill_i0.I0Agent(ContextAgent(0), seed=0, budget=skill_i0.BUDGET)
        for node, act in pairs:
            exhausted.observe(node, act, env.apply(node, act))
        exhausted.start_task()
        exhausted.decide(task.start, task.goal)
        exhausted.thinker.plan, exhausted.thinker.expected = (), None
        exhausted.thinker.search.plan = None
        exhausted.thinker.search.queue.clear()
        exhausted.observe(item, op, changed)
        self.assertEqual(exhausted.invalidations, 0)
        self.assertIsNone(exhausted.thinker.search)
    def test_shared_budget_across_all_planning_paths(self):
        env = world("val", 0)
        agent = skill_i0.I0Agent(skill_i0.TrueRules(env), seed=0, budget=2)
        task = tasks("val", 0, skill_i0.DEPTH, 1)[0]
        agent.start_task()
        item, seen = task.start, set()
        for _ in range(256):
            op = agent.decide(item, task.goal)
            seen.add(agent.last_path)
            nodes = sum(agent.last_path_nodes.values())
            self.assertEqual(nodes, agent.last_nodes)
            self.assertLessEqual(nodes, agent.budget)
            if op is not None:
                item = env.apply(item, op)
            if item == task.goal:
                break
        self.assertIn("new", seen)
        self.assertIn("resumed", seen)
        self.assertIn("direct", seen)
    def test_only_marked_ceiling_uses_true_rules(self):
        env = world("val", 0)
        for name in ("i0_context", "i0_overwrite", "random"):
            agent = skill_i0._new_model(name, env, 0)
            self.assertNotIsInstance(getattr(agent, "model", None), skill_i0.Rules)
        ceiling = skill_i0._new_model("ceiling", env, 0)
        self.assertIsInstance(ceiling.model, skill_i0.TrueRules)
    def test_report_has_per_path_cpu_and_invalidation_fields(self):
        report = skill_i0.evaluate("val", 1, seeds=(0,),
                                   variants=("i0_context", "random", "ceiling"))
        self.assertEqual(report["paths"], list(skill_i0.PATHS))
        for row in report["rows"] + report["summary"]:
            self.assertIn("invalidations", row)
            self.assertIn("nodes_max_per_tick", row)
            self.assertGreaterEqual(row["nodes_max_per_tick"], row["nodes_needs_max"])
            for path in skill_i0.PATHS:
                for key in (f"cpu_{path}_us_mean", f"cpu_{path}_us_max",
                            f"ticks_{path}", f"nodes_{path}", f"nodes_{path}_max"):
                    self.assertIn(key, row)
            for path in ("direct", "resumed", "new"):
                self.assertLessEqual(row[f"nodes_{path}_max"], skill_i0.BUDGET)
        random_row = next(row for row in report["rows"] if row["variant"] == "random")
        self.assertEqual(random_row["ticks_direct"], 0)
        self.assertEqual(random_row["cpu_direct_us_mean"], 0.0)
        self.assertEqual(random_row["cpu_direct_us_max"], 0.0)
        self.assertEqual(random_row["nodes_direct"], 0)
    def test_needs_planning_is_measured_per_tick_and_in_max(self):
        env, pairs = world("val", 0), practice("val", 0, skill_i0.LEARN)
        agent = skill_i0.I0Agent(ContextAgent(0), seed=0, budget=skill_i0.BUDGET)
        for item, op in pairs:
            agent.observe(item, op, env.apply(item, op))
        meter, path_meter = [], skill_i0._PathMeter()
        skill_i0._needs_phase(agent, env, "val", 0, 0, meter, path_meter)
        fields = path_meter.fields()
        self.assertEqual(fields["ticks_needs"], skill_i0.NEEDS_TICKS)
        self.assertGreater(fields["nodes_needs"], 0)
        self.assertGreater(fields["nodes_needs_max"], 0)
        self.assertEqual(fields["nodes_max_per_tick"], fields["nodes_needs_max"])
        self.assertGreater(fields["cpu_needs_us_mean"], 0.0)
        self.assertGreaterEqual(fields["cpu_needs_us_max"], fields["cpu_needs_us_mean"])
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
