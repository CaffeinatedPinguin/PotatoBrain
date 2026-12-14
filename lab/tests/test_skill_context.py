"""W1 context screening: no change label, A -> A -> A stays one context, frozen checks."""

import inspect
import pickle
import unittest

from lab import skill_context
from lab.skill import world
from lab.skill_context import ContextAgent
from lab.skill_tasks import practice, tasks
from lab.skill_transfer import target_world


class ContextAgentTest(unittest.TestCase):
    def test_observe_takes_no_change_signal_and_repeated_a_keeps_one_context(self):
        self.assertEqual(list(inspect.signature(ContextAgent.observe).parameters),
                         ["self", "item", "op", "result"])
        self.assertEqual(list(inspect.signature(ContextAgent.__init__).parameters),
                         ["self", "seed"])
        env, stream = world("val", 0), practice("val", 0, 32)
        agent = ContextAgent(0)
        for _ in range(3):
            for item, op in stream:
                agent.observe(item, op, env.apply(item, op))
        self.assertEqual(agent.contexts, 1)
        for item, op in stream:
            self.assertEqual(agent.predict(item, op), env.apply(item, op))

    def test_change_opens_one_context_and_the_return_to_a_restores_the_old_one(self):
        checked = 0
        for index in range(6):
            env_a, stream = world("val", index), practice("val", index, 32)
            env_b = target_world("val", index, 2)
            agent = ContextAgent(0)
            for item, op in stream:
                agent.observe(item, op, env_a.apply(item, op))
            for item, op in stream:
                agent.observe(item, op, env_b.apply(item, op))
            if agent.contexts == 1:
                continue
            checked += 1
            self.assertEqual(agent.contexts, 2)
            self.assertEqual(agent.current, 1)
            for item, op in stream:
                agent.observe(item, op, env_a.apply(item, op))
            self.assertEqual(agent.contexts, 2)
            self.assertEqual(agent.current, 0)
            for item, op in stream:
                self.assertEqual(agent.predict(item, op), env_a.apply(item, op))
        self.assertGreater(checked, 0)

    def test_a_b_a_b_keeps_two_contexts_and_b_has_no_a_results(self):
        checked = 0
        for index in range(6):
            env_a, env_b = world("val", index), target_world("val", index, 2)
            streams = skill_context._streams("val", index, 32, 4)
            self.assertNotEqual(streams[0], streams[1])
            self.assertNotEqual(streams[1], streams[2])
            agent = ContextAgent(0)
            for env, stream in zip((env_a, env_b, env_a), streams):
                for item, op in stream:
                    agent.observe(item, op, env.apply(item, op))
            if agent.contexts != 2:
                continue
            checked += 1
            for op, results in agent.models[1]._results.items():  # repaired before B returns
                for item, stored in results.items():
                    self.assertEqual(stored, env_b.apply(item, op))
            for item, op in streams[3]:
                agent.observe(item, op, env_b.apply(item, op))
            self.assertEqual((agent.contexts, agent.current), (2, 1))
        self.assertGreater(checked, 0)


class FrozenCheckTest(unittest.TestCase):
    def test_check_copies_the_agent_and_never_learns(self):
        env = world("val", 0)
        agent = ContextAgent(0)
        for item, op in practice("val", 0, 16):
            agent.observe(item, op, env.apply(item, op))
        held = tasks("val", 0, 2, 2)
        before = pickle.dumps(agent)
        skill_context._check(agent, env, held, env, held, 4)
        self.assertEqual(pickle.dumps(agent), before)


class EvaluateTest(unittest.TestCase):
    def test_small_run_reports_phases_memory_and_no_change(self):
        report = skill_context.evaluate("val", 1, seeds=(0,), changed=(2,), phase=8,
                                        chunks=(4, 8), tasks=1, depth=3)
        summary = {(row["agent"], row["phase"], row["chunk"]): row
                   for row in report["summary"]}
        self.assertEqual(summary["context", "A1", 8]["experiences"], 8)
        self.assertEqual(summary["context", "B", 8]["experiences"], 16)
        self.assertEqual(summary["context", "A2", 8]["experiences"], 24)
        self.assertTrue(report["ceiling"])
        reset = [row for row in report["memory"] if row["agent"] == "reset"]
        overwrite = [row for row in report["memory"] if row["agent"] == "overwrite"]
        history = [row for row in report["memory"] if row["agent"] == "history"]
        self.assertEqual(overwrite[0]["observations"], 8)
        self.assertLessEqual(reset[0]["observations"], overwrite[0]["observations"])
        self.assertGreater(history[0]["rules"], 0)
        self.assertEqual(report["no_change"]["max_contexts"], 1)
        self.assertEqual(report["target"], 0.8)
        self.assertTrue(any(row["phase"] == "retention" for row in report["thresholds"]))
        with self.assertRaises(ValueError):
            skill_context.evaluate("test", 1, seeds=(0,), changed=(2,), tasks=1)


if __name__ == "__main__":
    unittest.main()
