"""S6 transfer: exactly k shared operations, frozen tasks and no k handed to the agent."""

import inspect
import unittest

from lab import skill_transfer
from lab.skill import BITS, OPS, items, practice_items, world

class WorldTest(unittest.TestCase):
    def test_exactly_k_operations_differ(self):
        for index in range(3):
            source = world("val", index)
            for changed in skill_transfer.CHANGED:
                target = skill_transfer.target_world("val", index, changed)
                self.assertEqual(sum(a != b for a, b in zip(source.rules, target.rules)), changed)
                self.assertEqual(sorted(rule.target for rule in target.rules), list(range(BITS)))
                self.assertTrue(all(rule.condition != rule.target for rule in target.rules))

class TaskTest(unittest.TestCase):
    def test_starts_are_outside_both_practice_sets_and_depth_is_verified(self):
        checked = 0
        for index in range(2):
            for changed in skill_transfer.CHANGED:
                env = skill_transfer.target_world("val", index, changed)
                source = practice_items("val", index)
                target = practice_items("val", index + 1000 + 10 * changed if changed else index)
                for task in skill_transfer.target_tasks("val", index, changed, 4, 2):
                    checked += 1
                    self.assertNotIn(task.start, source)
                    self.assertNotIn(task.start, target)
                    self.assertEqual(skill_transfer._distances(env, task.start).get(task.goal), 4)
        self.assertGreater(checked, 0)
        self.assertEqual(skill_transfer.target_tasks("val", 0, 0, 4, 0), [])

class AcceptanceTest(unittest.TestCase):
    def test_k0_transfer_agent_has_the_rules_and_no_k_api(self):
        agent, source = skill_transfer.ModelAgent(0), world("val", 0)
        for item, op in skill_transfer.practice("val", 0, skill_transfer.SOURCE_PRACTICE):
            agent.observe(item, op, source.apply(item, op))
        agent.prepare()
        target = skill_transfer.target_world("val", 0, 0)
        for item in items():
            for op in range(OPS):
                self.assertEqual(agent.predict(item, op), target.apply(item, op))
        self.assertEqual(list(inspect.signature(skill_transfer.ModelAgent.observe).parameters),
                         ["self", "item", "op", "result"])
        self.assertEqual(list(inspect.signature(skill_transfer.ModelAgent.act).parameters),
                         ["self", "item", "goal"])

class EvaluatorTest(unittest.TestCase):
    def test_small_run_counts_a_and_b_and_refuses_test(self):
        report = skill_transfer.evaluate("val", 1, 1, seeds=(0,))
        self.assertEqual(len(report["rows"]), 4 * 5 * 2)
        for row in report["rows"]:
            self.assertEqual(row["experiences_total"],
                             row["experiences_a"] + row["experiences_b"])
            self.assertEqual(row["experiences_a"], 128 if row["agent"] == "transfer" else 0)
        with self.assertRaises(ValueError):
            skill_transfer.evaluate("test", 1, 1, seeds=(0,))
