"""S3 composition variant: two independent forced chains on disjoint bits."""

import unittest

from lab import skill_eval
from lab.skill import BITS, OPS, composition_ops, composition_roles, composition_world, items
from lab.skill_tasks import (COMPOSITION_DEPTHS, composition_practice,
                             composition_practice_items, composition_tasks, shortest_paths)


def _composed(roles):
    found = set()
    for first in (0, 1):
        for second in (0, 1):
            item = [0] * BITS
            item[roles[0][3]], item[roles[1][3]] = first, second
            found.add(tuple(item))
    return found


class CompositionWorldTest(unittest.TestCase):
    def test_two_gadgets_share_no_bit(self):
        for index in range(4):
            roles, ops = composition_roles("val", index), composition_ops("val", index)
            self.assertEqual(set(roles[0]) | set(roles[1]), set(range(BITS)))
            self.assertEqual(set(roles[0]) & set(roles[1]), set())
            self.assertEqual(set(ops), set(range(OPS)))
            env = composition_world("val", index)
            for gadget in range(2):
                for op in ops[4 * gadget:4 * gadget + 4]:
                    self.assertTrue({env.rules[op].condition, env.rules[op].target}
                                    <= set(roles[gadget][:3]))
            for item in items():
                for op in ops[:4]:
                    self.assertEqual([item[bit] for bit in roles[1]],
                                     [env.apply(item, op)[bit] for bit in roles[1]])


class CompositionTaskTest(unittest.TestCase):
    def test_two_chain_tasks_need_both_chains(self):
        checked = 0
        for index in range(10):
            env, ops = composition_world("val", index), set(composition_ops("val", index))
            for task in composition_tasks("val", index, 8, 4):
                checked += 1
                self.assertNotIn(task.start, composition_practice_items("val", index))
                for path in shortest_paths(env, task.start, task.goal):
                    self.assertEqual((len(path), set(path)), (8, ops))
        self.assertGreater(checked, 0)

    def test_single_chain_tasks_use_one_chain(self):
        checked = 0
        for index in range(10):
            env, ops = composition_world("val", index), composition_ops("val", index)
            groups = (set(ops[:4]), set(ops[4:]))
            for task in composition_tasks("val", index, 4, 8):
                checked += 1
                for path in shortest_paths(env, task.start, task.goal):
                    self.assertEqual(len(path), 4)
                    self.assertIn(set(path), groups)
        self.assertGreater(checked, 0)

    def test_practice_never_shows_a_composed_start(self):
        for index in range(10):
            roles = composition_roles("val", index)
            allowed = composition_practice_items("val", index)
            composed = _composed(roles)
            self.assertFalse(composed & allowed)
            self.assertFalse(composed & {item for item, _ in composition_practice("val", index, 64)})
            for depth in COMPOSITION_DEPTHS:
                for task in composition_tasks("val", index, depth, 8):
                    self.assertNotIn(task.start, allowed)

    def test_prefix_and_invalid_arguments(self):
        for depth in COMPOSITION_DEPTHS:
            index = next(i for i in range(10) if composition_tasks("val", i, depth, 2))
            self.assertEqual(composition_tasks("val", index, depth, 2),
                             composition_tasks("val", index, depth, 8)[:2])
        for call in (lambda: composition_tasks("val", 0, 2, 1),
                     lambda: composition_tasks("val", 0, 8, -1),
                     lambda: composition_tasks("nope", 0, 8, 1),
                     lambda: composition_practice("val", 0, -1)):
            with self.assertRaises(ValueError):
                call()


class CompositionEvaluatorTest(unittest.TestCase):
    def test_variant_checks_and_frozen_test(self):
        report = skill_eval.evaluate("val", 4, 2, [4, 8], [0, 32], ["table", "model"],
                                     variant="composition", frozen=True)
        self.assertEqual(report["variant"], "composition")
        self.assertTrue(all(row["real_experiences"]["test"] == 0 for row in report["results"]))
        self.assertEqual(set(report["task_checks"]), {"4", "8"})
        with self.assertRaises(ValueError):
            skill_eval.evaluate("val", 1, 1, [2], [0], ["random"], variant="composition")


if __name__ == "__main__":
    unittest.main()
