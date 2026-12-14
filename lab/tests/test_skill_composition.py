"""S3 composition variant: two independent forced chains on disjoint bits."""

import unittest

from lab import skill_eval
from lab.skill import (BITS, OPS, composition_ops, composition_roles, composition_world,
                       detour_world, items)
from lab.skill_agents import ModelAgent, OneStepAgent
from lab.skill_tasks import (COMPOSITION_DEPTHS, COMPOSITION_OPEN_DEPTHS,
                             all_shortest_paths_detour, composition_open_tasks,
                             composition_practice, composition_practice_items, composition_tasks,
                             detour_tasks, shortest_paths)
from lab.skill_thinking import Rules, Thinker, UNLIMITED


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


def _hamming(left, right):
    return sum(a != b for a, b in zip(left, right))


class PlanningSelectionTest(unittest.TestCase):
    def test_one_step_and_planning_share_the_model_and_differ_in_act(self):
        indices = [index for index in range(10) if composition_tasks("val", index, 4, 1)]
        self.assertTrue(indices)
        for index in indices[:3]:
            env = composition_world("val", index)
            planner, selector = ModelAgent(0), OneStepAgent(0)
            for item, op in composition_practice("val", index, 32):
                result = env.apply(item, op)
                planner.observe(item, op, result)
                selector.observe(item, op, result)
            planner.prepare()
            selector.prepare()
            for name in ("_results", "_flips", "_trees"):
                self.assertEqual(getattr(planner, name), getattr(selector, name))
            task = composition_tasks("val", index, 4, 1)[0]
            for item in items():  # exact model, so only the action rule can differ
                for op in range(OPS):
                    result = env.apply(item, op)
                    planner.observe(item, op, result)
                    selector.observe(item, op, result)
            start_distance = _hamming(task.start, task.goal)
            planned = planner.act(task.start, task.goal)
            selected = selector.act(task.start, task.goal)
            self.assertGreater(_hamming(env.apply(task.start, planned), task.goal),
                               start_distance)
            self.assertLessEqual(_hamming(env.apply(task.start, selected), task.goal),
                                 start_distance)
            self.assertNotEqual(planned, selected)

    def test_open_tasks_have_no_step_away_from_the_goal(self):
        checked = 0
        for index in range(10):
            env, allowed = composition_world("val", index), composition_practice_items("val", index)
            for depth in COMPOSITION_OPEN_DEPTHS:
                for task in composition_open_tasks("val", index, depth, 4):
                    checked += 1
                    self.assertEqual(task.depth, depth)
                    self.assertNotIn(task.start, allowed)
                    paths = shortest_paths(env, task.start, task.goal)
                    self.assertTrue(paths)
                    self.assertTrue(all(len(path) == depth for path in paths))
                    self.assertFalse(all_shortest_paths_detour(env, task.start, task.goal))
        self.assertGreater(checked, 0)

    def test_open_arguments(self):
        for call in (lambda: composition_open_tasks("val", 0, 4, 1),
                     lambda: composition_open_tasks("val", 0, 3, -1),
                     lambda: composition_open_tasks("nope", 0, 3, 1)):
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


def _flip(item, bit):
    return item[:bit] + (1 - item[bit],) + item[bit + 1:]


class ThinkingGridTest(unittest.TestCase):
    """p1b: one-shot and resumable search share plan execution; wait cannot find with small B."""

    @staticmethod
    def _detour():
        for index in range(30):
            tasks = detour_tasks("val", index, 8, 1)
            if tasks:
                return detour_world("val", index, 8), tasks[0]
        raise AssertionError("no detour task")

    def test_oneshot_and_resumable_execute_the_plan_identically(self):
        env, task = self._detour()
        reference = None
        for mode in ("oneshot_wait", "oneshot_explore", "resume_wait", "resume_explore"):
            thinker, item, actions = Thinker(Rules(env), UNLIMITED, mode), task.start, []
            for _ in range(32):
                if item == task.goal:
                    break
                op = thinker.decide(item, task.goal)
                self.assertIsNotNone(op)
                actions.append(op)
                item = env.apply(item, op)
            self.assertEqual(item, task.goal)
            self.assertEqual(len(actions), 8)
            self.assertEqual(thinker.restarts, 0)
            reference = actions if reference is None else reference
            self.assertEqual(actions, reference)

    def test_oneshot_wait_with_small_budget_never_finds(self):
        env, task = self._detour()
        thinker, item = Thinker(Rules(env), 4, "oneshot_wait"), task.start
        for _ in range(24):
            self.assertIsNone(thinker.decide(item, task.goal))
            self.assertLessEqual(thinker.last_nodes, 4)
            self.assertEqual(item, task.start)
        self.assertEqual(thinker.plan, ())

    def test_plan_invalidation_is_shared(self):
        env, task = self._detour()
        targets = sorted({rule.target for rule in env.rules})
        reference = None
        for mode in ("oneshot_wait", "oneshot_explore", "resume_wait", "resume_explore"):
            thinker = Thinker(Rules(env), UNLIMITED, mode)
            current = env.apply(task.start, thinker.decide(task.start, task.goal))
            candidates = []
            for bit in targets:
                changed = _flip(current, bit)
                if shortest_paths(env, changed, task.goal):
                    candidates.append(changed)
            self.assertTrue(candidates)
            item, actions = candidates[0], []
            for _ in range(32):
                if item == task.goal:
                    break
                op = thinker.decide(item, task.goal)
                self.assertIsNotNone(op)
                actions.append(op)
                item = env.apply(item, op)
            self.assertEqual(item, task.goal)
            self.assertEqual(thinker.restarts, 1)
            reference = actions if reference is None else reference
            self.assertEqual(actions, reference)


if __name__ == "__main__":
    unittest.main()
