"""S2 detour variant: every shortest path is a forced chain with a Hamming-increasing step."""

import unittest

from lab import skill_agents, skill_eval
from lab.skill import (BITS, OPS, Rule, World, detour_ops, detour_roles, detour_world, items,
                       practice_items, world)
from lab.skill_tasks import (all_shortest_paths_detour, chain_bounds, chain_length, detour_tasks,
                             practice, shortest_paths, tasks)


def _hamming(left, right):
    return sum(a != b for a, b in zip(left, right))


class DetourWorldTest(unittest.TestCase):
    def test_depths_and_disjoint_roles(self):
        for depth in (4, 5, 6, 7, 8):
            env = detour_world("val", 0, depth)
            detour, chain, fixed, free = detour_roles("val", 0, depth)
            self.assertEqual(len(env.rules), OPS)
            self.assertEqual(len(chain), depth - 2)
            roles = {detour, fixed, *chain, *free}
            self.assertEqual(roles, set(range(BITS)))
            self.assertEqual(len(set(detour_ops("val", 0, depth))), depth)
            self.assertNotIn(fixed, chain)
            self.assertNotIn(fixed, free)
        for call in (lambda: detour_world("val", 0, 3), lambda: detour_world("val", 0, 9),
                     lambda: detour_world("nope", 0, 4), lambda: detour_world("val", -1, 4)):
            with self.assertRaises(ValueError):
                call()

    def test_unused_operations_never_fire(self):
        env = detour_world("val", 0, 4)
        detour, chain, fixed, free = detour_roles("val", 0, 4)
        unused = set(range(OPS)) - set(detour_ops("val", 0, 4))
        self.assertEqual(len(unused), len(free))
        for item in items():
            if item[fixed] == 0:
                for op in unused:
                    self.assertEqual(env.apply(item, op), item)


class DetourTaskTest(unittest.TestCase):
    def test_generated_tasks_are_forced_detours(self):
        checked = 0
        for depth in (4, 6, 8):
            for index in range(10):
                env = detour_world("val", index, depth)
                for task in detour_tasks("val", index, depth, 4):
                    checked += 1
                    self.assertEqual(task.depth, depth)
                    self.assertNotIn(task.start, practice_items("val", index))
                    paths = shortest_paths(env, task.start, task.goal)
                    self.assertTrue(paths)
                    for path in paths:
                        self.assertEqual(len(path), depth)
                        self.assertEqual(chain_length(env, task.start, path), depth)
                        item, detour = task.start, False
                        for op in path:
                            nxt = env.apply(item, op)
                            detour = detour or _hamming(nxt, task.goal) > _hamming(item, task.goal)
                            item = nxt
                        self.assertTrue(detour)
                    self.assertEqual(chain_bounds(env, task.start, task.goal), (depth, depth))
                    self.assertIs(all_shortest_paths_detour(env, task.start, task.goal), True)
        self.assertGreater(checked, 0)

    def test_counts_per_depth(self):
        counts = {depth: sum(len(detour_tasks("val", world, depth, 4)) for world in range(30))
                  for depth in (4, 5, 6, 7, 8)}
        self.assertEqual(counts, {4: 119, 5: 108, 6: 61, 7: 28, 8: 15})

    def test_prefix_zero_and_invalid_arguments(self):
        self.assertEqual(detour_tasks("val", 0, 4, 2), detour_tasks("val", 0, 4, 8)[:2])
        self.assertEqual(detour_tasks("val", 0, 4, 0), [])
        for call in (lambda: detour_tasks("val", 0, 3, 1), lambda: detour_tasks("val", 0, 9, 1),
                     lambda: detour_tasks("val", 0, 4, -1), lambda: detour_tasks("nope", 0, 4, 1)):
            with self.assertRaises(ValueError):
                call()

    def test_dp_matches_enumeration_and_the_negative_cases(self):
        def path_has_detour(env, task, path):
            item = task.start
            for op in path:
                nxt = env.apply(item, op)
                if _hamming(nxt, task.goal) > _hamming(item, task.goal):
                    return True
                item = nxt
            return False

        for index in range(2):
            env = detour_world("val", index, 4)
            for task in detour_tasks("val", index, 4, 4):
                expected = all(path_has_detour(env, task, path)
                               for path in shortest_paths(env, task.start, task.goal))
                self.assertEqual(all_shortest_paths_detour(env, task.start, task.goal), expected)
        old = world("val", 0)
        self.assertIs(all_shortest_paths_detour(old, items()[0], items()[0]), False)
        monotone = tasks("val", 0, 2, 1)[0]
        self.assertIs(all_shortest_paths_detour(old, monotone.start, monotone.goal), False)
        closed = World(tuple(Rule(7, 1, bit) for bit in range(BITS)))
        self.assertIsNone(all_shortest_paths_detour(closed, items()[0], items()[1]))


class FrozenTest(unittest.TestCase):
    def test_frozen_never_observes_and_ignores_order(self):
        index = next((i for i in range(10) if len(detour_tasks("val", i, 4, 4)) >= 2), None)
        self.assertIsNotNone(index)
        env, tasks = detour_world("val", index, 4), detour_tasks("val", index, 4, 4)
        agent = skill_agents.TableAgent(0)
        for item, op in practice("val", index, 32):
            agent.observe(item, op, env.apply(item, op))
        first = skill_eval._run_tasks(env, agent, tasks, 8, learn=False)
        second = skill_eval._run_tasks(env, agent, tasks[::-1], 8, learn=False)
        for position in (0, 1, 2, 4):
            self.assertEqual(first[position], second[position])
        self.assertEqual(first[4], 0)
        calls = []

        class Spy(skill_agents.TableAgent):
            def observe(self, item, op, result):
                calls.append(item)
                super().observe(item, op, result)

        spy = Spy(0)
        for item, op in practice("val", index, 32):
            spy.observe(item, op, env.apply(item, op))
        before = len(calls)
        skill_eval._run_tasks(env, spy, tasks, 8, learn=False)
        self.assertEqual(len(calls), before)
        report = skill_eval.evaluate("val", 1, 2, [4], [32], ["table"], seeds=(0,), frozen=True)
        row = next(row for row in report["results"] if row["agent"] == "table")
        self.assertTrue(report["frozen"])
        self.assertIsNotNone(row["solved_learning"])
        self.assertEqual(row["real_experiences"]["test"], 0)


class EvaluatorVariantTest(unittest.TestCase):
    def test_variant_checks_and_cli(self):
        report = skill_eval.evaluate("val", 1, 2, [4], [0, 8], ["random", "model"],
                                     variant="detour")
        self.assertEqual(report["variant"], "detour")
        checks = report["task_checks"]["4"]
        self.assertGreater(checks["tasks"], 0)
        self.assertEqual(checks["every_path_detours"], 1.0)
        self.assertEqual(checks["min_chain_equals_depth"], 1.0)
        self.assertEqual(checks["hamming_equals_depth"], 0.0)
        with self.assertRaises(ValueError):
            skill_eval.evaluate("val", 1, 1, [4], [0], ["random"], variant="nope")


class PrepareTest(unittest.TestCase):
    def test_model_build_is_outside_the_measurement(self):
        index = next((i for i in range(10) if detour_tasks("val", i, 4, 2)), None)
        self.assertIsNotNone(index)
        env, tasks = detour_world("val", index, 4), detour_tasks("val", index, 4, 2)
        builds = []

        class Spy(skill_agents.ModelAgent):
            def _build_trees(self, op):
                builds.append(op)
                super()._build_trees(op)

        spy = Spy(0)
        for item, op in practice("val", index, 32):
            spy.observe(item, op, env.apply(item, op))
        spy.prepare()
        self.assertTrue(builds)
        before = len(builds)
        skill_eval._run_tasks(env, spy, tasks, 8, learn=False)
        self.assertEqual(len(builds), before)
        report = skill_eval.evaluate("val", 1, 2, [4], [32], ["table", "model"], seeds=(0,))
        rows = {row["agent"]: row for row in report["results"]}
        self.assertGreater(rows["model"]["build_cpu_us"], 0)
        self.assertEqual(rows["table"]["build_cpu_us"], 0)

    def test_detour_has_no_reference_flags(self):
        report = skill_eval.evaluate("val", 1, 2, [4], [32], ["table", "model"],
                                     variant="detour")
        self.assertEqual(report["cells_beaten"], [])
        self.assertTrue(all(cell["beats_reference"] is None for cell in report["summary"]))
