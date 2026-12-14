"""P2 backward planning: 16-bit chain worlds, both planners and the observation-only rules."""

from collections import deque
from inspect import signature

import unittest

from lab import skill_backward as backward
from lab.skill import Rule, World


def _bfs(env, start, goal, cap):
    """Shortest plan length in the real world, expanding states up to ``cap`` steps."""
    seen, queue = {start: 0}, deque([start])
    while queue:
        node = queue.popleft()
        if goal.matches(node):
            return seen[node]
        if seen[node] >= cap:
            continue
        for op in range(len(env.rules)):
            nxt = env.apply(node, op)
            if nxt not in seen:
                seen[nxt] = seen[node] + 1
                queue.append(nxt)
    return None


def _partial(task):
    return backward.Goal(task.goal_bits, tuple(task.goal[bit] for bit in task.goal_bits))


class ChainWorldTest(unittest.TestCase):
    def test_chain_is_the_shortest_plan_and_the_goal_is_partial(self):
        env, bits, ops, values = backward.backward_world("val", 0, 4, 0)
        task = backward.backward_tasks("val", 0, 4, 0, 1)[0]
        goal = _partial(task)
        full = backward.Goal(tuple(range(len(task.start))), task.goal)
        self.assertEqual(_bfs(env, task.start, full, 4), 4)
        self.assertFalse(goal.matches(task.start))
        self.assertTrue(goal.matches(task.goal))
        spare = next(bit for bit in range(16) if bit not in set(bits[:4]) | {bits[4]})
        other = task.goal[:spare] + (1 - task.goal[spare],) + task.goal[spare + 1:]
        self.assertTrue(goal.matches(other))
        self.assertFalse(full.matches(other))

    def test_distractors_act_but_never_touch_the_chain(self):
        env, bits, ops, values = backward.backward_world("val", 0, 4, 8)
        chain, trigger = set(bits[:4]), bits[4]
        for op in ops[4:]:
            rule = env.rules[op]
            self.assertNotIn(rule.target, chain)
            self.assertNotEqual(rule.target, trigger)
            item = [0] * 16
            item[rule.condition] = rule.value
            result = env.apply(tuple(item), op)
            self.assertNotEqual(tuple(item), result)
            self.assertTrue(all(result[bit] == item[bit] for bit in chain | {trigger}))


class GeneratorInvarianceTest(unittest.TestCase):
    def test_distractors_are_only_added(self):
        for depth in (4, 8):
            snapshots, distractor_rules = [], []
            pool = set(range(depth + backward.POOL))
            zero = tuple(0 for _ in range(16))
            for count in (0, 8, 16):
                env, bits, ops, values = backward.backward_world("val", 3, depth, count)
                tasks = backward.backward_tasks("val", 3, depth, count, 2, 0, goal_size=depth)
                chain = ops[:depth]
                snapshots.append((bits, values, chain,
                                  tuple(env.rules[op] for op in chain), tuple(tasks)))
                self.assertEqual(len(set(chain)), depth)
                self.assertTrue(set(chain) <= pool)
                for op in pool - set(ops):
                    self.assertEqual(env.apply(zero, op), zero)
                for op in ops[depth:]:
                    self.assertIn(env.rules[op].condition, bits[depth + 1:])
                    self.assertIn(env.rules[op].target, bits[depth + 1:])
                distractor_rules.append(tuple(env.rules[op] for op in ops[depth:]))
            self.assertEqual(snapshots[0], snapshots[1])
            self.assertEqual(snapshots[0], snapshots[2])
            self.assertEqual(distractor_rules[1], distractor_rules[2][:8])

    def test_goal_is_a_chain_suffix_and_bits_are_sorted(self):
        for depth in (4, 8):
            _, bits, _, _ = backward.backward_world("val", 2, depth, 8)
            whole = backward.backward_tasks("val", 2, depth, 8, 2, 0, goal_size=depth)
            for size in (1, 2, 4):
                tasks = backward.backward_tasks("val", 2, depth, 8, 2, 0, goal_size=size)
                for full, task in zip(whole, tasks):
                    self.assertEqual(task.goal_bits, bits[:depth][-size:])
                    self.assertEqual((task.start, task.goal), (full.start, full.goal))
                    goal = backward.Goal(task.goal_bits,
                                         tuple(task.goal[bit] for bit in task.goal_bits))
                    self.assertEqual(goal.bits, tuple(sorted(goal.bits)))
                    self.assertEqual(set(goal.bits), set(task.goal_bits))
        with self.assertRaises(ValueError):
            backward.backward_tasks("val", 0, 4, 0, 1, 0, goal_size=5)


class PlannerTest(unittest.TestCase):
    def test_both_planners_find_the_same_shortest_plan(self):
        env, _, _, _ = backward.backward_world("val", 1, 4, 0)
        task = backward.backward_tasks("val", 1, 4, 0, 1)[0]
        full = backward.Goal(tuple(range(len(task.start))), task.goal)
        model = backward.IdealModel(env)
        for goal in (_partial(task), full):
            ahead, _ = backward.forward_plan(model, task.start, goal, 64)
            behind, _ = backward.backward_plan(model, task.start, goal, 64)
            self.assertEqual((len(ahead), len(behind)), (4, 4))
            self.assertTrue(backward.reaches(env, task, goal, ahead))
            self.assertTrue(backward.reaches(env, task, goal, behind))

    def test_planners_receive_only_the_partial_goal(self):
        env, _, _, _ = backward.backward_world("val", 0, 4, 0)
        task = backward.backward_tasks("val", 0, 4, 0, 1)[0]
        goal = _partial(task)
        for planner in (backward.forward_plan, backward.backward_plan):
            self.assertEqual(list(signature(planner).parameters),
                             ["model", "start", "goal", "limit"])
        self.assertEqual(set(goal.bits), set(task.goal_bits))
        other = list(task.goal)
        other[next(bit for bit in range(len(task.start)) if bit not in goal.bits)] ^= 1
        self.assertTrue(goal.matches(tuple(other)))
        for planner in (backward.forward_plan, backward.backward_plan):
            path, _ = planner(backward.IdealModel(env), task.start, goal, 64)
            self.assertTrue(backward.reaches(env, task, goal, path))

    def test_plans_match_the_true_bfs_length(self):
        for index in (0, 1):
            for depth in (4, 8):
                for count in (0, 16):
                    env, _, _, _ = backward.backward_world("val", index, depth, count)
                    task = backward.backward_tasks("val", index, depth, count, 1)[0]
                    goal = _partial(task)
                    self.assertEqual(_bfs(env, task.start, goal, depth), depth)
                    model = backward.IdealModel(env)
                    for planner in (backward.forward_plan, backward.backward_plan):
                        path, _ = planner(model, task.start, goal, 1024)
                        self.assertIsNotNone(path)
                        self.assertEqual(len(path), depth)
                        self.assertTrue(backward.reaches(env, task, goal, path))


class ContradictionTest(unittest.TestCase):
    def test_contradictory_conditions_do_not_break_the_regression(self):
        env = World((Rule(0, 0, 2), Rule(2, 1, 1), Rule(2, 0, 1), Rule(1, 0, 2)))
        task = backward.Task((0, 0, 0, 0), (0, 1, 1, 0), 2, (1, 2))
        goal = backward.Goal((1, 2), (1, 1))
        path, _ = backward.backward_plan(backward.IdealModel(env), task.start, goal, 64)
        self.assertEqual(len(path), 2)
        self.assertTrue(backward.reaches(env, task, goal, path))
        only = World((Rule(2, 0, 1),))  # its condition contradicts the goal, so no plan exists
        self.assertIsNone(backward.backward_plan(backward.IdealModel(only), task.start, goal, 64)[0])


class RuleModelTest(unittest.TestCase):
    def test_learns_exact_rules_and_leaves_ambiguous_operations_unknown(self):
        env = World((Rule(0, 0, 2), Rule(2, 1, 1)))
        model = backward.RuleModel(2)
        for code in range(1 << 4):
            item = tuple((code >> bit) & 1 for bit in range(4))
            for op in range(2):
                model.observe(item, op, env.apply(item, op))
        model.learn()
        self.assertEqual(model.rules, {0: Rule(0, 0, 2), 1: Rule(2, 1, 1)})
        self.assertIsNone(backward.RuleModel(2).predict((0, 0, 0, 0), 0))


class EvaluatorTest(unittest.TestCase):
    def test_small_grid_reports_solved_and_unsolved_costs(self):
        report = backward.evaluate("val", 2, 1, (4,), (0,), (64,), 8, (0,), ("1", "all"))
        self.assertEqual(len(report["results"]), 8)
        ideal = [row for row in report["results"] if row["mode"] == "ideal"
                 and row["planner"] == "backward" and row["family"] == "1"]
        self.assertTrue(all(row["solved"] == 1.0 for row in ideal))
        self.assertTrue(all(row["nodes_solved"] is not None for row in ideal))
        self.assertTrue(all(0.0 <= row["rule_accuracy"] <= 1.0 for row in report["results"]))
        with self.assertRaises(ValueError):
            backward.evaluate("val", 1, 1, (4,), (0,), (64,), 8, (0,), ("chain",))
        with self.assertRaises(ValueError):
            backward.evaluate("test", 1, 1, (4,), (0,), (64,), 8, (0,), ("1",))


if __name__ == "__main__":
    unittest.main()
