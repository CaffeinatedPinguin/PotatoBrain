"""P3 hierarchy: observation-only discovery, held-out tasks and the budgeted comparison."""

import unittest
from types import SimpleNamespace

from lab import skill_hierarchy as hierarchy
from lab.skill_backward import BITS, IdealModel, backward_plan, forward_plan, reaches


class _BlindModel:
    """The discovery interface only: ``ops`` and ``predict``; any other field is an error."""

    def __init__(self, env):
        self.ops, self._env = len(env.rules), env

    def predict(self, item, op):
        return self._env.apply(item, op)

    def __getattr__(self, name):
        raise AssertionError(f"discovery used {name}")


def _training(index=0):
    return [task for depth in hierarchy.DISCOVERY_DEPTHS
            for task in hierarchy.prefix_tasks("val", index, depth, 8)]


class DiscoveryTest(unittest.TestCase):
    def test_discovery_reads_predictions_not_rules_or_roles(self):
        env = hierarchy.chain_world("val", 0)[0]
        blind = [SimpleNamespace(start=task.start, goal=task.goal) for task in _training()]
        library, stats = hierarchy.discover(_BlindModel(env), blind, 128, 2)
        self.assertTrue(library)
        self.assertTrue(all(0 < len(subgoal.goal.bits) < BITS for subgoal in library))
        self.assertEqual(stats["tasks"], 32)
        self.assertGreater(stats["experiences"], 0)
        self.assertLessEqual(stats["library"], stats["candidates"])
        self.assertEqual(len(hierarchy.other_tasks("val", 0, 8)), 8)

    def test_evaluation_tasks_are_held_out(self):
        discovery = {task.start for task in _training()}
        held = [task for seed in (0, 1, 2)
                for task in hierarchy.prefix_tasks("val", 0, hierarchy.HORIZON, 8, seed)]
        self.assertTrue(held)
        self.assertFalse(discovery & {task.start for task in held})


class BudgetTest(unittest.TestCase):
    def test_single_search_respects_a_small_limit(self):
        env = hierarchy.chain_world("val", 0)[0]
        model = IdealModel(env)
        task = hierarchy.prefix_tasks("val", 0, hierarchy.HORIZON, 8, 0)[0]
        goal = hierarchy.full_goal(task)
        self.assertLessEqual(forward_plan(model, task.start, goal, 7)[1], 7)
        self.assertLessEqual(backward_plan(model, task.start, goal, 7)[1], 7)
        library, _ = hierarchy.discover(model, _training(), 128, 2)
        self.assertLessEqual(
            hierarchy.hierarchical_plan(model, task.start, goal, library, 7)[1], 7)
        parts = hierarchy.goal_split(task.start, task.goal, 0)
        self.assertLessEqual(
            hierarchy.hierarchical_plan(model, task.start, goal, parts, 7, True)[1], 7)

    def test_flat_both_fail_and_discovery_solves_the_same_task(self):
        env = hierarchy.chain_world("val", 0)[0]
        model = IdealModel(env)
        library, _ = hierarchy.discover(model, _training(), 128, 2)
        task = hierarchy.prefix_tasks("val", 0, hierarchy.HORIZON, 8, 0)[0]
        goal = hierarchy.full_goal(task)
        self.assertIsNone(forward_plan(model, task.start, goal, 128)[0])
        self.assertIsNone(backward_plan(model, task.start, goal, 128)[0])
        path, nodes = hierarchy.hierarchical_plan(model, task.start, goal, library, 128)
        self.assertTrue(path is not None and reaches(env, task, goal, path))
        self.assertLessEqual(nodes, 128)
        oracle, oracle_nodes = hierarchy.hierarchical_plan(
            model, task.start, goal, hierarchy.true_waypoints("val", 0, task), 128)
        self.assertTrue(oracle is not None and reaches(env, task, goal, oracle))
        self.assertLess(oracle_nodes, nodes)

    def test_goal_split_covers_the_goal_delta(self):
        task = hierarchy.prefix_tasks("val", 0, hierarchy.HORIZON, 8, 0)[0]
        parts = hierarchy.goal_split(task.start, task.goal, 0)
        delta = sorted(bit for bit in range(BITS) if task.start[bit] != task.goal[bit])
        self.assertEqual(sorted(bit for part in parts for bit in part.goal.bits), delta)

    def test_evaluate_shares_one_budget_and_refuses_test(self):
        report = hierarchy.evaluate("val", 2, 2, (0,), 128, (2, 3, 4, 5), 4, 2,
                                    commit="local", dirty="yes", image="image")
        self.assertEqual([row["planner"] for row in report["summary"]], list(hierarchy.PLANNERS))
        self.assertTrue(all(row["nodes"] <= 128 + 1e-9 for row in report["results"]))
        self.assertTrue(report["discovery_summary"]["prefix"]["experiences"] > 0)
        self.assertTrue(report["discovery_summary"]["other"]["experiences"] > 0)
        with self.assertRaises(ValueError):
            hierarchy.evaluate("test", 1, 1, (0,), 128, (2,), 1, 1)


if __name__ == "__main__":
    unittest.main()
