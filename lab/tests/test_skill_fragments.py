"""P3/U1 fragments: observation-only discovery, held-out tasks, macro search and controls."""

import unittest

from lab import skill_fragments as fragments
from lab.skill import OPS, items, practice_items, world
from lab.skill_tasks import Task, shortest_path, tasks


class _BlindModel:
    def __init__(self, env):
        self.ops, self._env = len(env.rules), env

    def predict(self, item, op):
        return self._env.apply(item, op)

    def __getattr__(self, name):
        raise AssertionError(f"discovery used {name}")


class DiscoveryTest(unittest.TestCase):
    def test_discovery_uses_predictions_and_keeps_frequent_fragments(self):
        env, model = world("val", 0), _BlindModel(world("val", 0))
        training = [task for depth in fragments.PRACTICE_DEPTHS
                    for task in fragments.practice_tasks("val", 0, depth, 4)]
        library, stats = fragments.discover(model, training, 64, 2)
        self.assertTrue(library)
        self.assertTrue(all(len(item.ops) in fragments.FRAGMENT_LENGTHS for item in library))
        self.assertTrue(all(item.support >= 2 for item in library))
        self.assertEqual((stats["library"], stats["memory_ops"]),
                         (len(library), sum(len(item.ops) for item in library)))
        self.assertGreater(stats["planned_steps"], 0)
        self.assertEqual(stats["experienced_steps"], 0)
        self.assertNotIn("experience_memory", stats)
        self.assertEqual(fragments.discover(model, [], 64, 2)[0], [])
        control = fragments.random_fragments(library, seed=1)
        self.assertEqual(sorted(len(item.ops) for item in control),
                         sorted(len(item.ops) for item in library))
        self.assertTrue(all(0 <= op < OPS for item in control for op in item.ops))

    def test_practice_and_test_tasks_are_verified_and_held_out(self):
        env, practice_set = world("val", 0), practice_items("val", 0)
        training = []
        for depth in fragments.PRACTICE_DEPTHS:
            for task in fragments.practice_tasks("val", 0, depth, 4):
                self.assertIn(task.start, practice_set)
                self.assertIn(task.goal, practice_set)
                self.assertEqual(len(shortest_path(env, task.start, task.goal)), depth)
                training.append((task.start, task.goal))
        for depth in fragments.TEST_DEPTHS:
            for task in tasks("val", 0, depth, 2):
                self.assertNotIn(task.start, practice_set)
                self.assertNotIn((task.start, task.goal), training)

    def test_fragment_is_one_search_step_under_the_same_budget(self):
        env, model, task = world("val", 0), _BlindModel(world("val", 0)), tasks("val", 0, 2, 1)[0]
        path = shortest_path(env, task.start, task.goal)
        self.assertEqual(len(path), 2)
        self.assertIsNone(fragments.plan_with_fragments(model, task.start, task.goal, (), 1)[0])
        self.assertEqual(fragments.plan_with_fragments(
            model, task.start, task.goal, [fragments.Fragment(tuple(path), 1)], 1), (path, 1))

    def test_evaluate_compares_controls_on_the_same_budget_and_refuses_test(self):
        report = fragments.evaluate("val", 1, 1, (0,), (2,), 16, 64)
        self.assertEqual({row["agent"] for row in report["results"]}, set(fragments.AGENTS))
        self.assertEqual(report["discovery_summary"]["tasks"],
                         len(fragments.PRACTICE_DEPTHS) * fragments.PRACTICE_TASKS)
        discovery = report["discovery"][0]
        self.assertEqual((discovery["practice_steps"], discovery["experienced_steps"]), (64, 0))
        self.assertGreater(discovery["experience_memory"], 0)
        for row in report["results"]:
            self.assertTrue(0.0 <= row["solved"] <= 1.0 and row["nodes"] >= 0.0)
            self.assertTrue(row["planned_steps"] >= 0 and row["experienced_steps"] >= 0)
            if row["agent"] in ("fragments", "random"):
                self.assertEqual((row["memory_fragments"], row["memory_ops"]),
                                 (report["discovery"][0]["library"],
                                  report["discovery"][0]["memory_ops"]))
            if row["agent"] == "scratch":
                self.assertEqual((row["memory_fragments"], row["memory_ops"]), (0, 0))
                self.assertGreater(row["experience_memory"], 0)
                self.assertEqual(row["practice_steps"], 64)
            if row["agent"] == "oracle":
                self.assertEqual((row["test_observations"], row["experience_memory"]), (0, 0))
                self.assertEqual(row["practice_steps"], 0)
        self.assertTrue(all(row["experience_memory"] > 0 for row in report["results"]
                            if row["agent"] != "oracle"))
        self.assertEqual((report["discovery_summary"]["planned_steps"],
                          report["discovery_summary"]["experienced_steps"]),
                         (sum(item["planned_steps"] for item in report["discovery"]),
                          sum(item["experienced_steps"] for item in report["discovery"])))
        with self.assertRaises(ValueError):
            fragments.evaluate("test", 1, 1, (0,), (2,), 16, 64)


class _OverplanAgent(fragments.FragmentAgent):
    """Predict a three-step path when the true world reaches the goal in one step."""

    def __init__(self, start, goal, op):
        super().__init__((), 0, 16)
        first = tuple(1 - bit for bit in start)
        second = tuple(1 - bit for bit in goal)
        self.fake = {
            (start, op): first,
            (first, (op + 1) % OPS): second,
            (second, (op + 2) % OPS): goal,
        }

    def predict(self, item, op):
        return self.fake.get((item, op))


class CounterTest(unittest.TestCase):
    def test_planned_and_experienced_steps_are_counted_separately(self):
        env = world("val", 0)
        start = op = goal = None
        for item in items():
            for candidate in range(OPS):
                result = env.apply(item, candidate)
                if result != item:
                    start, op, goal = item, candidate, result
                    break
            if start is not None:
                break
        self.assertIsNotNone(start)
        task = Task(start, goal, 1)
        for learn, observations in ((True, 1), (False, 0)):
            agent = _OverplanAgent(start, goal, op)
            played = fragments._play(env, agent, task, 2, learn)
            self.assertTrue(played["solved"])
            self.assertEqual(played["planned_steps"], 3)
            self.assertEqual(played["experienced_steps"], 1)
            self.assertEqual(played["observations"], observations)

    def test_planned_steps_sum_every_returned_plan(self):
        class _Env:
            def apply(self, item, op):
                return (item[0] + 1,)

        class _RepeatPlanAgent:
            nodes = 0

            def act(self, item, goal):
                self.plan_length = 2
                return 0

            def observe(self, item, op, result):
                pass

        played = fragments._play(_Env(), _RepeatPlanAgent(), Task((0,), (2,), 2), 5, True)
        self.assertTrue(played["solved"])
        self.assertEqual((played["planned_steps"], played["experienced_steps"]), (4, 2))

    def test_longest_plan_drives_plan_length_while_planned_steps_sums(self):
        class _Env:
            def apply(self, item, op):
                return (item[0] + 1,)

        class _TwoPlanAgent:
            nodes = 0

            def __init__(self):
                self.lengths = iter((2, 3))
                self.plan_length = 0

            def act(self, item, goal):
                self.plan_length = next(self.lengths)
                return 0

            def observe(self, item, op, result):
                pass

        played = fragments._play(_Env(), _TwoPlanAgent(), Task((0,), (2,), 2), 5, True)
        self.assertTrue(played["solved"])
        self.assertEqual((played["planned_steps"], played["longest_plan"]), (5, 3))
        original = fragments._play
        fragments._play = lambda env, agent, task, limit, learn: {
            "solved": True, "nodes": 0, "planned_steps": 5, "longest_plan": 3,
            "experienced_steps": 0, "observations": 0, "observed_pairs": frozenset()}
        try:
            report = fragments.evaluate("val", 1, 1, (0,), (2,), 16, 64)
        finally:
            fragments._play = original
        for row in report["results"]:
            self.assertEqual((row["planned_steps"], row["plan_length"]), (5, 3))
