"""Skill options: learned initiation/effect, composition controls and test refusal."""

import tempfile
import unittest
from pathlib import Path

from lab import skill_options as options


class _BlindModel:
    """The planner interface only: ops and predict; any other access is an error."""

    def __init__(self, env):
        self.ops, self._env = len(env.rules), env

    def predict(self, item, op):
        return self._env.apply(item, op)

    def __getattr__(self, name):
        raise AssertionError(f"planner used {name}")


def _apply(env, start, ops):
    item = start
    for op in ops:
        item = env.apply(item, op)
    return item


class DiscoveryMechanismTest(unittest.TestCase):
    def test_learn_options_intersects_starts_and_effects(self):
        ops = (3, 4)
        first = ((0, 0, 0, 0), ops, (1, 1, 0, 0))
        second = ((0, 0, 1, 1), ops, (1, 1, 1, 1))
        learned, stats = options.learn_options([first, second], 2, 2)
        self.assertEqual(len(learned), 1)
        option = learned[0]
        self.assertEqual(option.ops, ops)
        self.assertEqual(option.support, 2)
        self.assertEqual(option.initiation, ((0, 0), (1, 0)))
        self.assertEqual(option.effect, ((0, 1), (1, 1)))
        self.assertEqual((stats["library"], stats["candidates"], stats["memory_ops"]),
                         (1, 1, 2))
        self.assertTrue(option.matches((0, 0, 1, 0)))
        self.assertEqual(option.apply((0, 0, 1, 0)), (1, 1, 1, 0))
        self.assertIsNone(option.apply((1, 0, 0, 0)))
        self.assertEqual(options.learn_options([first], 2, 2)[0], [])
        self.assertEqual(options.learn_options([first, second], 2, 3)[0], [])
        inconsistent = (0, 0, 1, 1), ops, (1, 1, 0, 1)
        self.assertEqual(options.learn_options([first, inconsistent], 2, 2)[0], [])

    def test_world_tasks_are_forced_and_composition_is_held_out(self):
        env, r = options.option_world("val", 0), options.roles("val", 0)
        training = options.training_tasks("val", 0, 4)
        self.assertEqual(len(training), 8)
        pairs = {(task.start, task.goal) for task in training}
        self.assertEqual(len(pairs), 8)
        self.assertEqual(len({(task.start, task.goal) for task in training[0::2]}), 4)
        self.assertEqual(len({(task.start, task.goal) for task in training[1::2]}), 4)
        self.assertEqual(len({(task.start, task.goal)
                              for task in options.training_tasks("val", 0, 2)}), 4)
        with self.assertRaises(ValueError):
            options.training_tasks("val", 0, 5)
        for task in training:
            path = r.ops[0:4] if task.start[r.chains[0][0]] == 0 else r.ops[4:8]
            self.assertEqual(_apply(env, task.start, path), task.goal)
        held = options.composition_tasks("val", 0, 4)
        self.assertEqual(len(held), 4)
        self.assertEqual(len({(task.start, task.goal) for task in held}), 4)
        self.assertEqual([task.start[r.spare[0]] for task in held], [0, 1, 0, 1])
        for task in held:
            self.assertNotIn((task.start, task.goal), pairs)
            self.assertEqual(task.depth, 8)
            self.assertEqual(_apply(env, task.start, r.ops[0:4] + r.ops[4:8]), task.goal)
            self.assertIsNone(options.plan_with_options(
                _BlindModel(env), task.start, task.goal, (), 3)[0])
        self.assertEqual(options.practice_pairs("val", 0, 12)[0],
                         options.practice_pairs("val", 0, 12)[0])

    def test_options_are_gated_macros_under_a_node_budget(self):
        env, r = options.option_world("val", 3), options.roles("val", 3)
        true = options.true_options("val", 3)
        task = options.composition_tasks("val", 3, 1)[0]
        model = _BlindModel(env)
        self.assertIsNone(options.plan_with_options(model, task.start, task.goal, (), 3)[0])
        path, nodes = options.plan_with_options(model, task.start, task.goal, true, 3)
        self.assertIsNotNone(path)
        self.assertLessEqual(nodes, 3)
        self.assertEqual(_apply(env, task.start, path), task.goal)
        self.assertEqual(path, list(r.ops[0:4] + r.ops[4:8]))
        blocked = options.Option(true[0].ops, true[0].initiation + ((r.spare[0], 1),),
                                 true[0].effect, 0)
        self.assertIsNone(blocked.apply(task.start))
        self.assertIsNone(options.plan_with_options(
            model, task.start, task.goal, (blocked,), 3)[0])
        self.assertTrue(all(0 <= op < options.OPS
                            for fragment in options.random_fragments(true, 1)
                            for op in fragment.ops))
        self.assertEqual(sorted(len(item.ops) for item in options.random_fragments(true, 1)),
                         sorted(len(item.ops) for item in true))


class EvaluationTest(unittest.TestCase):
    def test_evaluate_measures_controls_and_refuses_test(self):
        report = options.evaluate("val", 1, 2, (0,), 3, 256, 2, 2)
        self.assertEqual([row["agent"] for row in report["summary"]], list(options.AGENTS))
        self.assertEqual({row["agent"] for row in report["results"]}, set(options.AGENTS))
        discovery = report["discovery"][0]
        self.assertEqual(discovery["tasks"], 4)
        self.assertEqual(discovery["solved"], 1.0)
        self.assertEqual(discovery["option_library"], 2)
        self.assertEqual((discovery["ungated_library"], discovery["ungated_ops"]), (2, 8))
        self.assertEqual(discovery["replays"], 0)
        self.assertEqual(discovery["practice_steps"], 256)
        self.assertGreater(discovery["discovery_experiences"], 0)
        self.assertGreater(discovery["experience_memory"], 0)
        practice_set = {(item, op) for item, op in options.practice_pairs("val", 0, 256)}
        self.assertGreaterEqual(discovery["experience_memory"], len(practice_set))
        roles = options.roles("val", 0)
        learned = [tuple(item["ops"]) for item in discovery["options"]]
        self.assertEqual(sorted(learned), sorted([roles.ops[0:4], roles.ops[4:8]]))
        self.assertTrue(all([roles.spare[0], 0] in item["initiation"]
                            for item in discovery["options"]))
        rows = {row["agent"]: row for row in report["results"]}
        self.assertEqual((rows["options"]["solved_known"], rows["options"]["solved_unseen"]),
                         (1.0, 0.0))
        self.assertEqual((rows["ungated"]["solved_known"],
                          rows["ungated"]["solved_unseen"]), (1.0, 1.0))
        self.assertEqual((rows["ungated"]["solved"], rows["ungated"]["privileged"]),
                         (1.0, False))
        self.assertGreater(rows["ungated"]["solved_unseen"],
                           rows["options"]["solved_unseen"])
        self.assertEqual(rows["scratch"]["solved"], 0.0)
        self.assertEqual(rows["given"]["solved"], 1.0)
        self.assertTrue(rows["given"]["privileged"])
        self.assertEqual((rows["given"]["supplied_skills"], rows["given"]["supplied_ops"]),
                         (2, 8))
        self.assertEqual((rows["given"]["practice_steps"], rows["given"]["updates"],
                          rows["given"]["experience_memory"], rows["given"]["test_observations"]),
                         (0, 0, 0, 0))
        for name in ("scratch", "options", "random", "u1", "ungated"):
            row = rows[name]
            self.assertEqual((row["practice_steps"], row["replays"], row["test_observations"]),
                             (256, 0, 0))
            self.assertGreater(row["discovery_experiences"], 0)
            self.assertGreater(row["updates"], 0)
            self.assertGreater(row["experience_memory"], 0)
            self.assertGreater(row["nodes"], 0)
            self.assertGreaterEqual(row["cpu_ms"], 0)
            self.assertEqual(row["seed"], 0)
        summary = {row["agent"]: row for row in report["summary"]}
        self.assertEqual(summary["given"]["experienced_steps"], 8.0)
        self.assertGreater(summary["options"]["experienced_steps"], 0)
        self.assertLessEqual(summary["options"]["experienced_steps"], 16.0)
        self.assertEqual(report["supplied"]["skills"], 2)
        with self.assertRaises(ValueError):
            options.evaluate("test", 1, 1, (0,), 3, 256, 2, 2)

    def test_cli_refuses_test_without_writing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.json"
            code = options.main(["--split", "test", "--worlds", "1", "--tasks", "1",
                                 "--seeds", "0", "--experience", "256", "--train-tasks", "2",
                                 "--out", str(output)])
            self.assertEqual(code, 2)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
