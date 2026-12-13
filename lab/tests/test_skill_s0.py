"""Acceptance tests for S0: verified depths, dependency chains, agents and the evaluator."""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import tempfile
import unittest
from collections import deque
from pathlib import Path

from lab import skill_agents, skill_eval, skill_tasks
from lab.skill import OPS, Rule, World, items, practice_items, world

START = (0, 1, 0, 0, 0, 1, 0, 0)
RULES = (Rule(1, 1, 0), Rule(0, 1, 2), Rule(0, 1, 0), Rule(5, 1, 0),
         Rule(6, 1, 7), Rule(6, 1, 7), Rule(6, 1, 7), Rule(2, 1, 4))


def distance(env, start, goal):
    """An independent BFS for depth 8, where exhaustive enumeration is out of reach."""
    seen, queue = {start: 0}, deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            return seen[node]
        for op in range(OPS):
            nxt = env.apply(node, op)
            if nxt not in seen:
                seen[nxt] = seen[node] + 1
                queue.append(nxt)
    return None


def play(env, agent, task):
    item = task.start
    for _ in range(2 * task.depth):
        if item == task.goal:
            return True
        op = agent.act(item, task.goal)
        result = env.apply(item, op)
        agent.observe(item, op, result)
        item = result
    return item == task.goal


def hamming(left, right):
    return sum(a != b for a, b in zip(left, right))


class TaskTest(unittest.TestCase):
    def test_verified_minimal_depth_and_start_outside_practice(self):
        for index in range(2):
            env, practice = world("val", index), practice_items("val", index)
            for depth in (2, 3, 4):
                for task in skill_tasks.tasks("val", index, depth, 2):
                    self.assertEqual(task.depth, depth)
                    self.assertNotIn(task.start, practice)
                    for length in range(depth):
                        for sequence in itertools.product(range(OPS), repeat=length):
                            item = task.start
                            for op in sequence:
                                item = env.apply(item, op)
                            self.assertNotEqual(item, task.goal, (task, sequence))
        for task in skill_tasks.tasks("val", 0, 8, 2):
            self.assertEqual(distance(world("val", 0), task.start, task.goal), 8)

    def test_empty_world_determinism_and_practice(self):
        self.assertEqual(skill_tasks.tasks("val", 0, 255, 4), [])
        self.assertEqual(skill_tasks.tasks("val", 0, 2, 0), [])
        for split in ("train", "val"):
            self.assertEqual(skill_tasks.tasks(split, 0, 4, 5), skill_tasks.tasks(split, 0, 4, 5))
            pairs = skill_tasks.practice(split, 0, 200)
            self.assertEqual(pairs, skill_tasks.practice(split, 0, 200))
            self.assertEqual(len(pairs), len(set(pairs)))
            self.assertTrue(all(item in practice_items(split, 0) for item, _ in pairs))

    def test_chain_length_uses_the_last_change(self):
        env = World(RULES)
        for path, length in (([0, 1], 2), ([0, 1, 7], 3), ([0, 4, 1], 2),
                             ([4, 4, 4], 0), ([0, 2, 3, 1], 2)):
            self.assertEqual(skill_tasks.chain_length(env, START, path), length)

    def test_invalid_arguments_are_rejected(self):
        for call in (lambda: skill_tasks.tasks("nope", 0, 2, 1),
                     lambda: skill_tasks.tasks("val", -1, 2, 1),
                     lambda: skill_tasks.tasks("val", 0, 0, 1),
                     lambda: skill_tasks.tasks("val", 0, 2, -1),
                     lambda: skill_tasks.practice("val", 0, -1)):
            with self.assertRaises(ValueError):
                call()


class AgentTest(unittest.TestCase):
    def test_history_never_predicts_wrongly_and_learns(self):
        for index in range(2):
            env, agent = world("val", index), skill_agents.HistoryAgent(0)
            for item, op in skill_tasks.practice("val", index, 64):
                agent.observe(item, op, env.apply(item, op))
            known = 0
            for item in items():
                for op in range(OPS):
                    predicted = agent.predict(item, op)
                    if predicted is not None:
                        known += 1
                        self.assertEqual(predicted, env.apply(item, op))
            self.assertGreater(known, 0)
            self.assertTrue(all(play(env, agent, task)
                                for task in skill_tasks.tasks("val", index, 4, 2)))

    def test_table_and_greedy_keep_their_contract(self):
        env, agent = world("val", 0), skill_agents.TableAgent(0)
        pair = (items()[5], 3)
        self.assertIsNone(agent.predict(*pair))
        agent.observe(*pair, env.apply(*pair))
        self.assertEqual(agent.predict(*pair), env.apply(*pair))
        self.assertIsNone(agent.predict(items()[6], 3))
        greedy = skill_agents.GreedyAgent(0)
        for item in items():
            for op in range(OPS):
                greedy.observe(item, op, env.apply(item, op))
        for item in items()[::64]:
            for goal in items()[::64]:
                best = min(hamming(env.apply(item, op), goal) for op in range(OPS))
                if best < hamming(item, goal):
                    self.assertEqual(hamming(env.apply(item, greedy.act(item, goal)), goal), best)


class EvaluatorTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_cli_small_run_and_the_normalized_rule(self):
        out = self.directory / "s0.json"
        code = skill_eval.main(["--worlds", "1", "--tasks", "1", "--depths", "2",
                                "--agents", "random,table", "--out", str(out)])
        self.assertEqual(code, 0)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["agents"], ["random", "table", "history"])
        checks = report["task_checks"]["2"]
        self.assertEqual((checks["tasks"], checks["worlds_without_tasks"]), (1, 0))
        self.assertEqual(checks["solved_by"].keys(), {"random", "greedy_true", "fixed_ops"})
        random = next(r["solved"] for r in report["results"] if r["agent"] == "random")
        history = next(r["solved"] for r in report["results"] if r["agent"] == "history")
        for row in report["results"]:
            self.assertTrue(0.0 <= row["solved"] <= 1.0)
            self.assertEqual(row["normalized"],
                             skill_eval.normalized(row["solved"], random, history))
        self.assertEqual(skill_eval.normalized(0.5, 0.2, 0.5), 1.0)
        self.assertAlmostEqual(skill_eval.normalized(0.3, 0.2, 0.6), 0.25)
        self.assertIsNone(skill_eval.normalized(0.9, 0.5, 0.6))

    def test_test_split_and_bad_arguments_are_refused(self):
        with self.assertRaises(ValueError):
            skill_eval.evaluate("test", 1, 1, [2], [0], ["random"])
        out = self.directory / "refused.json"
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            code = skill_eval.main(["--split", "test", "--out", str(out)])
        self.assertEqual(code, 2)
        self.assertFalse(out.exists())
        self.assertIn("test split", stderr.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(skill_eval.main(["--depths", "x", "--out", str(out)]), 2)


if __name__ == "__main__":
    unittest.main()
