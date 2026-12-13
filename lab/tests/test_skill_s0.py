"""Acceptance tests for S0: verified depths, dependency chains, agents and the evaluator."""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import platform
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest import mock

from lab import skill_agents, skill_eval, skill_tasks
from lab.skill import BITS, OPS, Rule, World, items, practice_items, world
from lab.skill_agent import MAX_NODES, PlanningAgent

START = (0, 1, 0, 0, 0, 1, 0, 0)
RULES = (Rule(1, 1, 0), Rule(0, 1, 2), Rule(0, 1, 0), Rule(5, 1, 0),
         Rule(6, 1, 7), Rule(6, 1, 7), Rule(6, 1, 7), Rule(2, 1, 4))

# Two equal-length shortest paths with different dependency chains: op 1 fires only after op 0
# changed its condition bit, so using op 2 instead gives a shorter chain.
TWISTED = (Rule(5, 0, 1), Rule(1, 1, 0), Rule(5, 0, 0), Rule(0, 1, 2), Rule(2, 1, 3),
           Rule(7, 2, 4), Rule(7, 2, 5), Rule(7, 2, 6))
TWISTED_START = (0,) * BITS
TWISTED_GOAL = (1, 1, 1, 1, 0, 0, 0, 0)


class _TablePlanner(PlanningAgent):
    def __init__(self, table=None):
        super().__init__(0)
        self.table, self.calls = table or {}, 0

    def predict(self, item, op):
        self.calls += 1
        return self.table.get((item, op))


class _EndlessPlanner(PlanningAgent):
    def __init__(self):
        super().__init__(0)
        self.calls = 0

    def predict(self, item, op):
        self.calls += 1
        return (item[0] + 1,) if op == 0 else None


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

    def test_task_and_practice_sets_are_prefixes(self):
        for split in ("train", "val"):
            for depth in (2, 4):
                small = skill_tasks.tasks(split, 0, depth, 6)
                large = skill_tasks.tasks(split, 0, depth, 40)
                self.assertEqual(large[:len(small)], small)
            small = skill_tasks.practice(split, 0, 5)
            large = skill_tasks.practice(split, 0, 40)
            self.assertEqual(large[:len(small)], small)
            self.assertEqual({op for _, op in skill_tasks.practice(split, 0, OPS)},
                             set(range(OPS)))
            counts = {op: 0 for op in range(OPS)}
            for _, op in skill_tasks.practice(split, 0, 21):
                counts[op] += 1
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        generated = skill_tasks.tasks("val", 0, 2, 8)
        self.assertEqual(len({task.start for task in generated}), 8)

    def test_shortest_path_chain_bounds_and_goal_state(self):
        env = World(TWISTED)
        self.assertEqual(skill_tasks.shortest_path(env, TWISTED_START, TWISTED_START), [])
        self.assertEqual(len(skill_tasks.shortest_paths(env, TWISTED_START, TWISTED_GOAL)), 5)
        self.assertEqual(skill_tasks.chain_bounds(env, TWISTED_START, TWISTED_GOAL), (3, 4))
        unreachable = tuple(1 if bit == 7 else 0 for bit in range(BITS))
        self.assertEqual(skill_tasks.shortest_paths(env, TWISTED_START, unreachable), [])
        self.assertIsNone(skill_tasks.chain_bounds(env, TWISTED_START, unreachable))

    def test_chain_bounds_match_path_enumeration(self):
        for index in range(2):
            env = world("val", index)
            for depth in (2, 3, 4):
                for task in skill_tasks.tasks("val", index, depth, 3):
                    paths = skill_tasks.shortest_paths(env, task.start, task.goal)
                    lengths = [skill_tasks.chain_length(env, task.start, path) for path in paths]
                    self.assertEqual(skill_tasks.chain_bounds(env, task.start, task.goal),
                                     (min(lengths), max(lengths)))

    def test_chain_bounds_on_depth_eight_without_path_enumeration(self):
        env = world("val", 0)
        tasks = skill_tasks.tasks("val", 0, 8, 2)
        with mock.patch.object(skill_tasks, "shortest_paths",
                               side_effect=AssertionError("paths enumerated")):
            bounds = [skill_tasks.chain_bounds(env, task.start, task.goal) for task in tasks]
        self.assertEqual(bounds, [(2, 2), (2, 2)])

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


class RuleTest(unittest.TestCase):
    def test_apply_flips_one_bit_only_when_the_condition_matches(self):
        rule = Rule(2, 1, 5)
        matching = (0, 0, 1, 0, 0, 0, 0, 0)
        flipped = rule.apply(matching)
        self.assertEqual(flipped, (0, 0, 1, 0, 0, 1, 0, 0))
        self.assertEqual(flipped[rule.condition], matching[rule.condition])
        self.assertEqual(rule.apply(flipped), matching)
        self.assertEqual(rule.apply((0,) * BITS), (0,) * BITS)
        for split in ("train", "val"):
            for index in range(3):
                rules = world(split, index).rules
                self.assertEqual(sorted(rule.target for rule in rules), list(range(BITS)))
                self.assertTrue(all(rule.condition != rule.target for rule in rules))


class PlannerTest(unittest.TestCase):
    def test_goal_state_needs_no_plan_and_no_prediction(self):
        agent, state = _TablePlanner(), items()[3]
        self.assertEqual(agent.plan(state, state), [])
        self.assertEqual(agent.act(state, state), 0)
        self.assertEqual(agent.calls, 0)

    def test_shortest_path_and_the_node_budget(self):
        table = {((0,), 0): (1,), ((0,), 1): (2,), ((1,), 0): (3,), ((2,), 0): (3,)}
        agent = _TablePlanner(table)
        self.assertEqual(agent.plan((0,), (3,)), [0, 0])
        self.assertEqual(MAX_NODES, 2 ** BITS)
        endless = _EndlessPlanner()
        self.assertIsNone(endless.plan((0,), (1 << 20,)))
        self.assertEqual(endless.calls, MAX_NODES * OPS)


class AgentTest(unittest.TestCase):
    def test_history_never_predicts_wrongly_after_partial_practice(self):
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

    def test_history_uses_family_elimination_and_largest_uncertainty(self):
        env, agent = world("val", 1), skill_agents.HistoryAgent(0)
        item = next(candidate for candidate in items() if env.apply(candidate, 0) != candidate)
        result = env.apply(item, 0)
        target = next(bit for bit in range(BITS) if item[bit] != result[bit])
        agent.observe(item, 0, result)
        for op in range(1, OPS):
            self.assertTrue(all(rule[2] != target for rule in agent._rules[op]))
        for rules in agent._rules.values():
            self.assertTrue(all(rule[0] != rule[2] for rule in rules))
        untried = [op for op in range(OPS) if (item, op) not in agent.tried]
        self.assertIsNone(agent.plan(item, tuple(1 - bit for bit in item)))
        chosen = agent.act(item, tuple(1 - bit for bit in item))
        self.assertIn(chosen, untried)
        self.assertEqual(len(agent._rules[chosen]),
                         max(len(agent._rules[op]) for op in untried))

    def test_history_with_full_practice_predicts_every_pair(self):
        env, agent = world("val", 2), skill_agents.HistoryAgent(0)
        for item, op in skill_tasks.practice("val", 2, (1 << (BITS - 1)) * OPS):
            agent.observe(item, op, env.apply(item, op))
        for item in items():
            for op in range(OPS):
                self.assertEqual(agent.predict(item, op), env.apply(item, op))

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
        self.assertEqual(checks["solved_by"].keys(),
                         {"random_walk_control", "greedy_true", "fixed_ops"})
        random = next(r["solved"] for r in report["results"] if r["agent"] == "random")
        history = next(r["solved"] for r in report["results"] if r["agent"] == "history")
        for row in report["results"]:
            self.assertTrue(0.0 <= row["solved"] <= 1.0)
            self.assertEqual(row["normalized"],
                             skill_eval.normalized(row["solved"], random, history))
            self.assertEqual(row["planner"], row["agent"] != "random")
            if row["planner"]:
                self.assertGreaterEqual(row["nodes"], 0.0)
            else:
                self.assertIsNone(row["nodes"])
        self.assertEqual(skill_eval.normalized(0.5, 0.2, 0.5), 1.0)
        self.assertAlmostEqual(skill_eval.normalized(0.3, 0.2, 0.6), 0.25)
        self.assertIsNone(skill_eval.normalized(0.9, 0.5, 0.6))

    def test_known_result_manifest_seeds_and_costs(self):
        out = self.directory / "known.json"
        code = skill_eval.main(["--worlds", "1", "--tasks", "3", "--depths", "2",
                                "--practice", "1024", "--agents", "history",
                                "--seeds", "0,1", "--commit", "abc", "--dirty", "no",
                                "--image", "img", "--out", str(out)])
        self.assertEqual(code, 0)
        report = json.loads(out.read_text(encoding="utf-8"))
        rows = [row for row in report["results"] if row["agent"] == "history"]
        self.assertEqual([row["seed"] for row in rows], [0, 1])
        self.assertTrue(all(row["solved"] == 1.0 for row in rows))
        self.assertTrue(all(row["cpu_us_per_act"] >= 0.0 and row["cpu_us_per_observe"] >= 0.0
                            for row in rows))
        self.assertEqual(report["manifest"], {"commit": "abc", "dirty": "no", "image": "img",
                                              "python": platform.python_version()})
        self.assertGreaterEqual(report["peak_rss_kib"], 0)
        medians = [row for row in report["summary"] if row["agent"] == "history"]
        self.assertTrue(medians and all(row["solved_median"] == 1.0 for row in medians))
        self.assertEqual(report["cells_beaten"], [])

    def test_summary_median_and_reference_flag(self):
        rows = [
            {"depth": 2, "practice": 0, "seed": 0, "agent": "random", "solved": 0.8},
            {"depth": 2, "practice": 0, "seed": 1, "agent": "random", "solved": 0.9},
            {"depth": 2, "practice": 0, "seed": 0, "agent": "history", "solved": 0.5},
            {"depth": 2, "practice": 0, "seed": 1, "agent": "history", "solved": 0.7},
            {"depth": 2, "practice": 0, "seed": 0, "agent": "table", "solved": 0.9},
            {"depth": 2, "practice": 0, "seed": 1, "agent": "table", "solved": 0.9},
        ]
        summary, beaten = skill_eval.summarize(rows)
        by_agent = {row["agent"]: row for row in summary}
        self.assertEqual(by_agent["table"]["solved_median"], 0.9)
        self.assertTrue(by_agent["table"]["beats_reference"])
        self.assertFalse(by_agent["history"]["beats_reference"])
        self.assertFalse(by_agent["random"]["beats_reference"])
        self.assertFalse(by_agent["history"]["ceiling"])
        self.assertEqual(beaten, [{"depth": 2, "practice": 0}])

    def test_peak_rss_is_sampled_after_the_task_checks(self):
        calls = []

        def checks(*args):
            calls.append("checks")
            return {"2": {}}

        def peak():
            calls.append("peak")
            return 123

        with mock.patch.object(skill_eval, "_task_checks", checks), \
                mock.patch.object(skill_eval, "_peak_rss_kib", peak):
            report = skill_eval.evaluate("val", 1, 0, [2], [0], ["random"])
        self.assertEqual(calls, ["checks", "peak"])
        self.assertEqual(report["peak_rss_kib"], 123)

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
