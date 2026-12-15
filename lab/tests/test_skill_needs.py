"""N1 needs: same stream and model, state-dependent costs, plan versus greedy."""

import json
import tempfile
import unittest
from collections import deque
from pathlib import Path

from lab import skill_needs
from lab.skill import OPS, items, world
from lab.skill_model import FeatureModelAgent


def _old_refill_plan(predict, item, bit):
    paths = {(item, item[bit] == 0): []}
    queue, expanded = deque(paths), 0
    while queue and expanded < skill_needs.PLAN_NODES:
        node, left = queue.popleft()
        expanded += 1
        for op in range(OPS):
            nxt = predict(node, op)
            if nxt is None:
                continue
            state = (nxt, left or nxt[bit] == 0)
            if state not in paths:
                paths[state] = paths[(node, left)] + [op]
                if state[1] and nxt[bit] == 1:
                    return paths[state], expanded
                queue.append(state)
    return None, expanded


class TaskTest(unittest.TestCase):
    def test_bits_are_refillable_and_the_cost_depends_on_the_state(self):
        for index in range(4):
            env, task = world("val", index), skill_needs.needs_task("val", index)
            self.assertEqual(len(set(task.bits)), 2)
            component = [task.start]
            seen = {task.start}
            for node in component:
                for op in range(OPS):
                    nxt = env.apply(node, op)
                    if nxt not in seen:
                        seen.add(nxt)
                        component.append(nxt)
            lengths = []
            for state in component:
                for bit in task.bits:
                    path, _ = skill_needs.refill_plan(env.apply, state, bit)
                    self.assertIsNotNone(path)
                    lengths.append(len(path))
            self.assertGreater(len(set(lengths)), 1)
        for call in (lambda: skill_needs.needs_task("nope", 0),
                     lambda: skill_needs.needs_task("test", 0),
                     lambda: skill_needs.needs_task("val", -1)):
            with self.assertRaises(ValueError):
                call()

    def test_default_limit_is_identical_and_limited_cache_resumes(self):
        for index in range(3):
            env, task = world("val", index), skill_needs.needs_task("val", index)
            states = [task.start, *[env.apply(task.start, op) for op in range(OPS)]]
            default = skill_needs.PlanCache(env.apply, task.bits)
            chunked = skill_needs.PlanCache(env.apply, task.bits)
            for state in states:
                for position in range(2):
                    bit = task.bits[position]
                    found, expanded = skill_needs.refill_plan(env.apply, state, bit)
                    self.assertEqual((found, expanded),
                                     _old_refill_plan(env.apply, state, bit))
                    self.assertEqual(skill_needs.refill_plan(env.apply, state, bit,
                                                             limit=0), (None, 0))
                    self.assertEqual(default.path(state, position), found)
                    key = (bit, state)
                    steps = 0
                    while key not in chunked.cache and steps <= skill_needs.PLAN_NODES:
                        chunked.path(state, position, limit=5)
                        steps += 1
                    self.assertIn(key, chunked.cache)
                    self.assertEqual(chunked.cache[key], default.path(state, position))
                    self.assertNotIn(key, chunked.pending)
            self.assertGreater(chunked.verify_nodes, 0)
            self.assertEqual(chunked.nodes, default.nodes + chunked.verify_nodes)
            self.assertEqual(chunked.cache, default.cache)
            self.assertEqual(chunked.pending, {})

    def test_budgeted_cache_resumes_identical_plans_over_many_ticks(self):
        budgets = (1, 2, 4, 16)
        for index in range(3):
            env, task = world("val", index), skill_needs.needs_task("val", index)
            states = [task.start, *[env.apply(task.start, op) for op in range(OPS)]]
            for budget in budgets:
                cache, expected_nodes, seen = skill_needs.PlanCache(env.apply, task.bits), 0, set()
                for state in states:
                    for position in range(2):
                        key = (task.bits[position], state)
                        if key in seen:
                            continue
                        seen.add(key)
                        expected, expanded = skill_needs.refill_plan(env.apply, state,
                                                                     key[0])
                        expected_nodes += expanded
                        ticks = 0
                        while key not in cache.cache:
                            ticks += 1
                            self.assertLessEqual(ticks, skill_needs.PLAN_NODES + 1)
                            before = cache.nodes
                            got = cache.path(state, position, limit=budget)
                            self.assertLessEqual(cache.nodes - before, budget)
                            if key in cache.cache:
                                self.assertEqual(got, expected)
                                self.assertEqual(cache.cache[key], expected)
                            else:
                                self.assertIsNone(got)
                                self.assertIn(key, cache.pending)
                        self.assertNotIn(key, cache.pending)
                        if expanded > budget:
                            self.assertGreater(ticks, 1)
                self.assertEqual(cache.nodes, expected_nodes + cache.verify_nodes)
                self.assertEqual(cache.pending, {})

    def test_every_budget_resumes_one_deferred_plan_over_multiple_ticks(self):
        budgets, steps = (1, 2, 4, 16), 40
        chain = [tuple([0] + [(index >> bit) & 1 for bit in range(7)])
                 for index in range(steps)]
        goal = (1,) * 8
        transitions = {item: (chain[index + 1] if index + 1 < steps else goal)
                       for index, item in enumerate(chain)}

        def predict(item, op):
            return transitions[item] if op == 0 and item in transitions else None

        expected, expanded = skill_needs.refill_plan(predict, chain[0], 0)
        self.assertEqual((expected, expanded), ([0] * steps, steps))
        for budget in budgets:
            cache, key, ticks = skill_needs.PlanCache(predict, (0, 1)), (0, chain[0]), 0
            while key not in cache.cache:
                ticks += 1
                before = cache.nodes
                got = cache.path(chain[0], 0, limit=budget)
                self.assertLessEqual(cache.nodes - before, budget)
                if key in cache.cache:
                    self.assertEqual(got, expected)
                else:
                    self.assertIsNone(got)
                    self.assertIn(key, cache.pending)
            self.assertGreater(ticks, 1)
            self.assertEqual(cache.cache[key], expected)
            self.assertEqual(cache.nodes, expanded + cache.verify_nodes)
            self.assertEqual(cache.pending, {})

    def test_knowledge_change_during_deferral_invalidates_the_partial_search(self):
        start = (0,) * 8
        middle, other, goal = (0, 1) + (0,) * 6, (0, 0, 1) + (0,) * 5, (1,) * 8
        old_table = {(start, 0): middle, (middle, 0): other, (other, 0): goal}
        new_table = {**old_table, (start, 1): goal}
        current = [old_table]

        def predict(item, op):
            return current[0].get((item, op))

        cache, key = skill_needs.PlanCache(predict, (0, 1)), (0, start)
        self.assertIsNone(cache.path(start, 0, limit=1))
        self.assertIn(key, cache.pending)
        stale_nodes = cache.nodes
        self.assertEqual(stale_nodes, 1)
        old, _ = skill_needs.refill_plan(predict, start, 0)
        self.assertEqual(old, [0, 0, 0])
        current[0] = new_table
        new, _ = skill_needs.refill_plan(predict, start, 0)
        self.assertEqual(new, [1])
        for _ in range(skill_needs.PLAN_NODES + 2):
            before = cache.nodes
            result = cache.path(start, 0, limit=1)
            self.assertLessEqual(cache.nodes - before, 1)
            self.assertLessEqual(cache.last_verify_nodes, 1)
            if key in cache.cache:
                self.assertEqual(result, new)
                break
        self.assertGreaterEqual(cache.verify_nodes, 2)
        self.assertEqual(cache.cache[key], new)
        self.assertNotEqual(cache.cache[key], old)
        self.assertNotIn(key, cache.pending)
        self.assertGreater(cache.nodes, stale_nodes + 1)

    def test_deferred_search_verification_shares_the_tick_budget(self):
        states = [tuple([0] + [(index >> bit) & 1 for bit in range(7)])
                  for index in range(10)]
        start, goal = states[0], (1,) * 8
        old_table = {(state, 0): (states[index + 1] if index + 1 < len(states) else goal)
                     for index, state in enumerate(states)}
        new_table = {**old_table, (start, 1): goal}
        current = [old_table]

        def predict(item, op):
            return current[0].get((item, op))

        cache, key = skill_needs.PlanCache(predict, (0, 1)), (0, start)
        before = cache.nodes
        self.assertIsNone(cache.path(start, 0, limit=2))
        self.assertLessEqual(cache.nodes - before, 2)
        self.assertIn(key, cache.pending)
        current[0] = new_table
        found = None
        for _ in range(64):
            before = cache.nodes
            found = cache.path(start, 0, limit=2)
            self.assertLessEqual(cache.nodes - before, 2)
            self.assertLessEqual(cache.last_verify_nodes, 2)
            if key in cache.cache:
                break
        self.assertEqual(found, [1])
        self.assertGreaterEqual(cache.verify_nodes, 2)
        self.assertEqual(cache.cache[key], [1])
        self.assertNotIn(key, cache.pending)

    def test_a_refill_path_returns_the_bit_and_can_refill_the_other_incidentally(self):
        found = False
        for index in range(12):
            env, task = world("val", index), skill_needs.needs_task("val", index)
            cache = skill_needs.PlanCache(env.apply, task.bits)
            for state in [task.start, *[env.apply(task.start, op) for op in range(OPS)]]:
                for target in (0, 1):
                    path = cache.path(state, target)
                    trace = [state]
                    for op in path:
                        trace.append(env.apply(trace[-1], op))
                    self.assertEqual(trace[-1][task.bits[target]], 1)
                    if state[task.bits[target]] == 1:
                        self.assertIn(0, [node[task.bits[target]] for node in trace])
                    other = 1 - target
                    mini = skill_needs.NeedsTask(state, (task.bits[target], task.bits[other]))
                    mini_cache = skill_needs.PlanCache(env.apply, mini.bits)
                    if state[task.bits[other]] == 0 and trace[1][task.bits[other]] == 1:
                        self.assertEqual(skill_needs.run(env, mini, mini_cache, "fixed", 0, 1)["turn"], 0)
                        found = True
                    if state[task.bits[target]] == 0 and trace[1][task.bits[target]] == 1:
                        self.assertEqual(skill_needs.run(env, mini, mini_cache, "fixed", 0, 1)["turn"], 1)
        self.assertTrue(found)


class SelectionTest(unittest.TestCase):
    def test_plan_choice_differs_from_greedy_and_falls_back_to_the_level(self):
        levels, lengths = [1, 3], [2, 6]
        self.assertEqual(skill_needs.select_need("greedy", levels, lengths, None), 0)
        self.assertEqual(skill_needs.select_need("plan", levels, lengths, None), 1)
        self.assertEqual(skill_needs.select_need("plan", [1, 3], [None, 2], None), 0)
        self.assertEqual(skill_needs.select_need("plan", [3, 1], [2, None], None), 1)

    def test_a_wrong_model_changes_the_plan_choice(self):
        found = False
        for index in range(12):
            env, task = world("val", index), skill_needs.needs_task("val", index)
            true, wrong = (skill_needs.PlanCache(env.apply, task.bits),
                           skill_needs.PlanCache(lambda item, op: item, task.bits))
            for state in [task.start, *[env.apply(task.start, op) for op in range(OPS)]]:
                def lengths(cache):
                    return [None if cache.path(state, i) is None else len(cache.path(state, i))
                            for i in range(2)]
                if (skill_needs.select_need("plan", [4, 4], lengths(true), None)
                        != skill_needs.select_need("plan", [4, 4], lengths(wrong), None)):
                    found = True
        self.assertTrue(found)

    def test_the_policy_sees_neither_rules_nor_world(self):
        import inspect
        self.assertEqual(list(inspect.signature(skill_needs.select_need).parameters),
                         ["strategy", "levels", "lengths", "rng", "turn"])
        self.assertEqual(list(inspect.signature(skill_needs.PlanCache.__init__).parameters),
                         ["self", "predict", "bits"])
        model, item = FeatureModelAgent(0), items()[3]
        self.assertIsNone(model.predict(item, 0))
        fake = tuple(1 - value for value in item)
        model.observe(item, 0, fake)
        self.assertEqual(model.predict(item, 0), fake)


class EvaluateTest(unittest.TestCase):
    def test_stream_model_and_plan_oracle_match(self):
        report = skill_needs.evaluate("val", 2, seeds=(0, 1), practice_pairs=96, ticks=8)
        for world in range(2):
            rows = [row for row in report["results"] if row["world"] == world]
            self.assertEqual(len({row["stream_sha"] for row in rows}), 1)
            self.assertEqual(len({row["model_sha"] for row in rows
                                  if row["strategy"] != "oracle"}), 1)
            by_name = {row["strategy"]: row for row in rows}
            self.assertEqual([by_name["plan"][key] for key in ("alive", "failures", "refills")],
                             [by_name["oracle"][key] for key in ("alive", "failures", "refills")])
        self.assertTrue({"oracle", "best_learned", "random", "best_minus_random",
                         "oracle_below_one", "all_learned_above_random",
                         "inconclusive"} <= set(report["calibration"]))
        gap = report["calibration"]
        self.assertAlmostEqual(gap["best_minus_random"],
                               gap["best_learned"] - gap["random"])
        with self.assertRaises(ValueError):
            skill_needs.evaluate("test", 1, seeds=(0,), ticks=4)

    def test_cli_writes_the_report_and_refuses_test(self):
        with tempfile.TemporaryDirectory() as directory:
            output, refused = Path(directory) / "run.json", Path(directory) / "no.json"
            self.assertEqual(skill_needs.main(["--worlds", "1", "--seeds", "0", "--practice", "16",
                                               "--ticks", "6", "--out", str(output)]), 0)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["ticks"], 6)
            self.assertEqual(skill_needs.main(["--split", "test", "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())


if __name__ == "__main__":
    unittest.main()
