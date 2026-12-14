"""S3 composition variant: two independent forced chains on disjoint bits."""

import unittest

from lab import skill_eval
from lab.skill import (BITS, OPS, composition_ops, composition_roles, composition_world,
                       detour_world, items)
from lab.skill_agent import MAX_NODES
from lab.skill_agents import ModelAgent, OneStepAgent, ReuseAgent, ReuseMemoryAgent
from lab.skill_tasks import (COMPOSITION_DEPTHS, COMPOSITION_OPEN_DEPTHS,
                             all_shortest_paths_detour, composition_open_tasks,
                             composition_practice, composition_practice_items, composition_tasks,
                             detour_tasks, shortest_paths)
from lab.skill_thinking import Rules, Thinker, UNLIMITED, evaluate
from lab.skill_thinking import _play as _tick_play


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


class P1cReuseTest(unittest.TestCase):
    """p1c: a routine changes the item; reuse keeps the predicted subtree when it contains it."""

    def test_reuse_keeps_the_plan_at_tree_nodes(self):
        env, task = ThinkingGridTest._detour()
        thinker = Thinker(Rules(env), UNLIMITED, "reuse")
        first = thinker.decide(task.start, task.goal)
        again = thinker.decide(task.start, task.goal)  # the routine undid the first step
        self.assertEqual((again, thinker.reused, thinker.restarts, thinker.mismatches),
                         (first, 1, 0, 1))
        item = env.apply(task.start, first)
        item = env.apply(item, thinker.decide(item, task.goal))
        plan = thinker.plan
        moved = env.apply(item, plan[0])  # the routine moved it one plan step forward
        self.assertEqual((thinker.decide(moved, task.goal), thinker.reused, thinker.restarts),
                         (plan[1], 2, 0))

    def test_no_variant_exceeds_the_per_tick_budget(self):
        env, task = ThinkingGridTest._detour()
        thinker = Thinker(Rules(env), 4, "reuse")
        thinker.decide(task.start, task.goal)
        thinker.search.queue.clear()
        thinker.search.queue.append(task.start)  # one expanded node: the step spends 1
        thinker.search.rerooted = True
        thinker.decide(task.start, task.goal)
        self.assertEqual((thinker.last_nodes, thinker.restarts), (4, 1))
        routine = next(op for op in range(OPS) if env.apply(task.start, op) != task.start)
        draws = [(0.0,)] * 32  # the routine fires every tick
        for mode in ("limit", "resume", "resume_wait", "resume_explore", "oneshot_wait",
                     "oneshot_explore", "reuse"):
            nodes = _tick_play(env, task, Thinker(Rules(env), 4, mode), 1.0, draws, 32, routine)[2]
            self.assertLessEqual(max(nodes), 4, mode)
        full = _tick_play(env, task, Thinker(Rules(env), UNLIMITED, "full"), 1.0, draws, 32, routine)
        self.assertLessEqual(max(full[2]), UNLIMITED)

    def test_a_foreign_state_restarts(self):
        env, task = ThinkingGridTest._detour()
        thinker = Thinker(Rules(env), UNLIMITED, "reuse")
        item = env.apply(task.start, thinker.decide(task.start, task.goal))
        foreign = next(bit for bit in range(BITS) if bit not in {r.target for r in env.rules})
        changed = _flip(item, foreign)
        self.assertIsNone(thinker.decide(changed, task.goal))
        self.assertEqual((thinker.reused, thinker.restarts, thinker.mismatches), (0, 1, 1))
        self.assertEqual(thinker.search.root, changed)

    def test_an_imposed_routine_costs_the_restart_reference_more(self):
        env, task = ThinkingGridTest._detour()
        routine = next(op for op in range(OPS) if env.apply(task.start, op) != task.start)
        draws = [(0.0,)] + [(1.0,)] * 15  # one imposed routine operation, then quiet ticks
        restart, reuse = (_tick_play(env, task, Thinker(Rules(env), 4, mode), 1.0, draws, 16, routine)
                          for mode in ("resume_wait", "reuse"))
        self.assertEqual((restart[0], reuse[0], restart[5], reuse[5]), (True, True, 1, 1))
        self.assertGreater(restart[4], 0)
        self.assertEqual(reuse[4], 0)
        self.assertLessEqual(reuse[1], restart[1])
        self.assertLess(sum(reuse[2]), sum(restart[2]))

    def test_routine_event_is_reported_per_variant(self):
        worlds = next(w for w in range(30) if detour_tasks("val", w, 8, 1)) + 1
        report = evaluate("val", worlds, 1, (0,), 12, (0.75,), knowledge=("ideal",),
                          event="routine", variants=("resume_wait", "reuse"), budgets=(4,))
        self.assertEqual((report["event"], report["knowledge"]), ("routine", ["ideal"]))
        rows = {row["variant"]: row for row in report["summary"]}
        self.assertTrue(0.0 <= rows["reuse"]["reuse_share"] <= 1.0)
        self.assertEqual(rows["resume_wait"]["reuse_share"], 0.0)


def _exact(agent, env):
    """Give ``agent`` every ``(item, op) -> result`` pair, so its model is exact."""
    for item in items():
        for op in range(OPS):
            agent.observe(item, op, env.apply(item, op))
    return agent


def _play(agent, env, task):
    """Frozen play up to twice the depth; return actions, expanded nodes and solved."""
    item, actions, nodes = task.start, [], 0
    for _ in range(2 * task.depth):
        if item == task.goal:
            break
        op = agent.act(item, task.goal)
        actions.append(op)
        nodes += agent.nodes
        item = env.apply(item, op)
    return actions, nodes, item == task.goal


def _first_task(depth):
    index = next(i for i in range(10) if composition_tasks("val", i, depth, 1))
    return composition_world("val", index), composition_tasks("val", index, depth, 1)[0]


class PlanReuseTest(unittest.TestCase):
    def test_reuse_repeats_correct_actions_with_fewer_nodes(self):
        env, task = _first_task(4)
        actions, nodes, hit = _play(_exact(ModelAgent(0), env), env, task)
        reused, reused_nodes, reused_hit = _play(_exact(ReuseAgent(0), env), env, task)
        self.assertTrue(hit and reused_hit)
        self.assertEqual(reused, actions)
        self.assertGreater(nodes, 0)
        self.assertLess(reused_nodes, nodes)

    def test_a_model_update_drops_the_active_plan(self):
        env, task = _first_task(4)
        agent = _exact(ReuseAgent(0), env)
        op = agent.act(task.start, task.goal)
        self.assertTrue(agent._plan)
        agent.observe(task.start, op, env.apply(task.start, op))
        self.assertEqual(agent._plan, [])

    def test_changed_knowledge_about_the_next_step_replans(self):
        class Tabled(ReuseAgent):
            def __init__(self):
                super().__init__(0)
                self.rules = {}

            def predict(self, item, op):
                return self.rules.get((item, op))

            def observe(self, item, op, result):
                self.rules[item, op] = result
                super().observe(item, op, result)

        start = (0,) * BITS
        middle, goal = (1,) + start[1:], (1, 1) + start[2:]
        agent = Tabled()
        agent.observe(start, 0, middle)
        agent.observe(middle, 1, goal)
        self.assertEqual(agent.act(start, goal), 0)
        agent.observe(middle, 1, start)  # the planned second step no longer works
        agent.observe(middle, 2, goal)
        self.assertEqual(agent.act(middle, goal), 2)

    def test_a_wrong_prediction_replans(self):
        class Spy(ReuseAgent):
            def __init__(self):
                super().__init__(0)
                self.plans = 0

            def plan(self, item, goal):
                self.plans += 1
                return super().plan(item, goal)

        env, task = _first_task(4)
        agent = _exact(Spy(), env)
        agent.act(task.start, task.goal)
        self.assertEqual(agent.plans, 1)
        expected, stale_next = agent._expected, agent._plan[0]
        self.assertEqual(agent.act(expected, task.goal), stale_next)
        self.assertEqual(agent.plans, 1)
        wrong = next(expected[:bit] + (1 - expected[bit],) + expected[bit + 1:]
                     for bit in range(BITS)
                     if expected[:bit] + (1 - expected[bit],) + expected[bit + 1:] != task.goal)
        agent.act(wrong, task.goal)
        self.assertEqual(agent.plans, 2)

    def test_plan_memory_caches_suffixes_and_clears_on_observe(self):
        env, task = _first_task(4)
        agent = _exact(ReuseMemoryAgent(0), env)
        actions, _, hit = _play(agent, env, task)
        self.assertTrue(hit)
        state = task.start
        for op in actions[:-1]:
            state = env.apply(state, op)
            self.assertIn((state, task.goal), agent.plan_memory)
        agent.reset_plan()
        agent.nodes = 0
        suffix = list(agent.plan_memory[(state, task.goal)])
        self.assertEqual((agent.plan(state, task.goal), agent.nodes), (suffix, 0))
        agent.observe(items()[0], 0, items()[0])
        self.assertEqual(agent.plan_memory, {})

    def test_defaults_are_unchanged(self):
        default = ModelAgent(0)
        self.assertEqual((default.budget, default.reuse, default.plan_memory),
                         (MAX_NODES, False, None))
        self.assertTrue(ReuseAgent(0).reuse)
        self.assertEqual(ReuseMemoryAgent(0).plan_memory, {})


if __name__ == "__main__":
    unittest.main()
