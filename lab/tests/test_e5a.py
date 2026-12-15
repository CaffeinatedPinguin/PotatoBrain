"""Acceptance tests for E5a: environment, identifiability, controls and causal checks."""
from __future__ import annotations
import unittest
from dataclasses import replace
from lab import e5a_agents, e5a_eval, grid
from lab.e5a import (
    E5a, MANIPULATE, NEED_ACTIVE, NEED_PROPERTY, OBJECT_BASE, OBSERVATION_SIZE,
    REACTION, _approach, optimal_plan,
)
def run_plan(episode, actions):
    session, last = episode.begin(), (0, False)
    while session.forced:
        session.step(0)
    for action in actions:
        last = session.step(action)
    return last
class ReplayAgent:
    def __init__(self, episode):
        self.actions = tuple(episode.prologue) + optimal_plan(episode)
        self.i = 0
    def reset(self): self.i = 0
    def act(self, observation):
        action = self.actions[self.i] if self.i < len(self.actions) else 0
        self.i += 1
        return action
    def observe(self, reward, done): pass
    def memory_size(self): return 0
class WrappedPrivileged(e5a_agents.PrivilegedPlannerAgent):
    def __init__(self, forced_action):
        super().__init__()
        self.forced_action, self.inner = forced_action, e5a_agents.PrivilegedPlannerAgent()
    def set_episode(self, episode): self.inner.set_episode(episode)
    def reset(self): self.inner.reset()
    def act(self, observation):
        return self.forced_action if not observation[NEED_ACTIVE] else self.inner.act(observation)
    def memory_size(self): return self.inner.memory_size()
def delivered_reactions(episode):
    session, seen = episode.begin(), {}
    while session.forced:
        o = session.observation()
        if o[REACTION]:
            seen[o[grid.VIEW_INDEX[(1, 0)]] - OBJECT_BASE] = o[REACTION] - 1
        session.step(0)
    return seen
class EnvironmentTest(unittest.TestCase):
    def test_deterministic_prologue_reward_and_free_history_source(self):
        for family in ("maze", "open"):
            env = E5a(9, family)
            for index in range(2):
                episode = env.episode("val", index)
                self.assertEqual(episode, env.episode("val", index))
                self.assertEqual(len(optimal_plan(episode)), episode.optimal)
                session, seen = episode.begin(), {}
                while session.forced:
                    o = session.observation()
                    self.assertEqual((len(o), o[NEED_ACTIVE]), (OBSERVATION_SIZE, 0))
                    if o[REACTION]:
                        seen[o[grid.VIEW_INDEX[(1, 0)]] - OBJECT_BASE] = o[REACTION] - 1
                    self.assertEqual(session.step(0), (0, False))
                self.assertEqual((seen, set(seen)),
                                 ({a: episode.reactions[a] for a in seen}, {x.appearance for x in episode.objects}))
                o = session.observation()
                self.assertEqual((o[NEED_ACTIVE], o[NEED_PROPERTY]), (1, episode.need_property))
                self.assertTrue(all(code < OBJECT_BASE for code in o[: grid.VIEW_SIZE]))
                plan = optimal_plan(episode)
                for action in plan[:-1]:
                    self.assertEqual(session.step(action), (0, False))
                self.assertEqual(session.step(plan[-1]), (1, True))
                with self.assertRaises(RuntimeError):
                    session.step(0)
        delivered, free = E5a(9).episode("val", 0), E5a(9, delivered=False).episode("val", 0)
        self.assertEqual(replace(free, delivered=True), delivered)
        self.assertTrue(delivered.begin().forced and not free.begin().forced)
        session = free.begin()
        while not session.observation()[NEED_ACTIVE]:
            self.assertEqual(session.step(0)[0], 0)
        self.assertEqual(session.observation()[NEED_PROPERTY], delivered.need_property)
    def test_wrong_property_validation_and_split_seeds(self):
        episode = E5a(9).episode("val", 0)
        wrong = next(x for x in episode.objects if x.prop != episode.need_property)
        session = episode.begin()
        while session.forced:
            session.step(0)
        self.assertEqual(session.step(MANIPULATE), (0, False))
        found = _approach(episode.walls, episode.size, episode.query_pos, episode.query_heading, wrong.cell)
        for action in found[0]:
            self.assertEqual(session.step(action), (0, False))
        self.assertEqual((session.step(MANIPULATE), session.observation()[REACTION]),
                         ((0, False), episode.reactions[wrong.appearance] + 1))
        for size in (3, 4, 6, -5):
            with self.assertRaises(ValueError):
                E5a(size)
        with self.assertRaises(ValueError):
            E5a(9).episode("foo", 0)
        try:
            session.step(9)
        except ValueError as error:
            self.assertEqual(str(error), "unknown action: 9")
        else:
            raise AssertionError("invalid action accepted")
        seeds = {s: {E5a(9).episode(s, i).seed for i in range(10)} for s in ("train", "val", "test")}
        self.assertFalse(seeds["train"] & seeds["val"] or (seeds["train"] | seeds["val"]) & seeds["test"])
class IdentifiabilityTest(unittest.TestCase):
    def test_property_worlds_match_before_contact_and_differ_after(self):
        good = E5a(9).episode("val", 0)
        props = [next(x.prop for x in good.objects if x.appearance == a) for a in range(2)]
        other = E5a(9).episode("val", 0, props=(props[1], props[0]))
        first, second, met = good.begin(), other.begin(), False
        while first.forced:
            if not met:
                self.assertEqual(first.observation(), second.observation())
            self.assertEqual(first.step(0), second.step(0))
            met |= first.observation()[REACTION] != second.observation()[REACTION]
        self.assertTrue(met and len(good.prologue) == len(other.prologue))
    def test_mirror_colour_and_order_symmetry_keep_the_dependence(self):
        env, episode = E5a(9), E5a(9).episode("val", 0)
        plan = optimal_plan(episode)
        self.assertEqual(run_plan(episode, plan), (1, True))
        mirror = lambda c: (c[0], episode.size - 1 - c[1])
        swap = {0: 0, 1: 2, 2: 1, 3: 3}
        mirrored = replace(episode, walls=frozenset(mirror(c) for c in episode.walls),
                           start=mirror(episode.start), heading=(-episode.heading) % 4,
                           objects=tuple(replace(x, cell=mirror(x.cell)) for x in episode.objects),
                           prologue=tuple(swap[a] for a in episode.prologue),
                           query_pos=mirror(episode.query_pos), query_heading=(-episode.query_heading) % 4)
        self.assertEqual(run_plan(mirrored, tuple(swap[a] for a in plan)), (1, True))
        colours = replace(episode, objects=tuple(replace(x, appearance=1 - x.appearance) for x in episode.objects),
                          reactions=(episode.reactions[1], episode.reactions[0]))
        self.assertEqual((set(delivered_reactions(episode).values()), run_plan(colours, plan)),
                         (set(delivered_reactions(colours).values()), (1, True)))
        expensive = env.episode("val", 0, order="expensive")
        self.assertEqual((expensive.walls, delivered_reactions(expensive)),
                         (episode.walls, delivered_reactions(episode)))
        self.assertEqual(run_plan(expensive, optimal_plan(expensive)), (1, True))
    def test_no_side_channel_in_observation_limits_or_errors(self):
        first = E5a(9).episode("val", 0)
        props = [next(x.prop for x in first.objects if x.appearance == a) for a in range(2)]
        a, b = first.begin(), E5a(9).episode("val", 0, props=(props[1], props[0])).begin()
        self.assertEqual((len(a.observation()), len(b.observation())), (OBSERVATION_SIZE, OBSERVATION_SIZE))
        self.assertEqual((a.observation()[NEED_ACTIVE], a.step(0)), (0, b.step(0)))
        for session in (a, b):
            try:
                session.step(7)
            except ValueError as error:
                self.assertEqual(str(error), "unknown action: 7")
            else:
                raise AssertionError("bad action accepted")
        self.assertEqual(len(a.observation()), OBSERVATION_SIZE)
class AgentControlTest(unittest.TestCase):
    def test_feature_planner_determinism_history_and_privileged(self):
        env = E5a(9)
        result = e5a_eval.evaluate(env, e5a_agents.FeaturePlannerAgent(), "val", 20)
        self.assertGreaterEqual(result.success, 0.5)
        self.assertEqual(result.trace_sha256, e5a_eval.evaluate(
            env, e5a_agents.FeaturePlannerAgent(), "val", 20).trace_sha256)
        self.assertGreater(result.out_of_view, 0.0)
        self.assertLess(e5a_eval.evaluate(env, e5a_agents.ReactiveAgent(), "val", 20).success, 1.0)
        self.assertEqual(e5a_eval.evaluate(env, e5a_agents.PrivilegedPlannerAgent(), "val", 20).success, 1.0)
        with self.assertRaises(ValueError):
            e5a_eval.evaluate(env, e5a_agents.RandomAgent(0), "test", 1)
        episode = env.episode("val", 1)
        first, second = episode.begin(), episode.begin()
        agents = (e5a_agents.RandomAgent(0), e5a_agents.FeaturePlannerAgent())
        while first.forced:
            observation = first.observation()
            self.assertEqual(observation, second.observation())
            first.step(agents[0].act(observation))
            second.step(agents[1].act(observation))
        self.assertEqual(first.observation(), second.observation())
    def test_free_out_of_view_metric_and_trace_uses_executed_actions(self):
        free_env = E5a(9, delivered=False)
        result = e5a_eval.evaluate(free_env, ReplayAgent(free_env.episode("val", 0)), "val", 1)
        self.assertEqual((result.success, result.out_of_view), (1.0, 1.0))
        a = e5a_eval.evaluate(E5a(9), WrappedPrivileged(0), "val", 1)
        b = e5a_eval.evaluate(E5a(9), WrappedPrivileged(3), "val", 1)
        self.assertEqual((a.success, a.ticks, a.trace_sha256), (b.success, b.ticks, b.trace_sha256))
    def test_val_span_controls_causal_control_retry_and_transfer(self):
        agents = ("random", "reactive", "last_result", "decaying", "feature",
                  "cheap_automaton", "feature_planner", "map_planner", "retry_planner")
        summary = {r["agent"]: r for r in e5a_eval.medians(e5a_eval.run(E5a(9), agents, "val", 40, (0, 1)))}
        self.assertGreaterEqual(summary["feature_planner"]["success"] - summary["random"]["success"], 0.2)
        for name in agents:
            if name != "feature_planner":
                self.assertLess(summary[name]["success"], 1.0, name)
        causal = {r["agent"]: r for r in e5a_eval.medians(
            e5a_eval.run(E5a(9, causal=True), ("feature_planner", "map_planner", "retry_planner"),
                         "val", 40, (0, 1)))}
        self.assertGreater(summary["retry_planner"]["success"], summary["map_planner"]["success"])
        self.assertGreaterEqual(summary["feature_planner"]["out_of_view"] - summary["retry_planner"]["out_of_view"], 0.2)
        self.assertGreater(summary["feature_planner"]["success"] - summary["map_planner"]["success"], 0.2)
        self.assertLess(abs(causal["feature_planner"]["success"] - causal["map_planner"]["success"]), 0.1)
        self.assertLessEqual(causal["feature_planner"]["success"] - causal["retry_planner"]["success"], 0.1)
        self.assertLess(abs(causal["retry_planner"]["success"] - summary["retry_planner"]["success"]), 0.05)
        transfer = e5a_eval.evaluate(E5a(9, "open"), e5a_agents.FeaturePlannerAgent(), "val", 20)
        random_transfer = e5a_eval.evaluate(E5a(9, "open"), e5a_agents.RandomAgent(0), "val", 20)
        self.assertGreaterEqual(transfer.success - random_transfer.success, 0.2)
if __name__ == "__main__":
    unittest.main()
