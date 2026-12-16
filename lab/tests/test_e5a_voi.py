"""Acceptance tests for E5a4: value-of-information choice, costs and learning."""
from __future__ import annotations
import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from lab import e5a_voi


class VoiEnvironmentTest(unittest.TestCase):
    def test_test_split_is_refused_and_val_cli_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = e5a_voi.main(["--split", "test", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
            with self.assertRaises(ValueError):
                e5a_voi.evaluate("test", episodes=1, seeds=(0,))
            with self.assertRaises(ValueError):
                e5a_voi.run(e5a_voi.E5aVoi(), ("learned",), "test", 1, (0,))
            with self.assertRaises(ValueError):
                e5a_voi.evaluate_agent(e5a_voi.E5aVoi(),
                                       e5a_voi.LearnedVoiAgent(0), "test", 1)
            accepted = Path(tmp) / "val.json"
            code = e5a_voi.main(["--split", "val", "--episodes", "1", "--seeds", "0",
                                 "--agents", "learned", "--out", str(accepted)])
            self.assertEqual(code, 0)
            report = json.loads(accepted.read_text(encoding="utf-8"))
            self.assertEqual((report["split"], report["agents"]), ("val", ["learned"]))
            self.assertEqual(len(report["rows"]), 1)

    def test_deterministic_world_observations_and_reward(self):
        env = e5a_voi.E5aVoi("standard")
        first, second = env.episode("val", 0), env.episode("val", 0)
        self.assertEqual(first, second)
        self.assertIn(first.hidden, (0, 1))
        self.assertEqual(len(first.signals), e5a_voi.PROBES)
        self.assertEqual((len(first.costs), len(first.reliabilities)), (e5a_voi.P,
                                                                       e5a_voi.P))
        session = first.begin()
        observation = session.observation()
        self.assertEqual(len(observation), e5a_voi.OBSERVATION_SIZE)
        self.assertEqual(observation[:2], (-1, 0))
        self.assertEqual(observation[2:], env.costs)
        probe = 1
        self.assertEqual(session.step(probe), (0, False))
        self.assertEqual(session.observation()[0:2], (probe, first.signals[probe]))
        chosen = e5a_voi.CHOOSE + first.hidden
        wrong = e5a_voi.CHOOSE + (1 - first.hidden)
        reward, done = session.step(wrong)
        self.assertTrue(done)
        self.assertEqual(reward, -env.costs[probe % e5a_voi.P])
        self.assertEqual(first.begin().step(chosen)[0], e5a_voi.PAYOFF)
        with self.assertRaises(RuntimeError):
            session.step(chosen)
        with self.assertRaises(ValueError):
            first.begin().step(99)
        with self.assertRaises(ValueError):
            env.episode("foo", 0)
        with self.assertRaises(ValueError):
            env.episode("val", -1)
        with self.assertRaises(ValueError):
            e5a_voi.E5aVoi("unknown")
        for costs, rel in (((1,), (0.5,) * 4), ((1, 2, 3, 4), (0.4, 0.5, 0.5, 0.5))):
            with self.assertRaises(ValueError):
                e5a_voi.E5aVoi(costs=costs, reliabilities=rel)

    def test_voi_depends_on_knowledge_and_cost(self):
        gain = e5a_voi._voi_gain
        self.assertGreater(gain(0.5, 0, 0.9, 1), 0.0)
        self.assertLess(gain(0.5, 0, 0.5, 1), 0.0)
        # A weak probe cannot flip a decision already supported at 0.9.
        self.assertAlmostEqual(gain(0.9, 0, 0.65, 1), -1.0, places=6)
        self.assertGreater(gain(0.75, 0, 0.95, 1), 0.0)
        self.assertLess(gain(0.75, 0, 0.95, 30), 0.0)
        self.assertGreater(e5a_voi._update_belief(0.5, 0, 0.9, 1), 0.5)
        self.assertLess(e5a_voi._update_belief(0.5, 1, 0.9, 1), 0.5)

    def test_voi_agent_probes_when_uncertain_and_stops_when_resolved(self):
        env = e5a_voi.E5aVoi(costs=(1, 2, 2, 2),
                             reliabilities=(0.9, 0.5, 0.5, 0.5))
        agent = e5a_voi.ScriptedVoiAgent()
        agent.set_reliabilities(env.reliabilities)
        observation = (-1, 0) + env.costs
        action = agent.act(observation)
        self.assertLess(action, e5a_voi.CHOOSE)
        self.assertEqual(action, 0)
        resolved = (action, 1) + env.costs
        choice = agent.act(resolved)
        self.assertGreaterEqual(choice, e5a_voi.CHOOSE)
        self.assertEqual(choice, e5a_voi.CHOOSE)
        self.assertTrue(agent.scripted)
        self.assertTrue(e5a_voi.PrivilegedVoiAgent().privileged)
        learned = e5a_voi.LearnedVoiAgent(0)
        self.parse_boundary(learned)
        self.assertFalse(e5a_voi.ScriptedVoiAgent().learning)

    def parse_boundary(self, learned):
        self.assertFalse(hasattr(learned, "set_episode"))
        self.assertFalse(hasattr(learned, "set_reliabilities"))
        self.assertTrue(learned.learning)
        self.assertGreaterEqual(learned.act((-1, 0) + (1, 1, 4, 1)), 0)

    def test_cheapest_once_control_and_clamped_reliability(self):
        agent = e5a_voi.CheapestOnceAgent()
        self.assertTrue(agent.simple)
        costs = (2, 1, 3, 1)
        observation = (-1, 0) + costs
        probe = agent.act(observation)
        self.assertEqual(probe, 1)  # lowest-index minimum-cost property
        self.assertEqual(agent.act((probe, 1) + costs), e5a_voi.CHOOSE)
        agent.reset()
        probe = agent.act(observation)
        self.assertEqual(agent.act((probe, 0) + costs), e5a_voi.CHOOSE + 1)
        learned = e5a_voi.LearnedVoiAgent(0)
        learned.counts = [[0, 100], [1, 100], [0, 3], [1, 3]]
        for prop in range(e5a_voi.P):
            q = learned._q(prop)
            self.assertGreaterEqual(q, 0.5)
            self.assertLessEqual(q, 0.99)
            self.assertGreaterEqual(learned.estimates[prop], 0.5)
        learned.counts = [[0, 100] for _ in range(e5a_voi.P)]
        for prop in range(e5a_voi.P):
            self.assertLessEqual(
                e5a_voi._voi_gain(e5a_voi.PRIOR, 0, learned._q(prop), 1), 0.0)

    def test_knowledge_dependent_multi_probe_stops_or_continues(self):
        report = e5a_voi.evaluate("val", episodes=100, seeds=(0,),
                                  agents=("scripted", "learned"),
                                  variant="standard")
        rows = {row["agent"]: row for row in report["rows"]}
        for name in ("scripted", "learned"):
            row = rows[name]
            support_total, support_cont, oppose_total, oppose_cont = row[
                "continuation"]
            self.assertGreater(oppose_cont, 0)
            self.assertGreaterEqual(oppose_total, oppose_cont)
            self.assertLess(support_cont, oppose_cont)
            self.assertGreater(sum(row["probe_histogram"][2:]), 0)
        self.assertEqual(rows["scripted"]["continuation"][1], 0)

    def test_controls_learning_costs_and_new_properties(self):
        report = e5a_voi.evaluate("val", episodes=100, seeds=(0,),
                                  agents=e5a_voi.AGENT_NAMES)
        rows = {row["agent"]: row for row in report["rows"]}
        self.assertEqual(rows["ceiling"]["success"], 1.0)
        self.assertEqual((rows["ceiling"]["info_cost"], rows["ceiling"]["net"]),
                         (0.0, float(e5a_voi.PAYOFF)))
        self.assertEqual((rows["never"]["probes"], rows["never"]["info_cost"]), (0.0, 0.0))
        self.assertLess(rows["never"]["success"], 1.0)
        self.assertGreaterEqual(rows["scripted"]["success"] - rows["never"]["success"], 0.2)
        self.assertEqual(rows["scripted"]["unnecessary_probes"], 0.0)
        self.assertGreater(rows["always"]["unnecessary_probes"], 0.0)
        self.assertEqual(rows["cheapest_once"]["probes"], 1.0)
        self.assertLess(rows["cheapest_once"]["success"], rows["never"]["success"])
        self.assertLess(rows["cheapest_once"]["success"], rows["learned"]["success"])
        self.assertGreater(rows["learned"]["updates"], 0.0)
        self.assertGreater(rows["learned"]["train_cpu_us"], 0.0)
        self.assertGreater(rows["learned"]["memory_size"], 0.0)
        self.assertEqual(rows["scripted"]["updates"], 0.0)
        self.assertEqual(rows["scripted"]["train_cpu_us"], 0.0)
        self.assertEqual(rows["never"]["updates"], 0.0)
        for row in rows.values():
            self.assertEqual(row["experiences"], row["ticks"])
            self.assertEqual(row["replays"], 0.0)
            self.assertEqual(len(row["worlds"]), 100)
            self.assertEqual(sum(row["probe_histogram"]), 100)
            self.assertEqual(row["timeouts"], 0)
        repeat = e5a_voi.evaluate("val", episodes=100, seeds=(0,),
                                  agents=("learned",))["rows"][0]
        for key in ("success", "net", "trace_sha256", "estimates", "updates"):
            self.assertEqual(rows["learned"][key], repeat[key])
        seeds = e5a_voi.evaluate("val", episodes=100, seeds=(0, 1),
                                 agents=("learned",))["rows"]
        self.assertNotEqual(seeds[0]["trace_sha256"], seeds[1]["trace_sha256"])
        self.assertIn("learned-never", report["paired"])
        self.assertEqual(set(report["paired"]["learned-never"]),
                         {"success", "info_cost", "unnecessary_probes", "net"})
        self.assertEqual(len(report["medians"]), len(e5a_voi.AGENT_NAMES))
        transfer = {row["agent"]: row for row in e5a_voi.evaluate(
            "val", episodes=100, seeds=(0,),
            agents=("never", "cheapest_once", "learned", "scripted", "ceiling"),
            variant="transfer")["rows"]}
        self.assertGreaterEqual(transfer["scripted"]["success"]
                                - transfer["never"]["success"], 0.2)
        self.assertGreater(transfer["learned"]["updates"], 0.0)
        self.assertLess(transfer["cheapest_once"]["success"],
                        transfer["learned"]["success"])
        noise = {row["agent"]: row for row in e5a_voi.evaluate(
            "val", episodes=100, seeds=(0,),
            agents=("never", "scripted", "learned"), variant="noise")["rows"]}
        self.assertEqual(noise["scripted"]["probes"], 0.0)
        self.assertGreater(noise["learned"]["updates"], 0.0)
        self.assertGreater(noise["learned"]["success"], 0.0)
        self.assertLess(noise["learned"]["info_cost"], 1.0)
        self.assertGreaterEqual(min(noise["learned"]["estimates"]), 0.5)
        self.assertEqual(noise["learned"]["curve"][-1]["info_cost"], 0.0)

    def test_learned_voi_identifies_new_informative_properties(self):
        standard = {row["agent"]: row for row in e5a_voi.evaluate(
            "val", episodes=100, seeds=(0,), agents=("learned", "threshold"),
            variant="standard")["rows"]}
        learned = standard["learned"]
        self.assertLess(learned["estimates"][0], 0.6)  # noise property
        self.assertGreater(learned["estimates"][1], 0.85)  # informative property
        self.assertTrue(all(v >= 0.5 for v in learned["estimates"]))
        self.assertLess(learned["unnecessary_probes"], 0.3)
        self.assertLess(learned["info_cost"], 2.0)
        self.assertGreater(learned["net"] - standard["threshold"]["net"], 3.0)
        transfer = {row["agent"]: row for row in e5a_voi.evaluate(
            "val", episodes=100, seeds=(0,), agents=("learned",),
            variant="transfer")["rows"]}
        estimates = transfer["learned"]["estimates"]
        self.assertGreater(estimates[2], 0.85)  # newly informative property
        self.assertLess(estimates[1], 0.6)  # newly noisy property
        self.assertLess(transfer["learned"]["info_cost"], 2.0)


    def test_reset_control_clears_reliability_between_episodes(self):
        env = e5a_voi.E5aVoi("standard")
        learned = e5a_voi.LearnedVoiAgent(0)
        reset = e5a_voi.LearnedResetVoiAgent(0)
        self.assertFalse(hasattr(reset, "set_episode"))
        self.assertFalse(hasattr(reset, "set_reliabilities"))
        persistent = e5a_voi.evaluate_agent(env, learned, "val", 12)
        cleared = e5a_voi.evaluate_agent(env, reset, "val", 12)
        self.assertGreater(sum(n for _, n in learned.counts),
                           sum(n for _, n in reset.counts))
        self.assertGreater(sum(n for _, n in reset.counts), 0)
        self.assertNotEqual(persistent.trace_sha256, cleared.trace_sha256)
        reset.reset()
        self.assertEqual(reset.counts, [[0, 0] for _ in range(e5a_voi.P)])
        live = e5a_voi.LearnedVoiAgent(0)
        live.counts = [[3, 3], [0, 0], [0, 0], [0, 0]]
        empty = e5a_voi.LearnedResetVoiAgent(0)
        self.assertEqual(live.memory_size() - empty.memory_size(), 2)
        model = e5a_voi.ConsequenceModel()
        self.assertEqual(model.memory_size(), 0)
        model.observe(1, 0, 1)
        self.assertEqual(model.memory_size(), 2)

    def test_change_variant_switches_reliability_costs_and_adaptation(self):
        env = e5a_voi.E5aVoi("change")
        before = env.episode("val", e5a_voi.CHANGE_AT - 1)
        after = env.episode("val", e5a_voi.CHANGE_AT)
        self.assertEqual((before.costs, before.reliabilities, before.phase),
                         ((1, 1, 4, 1), (0.5, 0.90, 0.95, 0.5), 0))
        self.assertEqual((after.costs, after.reliabilities, after.phase),
                         ((1, 4, 1, 1), (0.5, 0.5, 0.90, 0.80), 1))
        self.assertEqual(env.episode("val", 60), env.episode("val", 60))
        with self.assertRaises(ValueError):
            e5a_voi.E5aVoi("change", costs=(1, 1, 1, 1))
        with self.assertRaises(ValueError):
            e5a_voi.evaluate("test", episodes=1, seeds=(0,),
                             agents=("simple_rule",), variant="change")
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "change-test.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = e5a_voi.main(["--split", "test", "--variant", "change",
                                     "--episodes", "1", "--seeds", "0",
                                     "--agents", "simple_rule", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
        worlds = [(0, 1, 0, 1, 10)] * 50 + [(1, 0, 0, 1, 20)] * 50
        first_props = [1] * 50 + [1, 2] + [2] * 48
        masks = [1 << 1] * 50 + [(1 << 1) | (1 << 2), 1 << 2] + [1 << 2] * 48
        summary = e5a_voi.change_summary(worlds, first_props, masks)
        self.assertEqual(summary["change_at"], 50)
        self.assertAlmostEqual(summary["pre"]["success"], 0.0)
        self.assertAlmostEqual(summary["post"]["success"], 1.0)
        # First post-change episode starts with p1 and probes p2 second.
        self.assertEqual(summary["adaptation_episodes"], 1)
        self.assertAlmostEqual(summary["post_p1_first_share"], 0.02)
        self.assertAlmostEqual(summary["post_new_informative_first_share"], 0.98)
        only_p0 = [1 << 1] * 50 + [1 << 0] * 50
        self.assertIsNone(e5a_voi.change_summary(worlds, first_props, only_p0)
                          ["adaptation_episodes"])
        report = e5a_voi.evaluate("val", episodes=60, seeds=(0,),
                                  agents=("learned", "learned_reset", "simple_rule"),
                                  variant="change")
        self.assertEqual(report["change_phases"]["change_at"], 50)
        self.assertEqual([phase["name"] for phase in report["change_phases"]["phases"]],
                         ["standard", "transfer"])
        self.assertEqual(report["change_phases"]["phases"][1]["costs"], [1, 4, 1, 1])
        self.assertEqual(report["change_phases"]["phases"][1]["reliabilities"],
                         [0.5, 0.5, 0.9, 0.8])
        for row in report["rows"]:
            self.assertEqual(len(row["first_props"]), 60)
            self.assertEqual(len(row["probed_masks"]), 60)
            self.assertEqual(row["change"]["change_at"], 50)
            post = row["worlds"][50:]
            self.assertAlmostEqual(row["change"]["pre"]["success"],
                                   sum(w[0] for w in row["worlds"][:50]) / 50)
            self.assertAlmostEqual(row["change"]["post"]["success"],
                                   sum(w[0] for w in post) / len(post))

    def test_simple_rule_recency_cost_benefit_and_stop(self):
        agent = e5a_voi.SimpleRuleAgent(0)
        self.assertTrue(agent.simple)
        agent._history = [[0] * 8, [1] * 8, [1] * 8, [0] * 8]
        agent._belief = e5a_voi.PRIOR
        costs = (1, 1, 4, 1)
        self.assertEqual(agent._best_probe(costs), 1)
        self.assertLess(agent._q(0), 0.6)
        self.assertGreater(agent._q(1), 0.85)
        # fixed cost/benefit rule rejects a channel that cannot pay its cost
        self.assertIsNone(agent._best_probe((1, 20, 20, 1)))
        # stop at confidence threshold
        agent._belief = 0.95
        self.assertIsNone(agent._best_probe(costs))
        # recency window forgets old outcomes
        agent._history[1] = [1] * 8 + [0] * 8
        self.assertAlmostEqual(agent._q(1), 0.5)

    def test_consequence_model_sf_need_value_and_reward_only_boundary(self):
        model = e5a_voi.ConsequenceModel()
        model.observe(1, 0, 1)
        model.observe(1, 0, 1)
        p1, b1, b0 = model.predict(1, 0.5)
        self.assertAlmostEqual(p1, 0.5)
        self.assertGreater(b1, 0.5)
        self.assertLess(b0, 0.5)
        self.assertAlmostEqual(model.update_belief(0.5, 1, 1), b1)
        self.assertGreater(model._q(1), model._q(0))
        voiced = e5a_voi.ModelVoiAgent(0)
        voiced.model.counts[1] = [20, 20]
        for action in (0, 2, 3):
            voiced.model.counts[action] = [0, 20]
        self.assertEqual(voiced.act((-1, 0) + (5, 1, 5, 5)), 1)
        for agent in (voiced, e5a_voi.SfVoiAgent(0), e5a_voi.SimpleRuleAgent(0)):
            self.assertFalse(hasattr(agent, "set_episode"))
            self.assertFalse(hasattr(agent, "set_reliabilities"))
        sf = e5a_voi.SfVoiAgent(0)
        sf.counts = [[3, 6], [8, 9], [0, 0], [1, 2]]
        self.assertIn("choose0", sf._sf_table(0.5))
        for action in range(e5a_voi.PROBES):
            obj, prop = divmod(action, e5a_voi.P)
            expected = e5a_voi._voi_gain(0.3, obj, sf._q(prop), 2)
            self.assertAlmostEqual(sf._voi(0.3, action, 2), expected, places=6)
            self.assertAlmostEqual(
                sf._gpi_value(0.7), e5a_voi.PAYOFF * max(0.7, 0.3), places=6)
        report = e5a_voi.evaluate("val", episodes=30, seeds=(0,),
                                  agents=("simple_rule", "model_voi", "sf_voi",
                                          "learned_reset", "ceiling"))
        for row in report["rows"]:
            self.assertEqual(row["timeouts"], 0)
            self.assertEqual(row["replays"], 0.0)
            self.assertEqual(row["experiences"], row["ticks"])
            self.assertAlmostEqual(row["net"], e5a_voi.PAYOFF * row["success"]
                                   - row["info_cost"], places=6)
        self.assertEqual(report["rows"][-1]["agent"], "ceiling")
        self.assertEqual(report["rows"][-1]["success"], 1.0)

    def test_separate_cost_and_reliability_change_ablations(self):
        cost = e5a_voi.E5aVoi("cost_change")
        before = cost.episode("val", e5a_voi.CHANGE_AT - 1)
        after = cost.episode("val", e5a_voi.CHANGE_AT)
        self.assertEqual((before.costs, before.reliabilities),
                         ((1, 1, 4, 1), (0.5, 0.90, 0.95, 0.5)))
        self.assertEqual((after.costs, after.reliabilities),
                         ((1, 4, 1, 1), (0.5, 0.90, 0.95, 0.5)))
        reliability = e5a_voi.E5aVoi("reliability_change")
        before = reliability.episode("val", e5a_voi.CHANGE_AT - 1)
        after = reliability.episode("val", e5a_voi.CHANGE_AT)
        self.assertEqual((before.costs, before.reliabilities),
                         ((1, 1, 4, 1), (0.5, 0.90, 0.95, 0.5)))
        self.assertEqual((after.costs, after.reliabilities),
                         ((1, 1, 4, 1), (0.5, 0.5, 0.90, 0.80)))
        for variant in ("cost_change", "reliability_change"):
            with self.assertRaises(ValueError):
                e5a_voi.E5aVoi(variant, costs=(1, 1, 1, 1))
            with self.assertRaises(ValueError):
                e5a_voi.evaluate("test", episodes=1, seeds=(0,),
                                 agents=("stale",), variant=variant)
            report = e5a_voi.evaluate("val", episodes=55, seeds=(0,),
                                      agents=("learned", "stale"), variant=variant)
            names = [phase["name"] for phase in report["change_phases"]["phases"]]
            self.assertEqual(names, list(e5a_voi.CHANGE_NAMES[variant]))
            self.assertEqual(report["change_phases"]["change_at"], e5a_voi.CHANGE_AT)
            for row in report["rows"]:
                self.assertEqual(row["change"]["change_at"], e5a_voi.CHANGE_AT)
                self.assertIn("post", row["change"])
                self.assertEqual(len(row["worlds"]), 55)
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = e5a_voi.main(["--split", "test", "--variant",
                                     "reliability_change", "--episodes", "1",
                                     "--seeds", "0", "--agents", "stale",
                                     "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())

    def test_shared_voi_interface_costs_availability_and_net_value(self):
        gain = e5a_voi.accuracy_gain(0.5, 0, 0.9)
        self.assertAlmostEqual(e5a_voi.net_voi(0.5, 1.0),
                               e5a_voi.PAYOFF * 0.5 - 1.0)
        self.assertAlmostEqual(e5a_voi._voi_gain(0.5, 0, 0.9, 1.0),
                               e5a_voi.net_voi(gain, 1.0))
        choices = [e5a_voi.InfoChoice("a", 0.5, 5.0),
                   e5a_voi.InfoChoice("b", 0.5, 10.0),
                   e5a_voi.InfoChoice("c", 0.5, 0.0, available=False)]
        best, tied = e5a_voi.voi_shortlist(choices)
        self.assertEqual((tied, best), (["a"], 5.0))
        self.assertEqual(e5a_voi.choose_voi([e5a_voi.InfoChoice("x", 0.1, 10.0)]),
                         (None, None))
        tied_choices = [e5a_voi.InfoChoice("a", 0.5, 5.0),
                        e5a_voi.InfoChoice("b", 0.5, 5.0)]
        self.assertEqual(e5a_voi.voi_shortlist(tied_choices)[0], 5.0)
        picked, _ = e5a_voi.choose_voi(tied_choices, rng=random.Random(0))
        self.assertIn(picked, ("a", "b"))

    def test_stale_agent_reopens_old_noise_belief_for_verification(self):
        agent = e5a_voi.StaleVoiAgent(0)
        self.assertTrue(agent.stale)
        self.assertTrue(agent.learning)
        self.assertFalse(hasattr(agent, "set_episode"))
        self.assertFalse(hasattr(agent, "set_reliabilities"))
        agent.counts = [[0, 100] for _ in range(e5a_voi.P)]
        agent._last_seen = [0] * e5a_voi.P
        agent._episode = 0
        self.assertLess(agent._q(0), 0.6)
        agent._episode = 80
        self.assertGreater(agent._q(0), 0.8)
        agent._last_seen = [80] * e5a_voi.P
        self.assertLess(agent._q(0), 0.6)
        costs = (1, 1, 1, 1)
        learned = e5a_voi.LearnedVoiAgent(0)
        learned.counts = [[0, 100] for _ in range(e5a_voi.P)]
        self.assertGreaterEqual(learned.act((-1, 0) + costs), e5a_voi.CHOOSE)
        stale = e5a_voi.StaleVoiAgent(0)
        stale.counts = [[0, 100] for _ in range(e5a_voi.P)]
        stale._last_seen = [0] * e5a_voi.P
        stale._episode = 80
        self.assertLess(stale.act((-1, 0) + costs), e5a_voi.CHOOSE)
        report = e5a_voi.evaluate("val", episodes=30, seeds=(0,),
                                  agents=("learned", "stale"), variant="standard")
        rows = {row["agent"]: row for row in report["rows"]}
        self.assertIn("stale-learned", report["paired"])
        self.assertGreater(rows["stale"]["memory_size"],
                           rows["learned"]["memory_size"])
        self.assertEqual(rows["stale"]["experiences"], rows["stale"]["ticks"])


if __name__ == "__main__":
    unittest.main()
