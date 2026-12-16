"""Acceptance tests for the causal reasoning screening."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from lab import skill_causal
from lab.skill_causal import (
    AGENT_NAMES,
    OBSERVE,
    CausalAgent,
    CausalWorld,
    CorrelationalAgent,
    PrivilegedCausalAgent,
    RandomInterventionAgent,
    Session,
    VoiCausalAgent,
    _counterfactual,
    _hypotheses,
    _intervention_action,
    _likelihood,
)


class CausalEnvironmentTest(unittest.TestCase):
    def test_test_split_is_refused_and_val_cli_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = skill_causal.main(["--split", "test", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
            with self.assertRaises(ValueError):
                skill_causal.evaluate("test", episodes=1, seeds=(0,), variants=("pair",),
                                      noises=(0.1,))
            world = CausalWorld("pair", 0.1)
            with self.assertRaises(ValueError):
                skill_causal.run(world, ("causal",), "test", 1, (0,))
            with self.assertRaises(ValueError):
                skill_causal.evaluate_agent(world, CausalAgent(0, "pair", 0.1), "test", 1)
            accepted = Path(tmp) / "val.json"
            code = skill_causal.main([
                "--split", "val", "--episodes", "1", "--seeds", "0", "--agents", "causal",
                "--variants", "pair", "--noises", "0.1", "--out", str(accepted)])
            self.assertEqual(code, 0)
            report = json.loads(accepted.read_text(encoding="utf-8"))
            self.assertEqual((report["split"], report["variants"]), ("val", ["pair"]))
            self.assertEqual(len(report["rows"]), 1)
            self.assertEqual(report["rows"][0]["agent"], "causal")

    def test_observational_equivalence_and_intervention_identification(self):
        for variant in ("pair", "chain"):
            variables = skill_causal.VARIANTS[variant]["variables"]
            hyps = _hypotheses(variant)
            for mask in range(1 << len(variables)):
                obs = tuple((mask >> bit) & 1 for bit in range(len(variables)))
                values = [_likelihood(hyp, None, obs, variant, 0.1) for hyp in hyps]
                self.assertTrue(all(abs(v - values[0]) < 1e-12 for v in values))
                self.assertGreater(values[0], 0.0)
        pair = _hypotheses("pair")
        do_x0 = ("x", 0)
        l0 = _likelihood(pair[0], do_x0, (0, 0), "pair", 0.1)
        l1 = _likelihood(pair[1], do_x0, (0, 0), "pair", 0.1)
        l2 = _likelihood(pair[2], do_x0, (0, 0), "pair", 0.1)
        self.assertGreater(l0, l1 + 0.2)
        self.assertAlmostEqual(l1, l2)
        chain = _hypotheses("chain")
        lf = _likelihood(chain[0], ("x", 0), (0, 0, 0), "chain", 0.1)
        lr = _likelihood(chain[1], ("x", 0), (0, 0, 0), "chain", 0.1)
        self.assertGreater(lf, lr + 0.2)
        self.assertGreater(_likelihood(chain[2], ("m", 1), (1, 1, 1), "chain", 0.1),
                           _likelihood(chain[0], ("m", 1), (1, 1, 1), "chain", 0.1))

    def test_counterfactual_reasoning_and_agent_uses_map(self):
        pair = _hypotheses("pair")
        flip = _counterfactual(pair[0], (0, 0), "x", 1, "y", "pair", 0.1)
        stay = _counterfactual(pair[2], (0, 0), "x", 1, "y", "pair", 0.1)
        self.assertEqual((flip, stay), (1, 0))
        self.assertEqual(_counterfactual(pair[1], (0, 1), "x", 0, "y", "pair", 0.1), 1)
        chain = _hypotheses("chain")
        self.assertEqual(_counterfactual(chain[0], (0, 0, 0), "x", 1, "y",
                                         "chain", 0.1), 1)
        self.assertEqual(_counterfactual(chain[2], (0, 0, 0), "m", 1, "x",
                                         "chain", 0.1), 1)
        self.assertEqual(_counterfactual(chain[2], (0, 0, 0), "m", 1, "y",
                                         "chain", 0.1), 1)
        agent = CausalAgent(0, "pair", 0.1)
        query = ((0, 0), "x", 1, "y")
        agent.posterior = [1.0, 0.0, 0.0]
        self.assertEqual(agent.counterfactual(query), 1)
        agent.posterior = [0.0, 0.0, 1.0]
        self.assertEqual(agent.counterfactual(query), 0)
        for cls in (CausalAgent, VoiCausalAgent, RandomInterventionAgent, CorrelationalAgent):
            instance = cls(0, "pair", 0.1)
            self.assertFalse(hasattr(instance, "set_episode"))
            self.assertFalse(getattr(instance, "privileged", False))
        ceiling = PrivilegedCausalAgent(0, "pair", 0.1)
        self.assertTrue(ceiling.privileged)
        self.assertTrue(hasattr(ceiling, "set_episode"))
        self.assertTrue(CausalAgent(0).learning)
        self.assertTrue(VoiCausalAgent(0).learning)
        self.assertTrue(CorrelationalAgent(0).correlational)
        self.assertTrue(RandomInterventionAgent(0).simple)

    def test_documented_edge_noise_and_medians_from_rows(self):
        common = _hypotheses("pair")[2]
        edges = {child: edge_noise for child, parent, edge_noise in common.edges}
        self.assertEqual((edges["x"], edges["y"]), (0.0, None))
        for hyp in _hypotheses("pair")[:2] + _hypotheses("chain"):
            self.assertTrue(all(edge_noise is None for _, _, edge_noise in hyp.edges))
        rows = skill_causal.run(CausalWorld("pair", 0.1), ("causal",), "val", 6, (0, 1))
        medians = skill_causal.medians(rows)
        self.assertEqual(len(medians), 1)
        for key in ("explanation_accuracy", "cpu_us_per_act", "train_cpu_us"):
            self.assertAlmostEqual(
                medians[0][key],
                skill_causal.e5a_voi._median(row[key] for row in rows))

    def test_rewards_and_episode_session(self):
        world = CausalWorld("pair", 0.0)
        episode = world.episode("val", 0)
        session = Session(episode)
        self.assertEqual(session.step(OBSERVE), (0, False))
        action = _intervention_action("pair", 0, 1)
        self.assertEqual(session.step(action), (0, False))
        self.assertEqual((session.interventions, session.cost, session.passive),
                         (1, 1, 1))
        base = 1 + 2 * len(world.variables)
        reward, done = session.step(base + episode.hypothesis_index)
        self.assertEqual((reward, done, session.answer), (1, True, episode.hypothesis_index))
        with self.assertRaises(RuntimeError):
            session.step(OBSERVE)
        wrong = Session(episode)
        reward, done = wrong.step(base + (episode.hypothesis_index + 1) % 3)
        self.assertEqual((reward, done), (0, True))
        with self.assertRaises(ValueError):
            Session(episode).step(99)
        with self.assertRaises(ValueError):
            Session(episode).step(True)

    def test_agent_adapts_interventions_and_answers_counterfactual(self):
        agent = CausalAgent(0, "pair", 0.0)
        base = 1 + 2 * len(agent.variables)
        agent.reset()
        action = agent.act((0, 0))
        kind, var, value = skill_causal._decode_action(action, "pair")
        self.assertEqual(kind, "intervene")
        mismatch = (value, 1 - value) if var == "x" else (1 - value, value)
        action = agent.act(mismatch)
        kind, var2, value2 = skill_causal._decode_action(action, "pair")
        self.assertEqual(kind, "intervene")
        self.assertNotEqual(var, var2)
        mismatch = ((value2, 1 - value2) if var2 == "x" else (1 - value2, value2))
        self.assertEqual(agent.act(mismatch), base + 2)  # common cause
        self.assertEqual(agent.best_hypothesis(), 2)
        self.assertEqual(agent.updates, 2)
        self.assertEqual(agent.experiences, 3)

    def test_noise_new_structure_controls_and_seed_rows(self):
        report = skill_causal.evaluate(
            "val", episodes=24, seeds=(0,), agents=AGENT_NAMES,
            variants=("pair",), noises=(0.1,))
        rows = {row["agent"]: row for row in report["rows"]}
        for name in AGENT_NAMES:
            self.assertIn(name, rows)
            self.assertEqual(rows[name]["replays"], 0.0)
            self.assertEqual(rows[name]["timeouts"], 0)
            self.assertEqual(len(rows[name]["worlds"]), 24)
            self.assertGreater(rows[name]["experiences"], 0.0)
            self.assertGreater(rows[name]["memory_size"], 0.0)
        self.assertEqual(rows["correlational"]["interventions"], 0.0)
        self.assertEqual(rows["correlational"]["cost"], 0.0)
        self.assertGreater(rows["correlational"]["passive"], 0.0)
        self.assertGreater(rows["random"]["interventions"], 0.0)
        self.assertGreater(rows["random"]["cost"], 0.0)
        self.assertGreater(rows["voi"]["interventions"], 0.0)
        self.assertGreater(rows["causal"]["interventions"], 0.0)
        self.assertGreater(rows["causal"]["cost"], 0.0)
        self.assertEqual(rows["causal"]["passive"], 0.0)
        self.assertGreater(rows["causal"]["updates"], 0.0)
        self.assertGreater(rows["causal"]["cpu_us_per_act"], 0.0)
        self.assertGreater(rows["causal"]["train_cpu_us"], 0.0)
        self.assertGreaterEqual(rows["causal"]["experiences"],
                                1 + rows["causal"]["interventions"])
        self.assertEqual(rows["ceiling"]["explanation_accuracy"], 1.0)
        self.assertEqual(rows["ceiling"]["counterfactual_accuracy"], 1.0)
        self.assertEqual(rows["ceiling"]["interventions"], 0.0)
        self.assertEqual(rows["ceiling"]["cost"], 0.0)
        self.assertEqual(rows["ceiling"]["updates"], 0.0)
        self.assertGreaterEqual(rows["causal"]["explanation_accuracy"],
                                rows["correlational"]["explanation_accuracy"] + 0.2)
        self.assertGreater(rows["causal"]["counterfactual_accuracy"],
                           rows["correlational"]["counterfactual_accuracy"] + 0.1)
        transfer = skill_causal.evaluate(
            "val", episodes=24, seeds=(0,), agents=("causal", "correlational", "ceiling"),
            variants=("chain",), noises=(0.1,))
        chain = {row["agent"]: row for row in transfer["rows"]}
        self.assertEqual(chain["ceiling"]["explanation_accuracy"], 1.0)
        self.assertGreaterEqual(chain["causal"]["explanation_accuracy"],
                                chain["correlational"]["explanation_accuracy"] + 0.2)
        self.assertGreater(chain["causal"]["counterfactual_accuracy"],
                           chain["correlational"]["counterfactual_accuracy"] + 0.1)
        noisy = skill_causal.evaluate(
            "val", episodes=24, seeds=(0,), agents=("causal", "correlational"),
            variants=("pair",), noises=(0.25,))
        noisy_rows = {row["agent"]: row for row in noisy["rows"]}
        self.assertGreater(noisy_rows["causal"]["explanation_accuracy"],
                           noisy_rows["correlational"]["explanation_accuracy"])
        self.assertGreater(noisy_rows["causal"]["updates"], 0.0)
        seeded = skill_causal.evaluate(
            "val", episodes=12, seeds=(0, 1), agents=("causal",),
            variants=("pair",), noises=(0.1,))
        self.assertEqual(len(seeded["rows"]), 2)
        self.assertNotEqual(seeded["rows"][0]["trace_sha256"],
                            seeded["rows"][1]["trace_sha256"])

    def test_partial_variant_memory_mixing_and_test_refusal(self):
        world = CausalWorld("partial", 0.1)
        first, second = world.episode("val", 0), world.episode("val", skill_causal.PARTIAL_BLOCK)
        self.assertEqual((first.hypothesis.name, first.hypothesis_index),
                         ("forward", 0))
        self.assertEqual((second.hypothesis.name, second.hypothesis_index),
                         ("fork", 2))
        edges_first = {(child, parent) for child, parent, _ in first.hypothesis.edges}
        edges_second = {(child, parent) for child, parent, _ in second.hypothesis.edges}
        self.assertEqual(edges_first & edges_second, {("y", "m")})
        self.assertNotEqual(edges_first, edges_second)
        memory = skill_causal.MemoryCausalAgent(0, "partial", 0.1)
        self.assertTrue(memory.persistent)
        memory.posterior = [0.98, 0.01, 0.01]
        memory.reset()
        # The stale model is carried but mixed with the uniform prior, so it is checked.
        self.assertAlmostEqual(
            memory.posterior[0],
            skill_causal.CARRY * 0.98 + (1.0 - skill_causal.CARRY) / 3.0)
        self.assertLess(max(memory.posterior), skill_causal.STOP_THRESHOLD)
        fresh = CausalAgent(0, "partial", 0.1)
        fresh.posterior = [0.98, 0.01, 0.01]
        fresh.reset()
        self.assertEqual(fresh.posterior, [1.0 / 3.0] * 3)
        for cls in (skill_causal.MemoryCausalAgent, skill_causal.MemoryVoiCausalAgent):
            instance = cls(0, "pair", 0.1)
            self.assertFalse(hasattr(instance, "set_episode"))
            self.assertFalse(getattr(instance, "privileged", False))
            self.assertTrue(instance.persistent)
        with self.assertRaises(ValueError):
            skill_causal.evaluate("test", episodes=1, seeds=(0,),
                                  variants=("partial",), noises=(0.1,))
        with self.assertRaises(ValueError):
            skill_causal.run(world, ("memory_voi",), "test", 1, (0,))
        with self.assertRaises(ValueError):
            skill_causal.evaluate_agent(
                world, skill_causal.MemoryVoiCausalAgent(0, "partial", 0.1), "test", 1)
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = skill_causal.main([
                    "--split", "test", "--episodes", "1", "--seeds", "0",
                    "--agents", "memory_voi", "--variants", "partial",
                    "--noises", "0.1", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())

    def test_voi_choice_uses_shared_net_value_and_public_cost(self):
        agent = VoiCausalAgent(0, "pair", 0.0)
        agent.costs = {"x": 1, "y": 2}
        action = agent._choose_action()
        kind, var, _ = skill_causal._decode_action(action, "pair")
        self.assertEqual((kind, var), ("intervene", "x"))
        agent.costs = {"x": 1000, "y": 1000}
        self.assertIsNone(agent._choose_action())

    def test_memory_voi_choice_uses_cost_and_carried_posterior(self):
        agent = skill_causal.MemoryVoiCausalAgent(0, "partial", 0.1)
        agent.posterior = [0.5, 0.5, 0.0]
        agent.costs = {"x": 1, "m": 1000, "y": 1000}
        action = agent._choose_action()
        self.assertIsNotNone(action)
        kind, var, _ = skill_causal._decode_action(action, "partial")
        self.assertEqual((kind, var), ("intervene", "x"))
        agent.costs = {"x": 1000, "m": 1000, "y": 1000}
        self.assertIsNone(agent._choose_action())
        report = skill_causal.evaluate(
            "val", episodes=24, seeds=(0,),
            agents=("causal", "voi", "memory", "memory_voi", "ceiling"),
            variants=("partial",), noises=(0.1,))
        rows = {row["agent"]: row for row in report["rows"]}
        self.assertTrue(rows["memory"]["persistent"])
        self.assertTrue(rows["memory_voi"]["persistent"])
        self.assertFalse(rows["causal"]["persistent"])
        self.assertEqual(rows["ceiling"]["explanation_accuracy"], 1.0)
        for row in rows.values():
            self.assertEqual(row["timeouts"], 0)
            self.assertEqual(row["replays"], 0.0)
            self.assertGreater(row["experiences"], 0.0)
            self.assertIn("partial", row)
            base = sum(1 for index in range(24)
                       if (index // skill_causal.PARTIAL_BLOCK) % 2 == 0)
            self.assertEqual(row["partial"]["base_episodes"], base)
            self.assertEqual(row["partial"]["changed_episodes"], 24 - base)

if __name__ == "__main__":
    unittest.main()
