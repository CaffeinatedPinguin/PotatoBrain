"""Latent-cause pilot tests: CRP mechanism, bounded memory, replay control and test refusal."""
from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path

from lab import skill_latent
from lab.skill import world
from lab.skill_agents import IdealAgent


class LatentMechanismTest(unittest.TestCase):
    def test_observe_signature_is_observation_only(self):
        self.assertEqual(list(inspect.signature(skill_latent.LatentCauseAgent.observe).parameters),
                         ["self", "item", "op", "result"])
        self.assertEqual(
            list(inspect.signature(skill_latent.ReplayUniformAgent.observe).parameters),
            ["self", "item", "op", "result"])

    def test_mismatch_evidence_preserves_old_cause_and_returns_without_replay(self):
        item, old, new = (0,) * 8, (1,) + (0,) * 7, (0, 1) + (0,) * 6
        agent = skill_latent.LatentCauseAgent(0)
        for _ in range(40):
            agent.observe(item, 0, old)
        self.assertEqual(agent.predict(item, 0), old)
        self.assertEqual(len(agent.causes), 1)
        agent.observe(item, 0, new)  # m=1: below MIN_EVIDENCE
        self.assertEqual(agent.predict(item, 0), old)
        self.assertEqual((agent.creates, agent.switches, agent.rejected), (0, 0, 1))
        agent.observe(item, 0, new)  # m=2: odds still below DECISION_ODDS at weight 40
        self.assertEqual(agent.predict(item, 0), old)
        self.assertEqual((agent.creates, agent.switches), (0, 0))
        agent.observe(item, 0, new)  # m=3: new cause opens, old cause remains stored
        self.assertEqual(agent.predict(item, 0), new)
        self.assertEqual((agent.creates, agent.switches, len(agent.causes)), (1, 1, 2))
        self.assertEqual(getattr(agent, "replays", 0), 0)
        old_cause = agent.causes[0]
        self.assertEqual(old_cause.model._results[0][item], old)
        agent.observe(item, 0, old)  # one return contradiction rejected
        self.assertEqual(agent.predict(item, 0), new)
        agent.observe(item, 0, old)  # second contradiction selects the stored old cause
        self.assertEqual(agent.predict(item, 0), old)
        self.assertEqual((agent.creates, agent.switches, len(agent.causes)), (1, 2, 2))
        self.assertEqual(getattr(agent, "replays", 0), 0)

    def test_match_resets_pending_and_capacity_is_bounded(self):
        item, old, new = (0,) * 8, (1,) + (0,) * 7, (0, 1) + (0,) * 6
        agent = skill_latent.LatentCauseAgent(0)
        for _ in range(40):
            agent.observe(item, 0, old)
        agent.observe(item, 0, new)
        agent.observe(item, 0, old)  # resets pending mismatch
        agent.observe(item, 0, new)
        self.assertEqual(agent.predict(item, 0), old)
        self.assertEqual((agent.creates, agent.rejected), (0, 2))

        bounded = skill_latent.LatentCauseAgent(0, capacity=2)
        zero = (0,) * 8
        results = [(1,) + (0,) * 7, (0, 1) + (0,) * 6, (0, 0, 1) + (0,) * 5]
        for _ in range(40):
            bounded.observe(zero, 0, results[0])
        for result in results[1:]:
            for _ in range(3):
                bounded.observe(zero, 0, result)
        self.assertLessEqual(len(bounded.causes), 2)
        self.assertGreaterEqual(bounded.evictions, 1)
        self.assertEqual(bounded.predict(zero, 0), results[-1])

    def test_capacity_one_evicts_active_and_adapts(self):
        item, old, new = (0,) * 8, (1,) + (0,) * 7, (0, 1) + (0,) * 6
        agent = skill_latent.LatentCauseAgent(0, capacity=1)
        for _ in range(10):
            agent.observe(item, 0, old)
        self.assertEqual(agent.predict(item, 0), old)
        for _ in range(3):
            agent.observe(item, 0, new)
        self.assertEqual(len(agent.causes), 1)
        self.assertGreaterEqual(agent.evictions, 1)
        self.assertEqual(agent.predict(item, 0), new)
        # the evicted old rule is gone, so one contradiction cannot switch back to it
        agent.observe(item, 0, old)
        self.assertEqual(agent.predict(item, 0), new)

    def test_weight_cap_changes_only_prior_weight(self):
        item = (0,) * 8
        capped = skill_latent.LatentCauseAgent(0, weight_cap=4)
        plain = skill_latent.LatentCauseAgent(0)
        for _ in range(20):
            capped.observe(item, 0, (1,) + (0,) * 7)
            plain.observe(item, 0, (1,) + (0,) * 7)
        self.assertEqual(capped.causes[0].weight, 4)
        self.assertEqual(plain.causes[0].weight, 20)
        with self.assertRaises(ValueError):
            skill_latent.LatentCauseAgent(0, weight_cap=0)

    def test_learners_have_no_environment_and_ceiling_is_marked(self):
        env = world("val", 0)
        for name in ("overwrite", "context", "evidence", "window", "belief", "latent",
                     "replay_uniform"):
            agent = skill_latent._new_agent(name, 0, env)
            self.assertNotIsInstance(agent, IdealAgent)
            self.assertIsNone(getattr(agent, "env", None))
        self.assertIsInstance(skill_latent._new_agent("ceiling", 0, env), IdealAgent)

    def test_replay_uniform_is_observed_only_and_counts_replays(self):
        agent = skill_latent.ReplayUniformAgent(7, capacity=4, budget=2, every=3)
        zero = (0,) * 8
        for index in range(6):
            result = (index % 2,) + (0,) * 7
            agent.observe(zero, index % 3, result)
        self.assertEqual(agent.replays, 4)  # two triggers at lived 3 and 6
        self.assertEqual(len(agent.archive.entries), 4)
        self.assertEqual(agent.archive.dropped, 2)
        self.assertTrue(all(entry.origin == "source" for entry in agent.archive.entries))
        self.assertTrue(all(entry.item == zero for entry in agent.archive.entries))
        self.assertTrue(all(entry.op in (0, 1, 2) for entry in agent.archive.entries))


class LatentExperimentTest(unittest.TestCase):
    def test_stream_is_shared_and_phases_match_scenario(self):
        phases, env_a, env_b = skill_latent.stream(
            "val", 0, "return", noise=0.0, pairs=8, phase=16, changed=8)
        again, _, _ = skill_latent.stream(
            "val", 0, "return", noise=0.0, pairs=8, phase=16, changed=8)
        self.assertEqual(phases, again)
        self.assertEqual(len(phases), 3)
        base = skill_latent.practice("val", 0, 8)
        affected = {pair for pair in base if env_a.apply(*pair) != env_b.apply(*pair)}
        self.assertGreater(len(affected), 0)
        for phase in (phases[0], phases[2]):
            self.assertTrue(all((item, op) in base for item, op, _ in phase))
            self.assertTrue(all(result == env_a.apply(item, op) for item, op, result in phase))
        self.assertTrue(any((item, op) in affected for item, op, _ in phases[1]))
        steady, a, b = skill_latent.stream(
            "val", 0, "steady", noise=0.0, pairs=8, phase=8, changed=8)
        self.assertIs(a, b)
        self.assertEqual(len(steady), 3)

    def test_evaluate_rows_per_seed_costs_and_cli_refusal(self):
        agents = skill_latent.AGENTS
        report = skill_latent.evaluate(
            "val", 1, seeds=(0, 1), scenarios=("steady", "return"), noise=0.0,
            pairs=8, phase=24, changed=8, agents=agents)
        self.assertEqual(report["split"], "val")
        self.assertEqual(len(report["rows"]), 2 * 2 * len(agents))
        self.assertEqual(set(report["seeds"]), {0, 1})
        for row in report["rows"]:
            self.assertEqual(row["experiences"], 72)
            self.assertIn("state_bytes", row["memory"])
            self.assertGreater(row["memory"]["state_bytes"], 0)
            self.assertIn("cpu_us_mean", row)
            self.assertIn("replays", row)
            self.assertIn("updates", row)
            if row["scenario"] == "steady":
                self.assertIsNone(row["detection_lag"])
                self.assertIsNone(row["recovery_lag"])
                self.assertIsNone(row["recovery_rate"])
            else:
                self.assertIsNotNone(row["b_retention"])
        for row in report["rows"]:
            if row["agent"] == "ceiling":
                self.assertTrue(row["ceiling"])
                self.assertEqual(row["prediction"], 1.0)
                self.assertEqual(row["false_changes"], 0)
                if row["scenario"] == "return" and row["affected_pairs"]:
                    self.assertEqual(row["detection_lag"], 0.0)
                    self.assertEqual(row["recovery_lag"], 0.0)
            if row["agent"] == "latent":
                self.assertEqual(row["replays"], 0)
                self.assertLessEqual(row["memory"]["causes"], skill_latent.CAUSE_CAP)
                self.assertEqual(row["memory"]["log"], 0)
            if row["agent"] == "replay_uniform":
                self.assertGreater(row["replays"], 0)
                self.assertGreater(row["replay_cpu_us"], 0.0)
                self.assertLessEqual(row["memory"]["archive_stored"],
                                     skill_latent.ARCHIVE_CAPACITY)
        summary = {(row["scenario"], row["agent"]): row for row in report["summary"]}
        self.assertEqual(set(summary[("return", "latent")]["per_seed"]), {"0", "1"})
        self.assertEqual(summary[("return", "latent")]["runs"], 2)
        self.assertEqual(summary[("return", "latent")]["replays"], 0.0)

        kwargs = dict(seeds=(0,), scenarios=("return",), noise=0.2, pairs=8, phase=16,
                      changed=8, agents=("overwrite", "latent", "belief", "ceiling"))
        first = skill_latent.evaluate("val", 1, **kwargs)
        second = skill_latent.evaluate("val", 1, **kwargs)
        keys = ("scenario", "world", "seed", "agent", "updates", "replays",
                "false_changes", "retention", "recovery_rate", "detection_lag",
                "recovery_lag", "memory")
        self.assertEqual([{k: row[k] for k in keys} for row in first["rows"]],
                         [{k: row[k] for k in keys} for row in second["rows"]])

        with tempfile.TemporaryDirectory() as tmp:
            out, refused = Path(tmp) / "latent.json", Path(tmp) / "refused.json"
            code = skill_latent.main([
                "--split", "val", "--worlds", "1", "--seeds", "0", "--scenarios", "return",
                "--noise", "0", "--pairs", "4", "--phase", "8", "--changed", "8",
                "--agents", "latent,replay_uniform,ceiling", "--out", str(out)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["split"], "val")
            code = skill_latent.main([
                "--split", "test", "--worlds", "1", "--seeds", "0", "--scenarios", "return",
                "--noise", "0", "--pairs", "4", "--phase", "8", "--changed", "8",
                "--agents", "latent", "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())
        with self.assertRaises(ValueError):
            skill_latent.evaluate("test", 1, seeds=(0,))
        with self.assertRaises(ValueError):
            skill_latent.evaluate("val", 1, seeds=(0,), agents=("unknown",))
        with self.assertRaises(ValueError):
            skill_latent.LatentCauseAgent(0, capacity=0)

    def test_persistent_context_ids_version_and_save_resume(self):
        from lab import skill_save
        item = (0,) * 8
        old, new = (1,) + (0,) * 7, (0, 1) + (0,) * 6
        agent = skill_latent.LatentCauseAgent(0)
        for _ in range(10):
            agent.observe(item, 0, old)
        self.assertEqual(agent.causes[0].cid, 0)
        self.assertEqual(agent.causes[0].version, 1)  # repeated same result: no bump
        agent.observe(item, 0, new)
        self.assertEqual(agent.causes[0].version, 1)  # rejected noise: no model change
        agent.observe(item, 0, new)
        agent.observe(item, 0, new)
        self.assertEqual([cause.cid for cause in agent.causes], [0, 1])
        self.assertEqual(agent.causes[1].version, 1)
        self.assertEqual(agent._next_id, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latent.json"
            resident = skill_save.Resident(agent, world("val", 0))
            saved = skill_save.state_hash(resident)
            skill_save.save(path, resident)
            loaded = skill_save.load_exact(path)
            self.assertEqual(skill_save.state_hash(loaded), saved)
            restored = loaded.agent
            self.assertEqual([c.cid for c in restored.causes], [0, 1])
            self.assertEqual(restored._next_id, 2)
            self.assertEqual([c.version for c in restored.causes], [1, 1])
            self.assertEqual(restored.active, 1)
            third = (0, 0, 1) + (0,) * 5
            restored.observe(item, 0, third)
            restored.observe(item, 0, third)
            self.assertEqual(restored.causes[restored.active].cid, 2)



if __name__ == "__main__":
    unittest.main()
