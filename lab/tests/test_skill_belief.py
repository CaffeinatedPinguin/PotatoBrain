"""Belief-currency pilot: confidence/decay mechanism, controls, determinism and test refusal."""

import inspect
import json
import tempfile
import unittest
from pathlib import Path

from lab import skill_belief
from lab.skill import world
from lab.skill_agents import IdealAgent


class BeliefMechanismTest(unittest.TestCase):
    def test_confidence_needs_contradictions_and_ages_out(self):
        self.assertEqual(list(inspect.signature(skill_belief.BeliefAgent.observe).parameters),
                         ["self", "item", "op", "result"])
        agent = skill_belief.BeliefAgent(0)
        item, old, new = (0,) * 8, (1,) + (0,) * 7, (0, 1) + (0,) * 6
        for _ in range(4):
            agent.observe(item, 0, old)
        self.assertEqual(agent.predict(item, 0), old)
        self.assertEqual(agent.beliefs[(0, item)][1], skill_belief.CAPACITY)
        agent.observe(item, 0, new)
        self.assertEqual(agent.predict(item, 0), old)
        self.assertEqual(agent.rejected, 1)
        for _ in range(3):
            agent.observe(item, 0, new)
        self.assertEqual(agent.predict(item, 0), new)
        self.assertEqual(agent.decays, 1)

        aged = skill_belief.BeliefAgent(0, capacity=2, start=2, stale_age=2)
        other = (1,) * 8
        aged.observe(item, 0, old)
        for _ in range(3):
            aged.observe(other, 1, other)
        aged.observe(item, 0, new)  # unsupported longer than stale_age: penalty 2
        self.assertEqual(aged.predict(item, 0), new)
        self.assertEqual(aged.decays, 1)
        fresh = skill_belief.BeliefAgent(0, capacity=2, start=2, stale_age=2)
        fresh.observe(item, 0, old)
        fresh.observe(item, 0, new)  # one contradiction still keeps the belief
        self.assertEqual(fresh.predict(item, 0), old)
        self.assertEqual(fresh.rejected, 1)

    def test_learners_do_not_get_an_environment_and_ceiling_is_marked(self):
        env = world("val", 0)
        for name in ("overwrite", "context", "evidence", "window", "belief"):
            agent = skill_belief._new_agent(name, 0, env)
            self.assertNotIsInstance(agent, IdealAgent)
            self.assertIsNone(getattr(agent, "env", None))
        ceiling = skill_belief._new_agent("ceiling", 0, env)
        self.assertIsInstance(ceiling, IdealAgent)

    def test_stream_runs_the_age_penalty_branch(self):
        phases, _, _ = skill_belief.stream("val", 0, "change", noise=0.0, pairs=8,
                                           phase_a=8, phase_b=8, changed=8)
        slow = skill_belief.BeliefAgent(0, stale_age=1)
        patient = skill_belief.BeliefAgent(0, stale_age=10 ** 9)
        for observations in phases:
            for item, op, result in observations:
                slow.observe(item, op, result)
                patient.observe(item, op, result)
        self.assertGreater(slow.decays, patient.decays)

    def test_evaluate_reports_per_seed_rows_and_shared_stream(self):
        report = skill_belief.evaluate("val", 1, seeds=(0, 1), scenarios=("steady", "change"),
                                       noise=0.0, pairs=4, phase_a=8, phase_b=8, changed=2)
        self.assertEqual(report["split"], "val")
        self.assertEqual(len(report["rows"]), 2 * 2 * len(skill_belief.AGENTS))
        for scenario in ("steady", "change"):
            for seed in (0, 1):
                group = [row for row in report["rows"]
                         if row["scenario"] == scenario and row["seed"] == seed]
                self.assertEqual(len(group), len(skill_belief.AGENTS))
                self.assertEqual({row["experiences"] for row in group}, {16})
                self.assertEqual({row["affected_pairs"] for row in group},
                                 {group[0]["affected_pairs"]})
                for row in group:
                    self.assertIn("observations", row["memory"])
                    self.assertGreaterEqual(row["cpu_us_mean"], 0.0)
        ceiling = [row for row in report["rows"] if row["agent"] == "ceiling"]
        self.assertTrue(ceiling)
        for row in ceiling:
            self.assertEqual(row["prediction"], 1.0)
            self.assertEqual(row["false_decays"], 0)
            if row["scenario"] == "change" and row["affected_pairs"]:
                self.assertEqual(row["detection_lag"], 0.0)
        belief = [row for row in report["rows"] if row["agent"] == "belief"]
        self.assertTrue(all("beliefs" in row["memory"] for row in belief))
        summary = {(row["scenario"], row["agent"]): row for row in report["summary"]}
        self.assertEqual(summary[("change", "belief")]["runs"], 2)
        self.assertIn("detection_lag", summary[("change", "belief")])
        self.assertIsNone(summary[("steady", "belief")]["adoption"])
        for row in report["rows"]:
            if row["scenario"] == "steady":
                self.assertIsNone(row["adoption"])
                self.assertIsNone(row["detection_lag"])
            elif row["affected_pairs"]:
                self.assertIsNotNone(row["detection_lag"])

    def test_deterministic_with_fixed_seeds(self):
        kwargs = dict(seeds=(0,), scenarios=("change",), noise=0.2, pairs=4, phase_a=8,
                      phase_b=8, changed=2, agents=("overwrite", "context", "evidence",
                                                    "window", "belief", "ceiling"))
        first = skill_belief.evaluate("val", 1, **kwargs)
        second = skill_belief.evaluate("val", 1, **kwargs)
        keys = ("scenario", "world", "seed", "agent", "updates", "false_decays",
                "retention", "adoption", "prediction", "detection_lag", "memory")
        self.assertEqual([{k: row[k] for k in keys} for row in first["rows"]],
                         [{k: row[k] for k in keys} for row in second["rows"]])

    def test_ceiling_detection_lag_is_zero_at_phase_start(self):
        report = skill_belief.evaluate("val", 1, seeds=(0,), scenarios=("change",),
                                       noise=0.0, pairs=32, phase_a=32, phase_b=8,
                                       changed=2, agents=("ceiling",))
        row = report["rows"][0]
        self.assertGreater(row["affected_pairs"], 0)
        self.assertEqual(row["detection_lag"], 0.0)
        self.assertEqual(row["detected"], row["affected_pairs"])

    def test_cli_val_and_test_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "belief.json"
            code = skill_belief.main(["--split", "val", "--worlds", "1", "--seeds", "0",
                                      "--scenarios", "steady", "--noise", "0", "--pairs", "2",
                                      "--phase-a", "4", "--phase-b", "4", "--agents", "belief,ceiling",
                                      "--out", str(out)])
            self.assertEqual(code, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["split"], "val")
            self.assertTrue(report["summary"])
            refused = Path(tmp) / "refused.json"
            code = skill_belief.main(["--split", "test", "--worlds", "1", "--seeds", "0",
                                      "--scenarios", "steady", "--pairs", "2", "--phase-a", "4",
                                      "--phase-b", "4", "--agents", "belief", "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())
        with self.assertRaises(ValueError):
            skill_belief.evaluate("test", 1, seeds=(0,))
        with self.assertRaises(ValueError):
            skill_belief.evaluate("val", 1, seeds=(0,), agents=("unknown",))


if __name__ == "__main__":
    unittest.main()
