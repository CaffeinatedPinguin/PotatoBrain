"""Belief-currency pilot: confidence/decay mechanism, controls, determinism and test refusal."""

import inspect
import json
import tempfile
import unittest
from pathlib import Path

from lab import skill_belief
from lab.skill import practice_items, world
from lab.skill_agents import IdealAgent
from lab.skill_tasks import practice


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


class BeliefCurrency2Test(unittest.TestCase):
    def test_confidence_and_age_ablations_differ_on_the_same_sequence(self):
        item, old, new = (0,) * 8, (1,) + (0,) * 7, (0, 1) + (0,) * 6
        other = (1,) * 8

        def aged(confidence, age):
            agent = skill_belief.BeliefAgent(0, capacity=2, start=2, stale_age=2,
                                             confidence=confidence, age=age)
            agent.observe(item, 0, old)
            for _ in range(3):
                agent.observe(other, 1, other)
            agent.observe(item, 0, new)
            return agent

        both = aged(True, True)  # extra age penalty: confidence 2 -> 0, replace
        self.assertEqual(both.predict(item, 0), new)
        self.assertEqual((both.decays, both.rejected), (1, 0))
        conf = aged(True, False)  # no age penalty: confidence 2 -> 1, reject
        self.assertEqual(conf.predict(item, 0), old)
        self.assertEqual((conf.decays, conf.rejected), (0, 1))
        conf.observe(item, 0, new)
        self.assertEqual(conf.predict(item, 0), new)
        self.assertEqual(conf.decays, 1)
        age = aged(False, True)  # age only: stale contradiction replaces in one hit
        self.assertEqual(age.predict(item, 0), new)
        self.assertEqual((age.decays, age.rejected), (1, 0))

        fresh_age = skill_belief.BeliefAgent(0, capacity=2, start=2, stale_age=2,
                                             confidence=False, age=True)
        fresh_age.observe(item, 0, old)
        fresh_age.observe(item, 0, new)
        self.assertEqual(fresh_age.predict(item, 0), old)
        self.assertEqual(fresh_age.rejected, 1)
        none = skill_belief.BeliefAgent(0, capacity=4, start=4,
                                        confidence=False, age=False)
        for _ in range(4):
            none.observe(item, 0, old)
        none.observe(item, 0, new)
        self.assertEqual(none.predict(item, 0), new)
        self.assertEqual((none.decays, none.rejected), (1, 0))

    def test_v2_streams_unseen_probes_and_rare_contradictions(self):
        base = practice("val", 0, 32)
        probes = skill_belief.unseen_pairs("val", 0, base, 32)
        seen = {item for item, _ in base}
        self.assertEqual(len(probes), 32)
        self.assertTrue(all(item not in seen for item, _ in probes))
        unseen = sorted(practice_items("val", 0) - seen)
        self.assertTrue({item for item, _ in probes} <= set(unseen))
        self.assertNotEqual({item for item, _ in probes}, set(unseen[:4]))
        self.assertEqual(probes, skill_belief.unseen_pairs("val", 0, base, 32))
        self.assertEqual(skill_belief.unseen_pairs("val", 0, practice("val", 0, 128), 32), [])
        phases, env_a, env_b = skill_belief.stream2(
            "val", 0, "rare", noise=0.0, pairs=32, phase_a=32, phase_b=96, changed=8)
        affected = {pair for pair in base if env_a.apply(*pair) != env_b.apply(*pair)}
        self.assertGreater(len(affected), 0)
        normal, _, _ = skill_belief.stream2(
            "val", 0, "return", noise=0.0, pairs=32, phase_a=32, phase_b=96, changed=8)
        rare_count = sum((item, op) in affected for item, op, _ in phases[1])
        normal_count = sum((item, op) in affected for item, op, _ in normal[1])
        self.assertEqual(rare_count, len(affected))
        self.assertGreater(normal_count, rare_count)
        base8 = practice("val", 0, 8)
        seen8 = {item for item, _ in base8}
        returned, _, _ = skill_belief.stream2(
            "val", 0, "return", noise=0.0, pairs=8, phase_a=16, phase_b=16, changed=8)
        self.assertEqual(len(returned), 3)
        self.assertEqual({item for phase in returned for item, _, _ in phase}, seen8)

    def test_v2_evaluate_ablation_equivalence_unseen_return_and_cli_refusal(self):
        report = skill_belief.evaluate_v2(
            "val", 1, seeds=(0,), scenarios=("steady_hard", "rare", "return"),
            pairs=8, phase_a=16, phase_b=16, changed=8,
            agents=("overwrite", "belief_both", "belief_conf", "belief_age",
                    "belief_none", "ceiling"))
        self.assertEqual(len(report["rows"]), 3 * 6)
        index = {(row["scenario"], row["agent"]): row for row in report["rows"]}
        fields = ("updates", "false_decays", "retention", "adoption", "prediction",
                  "unseen", "detection_lag", "return_lag", "scratch_lag")
        for scenario in ("steady_hard", "rare", "return"):
            overwrite = index[(scenario, "overwrite")]
            none = index[(scenario, "belief_none")]
            for key in fields:
                self.assertEqual(none[key], overwrite[key], (scenario, key))
            self.assertIsNotNone(index[(scenario, "ceiling")]["unseen"])
            self.assertEqual(index[(scenario, "ceiling")]["unseen"], 1.0)
            if scenario != "return":
                self.assertIsNone(index[(scenario, "belief_both")]["scratch"])
                self.assertIsNone(index[(scenario, "belief_both")]["return_lag"])
            if scenario == "steady_hard":
                self.assertIsNone(overwrite["false_decays"])
                self.assertIsNone(index[(scenario, "ceiling")]["false_decays"])
            else:
                self.assertIsNotNone(overwrite["false_decays"])
        returned = index[("return", "ceiling")]
        self.assertEqual(returned["return_lag"], 0.0)
        self.assertEqual(returned["scratch_lag"], 0.0)
        belief_return = index[("return", "belief_both")]
        self.assertIsNotNone(belief_return["return_lag"])
        self.assertIsNotNone(belief_return["scratch_lag"])
        self.assertEqual(belief_return["scratch"]["experiences"], 16)
        self.assertEqual(index[("return", "belief_both")]["experiences"], 48)
        with tempfile.TemporaryDirectory() as tmp:
            out, refused = Path(tmp) / "v2.json", Path(tmp) / "refused.json"
            code = skill_belief.main([
                "--suite", "currency2", "--split", "val", "--worlds", "1", "--seeds", "0",
                "--scenarios", "rare", "--pairs", "8", "--phase-a", "16", "--phase-b", "16",
                "--changed", "8", "--agents", "belief_both,ceiling", "--out", str(out)])
            self.assertEqual(code, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["scenarios"], ["rare"])
            self.assertTrue(data["summary"])
            code = skill_belief.main([
                "--suite", "currency2", "--split", "test", "--worlds", "1", "--seeds", "0",
                "--scenarios", "rare", "--pairs", "8", "--phase-a", "16", "--phase-b", "16",
                "--changed", "8", "--agents", "belief_both", "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())
            noisy = Path(tmp) / "noisy.json"
            code = skill_belief.main([
                "--suite", "currency2", "--split", "val", "--noise", "0.9", "--worlds", "1",
                "--seeds", "0", "--scenarios", "rare", "--pairs", "8", "--phase-a", "16",
                "--phase-b", "16", "--changed", "8", "--agents", "belief_both",
                "--out", str(noisy)])
            self.assertEqual(code, 2)
            self.assertFalse(noisy.exists())
        with self.assertRaises(ValueError):
            skill_belief.evaluate_v2("test", 1, seeds=(0,))
        with self.assertRaises(ValueError):
            skill_belief.evaluate_v2("val", 1, seeds=(0,), agents=("unknown",))


if __name__ == "__main__":
    unittest.main()
