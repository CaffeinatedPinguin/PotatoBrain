"""W12 evidence screening: accumulated contradictions, shared streams, unseen pairs."""
import json
import tempfile
import unittest
from pathlib import Path
from lab import skill_evidence
from lab.skill import world
from lab.skill_context import ContextAgent
from lab.skill_evidence import AGENTS, EVIDENCE, EvidenceAgent, fresh_probes, stream
from lab.skill_tasks import practice
from lab.skill_transfer import target_world


class EvidenceTest(unittest.TestCase):
    def test_contradictions_accumulate_agree_resets_and_w1_is_unchanged(self):
        env_a, env_b = world("val", 0), target_world("val", 0, 4)
        item, op = next((i, o) for i, o in practice("val", 0, 64)
                        if env_a.apply(i, o) != env_b.apply(i, o))
        old, new = env_a.apply(item, op), env_b.apply(item, op)
        agent = EvidenceAgent(0, evidence=EVIDENCE)
        agent.observe(item, op, old)
        for _ in range(EVIDENCE - 1): agent.observe(item, op, new)
        self.assertEqual((agent.contexts, agent.switches), (1, 0))
        agent.observe(item, op, old)
        for _ in range(EVIDENCE - 1): agent.observe(item, op, new)
        self.assertEqual((agent.contexts, agent.switches), (1, 0))
        agent.observe(item, op, new)
        self.assertEqual((agent.contexts, agent.switches), (2, 1))
        self.assertEqual(agent.predict(item, op), new)
        w1 = ContextAgent(0)
        w1.observe(item, op, old); w1.observe(item, op, new)
        self.assertEqual(w1.contexts, 2)

    def test_stream_has_four_phases_new_items_and_fresh_probes(self):
        phases = stream("val", 0, 0.0, True, pairs=4, visits=2, new_visits=1)
        self.assertEqual([p for p, _, _ in phases], ["A1", "B", "A2", "N"])
        self.assertEqual([len(o) for _, _, o in phases], [8, 8, 8, 4])
        seen = {item for _, _, obs in phases[:3] for item, _, _ in obs}
        fresh = {item for item, _, _ in phases[3][2]}
        self.assertEqual(len(seen), 4); self.assertTrue(fresh.isdisjoint(seen))
        silent = stream("val", 0, 1.0, False, pairs=2, visits=1, new_visits=1)
        self.assertTrue(all(result == item for _, _, obs in silent for item, _, result in obs))
        base = {item for item, _ in practice("val", 0, 128)}
        self.assertTrue(all(item not in base for item, _ in fresh_probes("val", 0, 8)))


class EvaluateTest(unittest.TestCase):
    def test_small_run_shares_stream_reports_variants_and_refuses_test(self):
        calls, original = [], skill_evidence.stream
        def spy(*args, **kwargs):
            calls.append(args); return original(*args, **kwargs)
        skill_evidence.stream = spy
        try:
            report = skill_evidence.evaluate(
                "val", 1, seeds=(0,), noises=(0.0,), pairs=4, visits=4, chunks=(2, 4),
                tasks=1, depth=2, changed=4, evidence=2)
        finally:
            skill_evidence.stream = original
        self.assertEqual(len(calls), 2)  # steady and change; agents and seeds share it
        self.assertEqual(set(report["agents"]), set(AGENTS))
        self.assertEqual(len(report["rows"]), 2 * len(AGENTS))
        ideal = [r for r in report["summary"] if r["agent"] == "ideal" and r["scenario"] == "change"][0]
        self.assertEqual((ideal["prediction_a"], ideal["fresh_after_n"], ideal["tasks_b"],
                          ideal["tasks_a_in_b"]), (1.0, 1.0, 1.0, 1.0))
        evidence = [r for r in report["summary"] if r["agent"] == "evidence" and r["scenario"] == "change"][0]
        self.assertIsNotNone(evidence["learn_ms_mean"]); self.assertIsNotNone(evidence["learn_ms_max"])
        self.assertTrue(report["thresholds"])
        with self.assertRaises(ValueError):
            skill_evidence.evaluate("test", 1, seeds=(0,), noises=(0.0,), tasks=0,
                                    pairs=2, visits=1, chunks=(1,))

    def test_cli_writes_a_report_outside_the_repo(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "w12.json"
            code = skill_evidence.main([
                "--split", "val", "--worlds", "1", "--seeds", "0", "--noises", "0",
                "--pairs", "2", "--visits", "1", "--chunks", "1", "--tasks", "0",
                "--depth", "2", "--out", str(out)])
            self.assertEqual(code, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["split"], "val")
            self.assertEqual(report["evidence"], EVIDENCE)
            self.assertTrue(report["summary"])


if __name__ == "__main__":
    unittest.main()
