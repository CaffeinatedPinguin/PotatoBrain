"""Acceptance tests for E5a3: uncertainty-driven active probing and persistent memory."""
from __future__ import annotations
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from lab import e5a_acquire, grid
from lab.e5a import E5a


def _obs(active=0, need=0, last=3, bumped=0, reaction=0):
    return (0,) * grid.VIEW_SIZE + (active, need, last, bumped, reaction)


class AcquireTest(unittest.TestCase):
    def test_test_split_is_refused_and_val_cli_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = e5a_acquire.main(["--split", "test", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
            with self.assertRaises(ValueError):
                e5a_acquire.evaluate("test", episodes=1, seeds=(0,))
            with self.assertRaises(ValueError):
                e5a_acquire.run(E5a(9, delivered=False), ("acquire",), "test", 1, (0,))
            accepted = Path(tmp) / "val.json"
            code = e5a_acquire.main(["--split", "val", "--episodes", "1", "--seeds", "0",
                                     "--agents", "acquire", "--out", str(accepted)])
            self.assertEqual(code, 0)
            report = json.loads(accepted.read_text(encoding="utf-8"))
            self.assertEqual(report["split"], "val")
            self.assertEqual(report["agents"], ["acquire"])
            self.assertEqual(len(report["rows"]), 1)

    def test_uncertainty_bucket_selects_information_action_and_state_persists(self):
        agent = e5a_acquire.AcquireAgent(seed=0)
        agent.objects = {(1, 1): 0, (2, 2): 1}
        agent.features = {}
        agent.weights = [-20.0, 20.0, 0.0]
        self.assertEqual(agent._uncertainty_bucket(), 1)
        self.assertEqual(agent._choose_probe(), (1, True))
        self.assertEqual(list(agent.bucket_decisions), [0, 1, 0])
        self.assertEqual(list(agent.bucket_probes), [0, 1, 0])
        agent.features = {0: 1}
        self.assertEqual(agent._uncertainty_bucket(), 0)
        self.assertEqual(agent._choose_probe(), (0, False))
        self.assertEqual(list(agent.bucket_decisions), [1, 1, 0])
        agent.weights = [0.5, -0.25, 1.0]
        agent.baseline = 0.4
        agent.updates = 0
        agent._decisions = [(1, 1, 0.3)]
        agent._updated = False
        agent.observe(1, True)
        self.assertEqual(agent.updates, 1)
        self.assertNotEqual(agent.weights, [0.5, -0.25, 1.0])
        saved = (list(agent.weights), agent.baseline, agent.updates)
        agent.reset()
        self.assertEqual((agent.weights, agent.baseline, agent.updates), saved)
        self.assertEqual((agent.features, agent.objects, agent._walls), ({}, {}, set()))

    def test_act_declines_one_appearance_without_blocking_another(self):
        agent = e5a_acquire.AcquireAgent(seed=0)
        agent.objects = {(1, 0): 0, (2, 0): 1}
        agent.features = {}
        agent.weights = [20.0, -20.0, 0.0]
        agent.act(_obs())
        self.assertEqual(agent.decision_count, 1)
        self.assertEqual(list(agent.bucket_decisions), [0, 1, 0])
        self.assertEqual(list(agent.bucket_probes), [0, 0, 0])
        self.assertIn(0, agent._declined)
        agent.act(_obs())
        self.assertEqual(agent.decision_count, 2)
        self.assertEqual(list(agent.bucket_decisions), [1, 1, 0])
        self.assertEqual(list(agent.bucket_probes), [1, 0, 0])
        self.assertEqual(agent._pending, 1)

    def test_bump_replans_pending_without_resampling(self):
        agent = e5a_acquire.AcquireAgent(seed=0)
        agent.objects = {(1, 0): 0}
        agent.features = {}
        agent.weights = [20.0, 0.0, 0.0]
        agent.act(_obs())
        self.assertEqual((agent.decision_count, agent._pending), (1, 0))
        agent.act(_obs(last=grid.FORWARD, bumped=1))
        self.assertEqual(agent.decision_count, 1)
        self.assertEqual(len(agent._decisions), 1)
        self.assertEqual(agent._pending, 0)
        self.assertEqual(list(agent.bucket_decisions), [1, 0, 0])

    def test_small_val_run_is_deterministic_and_reports_separate_costs(self):
        report = e5a_acquire.evaluate("val", episodes=20, seeds=(0,),
                                      agents=("acquire", "acquire_reset"))
        rows = {row["agent"]: row for row in report["rows"]}
        repeat = e5a_acquire.evaluate("val", episodes=20, seeds=(0,),
                                      agents=("acquire",))["rows"][0]
        for key in ("success", "ticks", "trace_sha256", "weights", "updates", "memory_size"):
            self.assertEqual(rows["acquire"][key], repeat[key])
        self.assertEqual(rows["acquire"]["experiences"], rows["acquire"]["ticks"])
        self.assertEqual(rows["acquire"]["replays"], 0.0)
        self.assertGreater(rows["acquire"]["updates"], 0.0)
        self.assertEqual(rows["acquire_reset"]["updates"], 0.0)
        self.assertGreater(rows["acquire"]["cpu_us_per_tick"], 0.0)
        self.assertGreater(rows["acquire"]["memory_size"], 0.0)
        self.assertGreater(sum(rows["acquire"]["bucket_decisions"]), 0)
        self.assertEqual(len(rows["acquire"]["bucket_probes"]), 3)
        self.assertIn("acquire-acquire_reset", report["paired"])
        self.assertEqual(set(report["paired"]["acquire-acquire_reset"]),
                         {"success", "out_of_view", "probes_before_need"})
        self.assertEqual(len(report["medians"]), 2)
        names = set(e5a_acquire.AGENT_NAMES)
        self.assertTrue({"acquire", "learner", "learner_reset", "retry_planner",
                         "cheap_automaton", "random", "probe_reference",
                         "privileged"} <= names)
        self.assertTrue(e5a_acquire.AGENT_FACTORIES["probe_reference"](0).scripted)
        self.assertTrue(e5a_acquire.AGENT_FACTORIES["privileged"](0).privileged)
        self.assertFalse(hasattr(e5a_acquire.AcquireAgent(0), "set_episode"))


if __name__ == "__main__":
    unittest.main()
