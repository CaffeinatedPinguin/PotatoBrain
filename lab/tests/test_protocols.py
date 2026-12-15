"""Protocol tests: E4 adaptation, new-skill speed, W3 retention and isolated evaluation."""
from __future__ import annotations
import json, pickle, tempfile, unittest
from pathlib import Path
from unittest import mock
from lab import e4_protocol, protocols, skill_retention
from lab.e4 import TICKS
from lab.protocols import frozen_check
from lab.skill import world
from lab.skill_agents import ModelAgent
from lab.skill_tasks import practice, tasks


class E4ProtocolTest(unittest.TestCase):
    def test_schedule_observation_and_refusals(self):
        episode, changes = e4_protocol.scheduled_episode("val", 0)
        self.assertEqual((episode, changes), (e4_protocol.scheduled_episode("val", 0)[0], ((500, "change"), (1500, "reversal"))))
        self.assertEqual(episode.length, TICKS)
        self.assertEqual({episode.observation(t) for t in range(episode.length)}, {(0,)})
        first, second = episode.rules[0], episode.rules[500]
        self.assertNotEqual(first, second)
        self.assertTrue(all(episode.rules[t] == first for t in list(range(500)) + list(range(1500, TICKS))))
        self.assertTrue(all(episode.rules[t] == second for t in range(500, 1500)))
        for call in (lambda: e4_protocol.scheduled_episode("test", 0), lambda: e4_protocol.scheduled_episode("val", 0, segments=(1, 2))):
            with self.assertRaises(ValueError): call()

    def test_evaluation_without_feedback_never_trains(self):
        episode, changes = e4_protocol.scheduled_episode("val", 1)
        agent = e4_protocol.BanditAgent(8, seed=0); before = list(agent.values)
        rewards, tally, trace, _ = e4_protocol.play(agent, episode, changes, feedback=False)
        self.assertEqual((agent.updates, tally.updates, tally.lived, len(rewards)), (0, 0, TICKS, TICKS))
        self.assertEqual(agent.values, before)
        self.assertEqual(trace, e4_protocol.play(e4_protocol.BanditAgent(8, seed=0), episode, changes, feedback=False)[2])
        _, trained, _, _ = e4_protocol.play(agent, episode, changes, feedback=True)
        self.assertEqual((agent.updates, trained.updates), (TICKS, TICKS)); self.assertNotEqual(agent.values, before)

    def test_metrics_n_a_reversal_reset_continue_determinism_and_cli(self):
        report = e4_protocol.evaluate("val", 1, ("learning", "frozen", "reference", "from_scratch"), 0)
        summary = {row["agent"]: row for row in report["summary"]}
        self.assertEqual(report["target"], 0.8); self.assertGreater(summary["reference"]["accuracy_median"], 0.9)
        self.assertTrue(summary["reference"]["recovery_median"]["change"] is not None)
        self.assertGreater(summary["frozen"]["never_recovered"]["change"], 0)
        self.assertGreater(summary["frozen"]["not_applicable"]["reversal"], 0)
        self.assertIsNone(summary["frozen"]["recovery_median"]["reversal"])
        frozen_events = [e for row in report["rows"] if row["agent"] == "frozen" for e in row["events"]]
        self.assertTrue(any(e["status"] == "not_applicable" for e in frozen_events))
        rows = {row["agent"]: row for row in report["rows"]}
        self.assertEqual((rows["learning"]["resets"], rows["from_scratch"]["resets"]), (0, 2))
        self.assertTrue(all(len(e["curves"]) == len(e4_protocol.OFFSETS) for row in report["rows"] for e in row["events"]))
        self.assertEqual(e4_protocol.evaluate("val", 1, ("learning",), 0)["rows"][0]["trace_sha256"],
                         e4_protocol.evaluate("val", 1, ("learning",), 0)["rows"][0]["trace_sha256"])
        cont = e4_protocol.evaluate("val", 2, ("learning",), 0, continue_state=True)["rows"][1]
        fresh = e4_protocol.evaluate("val", 2, ("learning",), 0, continue_state=False)["rows"][1]
        self.assertGreater(cont["model_state"]["updates"], fresh["model_state"]["updates"])
        with tempfile.TemporaryDirectory() as folder:
            out, bad = Path(folder) / "e4.json", Path(folder) / "bad.json"
            self.assertEqual(e4_protocol.main(["--split", "val", "--episodes", "1", "--agents", "learning", "--out", str(out)]), 0)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["split"], "val")
            self.assertEqual(e4_protocol.main(["--split", "test", "--episodes", "1", "--out", str(bad)]), 2)
            self.assertFalse(bad.exists())


class NewSkillTest(unittest.TestCase):
    def test_frozen_check_and_matched_new_task_experience(self):
        env, agent = world("val", 0), ModelAgent(0)
        for item, op in practice("val", 0, 4): agent.observe(item, op, env.apply(item, op))
        before = pickle.dumps(agent); frozen_check(agent, env, tasks("val", 0, 2, 1), depth=2)
        self.assertEqual(pickle.dumps(agent), before)
        report = protocols.evaluate_new_skill("val", 1, 1, (0,), 8, (4,), 2)
        self.assertEqual([r["agent"] for r in report["summary"]], ["experienced", "fresh"])
        rows = {r["agent"]: r for r in report["rows"]}
        self.assertEqual((rows["experienced"]["experiences_a"], rows["fresh"]["experiences_a"]), (8, 0))
        self.assertEqual((rows["experienced"]["experiences_b"], rows["fresh"]["experiences_b"]), (4, 4))
        self.assertEqual((rows["experienced"]["updates"], rows["fresh"]["updates"]), (12, 4))
        self.assertTrue(all(r["old_before"] is not None and r["old_after"] is not None for r in report["rows"]))
        for row in report["rows"]:
            self.assertIn("threshold_bracket", row); self.assertIn("reached_target", row)
            self.assertGreater(row["state_bytes"], 0); self.assertGreater(row["decisions"], 0)
            self.assertGreaterEqual(row["eval_cpu_us"], 0); self.assertGreaterEqual(row["act_cpu_us"], 0)
        for line in report["summary"]:
            self.assertNotIn("experiences_to_threshold_median", line)
            self.assertEqual(line["threshold_budget"], 4)
            self.assertEqual(sum(line["brackets"].values()), line["runs"])
            self.assertEqual(line["never_reached"], line["brackets"].get(">4", 0))
            self.assertEqual(set(line["target_fraction_by_chunk"]), {"4"})
            self.assertEqual(line["target_counts_by_chunk"]["4"],
                             round(line["target_fraction_by_chunk"]["4"] * line["runs"]))
            self.assertGreater(line["state_bytes_median"], 0)
        with self.assertRaises(ValueError): protocols.evaluate_new_skill("test", 1, 1, (0,), 4, (2,), 2)


class RetentionTest(unittest.TestCase):
    def test_factors_counts_replay_cap_median_loss_scratch_and_refusals(self):
        report = skill_retention.evaluate("val", 1, (0,), 8, 1, 2, (0, 4), (0, 4), (0, 2), (0, 32), 4)
        self.assertEqual(report["replay_cap"], 32)
        self.assertIn("runner sanity", report["time_arm"])
        rows = {(r["factor"], r["level"], r["replays_requested"]): r for r in report["rows"]}
        time_row, exp_row, conflict = rows[("time", 4, 0)], rows[("experiences", 4, 32)], rows[("interference", 2, 0)]
        self.assertTrue(time_row["runner_sanity"]); self.assertFalse(exp_row["runner_sanity"])
        self.assertEqual((time_row["idle_steps"], time_row["lived"], time_row["replays"], time_row["updates"], time_row["new_experiences"]), (4, 8, 0, 8, 0))
        self.assertEqual((exp_row["lived"], exp_row["replays"], exp_row["updates"]), (12, 8, 20))
        self.assertLessEqual(exp_row["replays"], 32); self.assertIn("state_bytes", exp_row)
        self.assertIsNotNone(exp_row["new_rate_pre"]); self.assertIsNotNone(exp_row["new_rate_post"])
        self.assertNotIn("interference_blocks_new", exp_row)
        self.assertEqual((conflict["interference_changed"], conflict["new_experiences"], conflict["lived"]), (2, 4, 12))
        for row in report["rows"]:
            if row["failure_to_learn"]:
                self.assertTrue(row["scratch_new_rate"] is not None and row["scratch_new_rate"] >= 0.8)
            if row["new_task_inconclusive"]:
                self.assertTrue(row["scratch_new_rate"] is not None and row["scratch_new_rate"] < 0.8)
            if row["new_rate_pre"] is not None and row["scratch_new_rate"] is not None and row["new_rate_pre"] < 0.8:
                self.assertTrue(row["failure_to_learn"] or row["new_task_inconclusive"])
        for line in report["summary"]:
            self.assertIn("loss_median", line); self.assertIn("loss_fraction", line)
            self.assertIn("old_after_min", line); self.assertIn("old_after_max", line)
            self.assertIn("new_rate_pre_min", line); self.assertIn("new_rate_post_max", line)
            self.assertEqual(line["runner_sanity"], line["factor"] == "time")
        self.assertEqual(report["loss_shown"], any(line["loss_shown"] for line in report["summary"]))
        self.assertEqual(report["consolidation_justified"], report["loss_shown"])
        with self.assertRaises(ValueError): skill_retention.evaluate("val", 1, (0,), 8, 1, 2, (0,), (0,), (0,), (33,), 4)
        with self.assertRaises(ValueError): skill_retention.evaluate("test", 1, (0,), 4, 1, 2, (0,), (0,), (0,), (0,), 4)

    def test_replay_checks_new_task_after_replay(self):
        observed, calls, keep = {}, [], []
        original_observe = ModelAgent.observe
        def observe(self_agent, item, op, result):
            keep.append(self_agent)
            observed[id(self_agent)] = observed.get(id(self_agent), 0) + 1
            return original_observe(self_agent, item, op, result)
        original_check = skill_retention.frozen_check
        def check(agent, env, task_list, depth=4, timing=None):
            calls.append(observed.get(id(agent), 0))
            return original_check(agent, env, task_list, depth, timing)
        with mock.patch.object(ModelAgent, "observe", observe), mock.patch.object(skill_retention, "frozen_check", check):
            skill_retention.evaluate("val", 1, (0,), 4, 1, 2, (0,), (2,), (0,), (4,), 2)
        self.assertEqual(calls.count(10), 3)


if __name__ == "__main__":
    unittest.main()
