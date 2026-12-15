"""Tests for the simple non-AI observation analyst (OBS-005)."""
from __future__ import annotations
import json, tempfile, unittest
from pathlib import Path
from lab import obs_analyst, trace

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "trace"


def insert_evaluator_unavailable(records, index):
    out = []
    for position, record in enumerate(records):
        copy = dict(record)
        if position >= index:
            copy["seq"] += 1
        out.append(copy)
        if position == index - 1:
            previous = records[position]
            out.append({
                "v": 1, "kind": "event", "run": previous["run"],
                "world": previous["world"], "resident": previous["resident"],
                "tick": previous["tick"], "seq": previous["seq"] + 1,
                "type": "unavailable", "view": "evaluator",
                "data": {"reason": "evaluator gap", "what": "truth"}})
    return out


class AnalystTest(unittest.TestCase):
    def test_known_changes_are_detected_and_distinguished(self):
        cases = (("environment", "environment"),
                 ("action", "action_distribution"),
                 ("prediction", "prediction_quality"),
                 ("success", "skill_success"))
        for index, (kind, signal) in enumerate(cases):
            records = obs_analyst.synthetic_trace(kind, changed=True, seed=index)
            self.assertEqual(trace.validate(records), [])
            report = obs_analyst.detect_changes(
                records, window=10, baseline_windows=1, persist=2)
            self.assertEqual({a["signal"] for a in report["alerts"]}, {signal}, kind)
            alert = report["alerts"][0]
            self.assertEqual((alert["kind"], alert["status"], alert["method"]),
                             ("behavior_change", "alert", "effect"))
            self.assertGreaterEqual(alert["effect"], 0.2)
            self.assertIn(alert["confidence"], ("low", "medium", "high"))
            self.assertTrue(alert["alternative_explanations"])
            self.assertTrue(alert["limitations"])
            self.assertTrue(alert["evidence_seqs"])
            by_seq = {record["seq"]: record for record in records}
            for seq in alert["evidence_seqs"]:
                self.assertEqual((by_seq[seq]["kind"], by_seq[seq]["view"]),
                                 ("event", "resident"))
            self.assertEqual(alert["seq_range"],
                             [min(alert["evidence_seqs"]), max(alert["evidence_seqs"])])
            ticks = [by_seq[seq]["tick"] for seq in alert["evidence_seqs"]]
            self.assertEqual(alert["tick_range"], [min(ticks), max(ticks)])
            self.assertEqual(report["signals"][signal]["status"], "ok")

    def test_unchanged_rare_missing_and_held_out_traces(self):
        for seed in (0, 7, 103):
            report = obs_analyst.detect_changes(
                obs_analyst.synthetic_trace("environment", changed=False, seed=seed),
                window=10, baseline_windows=1, persist=2)
            self.assertEqual(report["alerts"], [], seed)
            self.assertEqual({value["status"] for value in report["signals"].values()},
                             {"ok"})
        for rare in (1, 2):
            records = obs_analyst.synthetic_trace(
                "environment", changed=False, seed=5, rare=rare, phases=8)
            self.assertEqual(obs_analyst.detect_changes(
                records, window=10, baseline_windows=1, persist=2)["alerts"], [])
        missing = obs_analyst.synthetic_trace(
            "environment", changed=False, seed=4, missing=True)
        report = obs_analyst.detect_changes(
            missing, window=10, baseline_windows=1, persist=2)
        self.assertEqual(report["alerts"], [])
        self.assertTrue(report["unavailable"])
        for entry in report["unavailable"]:
            self.assertEqual(entry["status"], "unavailable")
        self.assertTrue(any(entry["signal"] == "missing_data"
                            or "gap" in entry["reason"]
                            for entry in report["unavailable"]))
        baseline_missing = obs_analyst.synthetic_trace(
            "environment", changed=False, seed=10, missing=True, missing_phase=0)
        report = obs_analyst.detect_changes(
            baseline_missing, window=10, baseline_windows=1, persist=2)
        self.assertEqual(report["alerts"], [])
        self.assertTrue(report["unavailable"])
        self.assertTrue(any("missing baseline" in entry["reason"]
                            for entry in report["unavailable"]))

    def test_count_window_control_uses_same_evidence_threshold_and_persist(self):
        records = obs_analyst.synthetic_trace("action", changed=True, seed=1)
        effect = obs_analyst.detect_changes(
            records, window=10, baseline_windows=1, threshold=0.2, persist=2)
        control = obs_analyst.count_window_control(
            records, window=10, baseline_windows=1, threshold=0.2, persist=2)
        self.assertEqual({a["signal"] for a in effect["alerts"]},
                         {"action_distribution"})
        self.assertEqual({a["signal"] for a in control["alerts"]},
                         {"action_distribution"})
        alert = control["alerts"][0]
        self.assertEqual((alert["method"], alert["threshold"]), ("count", 0.2))
        self.assertGreaterEqual(alert["statistic"], 0.2)
        self.assertTrue(alert["alternative_explanations"])
        self.assertEqual(alert["tick_range"], effect["alerts"][0]["tick_range"])

    def test_evaluator_truth_is_ignored_and_real_traces_reviewed(self):
        records = obs_analyst.synthetic_trace("environment", changed=True, seed=0)
        episode = trace.load_jsonl(FIXTURES / "e3a_demo.jsonl")[0]["data"]
        base_tick, base_seq = records[-1]["tick"], records[-1]["seq"]
        tail = [{
            "v": 1, "kind": "snapshot", "run": records[0]["run"],
            "world": records[0]["world"], "resident": records[0]["resident"],
            "tick": base_tick, "seq": base_seq + 1, "type": "snapshot",
            "view": "evaluator",
            "data": {"rules": [{"condition": (i + 1) % 8, "target": i,
                                "value": i % 2} for i in range(8)]}},
            {"v": 1, "kind": "event", "run": records[0]["run"],
             "world": records[0]["world"], "resident": records[0]["resident"],
             "tick": base_tick, "seq": base_seq + 2, "type": "episode",
             "view": "evaluator", "data": episode},
            {"v": 1, "kind": "event", "run": records[0]["run"],
             "world": records[0]["world"], "resident": records[0]["resident"],
             "tick": base_tick, "seq": base_seq + 3, "type": "unavailable",
             "view": "evaluator", "data": {"reason": "truth unavailable"}}]
        with_eval = list(records) + tail
        trace.validate(with_eval)
        base = obs_analyst.detect_changes(
            records, window=10, baseline_windows=1, persist=2)
        with_truth = obs_analyst.detect_changes(
            with_eval, window=10, baseline_windows=1, persist=2)
        self.assertEqual(base, with_truth)
        self.assertTrue(with_truth["alerts"])
        self.assertEqual(
            obs_analyst.evidence_review(with_eval)["evaluator_ignored"], 3)
        action = obs_analyst.synthetic_trace("action", changed=True, seed=1)
        inserted = insert_evaluator_unavailable(action, 130)
        trace.validate(inserted)
        report = obs_analyst.detect_changes(
            inserted, window=10, baseline_windows=1, persist=2)
        self.assertEqual({a["signal"] for a in report["alerts"]},
                         {"action_distribution"})
        self.assertEqual(report["unavailable"], [])
        i0 = trace.load_jsonl(FIXTURES / "i0_demo.jsonl")
        review = obs_analyst.evidence_review(i0)
        self.assertEqual(review["evaluator_ignored"], 1)
        self.assertEqual(review["evidence"]["environment"]["seqs"], [1])
        self.assertNotIn(0, review["evidence"]["environment"]["seqs"])
        self.assertEqual(review["evidence"]["action_distribution"]["seqs"], [4])
        self.assertEqual(review["evidence"]["prediction_quality"]["seqs"], [5])
        self.assertEqual(review["evidence"]["skill_success"]["seqs"], [5])
        e3 = trace.load_jsonl(FIXTURES / "e3a_demo.jsonl")
        e3_review = obs_analyst.evidence_review(e3)
        self.assertEqual(e3_review["evaluator_ignored"], 1)
        self.assertEqual(e3_review["evidence"]["environment"]["seqs"], [1, 4])
        self.assertEqual(e3_review["evidence"]["action_distribution"]["seqs"], [2, 5])
        self.assertEqual(e3_review["evidence"]["skill_success"]["seqs"], [3, 6])
        self.assertEqual(e3_review["evidence"]["prediction_quality"]["samples"], 0)

    def test_pilot_reports_required_metrics_and_real_traces(self):
        pilot = obs_analyst.pilot_report()
        self.assertEqual(pilot["split"], "val+synthetic")
        self.assertEqual((pilot["config"]["threshold"], pilot["config"]["persist"]),
                         (0.2, 2))
        for method in ("effect", "count"):
            metrics = pilot["methods"][method]["metrics"]
            for key in ("false_alarms", "missed_events", "delay_ticks",
                        "uncertainty", "cpu_us", "peak_rss_kib"):
                self.assertIn(key, metrics)
            self.assertGreaterEqual(metrics["scenarios"], 15)
            self.assertGreater(metrics["cpu_us"], 0.0)
            self.assertGreater(metrics["peak_rss_kib"], 0)
            by_name = {item["name"]: item
                       for item in pilot["methods"][method]["scenarios"]}
            for name in ("environment_change", "action_change", "prediction_change",
                         "success_change", "near_threshold_above", "held_out_change"):
                self.assertEqual(by_name[name]["missed"], 0, (method, name))
            self.assertGreater(by_name["missing_data"]["unavailable"], 0)
            self.assertGreater(by_name["missing_baseline"]["unavailable"], 0)
        effect_scenarios = {item["name"]: item for item in
                            pilot["methods"]["effect"]["scenarios"]}
        control_scenarios = {item["name"]: item for item in
                             pilot["methods"]["count"]["scenarios"]}
        self.assertEqual(effect_scenarios["action_spread_change"]["missed"], 0)
        self.assertEqual(control_scenarios["action_spread_change"]["missed"], 1)
        self.assertEqual(pilot["real"]["i0_demo"]["review"]["evaluator_ignored"], 1)
        self.assertEqual(pilot["real"]["i0_demo"]["review"]["evidence"]
                         ["environment"]["seqs"], [1])
        self.assertTrue(pilot["real"]["i0_demo"]["unavailable"])
        self.assertIn("e3a_demo", pilot["real"])
        summary = {
            "methods": {method: pilot["methods"][method]["metrics"]
                        for method in ("effect", "count")},
            "real": {name: {"evaluator_ignored": value["review"]["evaluator_ignored"],
                            "evidence_samples": {
                                signal: value["review"]["evidence"][signal]["samples"]
                                for signal in obs_analyst.SIGNALS}}
                     for name, value in pilot["real"].items()},
        }
        print("manifest", json.dumps(summary, sort_keys=True))

    def test_cli_refuses_test_split(self):
        records = obs_analyst.synthetic_trace("environment", changed=False, seed=0)
        test_records = [dict(record, world="synthetic:test") for record in records]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.jsonl"
            path.write_text("\n".join(json.dumps(record, sort_keys=True)
                                      for record in test_records) + "\n",
                            encoding="utf-8")
            with self.assertRaises(SystemExit):
                obs_analyst.main(["--trace", str(path)])


if __name__ == "__main__":
    unittest.main()
