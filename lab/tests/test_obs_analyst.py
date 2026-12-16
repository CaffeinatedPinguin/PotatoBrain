"""Tests for the simple non-AI observation analyst (OBS-005)."""
from __future__ import annotations
import contextlib, io, json, tempfile, unittest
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

    def test_prediction_pairing_repeated_actions_and_gaps(self):
        buffer = io.StringIO()
        writer = trace.TraceWriter(buffer, "pair", "val:0", "r", clock=None)
        item = [1, 0]
        writer.event("prediction", 0, {"item": item, "op": 0, "prediction": [1]})
        latest = writer.event("prediction", 0, {"item": item, "op": 0,
                                                "prediction": [0]})
        writer.event("outcome", 0, {"item": item, "op": 0, "result": [1]})
        second = writer.event("prediction", 1, {"item": item, "op": 0,
                                                "prediction": [0]})
        writer.event("action", 1, {"item": item, "goal": [1, 1], "action": 0,
                                   "proposed": 0, "forced": False})
        writer.event("outcome", 1, {"item": item, "op": 0, "result": [0]})
        writer.event("prediction", 2, {"item": item, "op": 0, "prediction": [1]})
        writer.gap(2, "dropped", missing=2, view="resident")
        writer.event("outcome", 2, {"item": item, "op": 0, "result": [1]})
        fresh = writer.event("prediction", 3, {"item": item, "op": 0,
                                               "prediction": [1]})
        writer.event("outcome", 3, {"item": item, "op": 0, "result": [1]})
        records = trace.read_jsonl(buffer.getvalue().splitlines())
        self.assertEqual(trace.validate(records), [(7, 8)])
        extracted = obs_analyst.extract_evidence(records)
        scores = extracted["signals"]["prediction_quality"]
        self.assertEqual([entry["value"] for entry in scores], [0.0, 1.0, 1.0])
        self.assertEqual([entry["prediction_seq"] for entry in scores],
                         [latest, second, fresh])
        self.assertEqual(extracted["pairing"], {
            "predictions": 5, "matched": 3, "superseded": 1, "gap_cleared": 1,
            "unmatched_outcomes": 1, "unconsumed": 0})
        self.assertTrue(any("sequence gap" in item["reason"]
                            for item in extracted["missing"]))
        self.assertTrue(any(item["signal"] == "prediction_quality"
                            for item in extracted["missing"]))
        review = obs_analyst.evidence_review(records)
        self.assertEqual(review["pairing"]["matched"], 3)
        report = obs_analyst.detect_changes(records, window=2, baseline_windows=1,
                                            persist=1)
        self.assertTrue(any(entry["status"] == "unavailable"
                            for entry in report["unavailable"]))

    def test_unavailable_prediction_and_result_block_keys(self):
        buffer = io.StringIO()
        writer = trace.TraceWriter(buffer, "block", "val:0", "r", clock=None)
        item_a, item_b, item_c = [1, 0], [2, 0], [3, 0]
        writer.event("unavailable", 0, {"item": item_a, "op": 0, "what": "prediction"})
        writer.event("outcome", 0, {"item": item_a, "op": 0, "result": [1]})
        writer.event("prediction", 1, {"item": item_b, "op": 0, "prediction": [1]})
        writer.event("unavailable", 1, {"item": item_b, "op": 0, "what": "result"})
        writer.event("outcome", 1, {"item": item_b, "op": 0, "result": [1]})
        writer.event("unavailable", 2, {"item": item_c, "op": 0, "what": "result"})
        writer.event("outcome", 2, {"item": item_c, "op": 0, "result": [1]})
        writer.event("prediction", 3, {"item": [4, 0], "op": 0, "prediction": [1]})
        good = writer.event("outcome", 3, {"item": [4, 0], "op": 0, "result": [1]})
        records = trace.read_jsonl(buffer.getvalue().splitlines())
        extracted = obs_analyst.extract_evidence(records)
        self.assertEqual([(entry["seq"], entry["value"]) for entry in
                          extracted["signals"]["prediction_quality"]],
                         [(good, 1.0)])
        self.assertEqual(extracted["pairing"]["predictions"], 2)
        self.assertEqual(extracted["pairing"]["matched"], 1)
        self.assertEqual(extracted["pairing"]["unmatched_outcomes"], 3)
        blocked = [item for item in extracted["missing"]
                   if item["reason"] == "prediction unavailable or broke at sequence gap"
                   and item["signal"] == "prediction_quality"]
        self.assertEqual(len(blocked), 3)

    def test_i0_wait_is_action_category_not_missing(self):
        buffer = io.StringIO()
        writer = trace.TraceWriter(buffer, "wait", "val:0", "i0", clock=None)
        item = [0, 1]
        writer.event("action", 0, {"item": item, "goal": [1, 0], "action": 0,
                                   "proposed": 0, "forced": False})
        writer.event("unavailable", 1, {"item": item, "goal": [1, 0], "what": "action"})
        writer.event("action", 2, {"item": item, "goal": [1, 0], "action": 1,
                                   "proposed": 1, "forced": False})
        records = trace.read_jsonl(buffer.getvalue().splitlines())
        extracted = obs_analyst.extract_evidence(records)
        self.assertEqual([entry["value"] for entry in
                          extracted["signals"]["action_distribution"]],
                         [0, "wait", 1])
        self.assertEqual(extracted["missing"], [])

    def test_windows_split_on_long_tick_gaps(self):
        buffer = io.StringIO()
        writer = trace.TraceWriter(buffer, "runs", "val:0", "r", clock=None)
        for tick in range(11):
            writer.event("action", tick, {"action": 0})
        for tick in range(100, 113):
            writer.event("action", tick, {"action": 1})
        records = trace.read_jsonl(buffer.getvalue().splitlines())
        samples = obs_analyst.extract_evidence(records)["signals"]["action_distribution"]
        windows = obs_analyst._sample_windows(samples, 4)
        self.assertEqual(len(windows), 5)
        for win in windows:
            ticks = [item["tick"] for item in win]
            self.assertLess(ticks[-1] - ticks[0], 4)
        report = obs_analyst.detect_changes(
            records, window=4, baseline_windows=1, threshold=0.2, persist=1)
        alert = report["alerts"][0]
        self.assertEqual(alert["signal"], "action_distribution")
        self.assertEqual(alert["tick_range"], [100, 103])

    def test_detector_can_continue_after_first_alert(self):
        buffer = io.StringIO()
        writer = trace.TraceWriter(buffer, "multi", "val:0", "r", clock=None)
        values = [0] * 5 + [1] * 5 + [0] * 5 + [1] * 5
        for tick, value in enumerate(values):
            writer.event("action", tick, {"action": value})
        records = trace.read_jsonl(buffer.getvalue().splitlines())
        stopping = obs_analyst.detect_changes(
            records, window=5, baseline_windows=1, threshold=0.2, persist=1)
        self.assertEqual(len(stopping["alerts"]), 1)
        continued = obs_analyst._detect(
            records, method="effect", window=5, baseline_windows=1, threshold=0.2,
            persist=1, all_alerts=True)
        self.assertEqual([alert["tick_range"] for alert in continued["alerts"]],
                         [[5, 9], [15, 19]])
        self.assertEqual(continued["signals"]["action_distribution"]["alerts"], 2)

    def test_score_calibration_table_is_not_a_probability(self):
        report = obs_analyst.detect_changes(
            obs_analyst.synthetic_trace("action", changed=True, seed=1),
            window=10, baseline_windows=1, persist=2)
        alert = report["alerts"][0]
        self.assertEqual(alert["score"], alert["statistic"])
        self.assertIs(alert["score_is_probability"], False)
        self.assertIn("not a probability", " ".join(alert["limitations"]))
        table = obs_analyst.calibration_table(
            [(0.05, False), (0.3, True), (0.3, False), (0.85, True)])
        self.assertEqual([row["count"] for row in table["bins"]], [1, 2, 0, 0, 1])
        self.assertEqual([row["actual_frequency"] for row in table["bins"]],
                         [0.0, 0.5, None, None, 1.0])
        self.assertIn("not a probability", table["validity"])
        pilot = obs_analyst.pilot_report()
        for method in ("effect", "count"):
            calibration = pilot["methods"][method]["metrics"]["score_calibration"]
            self.assertEqual(sum(row["count"] for row in calibration["bins"]),
                             calibration["total"])
            self.assertGreater(calibration["total"], 0)
            self.assertTrue(any(row["count"] for row in calibration["bins"]))
            self.assertIn("not a probability", calibration["validity"])
        effect_calibration = pilot["methods"]["effect"]["metrics"]["score_calibration"]
        count_calibration = pilot["methods"]["count"]["metrics"]["score_calibration"]
        self.assertEqual(effect_calibration["total"], 356)
        self.assertEqual(count_calibration["total"], 356)
        self.assertEqual([row["count"] for row in effect_calibration["bins"]],
                         [327, 4, 9, 0, 16])
        self.assertEqual([row["actual_changed"] for row in effect_calibration["bins"]],
                         [4, 4, 9, 0, 16])
        self.assertEqual([row["count"] for row in count_calibration["bins"]],
                         [331, 4, 5, 0, 16])
        self.assertEqual([row["actual_changed"] for row in count_calibration["bins"]],
                         [8, 4, 5, 0, 16])

    def test_long_report_real_traces_rows_and_controls(self):
        with tempfile.TemporaryDirectory() as folder:
            report = obs_analyst.long_report(
                runs_dir=folder, seeds=(0,), e5a_seeds=(0,),
                i0_task_counts=(2, 1, 2), e5a_episodes=1, i0_learn=8)
            rows = {row["trace"]: row for row in report["rows"]}
            self.assertIn("not a probability", report["calibration"]["effect"]["validity"])
            i0, e5a = rows["i0_long"], rows["e5a_long"]
            self.assertEqual((i0["seed"], e5a["seed"]), (0, 0))
            self.assertEqual(len(i0["change_ticks"]), 2)
            self.assertGreater(i0["ticks"], 0)
            self.assertGreater(i0["pairing"]["matched"], 0)
            self.assertEqual(i0["experiences"]["replays"], 0)
            self.assertIn("lived", i0["experiences"])
            self.assertGreaterEqual(i0["updates"], 0)
            self.assertGreater(i0["generation_cpu_us"], 0)
            self.assertGreater(i0["memory"]["trace_bytes"], 0)
            for method in ("effect", "count"):
                for trace in ("i0_long", "e5a_long"):
                    analysis = rows[trace]["analysis"][method]
                    for key in ("false_alarms", "missed", "delay_ticks",
                                "alerts", "unavailable", "cpu_us",
                                "boundary_crossing_alerts", "detected_signals",
                                "relevant_signals", "artifact_signals",
                                "missed_signals", "false_alarm_counts",
                                "second_change_signals"):
                        self.assertIn(key, analysis)
                    self.assertGreater(analysis["cpu_us"], 0)
                    self.assertEqual(analysis["boundary_crossing_alerts"], 0)
            for method in ("effect", "count"):
                analysis = i0["analysis"][method]
                self.assertEqual(analysis["relevant_signals"],
                                 ["prediction_quality", "skill_success"])
                self.assertEqual(analysis["artifact_signals"], ["environment"])
                self.assertEqual(set(analysis["missed_signals"])
                                 | set(analysis["detected_signals"]),
                                 set(analysis["relevant_signals"]))
                self.assertNotIn("environment", analysis["detected_signals"])
            self.assertEqual(e5a["evidence_samples"]["prediction_quality"], 0)
            self.assertEqual(e5a["pairing"]["predictions"], 0)
            self.assertTrue(
                any("no prediction_quality" in reason
                    for reason in e5a["analysis"]["effect"]["unavailable_reasons"]))
            for name in ("obs005-long-i0-seed0.jsonl",
                         "obs005-long-e5a-seed0.jsonl"):
                self.assertTrue((Path(folder) / name).exists())

    def test_long_analysis_relevant_signals_artifact_and_false_alarm_counts(self):
        metadata = {"change_ticks": [20], "affected_signals":
                    ["prediction_quality", "skill_success"],
                    "artifact_signals": ["environment"]}
        env_trace = obs_analyst.synthetic_trace("environment", changed=True, seed=0)
        env = obs_analyst._long_analysis(env_trace, metadata, "effect")
        self.assertEqual(env["detected_signals"], [])
        self.assertTrue(env["missed"])
        self.assertEqual(env["missed_signals"],
                         ["prediction_quality", "skill_success"])
        self.assertEqual(env["artifact_signals"], ["environment"])
        self.assertEqual(env["false_alarm_counts"], {})
        self.assertEqual(env["alerts"][0]["signal"], "environment")
        success_trace = obs_analyst.synthetic_trace("success", changed=True, seed=3)
        success = obs_analyst._long_analysis(success_trace, metadata, "effect")
        self.assertEqual(success["detected_signals"], ["skill_success"])
        self.assertFalse(success["missed"])
        self.assertEqual(success["missed_signals"], ["prediction_quality"])
        before_meta = dict(metadata, change_ticks=[50])
        before = obs_analyst._long_analysis(success_trace, before_meta, "effect")
        self.assertEqual(before["false_alarm_counts"], {"skill_success": 1})
        self.assertEqual(before["detected_signals"], [])
        self.assertEqual(before["missed_signals"],
                         ["prediction_quality", "skill_success"])

    def test_gtest_statistic_and_detector_mechanism(self):
        self.assertEqual(obs_analyst._gtest_stat([0, 0, 1, 1], [0, 0, 1, 1]), 0.0)
        self.assertGreater(obs_analyst._gtest_stat([0] * 5 + [1] * 5, [0] * 10), 0.0)
        changed = obs_analyst.synthetic_trace("action", changed=True, seed=1)
        report = obs_analyst.gtest_control(
            changed, window=10, baseline_windows=1, threshold=8.0, persist=2)
        self.assertEqual({alert["signal"] for alert in report["alerts"]},
                         {"action_distribution"})
        self.assertEqual(report["alerts"][0]["method"], "gtest")
        self.assertGreaterEqual(report["alerts"][0]["statistic"], 8.0)
        unchanged = obs_analyst.synthetic_trace("environment", changed=False, seed=0)
        clean = obs_analyst.gtest_control(
            unchanged, window=10, baseline_windows=1, threshold=8.0, persist=2)
        self.assertEqual(clean["alerts"], [])

    def test_cusum_detects_sustained_shift_not_unchanged(self):
        changed = obs_analyst.synthetic_trace("success", changed=True, seed=3)
        report = obs_analyst.cusum_detect(
            changed, threshold=8.0, window=10, baseline_windows=1, all_alerts=True)
        self.assertIn("skill_success", {a["signal"] for a in report["alerts"]})
        self.assertTrue(all(a["method"] == "cusum" for a in report["alerts"]))
        alert = next(a for a in report["alerts"] if a["signal"] == "skill_success")
        self.assertGreaterEqual(alert["tick_range"][0], 20)
        self.assertGreaterEqual(alert["statistic"], 8.0)
        unchanged = obs_analyst.synthetic_trace("environment", changed=False, seed=0)
        clean = obs_analyst.cusum_detect(
            unchanged, threshold=8.0, window=10, baseline_windows=1, all_alerts=True)
        self.assertEqual(clean["alerts"], [])

    def test_cusum_window_median_baseline_mechanism(self):
        values = [0.0] * 30 + [100.0] * 10 + [40.0] * 20
        extracted = {"signals": {name: [] for name in obs_analyst.SIGNALS},
                     "missing": [], "gaps": [], "wait_ticks": set(),
                     "evaluator_ignored": 0, "pairing": {}}
        extracted["signals"]["prediction_quality"] = [
            {"seq": index, "tick": index, "value": value}
            for index, value in enumerate(values)]
        mean_report = obs_analyst._cusum_extracted(
            extracted, threshold=2.0, window=10, baseline_windows=4,
            allowance=0.5, all_alerts=True, baseline_mode="mean")
        median_report = obs_analyst._cusum_extracted(
            extracted, threshold=2.0, window=10, baseline_windows=4,
            allowance=0.5, all_alerts=True, baseline_mode="window_median")
        self.assertEqual(mean_report["alerts"], [])
        self.assertTrue(median_report["alerts"])
        self.assertEqual(median_report["alerts"][0]["signal"], "prediction_quality")
        self.assertEqual(median_report["alerts"][0]["tick_range"][0], 40)
        with self.assertRaises(ValueError):
            obs_analyst._cusum_extracted(
                extracted, threshold=2.0, window=10, baseline_windows=4,
                baseline_mode="unknown")
        changed = obs_analyst.synthetic_trace("success", changed=True, seed=3)
        report = obs_analyst.cusum_detect(
            changed, threshold=8.0, window=10, baseline_windows=4, all_alerts=True,
            baseline_mode="window_median")
        self.assertIn("skill_success", {a["signal"] for a in report["alerts"]})

    def test_calibration_report_and_pelt_decision(self):
        with tempfile.TemporaryDirectory() as folder:
            report = obs_analyst.calibration_report(
                runs_dir=folder, train_worlds=(0,), train_seeds=(0,),
                val_worlds=(0, 1), val_seeds=(0,), changed_worlds=(0,),
                changed_seeds=(0,), learn=4, task_count=2,
                change_task_counts=(2, 1, 2), grid=(4.0, 30.0))
            config = report["config"]
            self.assertEqual(config["split"], "train+val")
            self.assertEqual(config["thresholds"]["control"], 30.0)
            self.assertIn(config["thresholds"]["stable"], (4.0, 30.0))
            self.assertEqual(config["stable_baseline_mode"], "window_median")
            self.assertEqual(config["baseline_windows"], 4)
            self.assertEqual(config["threshold_grid"], [4.0, 30.0])
            for method in ("stable", "control"):
                selection = report["train_selection"][method]
                self.assertEqual(selection["unique_runs"], 1)
                summary = report["val_change_free_summary"][method]
                self.assertEqual(summary["runs"], 2)
                self.assertEqual(len(summary["ci95"]), 2)
                self.assertIn("by_signal", summary)
            self.assertEqual(len(report["val_change_free_rows"]), 2)
            for row in report["val_change_free_rows"]:
                self.assertIn("ticks", row)
                self.assertEqual(row["experiences"]["replays"], 0)
                self.assertIn("updates", row)
                for method in ("stable", "control"):
                    self.assertIn("events", row["analysis"][method])
                    self.assertIn("cpu_us", row["analysis"][method])
            self.assertEqual(len(report["val_changed_rows"]), 1)
            changed = report["val_changed_rows"][0]
            self.assertEqual(len(changed["change_ticks"]), 2)
            for method in ("stable", "control"):
                analysis = changed["analysis"][method]
                for key in ("false_alarms", "sensitivity", "delay_ticks",
                            "delay_by_signal", "detected_signals", "missed_signals"):
                    self.assertIn(key, analysis)
                self.assertGreaterEqual(analysis["sensitivity"], 0.0)
                self.assertLessEqual(analysis["sensitivity"], 1.0)
            self.assertEqual(len(report["changed_by_world"]), 1)
            self.assertEqual(report["changed_by_world"][0]["world"], 0)
            for method in ("stable", "control"):
                self.assertIn(method, report["changed_by_world"][0])
            decision = report["pelt_decision"]
            self.assertIsInstance(decision["triggered"], bool)
            self.assertEqual(decision["changed_runs"], 1)
            self.assertIn("rule", decision)
            for name in ("obs-calibration-train-w0-s0.jsonl",
                         "obs-calibration-val-w0-s0.jsonl",
                         "obs-calibration-val-w1-s0.jsonl",
                         "obs-calibration-changed-w0-s0.jsonl"):
                self.assertTrue((Path(folder) / name).exists())

    def test_alert_aggregation_merges_only_nearby_same_signal(self):
        def alert(signal, start, end):
            return {"signal": signal, "method": "effect", "tick_range": [start, end],
                    "statistic": 0.5, "threshold": 0.2}
        alerts = [alert("skill_success", 0, 9), alert("skill_success", 15, 24),
                  alert("skill_success", 50, 59), alert("environment", 10, 19),
                  alert("skill_success", 90, 99)]
        events = obs_analyst.aggregate_alerts(alerts, gap=20)
        by_signal = {}
        for event in events:
            by_signal.setdefault(event["signal"], []).append(event)
        skill = by_signal["skill_success"]
        self.assertEqual([e["tick_range"] for e in skill],
                         [[0, 24], [50, 59], [90, 99]])
        self.assertEqual([e["raw_alerts"] for e in skill], [2, 1, 1])
        self.assertEqual(len(by_signal["environment"]), 1)
        self.assertEqual(by_signal["environment"][0]["tick_range"], [10, 19])
        rate = obs_analyst.rate_per_1000(0, 1000)
        self.assertEqual(rate["rate"], 0.0)
        self.assertGreater(rate["ci95"][1], 0.0)
        self.assertLess(rate["ci95"][0], rate["ci95"][1])

    def test_detector_report_independent_runs_and_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            report = obs_analyst.detector_report(
                runs_dir=folder, train_worlds=(0, 1), val_worlds=(0, 1),
                seeds=(0,), learn=8, task_count=4, change_seeds=(0,),
                change_task_counts=(2, 1, 2))
            self.assertEqual(report["split"], "train+val")
            self.assertEqual(report["config"]["aggregation_gap_ticks"], 20)
            for method in obs_analyst.DETECTOR_METHODS:
                selected = report["train_selection"][method]
                self.assertIn(selected["threshold"],
                              report["config"]["threshold_grids"][method])
                self.assertEqual(selected["threshold"],
                                 report["config"]["thresholds"][method])
                if selected["rate_per_1000"] is not None:
                    self.assertTrue(
                        selected["rate_per_1000"]
                        <= report["config"]["target_rate_per_1000"]
                        or selected["threshold"]
                        == report["config"]["threshold_grids"][method][-1])
                summary = report["val_change_free_summary"][method]
                self.assertEqual(len(summary["ci95"]), 2)
                self.assertEqual(set(summary["by_signal"]), set(obs_analyst.SIGNALS))
            self.assertEqual(len(report["val_change_free_rows"]), 2)
            for row in report["val_change_free_rows"]:
                self.assertEqual(row["experiences"]["replays"], 0)
                self.assertIn("updates", row)
                self.assertIn("ticks", row)
                self.assertGreater(row["memory"]["trace_bytes"], 0)
                records = trace.load_jsonl(
                    Path(folder) / f"obs005-detectors-val-w{row['world']}-s{row['seed']}.jsonl")
                extracted = obs_analyst.extract_evidence(records)
                for method in obs_analyst.DETECTOR_METHODS:
                    result = obs_analyst._detector_alerts(
                        extracted, method, row["analysis"][method]["threshold"],
                        window=10, baseline_windows=1, persist=2)
                    events = obs_analyst.aggregate_alerts(result["alerts"])
                    self.assertEqual(row["analysis"][method]["events"], len(events))
            changed = report["val_changed_rows"][0]
            self.assertEqual(len(changed["change_ticks"]), 2)
            for method in obs_analyst.DETECTOR_METHODS:
                analysis = changed["analysis"][method]
                for key in ("false_alarms", "missed", "delay_ticks",
                            "detected_signals", "missed_signals",
                            "boundary_crossing_events", "events", "raw_alerts"):
                    self.assertIn(key, analysis)
            self.assertIn("obs005-detectors-changed-seed0.jsonl",
                          [p.name for p in Path(folder).iterdir()])

    def test_cli_method_specific_default_thresholds(self):
        for method, kind, seed, default in (
                ("gtest", "action", 1, obs_analyst.DEFAULT_GTEST_THRESHOLD),
                ("cusum", "success", 3, obs_analyst.DEFAULT_CUSUM_THRESHOLD)):
            records = obs_analyst.synthetic_trace(kind, changed=True, seed=seed)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / f"{method}.jsonl"
                path.write_text("\n".join(json.dumps(record, sort_keys=True)
                                          for record in records) + "\n",
                                encoding="utf-8")
                captured = io.StringIO()
                with contextlib.redirect_stdout(captured):
                    obs_analyst.main(["--trace", str(path), "--method", method])
                report = json.loads(captured.getvalue())
                self.assertEqual(report["method"], method)
                self.assertTrue(report["alerts"], method)
                self.assertEqual(report["alerts"][0]["threshold"], default, method)
                self.assertNotEqual(default, obs_analyst.DEFAULT_THRESHOLD, method)

    def test_bootstrap_interval_and_duplicate_runs(self):
        even = obs_analyst.bootstrap_rate_per_1000([1, 1, 1], [100, 100, 100])
        clustered = obs_analyst.bootstrap_rate_per_1000([0, 0, 3], [100, 100, 100])
        self.assertEqual(even["rate"], 10.0)
        self.assertEqual(clustered["rate"], 10.0)
        self.assertEqual(len(even["ci95"]), 2)
        self.assertGreater(clustered["ci95"][1] - clustered["ci95"][0],
                           even["ci95"][1] - even["ci95"][0])
        first = obs_analyst.synthetic_trace("environment", changed=False, seed=0)
        second = obs_analyst.synthetic_trace("environment", changed=False, seed=0)
        changed = obs_analyst.synthetic_trace("environment", changed=True, seed=0)
        sig_first = obs_analyst._behavior_signature(obs_analyst.extract_evidence(first))
        sig_second = obs_analyst._behavior_signature(obs_analyst.extract_evidence(second))
        sig_changed = obs_analyst._behavior_signature(obs_analyst.extract_evidence(changed))
        self.assertEqual(sig_first, sig_second)
        self.assertNotEqual(sig_first, sig_changed)
        with tempfile.TemporaryDirectory() as folder:
            report = obs_analyst.detector_report(
                runs_dir=folder, train_worlds=(0, 0), val_worlds=(0, 0),
                seeds=(0,), learn=4, task_count=2, change_seeds=())
            self.assertEqual(report["config"]["train_rows"], 2)
            self.assertEqual(report["config"]["train_unique_runs"], 1)
            self.assertEqual(report["config"]["val_rows"], 2)
            self.assertEqual(report["config"]["val_unique_runs"], 1)
            rows = report["val_change_free_rows"]
            self.assertIsNone(rows[0]["duplicate_of"])
            self.assertEqual(rows[1]["duplicate_of"], [0, 0])
            for method in obs_analyst.DETECTOR_METHODS:
                summary = report["val_change_free_summary"][method]
                self.assertEqual(summary["runs"], 2)
                self.assertEqual(summary["unique_runs"], 1)
                self.assertEqual(summary["ticks"],
                                 rows[0]["ticks"])

    def test_change_free_trace_refuses_test_split(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.jsonl"
            with self.assertRaises(ValueError):
                obs_analyst.write_i0_change_free_trace(
                    path, split="test", index=0, seed=0, learn=2, task_count=1)
            self.assertFalse(path.exists())

    def test_cli_refuses_test_split(self):
        records = obs_analyst.synthetic_trace("environment", changed=False, seed=0)
        test_records = [dict(record, world="synthetic:test") for record in records]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.jsonl"
            path.write_text("\n".join(json.dumps(record, sort_keys=True)
                                      for record in test_records) + "\n",
                            encoding="utf-8")
            for method in ("effect", "gtest", "cusum"):
                out = Path(folder) / f"{method}.json"
                with self.assertRaises(SystemExit):
                    obs_analyst.main(["--trace", str(path), "--method", method,
                                      "--out", str(out)])
                self.assertFalse(out.exists())

    def test_merged_detectors_keep_independent_runs_and_summary(self):
        def labeled(kind, seed, run, world, resident):
            return [dict(record, run=run, world=world, resident=resident)
                    for record in obs_analyst.synthetic_trace(kind, changed=True, seed=seed)]
        cases = ((obs_analyst.gtest_control, "action", 1, {"threshold": 8.0}),
                 (obs_analyst.cusum_detect, "success", 3,
                  {"threshold": 8.0, "all_alerts": True}))
        for runner, kind, seed, options in cases:
            run_a = labeled("environment", 0, "run-a", "val:0", "ra")
            run_b = labeled(kind, seed, "run-b", "val:1", "rb")
            alone_b = runner(run_b, **options)
            self.assertTrue(alone_b["alerts"])
            combined_ab = runner(run_a + run_b, **options)
            combined_ba = runner(run_b + run_a, **options)
            self.assertEqual(combined_ab, combined_ba)
            self.assertEqual([a for a in combined_ab["alerts"] if a["run"] == "run-b"],
                             alone_b["alerts"])
            runs = {row["run"]: row for row in combined_ab["runs"]}
            self.assertEqual(set(runs), {"run-a", "run-b"})
            self.assertEqual(runs["run-b"]["alerts"], len(alone_b["alerts"]))
            self.assertEqual(runs["run-b"]["signals"], alone_b["runs"][0]["signals"])
            self.assertEqual(combined_ab["summary"]["runs"], 2)
            self.assertEqual(combined_ab["summary"]["alerts"],
                             len(combined_ab["alerts"]))
            self.assertEqual(combined_ab["summary"]["alerts"],
                             sum(row["alerts"] for row in combined_ab["runs"]))
        first = {"signal": "skill_success", "method": "effect", "tick_range": [0, 9],
                 "statistic": 0.5, "threshold": 0.2,
                 "run": "run-a", "world": "val:0", "resident": "ra"}
        second = dict(first, run="run-b", world="val:1", resident="rb",
                      tick_range=[10, 19])
        events = obs_analyst.aggregate_alerts([first, second], gap=20)
        self.assertEqual(len(events), 2)
        self.assertEqual({event["run"] for event in events}, {"run-a", "run-b"})


    def test_pelt_offline_known_change_points(self):
        series = [0.0] * 20 + [10.0] * 20 + [0.0] * 20
        self.assertEqual(obs_analyst.pelt_change_points(series, penalty=10.0),
                         [20, 40])
        self.assertEqual(obs_analyst.pelt_change_points([0.0] * 30, penalty=10.0), [])
        self.assertEqual(obs_analyst.pelt_change_points(series, penalty=100000.0), [])
        with self.assertRaises(ValueError):
            obs_analyst.pelt_change_points(series, penalty=0.0)
        bounded = [0.0] * 20 + [10.0] * 10 + [0.0] * 20
        self.assertEqual(obs_analyst.pelt_change_points(bounded, penalty=10.0,
                                                        min_size=4), [20, 30])


if __name__ == "__main__":
    unittest.main()
