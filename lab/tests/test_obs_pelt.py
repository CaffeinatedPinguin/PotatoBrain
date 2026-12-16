"""Tests for ob3 offline PELT, online/offline split and I1 stage-6 package."""
from __future__ import annotations
import hashlib, io, json, tempfile, unittest
from pathlib import Path
from lab import obs_analyst, obs_export, obs_package, trace


def labeled(records, run, world, resident):
    return [dict(record, run=run, world=world, resident=resident)
            for record in records]


def action_trace(run, world, resident):
    buffer = io.StringIO()
    writer = trace.TraceWriter(buffer, run, world, resident, clock=None)
    writer.run, writer.world, writer.resident = run, world, resident
    for tick in range(60):
        writer.event("action", tick, {"action": 0 if tick < 30 else 1})
    return trace.read_jsonl(buffer.getvalue().splitlines())


class PeltTest(unittest.TestCase):
    def test_online_and_offline_reports_are_separate_and_order_invariant(self):
        run_a = labeled(obs_analyst.synthetic_trace("environment", changed=False, seed=0),
                        "run-a", "val:0", "ra")
        run_b = action_trace("run-b", "val:1", "rb")
        online_alone = obs_analyst.online_detection_report(
            run_b, threshold=5.0, window=5, baseline_windows=1, allowance=0.5)
        self.assertEqual(online_alone["mode"], "online")
        self.assertEqual(online_alone["method"], "cusum")
        self.assertFalse(online_alone["state_carried_between_runs"])
        self.assertTrue(online_alone["events"])
        self.assertTrue(all("change_points" not in row for row in online_alone["runs"]))
        combined_online = obs_analyst.online_detection_report(
            run_a + run_b, threshold=5.0, window=5, baseline_windows=1, allowance=0.5)
        reversed_online = obs_analyst.online_detection_report(
            run_b + run_a, threshold=5.0, window=5, baseline_windows=1, allowance=0.5)
        self.assertEqual(combined_online["runs"], reversed_online["runs"])
        self.assertEqual(combined_online["events"], reversed_online["events"])
        run_b_row = next(row for row in combined_online["runs"] if row["run"] == "run-b")
        self.assertEqual(run_b_row["events"], online_alone["runs"][0]["events"])
        self.assertEqual(run_b_row["event_ranges"], online_alone["runs"][0]["event_ranges"])

        offline_alone = obs_analyst.offline_pelt_report(
            run_b, penalty=1.0, min_size=5, aggregation_gap=20)
        self.assertEqual(offline_alone["mode"], "offline")
        self.assertEqual(offline_alone["method"], "pelt")
        self.assertFalse(offline_alone["state_carried_between_runs"])
        points = offline_alone["runs"][0]["change_points"]["action_distribution"]
        self.assertEqual([point["tick"] for point in points], [30])
        self.assertNotIn("alerts", offline_alone["runs"][0])
        combined_offline = obs_analyst.offline_pelt_report(
            run_a + run_b, penalty=1.0, min_size=5, aggregation_gap=20)
        reversed_offline = obs_analyst.offline_pelt_report(
            run_b + run_a, penalty=1.0, min_size=5, aggregation_gap=20)
        self.assertEqual(combined_offline["runs"], reversed_offline["runs"])
        self.assertEqual(combined_offline["events"], reversed_offline["events"])
        run_b_offline = next(row for row in combined_offline["runs"]
                             if row["run"] == "run-b")
        self.assertEqual(run_b_offline["change_points"],
                         offline_alone["runs"][0]["change_points"])
        with self.assertRaises(ValueError):
            obs_analyst.online_detection_report(
                [dict(record, world="val:test") for record in run_b])
        with self.assertRaises(ValueError):
            obs_analyst.offline_pelt_report(
                [dict(record, world="val:test") for record in run_b], penalty=1.0)

    def test_pelt_report_small_real_run_and_mechanism(self):
        with tempfile.TemporaryDirectory() as folder:
            report = obs_analyst.pelt_report(
                runs_dir=folder, train_worlds=(0,), train_seeds=(0,),
                val_worlds=(0, 1), val_seeds=(0,), changed_worlds=(0,),
                changed_seeds=(0,), learn=4, task_count=2,
                change_task_counts=(2, 1, 2), penalty_grid=(8.0, 128.0),
                min_size=5)
            config = report["config"]
            self.assertEqual(config["split"], "train+val")
            self.assertEqual(config["mode_separation"]["state_carried_between_runs"], False)
            selection = report["train_selection"]
            self.assertIn(selection["penalty"], (8.0, 128.0))
            self.assertEqual(selection["penalty"], config["pelt"]["selected_penalty"])
            self.assertEqual(selection["unique_runs"], 1)
            self.assertEqual(report["online"]["mode"], "online")
            self.assertEqual(report["offline"]["mode"], "offline")
            self.assertEqual(report["offline"]["method"], "pelt")
            for summary in (report["online"]["val_change_free"]["stable"],
                            report["online"]["val_change_free"]["control"],
                            report["offline"]["val_change_free"]):
                self.assertEqual(len(summary["ci95"]), 2)
                self.assertEqual(summary["runs"], 2)
                self.assertEqual(summary["unique_runs"], 2)
                self.assertEqual(set(summary["by_signal"]), set(obs_analyst.SIGNALS))
            self.assertEqual(len(report["val_change_free_rows"]), 2)
            for row in report["val_change_free_rows"]:
                self.assertEqual(row["experiences"]["replays"], 0)
                self.assertIn("updates", row)
                for name in ("stable", "control", "pelt"):
                    self.assertIn("events", row["analysis"][name])
                    self.assertGreater(row["analysis"][name]["cpu_us"], 0.0)
            changed = report["val_changed_rows"][0]
            self.assertEqual(len(changed["change_ticks"]), 2)
            for name in ("stable", "control", "pelt"):
                analysis = changed["analysis"][name]
                for key in ("false_alarms", "sensitivity", "delay_ticks",
                            "delay_by_signal", "detected_signals", "missed_signals"):
                    self.assertIn(key, analysis)
                self.assertGreaterEqual(analysis["sensitivity"], 0.0)
                self.assertLessEqual(analysis["sensitivity"], 1.0)
            self.assertEqual(len(report["changed_by_world"]), 1)
            for name in ("stable", "control", "pelt"):
                summary = report["offline"]["val_changed"] if name == "pelt" else \
                    report["online"]["val_changed"][name]
                self.assertIn("sensitivity_range", summary)
                self.assertIn("delay_ticks_range", summary)
            for name in ("obs-pelt-train-w0-s0.jsonl", "obs-pelt-val-w0-s0.jsonl",
                         "obs-pelt-val-w1-s0.jsonl", "obs-pelt-changed-w0-s0.jsonl"):
                self.assertTrue((Path(folder) / name).exists())

    def test_semantic_signals_match_their_changes(self):
        buffer = io.StringIO()
        writer = trace.TraceWriter(buffer, "sem", "val:0", "res", clock=None)
        item, goal = [0, 0], [1, 0]
        writer.event("prediction", 0, {"item": item, "op": 0, "prediction": [1, 1]})
        writer.event("action", 0, {"item": item, "goal": goal, "action": 0,
                                   "proposed": 0, "forced": False})
        writer.event("outcome", 0, {"item": item, "op": 0, "result": [0, 0]})
        writer.event("unavailable", 1, {"item": item, "goal": goal, "what": "action"})
        records = trace.read_jsonl(buffer.getvalue().splitlines())
        signals = obs_analyst._semantic_signal_samples(records)
        self.assertEqual([item["value"] for item in signals["prediction_error"]], [1.0])
        self.assertEqual([item["value"] for item in
                          signals["unmet_predicted_consequence"]], [1])
        self.assertEqual([item["value"] for item in signals["skill_success"]], [0])
        self.assertEqual([item["value"] for item in signals["failed_plan"]], [0, 1])
        failed = obs_analyst._compare_signal_window(
            signals["failed_plan"], 1, "increase")
        self.assertEqual(failed["diff"], 1.0)
        self.assertTrue(failed["direction_ok"])
        self.assertTrue(failed["meets_threshold_0_2"])
        self.assertFalse(obs_analyst._compare_signal_window(
            signals["failed_plan"], 1, "decrease")["direction_ok"])
        empty_after = obs_analyst._compare_signal_window(
            signals["prediction_error"], 1, "increase")
        self.assertIsNone(empty_after["diff"])
        self.assertFalse(empty_after["meets_threshold_0_2"])
        self.assertEqual(set(obs_analyst.SIGNAL_CHANGE_EXPECTATIONS),
                         set(obs_analyst.SEMANTIC_SIGNALS))

    def test_signal_alignment_report_parallel_per_world_and_refuses_test(self):
        with tempfile.TemporaryDirectory() as folder:
            kwargs = dict(changed_worlds=(0,), control_worlds=(1,), learn=4,
                          task_count=2, change_task_counts=(2, 1, 2))
            serial = obs_analyst.signal_alignment_report(
                runs_dir=Path(folder) / "one", workers=1, **kwargs)
            parallel = obs_analyst.signal_alignment_report(
                runs_dir=Path(folder) / "two", workers=2, **kwargs)
            self.assertEqual([(r["condition"], r["world"], r["ticks"], r["analysis"])
                              for r in serial["rows"]],
                             [(r["condition"], r["world"], r["ticks"], r["analysis"])
                              for r in parallel["rows"]])
            self.assertEqual(serial["summary"], parallel["summary"])
            self.assertEqual(serial["decision"], parallel["decision"])
            self.assertEqual(serial["config"]["changed_worlds"], [0])
            self.assertEqual(serial["config"]["control_worlds"], [1])
            self.assertEqual(len(serial["rows"]), 2)
            for row in serial["rows"]:
                self.assertEqual(row["experiences"]["replays"], 0)
                self.assertIn("updates", row)
                self.assertEqual(set(row["analysis"]), set(obs_analyst.SEMANTIC_SIGNALS))
                for entry in row["analysis"].values():
                    self.assertIn(entry["expected"], ("increase", "decrease"))
            self.assertEqual(set(serial["summary"]), {"changed", "change_free"})
            self.assertEqual(set(serial["decision"]), set(obs_analyst.SEMANTIC_SIGNALS))
            with self.assertRaises(ValueError):
                obs_analyst.signal_alignment_report(
                    runs_dir=Path(folder) / "bad", changed_worlds=(0,),
                    control_worlds=(), split="test")
            with self.assertRaises(ValueError):
                obs_analyst.signal_alignment_report(
                    runs_dir=Path(folder) / "bad", changed_worlds=(0,),
                    control_worlds=(), split="train")

    def test_i1d_generator_is_marked_not_ready_and_refuses_test(self):
        from lab import i1_life
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bad = root / "bad"
            self.assertEqual(obs_package.main([
                "--suite", "i1d", "--split", "test", "--worlds", "1",
                "--seeds", "0", "--out", str(bad)]), 2)
            self.assertFalse(bad.exists())
            with self.assertRaises(ValueError):
                obs_package.run_i1_package("test", 1, (0,), ("integrated",),
                                           out_dir=bad, suite="i1d")
            self.assertFalse(bad.exists())
            required = ("evaluate_i1d", "_i1d_resident", "_sf_stage",
                        "_learn_skills_stage")
            if any(not hasattr(i1_life, name) for name in required):
                with self.assertRaises(ValueError) as caught:
                    obs_package.build_i1d_trace("val", 1, (0,), ("integrated",))
                self.assertIn("I1d is not present", str(caught.exception))

    def test_i1_stage6_trace_and_selected_package_keep_limits_and_refuse_test(self):
        records, raw, rows = obs_package.build_i1_stage6_trace(
            "val", 1, (0,), ("self",))
        self.assertEqual(trace.validate(records), [])
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["variant"], "self")
        self.assertEqual(row["experiences"]["delivered"], 0)
        self.assertEqual(row["experiences"]["replays"], 0)
        self.assertGreater(row["experiences"]["lived"], 0)
        self.assertIn("after_solved_rate", row["stage6"])
        self.assertIn("fresh_solved_rate", row["stage6"])
        self.assertTrue(any(record["type"] in ("action", "observed", "prediction")
                            for record in records))
        for record in records:
            if record["view"] == "resident":
                self.assertNotIn("rules", record["data"])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "package"
            summary = obs_package.run_i1_package(
                "val", 1, (0,), ("self",), out_dir=out)
            self.assertTrue(summary["package"]["deterministic"])
            self.assertEqual(summary["package"]["repeats"], 2)
            self.assertEqual(summary["package"]["files"], 6)
            self.assertLessEqual(summary["package"]["total_bytes"],
                                 obs_package.PACKAGE_LIMITS["max_total_bytes"])
            self.assertEqual(summary["limits"], obs_package.EXPORT_LIMITS)
            self.assertEqual((summary["package"]["export_experiences"],
                              summary["package"]["export_replays"],
                              summary["package"]["export_updates"]), (0, 0, 0))
            self.assertEqual(summary["selection"], {"run": rows[0]["run"]})
            files = {path.name: path.read_text(encoding="utf-8")
                     for path in out.iterdir()}
            self.assertEqual(set(files), set(obs_export.FILES) | {
                "selected_evidence.json"})
            manifest = json.loads(files["manifest.json"])
            selected = json.loads(files["selected_evidence.json"])
            self.assertEqual(selected["selection"], {"run": rows[0]["run"]})
            self.assertTrue(selected["resident"])
            for record in selected["resident"]:
                self.assertEqual(record["run"], rows[0]["run"])
                self.assertEqual(record["view"], "resident")
                self.assertNotIn("rules", record["data"])
            for record in selected["evaluator"]:
                self.assertEqual(record["view"], "evaluator")
                self.assertTrue(record["evaluator_only"])
            self.assertTrue(manifest["selected"]["limits_unchanged"])
            self.assertIn("selected_evidence.json", manifest["files"])
            self.assertTrue(any(selected["resident"]))
            self.assertNotIn(str(root), "".join(files.values()))
            sample_out = root / "sample"
            sample = obs_package.run_i1_package(
                "val", 1, (0,), ("self",), out_dir=sample_out, sample=True)
            self.assertTrue(sample["sample"])
            self.assertIn("event_id", sample["selection"])
            self.assertTrue(sample["selection"]["event_id"].startswith(rows[0]["run"] + ":"))
            self.assertEqual(sample["limits"]["max_evidence_bytes"], 1024)
            sample_selected = json.loads(
                (sample_out / "selected_evidence.json").read_text(encoding="utf-8"))
            self.assertEqual(sample_selected["selection"], sample["selection"])
            self.assertLessEqual(sample["package"]["total_bytes"],
                                 obs_package.PACKAGE_LIMITS["max_total_bytes"])
            bad = root / "bad"
            self.assertEqual(obs_package.main([
                "--suite", "i1-stage6", "--split", "test", "--worlds", "1",
                "--seeds", "0", "--out", str(bad)]), 2)
            self.assertFalse(bad.exists())
            with self.assertRaises(ValueError):
                obs_package.build_i1_stage6_trace("test", 1, (0,), ("self",))
            with self.assertRaises(ValueError):
                obs_package.run_i1_package("test", 1, (0,), ("self",),
                                           out_dir=bad)

    def test_committed_sample_package_files_match_manifest(self):
        root = (Path(__file__).resolve().parents[2]
                / "docs" / "results" / "obs-package-sample")
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        for name, info in manifest["files"].items():
            data = (root / name).read_bytes()
            self.assertEqual(len(data), info["bytes"], name)
            self.assertEqual(hashlib.sha256(data).hexdigest(), info["sha256"], name)
        selected = json.loads((root / "selected_evidence.json").read_text(
            encoding="utf-8"))
        self.assertEqual(selected["selection"], manifest["selected"]["selection"])
        self.assertEqual(selected["selection"], {"event_id": selected["resolved"]["event_id"]})
        self.assertTrue(selected["resident"])
        self.assertTrue(selected["evaluator"] == [])
        self.assertTrue(manifest["selected"]["limits_unchanged"])

if __name__ == "__main__":
    unittest.main()
