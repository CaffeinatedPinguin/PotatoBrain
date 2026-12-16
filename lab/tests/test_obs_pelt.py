"""Tests for ob3 offline PELT, online/offline split and I1 stage-6 package."""
from __future__ import annotations
import io, json, tempfile, unittest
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

if __name__ == "__main__":
    unittest.main()
