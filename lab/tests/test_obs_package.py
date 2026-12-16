"""Tests for the long real I0 observation package (p89b)."""
from __future__ import annotations
import hashlib, json, tempfile, unittest
from pathlib import Path
from lab import obs_analyst, obs_export, obs_package, trace

EXPECTED_FILES = set(obs_package.EXPORTED_FILES) | {"index.md"}


def read_package(folder):
    return {path.name: path.read_text(encoding="utf-8")
            for path in sorted(Path(folder).iterdir())}


class PackageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.raw, cls.rows = obs_package.build_i0_trace("val", 1, (0,))

    def test_real_trace_and_package_are_deterministic_separated_and_bounded(self):
        self.assertEqual(trace.validate(self.records), [])
        self.assertEqual(len(self.rows), 1)
        row = self.rows[0]
        self.assertGreater(row["experiences"], 0)
        self.assertGreater(row["updates"], 0)
        self.assertEqual((row["split"], row["world"], row["replays"]), ("val", 0, 0))
        types = {record["type"] for record in self.records if record["kind"] == "event"}
        self.assertTrue({"observed", "prediction", "action", "outcome"} <= types)
        snapshots = [record for record in self.records if record["kind"] == "snapshot"]
        self.assertTrue(snapshots)
        for snapshot in snapshots:
            self.assertEqual(snapshot["view"], "evaluator")
        for record in self.records:
            if record["view"] == "resident":
                self.assertNotIn("rules", record["data"])
        source = {"experiment": "I0 i0_context", "split": "val",
                  "note": "/home/private-user/secret", "contact": "person@example.org"}
        kwargs = dict(source=source, limits={"max_evidence_bytes": 65536},
                      command="python -m lab.obs_package --split val --worlds 1 "
                              "--seeds 0 --out <dir>")
        first, total1 = obs_package.build_conversation_package(self.records, self.raw,
                                                               **kwargs)
        second, total2 = obs_package.build_conversation_package(self.records, self.raw,
                                                                **kwargs)
        self.assertEqual(first, second)
        self.assertEqual(total1, total2)
        self.assertEqual(set(first), EXPECTED_FILES)
        self.assertLessEqual(total1, obs_package.PACKAGE_LIMITS["max_total_bytes"])
        combined = "".join(first.values())
        self.assertNotIn("private-user", combined)
        self.assertNotIn("person@example.org", combined)
        self.assertNotIn("/home/", combined)
        manifest = json.loads(first["manifest.json"])
        self.assertEqual(manifest["input"]["sha256"], hashlib.sha256(self.raw).hexdigest())
        self.assertEqual(manifest["input"]["records"], len(self.records))
        self.assertNotIn("--trace", manifest["command"])
        for name in obs_package.EXPORTED_FILES:
            encoded = first[name].encode("utf-8")
            if name in manifest["files"]:
                self.assertEqual(manifest["files"][name]["bytes"], len(encoded))
                self.assertEqual(manifest["files"][name]["sha256"],
                                 hashlib.sha256(encoded).hexdigest())
            self.assertIn(hashlib.sha256(encoded).hexdigest(), first["index.md"])
        metrics = json.loads(first["metrics.json"])
        evidence = json.loads(first["evidence.json"])
        self.assertEqual(metrics["counts"]["records"], len(self.records))
        self.assertEqual(metrics["analyst"]["evaluator_ignored"],
                         len(snapshots))
        self.assertTrue(evidence["evaluator"]["records"])
        for record in evidence["evaluator"]["records"]:
            self.assertEqual(record["view"], "evaluator")
            self.assertTrue(record["evaluator_only"])
            self.assertIn("rules", record["data"])
        for fragment in evidence["fragments"]:
            self.assertIn("evaluator-only truth", fragment["evaluator_note"])
            for record in fragment["resident"]:
                self.assertEqual(record["view"], "resident")
                self.assertNotIn("rules", record["data"])
            for record in fragment["evaluator"]:
                self.assertEqual(record["view"], "evaluator")
                self.assertTrue(record["evaluator_only"])
        self.assertIn("not a probability", combined)
        self.assertIn("never resident evidence", first["index.md"])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "package"
            obs_export.write_package(out, first)
            on_disk = read_package(out)
            self.assertEqual(on_disk, first)
            self.assertNotIn(str(root), "".join(on_disk.values()))

    def test_total_byte_cap_trims_evidence_and_flags_truncation(self):
        source = {"experiment": "I0 i0_context"}
        base, base_total = obs_package.build_conversation_package(
            self.records, self.raw, source=source,
            command="python -m lab.obs_package --split val --worlds 1 --seeds 0 --out <dir>")
        cap = max(6000, base_total - 1500)
        clipped, total = obs_package.build_conversation_package(
            self.records, self.raw, source=source,
            command="python -m lab.obs_package --split val --worlds 1 --seeds 0 --out <dir>",
            max_total_bytes=cap)
        self.assertLessEqual(total, cap)
        self.assertLess(total, base_total)
        self.assertLessEqual(len(clipped["evidence.json"].encode("utf-8")),
                             len(base["evidence.json"].encode("utf-8")))
        metrics = json.loads(clipped["metrics.json"])
        self.assertLessEqual(len(clipped["evidence.json"].encode("utf-8")),
                             metrics["evidence"]["limits"]["max_evidence_bytes"])
        self.assertTrue(metrics["evidence"]["truncated"])
        with self.assertRaises(ValueError):
            obs_package.build_conversation_package(
                self.records, self.raw, source=source, max_total_bytes=1000)

    def test_package_val_pilot_reports_manifest_and_sample(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "package"
            summary = obs_package.run_package("val", 10, (0, 1, 2), out_dir=out)
            self.assertEqual(summary["split"], "val")
            self.assertTrue(summary["package"]["deterministic"])
            self.assertEqual(summary["package"]["repeats"], 2)
            self.assertEqual(summary["package"]["files"], 6)
            self.assertLessEqual(summary["package"]["total_bytes"],
                                 obs_package.PACKAGE_LIMITS["max_total_bytes"])
            self.assertGreaterEqual(summary["trace"]["ticks"], 1000)
            self.assertEqual(len(summary["seed_rows"]), 3)
            self.assertEqual([row["seed"] for row in summary["seed_rows"]], [0, 1, 2])
            for row in summary["seed_rows"]:
                self.assertEqual(row["runs"], 10)
                self.assertGreater(row["experiences"], 0)
                self.assertGreater(row["updates"], 0)
                self.assertEqual(row["replays"], 0)
            self.assertEqual((summary["package"]["export_experiences"],
                              summary["package"]["export_replays"],
                              summary["package"]["export_updates"]), (0, 0, 0))
            compact = {key: summary[key] for key in (
                "package_version", "export_version", "schema_version", "split", "worlds",
                "seeds", "variant", "limits", "package_limits", "trace", "package",
                "seed_rows")}
            self.assertEqual(set(compact["package"]["files_sha256"]),
                             EXPECTED_FILES)
            print("obs-package-manifest", json.dumps(compact, sort_keys=True))
            print("obs-package-analysis-summary",
                  json.dumps(summary["analysis_summary"], sort_keys=True))
            print("obs-package-analysis-table-start")
            print("| run | world | resident | records | alerts | unavailable |")
            print("|---|---|---|---|---|---|")
            for row in summary["analysis_runs"]:
                print(f"| {row['run']} | {row['world']} | {row['resident']} | "
                      f"{row['records']} | {row['alerts']} | {row['unavailable']} |")
            print("obs-package-analysis-table-end")
            print("obs-package-seed-table-start")
            print("| seed | runs | records | ticks | experiences | delivered | replays | "
                  "updates | predictions | trace CPU us |")
            print("|---|---|---|---|---|---|---|---|---|---|")
            for row in summary["seed_rows"]:
                print(f"| {row['seed']} | {row['runs']} | {row['records']} | "
                      f"{row['ticks']} | {row['experiences']} | {row['delivered']} | "
                      f"{row['replays']} | {row['updates']} | {row['predictions']} | "
                      f"{row['trace_cpu_us']} |")
            print("obs-package-seed-table-end")
            print("obs-package-sample-start")
            print((out / "report.md").read_text(encoding="utf-8")[:1400])
            print("obs-package-sample-end")
            self.assertNotIn(str(root), (out / "manifest.json").read_text(encoding="utf-8"))

    def test_independent_runs_are_separate_and_order_presence_invariant(self):
        def labeled(kind, seed, run, world, resident):
            return [dict(record, run=run, world=world, resident=resident)
                    for record in obs_analyst.synthetic_trace(kind, changed=True, seed=seed)]
        run_a = labeled("environment", 0, "run-a", "val:0", "ra")
        run_b = labeled("action", 1, "run-b", "val:1", "rb")
        alone_b = obs_analyst.detect_changes(run_b)
        self.assertEqual({alert["signal"] for alert in alone_b["alerts"]},
                         {"action_distribution"})
        combined_ab = obs_analyst.detect_changes(run_a + run_b)
        combined_ba = obs_analyst.detect_changes(run_b + run_a)
        self.assertEqual(combined_ab, combined_ba)
        self.assertEqual({alert["signal"] for alert in combined_ab["alerts"]},
                         {"environment", "action_distribution"})
        runs = {row["run"]: row for row in combined_ab["runs"]}
        self.assertEqual(set(runs), {"run-a", "run-b"})
        alone_row = alone_b["runs"][0]
        for key in ("records", "alerts", "unavailable", "signals"):
            self.assertEqual(runs["run-b"][key], alone_row[key], key)
        self.assertEqual([alert for alert in combined_ab["alerts"]
                          if alert["run"] == "run-b"], alone_b["alerts"])
        self.assertEqual(combined_ab["summary"]["runs"], 2)
        self.assertEqual(combined_ab["summary"]["alerts"],
                         len(combined_ab["alerts"]))
        self.assertEqual(combined_ab["summary"]["alerts_by_signal"],
                         {"action_distribution": 1, "environment": 1})
        self.assertEqual(
            sum(row["alerts"] for row in combined_ab["runs"]),
            combined_ab["summary"]["alerts"])
        control = obs_analyst.count_window_control(run_b + run_a)
        self.assertEqual(control["summary"]["runs"], 2)
        self.assertEqual([row["run"] for row in control["runs"]],
                         ["run-a", "run-b"])
        raw = "".join(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                      for record in run_a + run_b).encode("utf-8")
        files = obs_export.build_package(run_a + run_b, raw_bytes=raw, seed=0)
        metrics = json.loads(files["metrics.json"])
        evidence = json.loads(files["evidence.json"])
        self.assertEqual([row["run"] for row in metrics["analyst"]["runs"]],
                         ["run-a", "run-b"])
        self.assertEqual(metrics["analyst"]["runs_summary"]["runs"], 2)
        self.assertIn("## Runs", files["report.md"])
        self.assertIn("| run-b | val:1 | rb |", files["report.md"])
        for fragment in evidence["fragments"]:
            alert_run = fragment["alert"]["run"]
            self.assertIn(alert_run, ("run-a", "run-b"))
            for record in fragment["resident"]:
                self.assertEqual(record["run"], alert_run)
        with self.assertRaises(ValueError):
            obs_export.build_package(
                [dict(record, world="val:test") for record in run_a],
                raw_bytes=raw, seed=0)

    def test_gaps_are_scoped_per_run_and_boundaries_are_validated(self):
        def labeled(kind, seed, run, world, resident):
            return [dict(record, run=run, world=world, resident=resident)
                    for record in obs_analyst.synthetic_trace(kind, changed=True, seed=seed)]
        run_b = labeled("action", 1, "run-b", "val:1", "rb")
        alone_b = obs_analyst.detect_changes(run_b)
        alert = alone_b["alerts"][0]
        gap_lo = min(alert["evidence_seqs"])
        gap_hi = gap_lo + 2
        run_a = labeled("environment", 0, "run-a", "val:0", "ra")
        run_a_gap = [record for record in run_a
                     if not gap_lo <= record["seq"] <= gap_hi]
        combined = obs_analyst.detect_changes(run_a_gap + run_b)
        runs = {row["run"]: row for row in combined["runs"]}
        self.assertEqual(runs["run-b"], alone_b["runs"][0])
        self.assertEqual([item for item in combined["alerts"] if item["run"] == "run-b"],
                         alone_b["alerts"])
        raw = "".join(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                      for record in run_a_gap + run_b).encode("utf-8")
        files = obs_export.build_package(run_a_gap + run_b, raw_bytes=raw, seed=0)
        evidence = json.loads(files["evidence.json"])
        fragment = next(item for item in evidence["fragments"]
                        if item["alert"]["run"] == "run-b")
        self.assertEqual(fragment["gaps"], [])
        self.assertTrue(any(gap["run"] == "run-a"
                            and gap["seq_range"] == [gap_lo, gap_hi]
                            for gap in evidence["unavailable"]["gaps"]))
        base_a = labeled("action", 1, "run-a", "val:0", "ra")[:40]
        base_b = labeled("action", 1, "run-b", "val:1", "rb")[:40]
        contiguous_b = [dict(record, seq=record["seq"] + 40,
                             tick=record["tick"] + 10) for record in base_b]
        self.assertEqual(trace.validate(base_a + contiguous_b), [])
        contiguous = obs_analyst.validate_runs(base_a + contiguous_b)
        self.assertEqual(contiguous[("run-a", "val:0", "ra")], [])
        self.assertEqual(contiguous[("run-b", "val:1", "rb")], [])
        missing = [dict(record, seq=record["seq"] + 43,
                        tick=record["tick"] + 10) for record in base_b]
        gap_map = obs_analyst.validate_runs(base_a + missing)
        self.assertEqual(gap_map[("run-a", "val:0", "ra")], [])
        self.assertEqual(gap_map[("run-b", "val:1", "rb")], [(40, 42)])
        reset_b = [dict(record, seq=record["seq"] + 5) for record in base_b]
        reset_map = obs_analyst.validate_runs(base_a + reset_b)
        self.assertEqual(reset_map[("run-a", "val:0", "ra")], [])
        self.assertEqual(reset_map[("run-b", "val:1", "rb")], [(0, 4)])

    def test_cli_writes_summary_and_refuses_test_before_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out, summary_path = root / "package", root / "summary.json"
            self.assertEqual(obs_package.main([
                "--split", "val", "--worlds", "1", "--seeds", "0",
                "--out", str(out), "--summary", str(summary_path)]), 0)
            self.assertEqual(set(read_package(out)), EXPECTED_FILES)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["split"], "val")
            self.assertTrue(summary["package"]["deterministic"])
            self.assertEqual(summary["package"]["repeats"], 2)
            self.assertGreater(summary["package"]["export_cpu_us"], 0.0)
            self.assertGreater(summary["package"]["peak_rss_kib"], 0)
            self.assertEqual(len(summary["seed_rows"]), 1)
            self.assertEqual(summary["seed_rows"][0]["seed"], 0)
            self.assertGreater(summary["seed_rows"][0]["experiences"], 0)
            self.assertGreater(summary["seed_rows"][0]["updates"], 0)
            self.assertEqual((summary["package"]["export_experiences"],
                              summary["package"]["export_replays"],
                              summary["package"]["export_updates"]), (0, 0, 0))
            self.assertEqual(summary["seed_rows"][0]["replays"], 0)
            self.assertNotIn(str(root), summary_path.read_text(encoding="utf-8"))
            bad = root / "bad"
            self.assertEqual(obs_package.main([
                "--split", "test", "--worlds", "1", "--seeds", "0",
                "--out", str(bad)]), 2)
            self.assertFalse(bad.exists())
            with self.assertRaises(ValueError):
                obs_package.build_i0_trace("test", 1, (0,))
            with self.assertRaises(ValueError):
                obs_package.run_package("test", 1, (0,), out_dir=bad)
            self.assertFalse(bad.exists())


class Ob4Test(unittest.TestCase):
    def test_semantic_signal_known_cases_and_discrepancies(self):
        audit = obs_analyst.semantic_signal_audit()
        self.assertTrue(audit["all_match"], audit["cases"])
        cases = audit["cases"]
        self.assertEqual(cases["one_bit_mismatch"]["observed"]["prediction_error"],
                         [0.5])
        self.assertEqual(cases["one_bit_mismatch"]["observed"][
            "unmet_predicted_consequence"], [1])
        self.assertEqual(cases["prediction_after_action"]["observed"][
            "unmet_predicted_consequence"], [])
        self.assertEqual(cases["missing_prediction"]["observed"][
            "prediction_error"], [])
        self.assertEqual(cases["unavailable_prediction"]["observed"][
            "prediction_error"], [])
        discrepancies = " ".join(audit["definitions"]["discrepancies"])
        self.assertIn("unavailable", discrepancies)
        self.assertIn("same-tick", discrepancies)

    def test_cross_run_gap_isolation_and_tick_range_selection(self):
        import io
        def trace_for(run, prediction, action, result):
            buffer = io.StringIO()
            writer = trace.TraceWriter(buffer, run, "val:0", "res", clock=None)
            item = [0, 0]
            if prediction is not None:
                writer.event("prediction", 0, {"item": item, "op": 0,
                                               "prediction": prediction})
            if action:
                writer.event("action", 0, {"item": item, "goal": [1, 0],
                                           "action": 0, "proposed": 0,
                                           "forced": False})
            if result is not None:
                writer.event("observed", 0, {"item": item, "op": 0,
                                             "result": result})
            return trace.read_jsonl(buffer.getvalue().splitlines())
        first = trace_for("run-a", [1, 0], True, None)
        second = trace_for("run-b", None, True, [0, 0])
        signals = obs_analyst._semantic_signal_samples(first + second)
        self.assertEqual(signals["unmet_predicted_consequence"], [])
        self.assertEqual(signals["prediction_error"], [])

        records = obs_analyst.synthetic_trace("environment", changed=True, seed=0)
        raw = "".join(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                      for record in records).encode("utf-8")
        lo, hi = 5, 12
        files = obs_export.build_package(
            records, raw_bytes=raw, selection={"run": records[0]["run"],
                                               "tick_range": [lo, hi]})
        selected = json.loads(files["selected_evidence.json"])
        self.assertEqual(selected["selection"]["tick_range"], [lo, hi])
        self.assertEqual(selected["resolved"]["requested_tick_range"], [lo, hi])
        self.assertFalse(selected["truncated"])
        ticks = [record["tick"] for record in selected["resident"]]
        self.assertTrue(ticks)
        self.assertEqual(ticks, sorted(ticks))
        self.assertTrue(all(lo <= tick <= hi for tick in ticks))
        self.assertTrue(all("event_id" in record for record in selected["resident"]))
        with self.assertRaises(ValueError):
            obs_export.build_package(
                [dict(record, world="val:test") for record in records],
                raw_bytes=raw, selection={"tick_range": [lo, hi]})
        with self.assertRaises(ValueError):
            obs_export.build_package(records, raw_bytes=raw,
                                     selection={"tick_range": [5]})

    def test_i1d_selected_attempt_mechanism_and_package_refuses_test(self):
        records, raw, rows = obs_package.build_i1d_trace(
            "val", 1, (0,), ("integrated", "current"))
        self.assertEqual(trace.validate(records), [])
        resident = [record for record in records if record["view"] == "resident"]
        types = {record["type"] for record in resident}
        self.assertTrue({"observed", "prediction", "action", "hypothesis",
                         "outcome"} <= types)
        self.assertTrue(any(record["type"] == "hypothesis"
                            and record["data"].get("plan") for record in resident))
        self.assertTrue(any(record["data"].get("memory_updated")
                            for record in resident
                            if record["type"] in ("observed", "outcome")))
        self.assertTrue(any(record["data"].get("context_before")
                            != record["data"].get("context_after")
                            for record in resident
                            if record["type"] in ("observed", "outcome")))
        self.assertTrue(all("rules" not in record["data"] for record in resident))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "package"
            summary = obs_package.run_i1_package(
                "val", 1, (0,), ("integrated", "current"), out_dir=out,
                suite="i1d")
            self.assertTrue(summary["package"]["deterministic"])
            self.assertEqual(summary["package"]["files"], 6)
            self.assertEqual(summary["limits"], obs_package.EXPORT_LIMITS)
            self.assertEqual((summary["package"]["export_experiences"],
                              summary["package"]["export_replays"],
                              summary["package"]["export_updates"]), (0, 0, 0))
            selected = json.loads((out / "selected_evidence.json").read_text(
                encoding="utf-8"))
            self.assertEqual(selected["selection"], summary["selection"])
            selected_types = {record["type"] for record in selected["resident"]}
            self.assertTrue({"action", "hypothesis", "prediction"} <= selected_types)
            self.assertTrue({"observed", "outcome"} & selected_types)
            self.assertTrue(all(record["view"] == "resident"
                                and "rules" not in record["data"]
                                for record in selected["resident"]))
            self.assertLessEqual(summary["package"]["selected_records"],
                                 obs_package.EXPORT_LIMITS["max_records_per_fragment"])
            self.assertLessEqual(summary["package"]["total_bytes"],
                                 obs_package.PACKAGE_LIMITS["max_total_bytes"])
            bad = root / "bad"
            self.assertEqual(obs_package.main([
                "--suite", "i1d", "--split", "test", "--worlds", "1",
                "--seeds", "0", "--out", str(bad)]), 2)
            self.assertFalse(bad.exists())
            with self.assertRaises(ValueError):
                obs_package.build_i1d_trace("test", 1, (0,), ("integrated",))
            print("ob4-semantic-audit-start")
            print(json.dumps(obs_analyst.semantic_signal_audit(), sort_keys=True))
            print("ob4-semantic-audit-end")
            compact = {key: summary[key] for key in (
                "package_version", "split", "worlds", "seeds", "variants",
                "selection", "sample", "selected_row", "failed_runs",
                "package_limits", "trace", "package", "seed_rows", "limits")}
            print("ob4-i1d-package-start")
            print(json.dumps(compact, sort_keys=True))
            print("ob4-i1d-package-end")
            import atexit
            marker = {"package": compact, "selected": {
                "resolved": selected["resolved"],
                "types": sorted(selected_types),
                "record_count": selected["record_count"],
                "truncated": selected["truncated"]},
                "semantic_audit": obs_analyst.semantic_signal_audit()}
            atexit.register(lambda: print("OB4RESULT " + json.dumps(
                marker, sort_keys=True, separators=(",", ":"))))


if __name__ == "__main__":
    unittest.main()
