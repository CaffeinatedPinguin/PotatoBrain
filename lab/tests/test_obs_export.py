"""Tests for the deterministic observation trace export package (#89)."""
from __future__ import annotations
import copy, hashlib, io, json, tempfile, unittest
from pathlib import Path
from lab import obs_analyst, obs_export, skill_i0, trace, trace_adapters
from lab.skill import world
from lab.skill_context import ContextAgent
from lab.skill_tasks import practice

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "trace"


def write_jsonl(path, records):
    text = "".join(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                   for record in records)
    path.write_text(text, encoding="utf-8")
    return text.encode("utf-8")


def read_package(folder):
    return {path.name: path.read_text(encoding="utf-8")
            for path in sorted(Path(folder).iterdir())}


def build_i0_records():
    buffer, env = io.StringIO(), world("val", 0)
    writer = trace.TraceWriter(buffer, "fixture-i0", "val:0", "i0", clock=None,
                               model="i0-context")
    trace_adapters.trace_i0_world(env, writer, tick=0)
    tracer = trace_adapters.I0Trace(writer)
    agent = tracer.wrap_agent(skill_i0.I0Agent(
        tracer.wrap_model(ContextAgent(0)), seed=0, budget=skill_i0.BUDGET))
    candidates = [p for p in practice("val", 0, 32) if env.apply(*p) != p[0]]
    item, op = min(candidates, key=lambda p: p[1])
    result = env.apply(item, op)
    agent.observe(item, op, result)
    agent.start_task()
    action = agent.decide(item, result)
    if action is not None:
        agent.observe(item, action, env.apply(item, action))
    return trace.read_jsonl(buffer.getvalue().splitlines())


def insert_evaluator_snapshot(records, tick=30):
    records = copy.deepcopy(records)
    rules = [{"condition": (i + 1) % 8, "target": i, "value": i % 2} for i in range(8)]
    index = next(i for i, record in enumerate(records) if record["tick"] >= tick)
    snapshot_tick = records[index]["tick"]
    snapshot_seq = records[index]["seq"]
    for record in records[index:]:
        record["seq"] += 1
    previous = records[index - 1]
    snapshot = {
        "v": 1, "kind": "snapshot", "run": previous["run"], "world": previous["world"],
        "resident": previous["resident"], "tick": snapshot_tick, "seq": snapshot_seq,
        "type": "snapshot", "view": "evaluator", "data": {"rules": rules},
    }
    return records[:index] + [snapshot] + records[index:]


class ExportTest(unittest.TestCase):
    def test_synthetic_package_is_deterministic_separated_and_path_free(self):
        records = obs_analyst.synthetic_trace("environment", changed=True, seed=0)
        records = copy.deepcopy(records)
        records[1]["unknown_path"] = "/home/private-user/secret"
        records[1]["data"]["debug_path"] = "/home/private-user/secret"
        trace.validate(records)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            trace_path = root / "trace.jsonl"
            raw = write_jsonl(trace_path, records)
            out1, out2 = root / "one", root / "two"
            self.assertEqual(obs_export.main(
                ["--trace", str(trace_path), "--out", str(out1), "--seed", "0"]), 0)
            self.assertEqual(obs_export.main(
                ["--trace", str(trace_path), "--out", str(out2), "--seed", "0"]), 0)
            first, second = read_package(out1), read_package(out2)
            self.assertEqual(set(first), set(obs_export.FILES))
            self.assertEqual(first, second)
            combined = "".join(first.values())
            self.assertNotIn(str(root), combined)
            self.assertNotIn("/home/private-user", combined)
            self.assertNotIn("private-user", combined)
            manifest = json.loads(first["manifest.json"])
            self.assertEqual((manifest["export_version"], manifest["schema_version"]), (1, 1))
            self.assertEqual(manifest["seed"], 0)
            self.assertEqual(manifest["input"]["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(manifest["input"]["records"], len(records))
            self.assertNotIn(str(trace_path), manifest["command"])
            for name, info in manifest["files"].items():
                encoded = first[name].encode("utf-8")
                self.assertEqual(info["bytes"], len(encoded))
                self.assertEqual(info["sha256"], hashlib.sha256(encoded).hexdigest())
            metrics = json.loads(first["metrics.json"])
            counts = metrics["counts"]
            self.assertEqual(counts["records"], len(records))
            self.assertEqual(counts["resident_records"] + counts["evaluator_records"],
                             len(records))
            self.assertGreaterEqual(len(metrics["analyst"]["alerts"]), 1)
            evidence = json.loads(first["evidence.json"])
            self.assertTrue(evidence["fragments"])
            alert = metrics["analyst"]["alerts"][0]
            fragment = evidence["fragments"][0]
            resident_seqs = {record["seq"] for record in fragment["resident"]}
            self.assertTrue(set(alert["evidence_seqs"]) <= resident_seqs)
            for record in fragment["resident"]:
                self.assertEqual(record["view"], "resident")
                self.assertNotIn("rules", record["data"])
                self.assertIn("event_id", record)
                self.assertIn("status", record)
            self.assertFalse(fragment["truncated"])
            report = first["report.md"]
            for heading in ("## Goal", "## Method", "## Results", "## Limitations"):
                self.assertIn(heading, report)
            self.assertIn("not a probability", report)
            self.assertIn("Questions for reviewer", first["questions.md"])

    def test_generated_real_i0_trace_export_keeps_view_separation(self):
        records = build_i0_records()
        self.assertEqual(trace.validate(records), [])
        self.assertEqual(len(records), 6)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            trace_path = root / "i0.jsonl"
            write_jsonl(trace_path, records)
            out = root / "export"
            obs_export.main(["--trace", str(trace_path), "--out", str(out)])
            package = read_package(out)
            metrics = json.loads(package["metrics.json"])
            counts = metrics["counts"]
            self.assertEqual((counts["records"], counts["resident_records"],
                              counts["evaluator_records"]), (6, 5, 1))
            self.assertEqual(metrics["analyst"]["evaluator_ignored"], 1)
            self.assertEqual(metrics["analyst"]["alerts"], [])
            self.assertIn("does not support a change claim", package["report.md"])
            self.assertEqual(metrics["experiment_results"], [])
            self.assertIn("no alerts", package["questions.md"].lower())
            evidence = json.loads(package["evidence.json"])
            truth = evidence["evaluator"]["records"]
            self.assertEqual(len(truth), 1)
            self.assertEqual((truth[0]["view"], truth[0]["evaluator_only"]), ("evaluator", True))
            self.assertEqual(len(truth[0]["data"]["rules"]), 8)
            self.assertNotIn("rules", json.dumps(evidence["fragments"]))
            self.assertEqual(metrics["evidence"]["evaluator_truth_records"], 1)

    def test_fragments_mark_unavailable_evaluator_and_bounds(self):
        records = obs_analyst.synthetic_trace(
            "environment", changed=True, seed=0, missing=True)
        records = insert_evaluator_snapshot(records, tick=30)
        self.assertEqual(len(trace.validate(records)), 1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            trace_path = root / "trace.jsonl"
            raw = write_jsonl(trace_path, records)
            out = root / "export"
            obs_export.main(["--trace", str(trace_path), "--out", str(out)])
            evidence = json.loads((out / "evidence.json").read_text(encoding="utf-8"))
            self.assertTrue(evidence["fragments"])
            fragment = evidence["fragments"][0]
            self.assertTrue(fragment["unavailable_seqs"])
            self.assertTrue(any(record["type"] == "unavailable"
                                and record["status"] == "unavailable"
                                for record in fragment["resident"]))
            self.assertEqual(evidence["unavailable"]["gaps"][0]["status"], "unavailable")
            self.assertTrue(evidence["unavailable"]["resident"])
            self.assertTrue(fragment["evaluator"])
            for record in fragment["evaluator"]:
                self.assertEqual(record["view"], "evaluator")
                self.assertTrue(record["evaluator_only"])
                self.assertIn("rules", record["data"])
            for record in fragment["resident"]:
                self.assertEqual(record["view"], "resident")
                self.assertNotIn("rules", record["data"])
            self.assertIn("evaluator-only truth", fragment["evaluator_note"])
            zero = root / "zero"
            obs_export.export_records(records, raw, zero, seed=0,
                                      limits={"max_fragments": 0})
            clipped = json.loads((zero / "evidence.json").read_text(encoding="utf-8"))
            self.assertEqual(clipped["fragments"], [])
            self.assertTrue(clipped["truncated"])
            self.assertGreaterEqual(clipped["alerts_not_fragmented"], 1)
            small = root / "small"
            obs_export.export_records(records, raw, small, seed=0,
                                      limits={"max_records_per_fragment": 5})
            bounded = json.loads((small / "evidence.json").read_text(encoding="utf-8"))
            self.assertTrue(bounded["fragments"][0]["truncated"])
            self.assertLessEqual(bounded["fragments"][0]["record_count"], 5)
            tiny = root / "tiny"
            obs_export.export_records(records, raw, tiny, seed=0,
                                      limits={"max_evidence_bytes": 4000})
            text = (tiny / "evidence.json").read_text(encoding="utf-8")
            tiny_evidence = json.loads(text)
            self.assertLessEqual(len(text.encode("utf-8")), 4000)
            self.assertTrue(tiny_evidence["truncated"])

    def test_evidence_metrics_and_report_bounds_hold(self):
        base = obs_analyst.synthetic_trace("environment", changed=True, seed=0)
        records = copy.deepcopy(base)
        last = records[-1]
        for index in range(120):
            records.append({
                "v": 1, "kind": "event", "run": last["run"], "world": last["world"],
                "resident": last["resident"], "tick": last["tick"],
                "seq": last["seq"] + 1 + index, "type": "unavailable", "view": "resident",
                "data": {"reason": f"dropped {index}"}})
        trace.validate(records)
        raw = "".join(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                      for record in records).encode("utf-8")
        raw_base = "".join(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                           for record in base).encode("utf-8")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            keep = obs_export.export_records(
                records, raw, root / "keep", seed=0, limits={"max_evidence_bytes": 90000})
            text = keep["evidence.json"]
            self.assertLessEqual(len(text.encode("utf-8")), 90000)
            kept = json.loads(text)
            self.assertTrue(kept["fragments"])
            self.assertTrue(kept["unavailable"]["truncated"])
            self.assertGreater(kept["unavailable"]["omitted"]["resident"], 0)
            small = obs_export.export_records(
                records, raw, root / "small", seed=0,
                limits={"max_evidence_bytes": 8000, "max_metric_entries": 5})
            self.assertLessEqual(len(small["evidence.json"].encode("utf-8")), 8000)
            metrics = json.loads(small["metrics.json"])
            review_env = metrics["analyst"]["review"]["evidence"]["environment"]
            self.assertLessEqual(len(review_env["seqs"]), 5)
            self.assertTrue(review_env["seqs_truncated"])
            self.assertLessEqual(len(metrics["analyst"]["unavailable"]), 5)
            self.assertTrue(metrics["analyst"]["unavailable_truncated"])
            alerts = obs_analyst.detect_changes(base)["alerts"]
            many = [dict(alerts[0]) for _ in range(6)]
            capped = obs_export.export_records(
                base, raw_base, root / "caps", alerts=many,
                results={"blob": "x" * 500}, seed=0,
                limits={"max_alerts": 3, "max_report_alerts": 2, "max_results_bytes": 100})
            metrics = json.loads(capped["metrics.json"])
            self.assertEqual(len(metrics["analyst"]["alerts"]), 3)
            self.assertEqual(metrics["analyst"]["alerts_total"], 6)
            self.assertTrue(metrics["analyst"]["alerts_truncated"])
            self.assertEqual(metrics["experiment_results"], [])
            self.assertTrue(metrics["experiment_results_truncated"]["truncated"])
            self.assertIn("more alert(s) omitted from report", capped["report.md"])
            self.assertIn("omitted by max_alerts=3", capped["report.md"])
            self.assertIn("omitted by max_results_bytes=100", capped["report.md"])
            with self.assertRaises(ValueError):
                obs_export.export_records(base, raw_base, root / "fail", seed=0,
                                          limits={"max_evidence_bytes": 10})

    def test_optional_inputs_are_hashed_and_sanitized(self):
        records = obs_analyst.synthetic_trace("action", changed=True, seed=1)
        alerts = copy.deepcopy(obs_analyst.detect_changes(records)["alerts"])
        alerts[0]["/home/private-user/alert-key"] = "path-key"
        alerts[0]["person@example.org"] = "email-key"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            trace_path = root / "trace.jsonl"
            write_jsonl(trace_path, records)
            alerts_path = root / "alerts.json"
            alerts_path.write_text(json.dumps(alerts), encoding="utf-8")
            results_path = root / "results.json"
            results_path.write_text(json.dumps({
                "accuracy": 0.5, "note": "/home/private-user/report",
                "contact": "person@example.org",
                "/home/private-user/key": {"person@example.org": 1}}), encoding="utf-8")
            out = root / "export"
            obs_export.main(["--trace", str(trace_path), "--out", str(out),
                             "--alerts", str(alerts_path), "--results", str(results_path),
                             "--seed", "7"])
            package = read_package(out)
            manifest = json.loads(package["manifest.json"])
            self.assertEqual(manifest["seed"], 7)
            self.assertIn("alerts_sha256", manifest["aux_inputs"])
            self.assertIn("results_sha256", manifest["aux_inputs"])
            self.assertNotIn(str(root), package["manifest.json"])
            self.assertIn("--alerts <alerts.json>", manifest["command"])
            self.assertIn("--results <results.json>", manifest["command"])
            metrics = json.loads(package["metrics.json"])
            self.assertEqual(metrics["analyst"]["source"], "provided")
            self.assertEqual(metrics["experiment_results"][0]["accuracy"], 0.5)
            combined = "".join(package.values())
            self.assertNotIn("private-user", combined)
            self.assertNotIn("person@example.org", combined)
            self.assertIn("provided by the caller", package["report.md"])
            self.assertIn("unverified by the analyst", package["report.md"])
            self.assertNotIn("read resident events only and produced",
                             package["report.md"])

    def test_cli_refuses_test_split_and_writes_nothing(self):
        records = obs_analyst.synthetic_trace("environment", changed=False, seed=0)
        test_records = [dict(record, world="synthetic:test") for record in records]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "test.jsonl"
            write_jsonl(path, test_records)
            out = root / "export"
            with self.assertRaises(SystemExit):
                obs_export.main(["--trace", str(path), "--out", str(out)])
            self.assertFalse(out.exists())
            with self.assertRaises(ValueError):
                obs_export.export_records(test_records, path.read_bytes(), out)

    def test_selected_evidence_export_keeps_global_limits(self):
        base = obs_analyst.synthetic_trace("environment", changed=True, seed=0)
        records = insert_evaluator_snapshot(base, tick=30)
        raw = "".join(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                      for record in records).encode("utf-8")
        alert = obs_analyst.detect_changes(records)["alerts"][0]
        seq = alert["evidence_seqs"][0]
        event_id = f"{records[0]['run']}:{seq}"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            trace_path = root / "trace.jsonl"
            write_jsonl(trace_path, records)
            out1, out2 = root / "one", root / "two"
            args = ["--trace", str(trace_path), "--out", str(out1), "--event-id", event_id]
            self.assertEqual(obs_export.main(args), 0)
            self.assertEqual(obs_export.main(["--trace", str(trace_path), "--out", str(out2),
                                              "--event-id", event_id]), 0)
            first, second = read_package(out1), read_package(out2)
            self.assertEqual(first, second)
            self.assertEqual(set(first), set(obs_export.FILES) | {"selected_evidence.json"})
            selected = json.loads(first["selected_evidence.json"])
            self.assertEqual(selected["selection"], {"event_id": event_id})
            self.assertEqual(selected["resolved"]["event_id"], event_id)
            self.assertEqual(selected["resolved"]["seq"], seq)
            self.assertGreater(selected["record_count"], 1)
            self.assertFalse(selected["truncated"])
            self.assertGreater(len(selected["resident"]), 0)
            self.assertTrue(any(record["event_id"] == event_id
                                and record["status"] == "available"
                                for record in selected["resident"] + selected["evaluator"]))
            for record in selected["resident"]:
                self.assertEqual(record["view"], "resident")
                self.assertEqual(record["run"], records[0]["run"])
                self.assertNotIn("rules", record["data"])
            for record in selected["evaluator"]:
                self.assertEqual(record["view"], "evaluator")
                self.assertTrue(record["evaluator_only"])
            self.assertIn("evaluator-only truth", selected["evaluator_note"])
            self.assertLessEqual(len(first["selected_evidence.json"].encode("utf-8")),
                                 obs_export.MAX_SELECTED_BYTES)
            manifest = json.loads(first["manifest.json"])
            self.assertEqual(manifest["selected"]["selection"], {"event_id": event_id})
            self.assertTrue(manifest["selected"]["limits_unchanged"])
            self.assertIn("selected_evidence.json", manifest["files"])
            self.assertEqual(
                manifest["files"]["selected_evidence.json"]["sha256"],
                hashlib.sha256(first["selected_evidence.json"].encode("utf-8")).hexdigest())
            self.assertIn("--event-id <event_id>", manifest["command"])
            metrics = json.loads(first["metrics.json"])
            limits = metrics["evidence"]["limits"]
            self.assertEqual(limits, obs_export.DEFAULT_LIMITS)
            self.assertLessEqual(len(first["evidence.json"].encode("utf-8")),
                                 limits["max_evidence_bytes"])
            self.assertLessEqual(len(metrics["analyst"]["alerts"]),
                                 limits["max_alerts"])
            self.assertLessEqual(metrics["selected_evidence"]["record_count"],
                                 limits["max_records_per_fragment"])
            self.assertTrue(metrics["selected_evidence"]["limits_unchanged"])
            self.assertIn("Selected evidence", first["report.md"])
            self.assertNotIn("selected_evidence.json",
                             json.dumps(json.loads(first["evidence.json"])))
            run_out = root / "run"
            obs_export.main(["--trace", str(trace_path), "--out", str(run_out),
                             "--run", records[0]["run"],
                             "--resident", records[0]["resident"]])
            by_run = json.loads((run_out / "selected_evidence.json").read_text(encoding="utf-8"))
            self.assertEqual(by_run["selection"],
                             {"run": records[0]["run"], "resident": records[0]["resident"]})
            self.assertTrue(by_run["resident"])
            for record in by_run["resident"] + by_run["evaluator"]:
                self.assertEqual(record["run"], records[0]["run"])
                self.assertEqual(record["resident"], records[0]["resident"])
            with self.assertRaises(ValueError):
                obs_export.build_package(records, raw_bytes=raw,
                                         selection={"event_id": "missing:999"})
            with self.assertRaises(ValueError):
                obs_export.build_package(records, raw_bytes=raw, selection={})

    def test_pilot_report_metrics_and_determinism(self):
        pilot = obs_export.pilot_report()
        self.assertEqual(pilot["schema_version"], 1)
        self.assertEqual(set(pilot["rows"]),
                         {"synthetic_environment_seed0", "synthetic_action_seed1",
                          "i0_val_fixture_seed0"})
        for name, row in pilot["rows"].items():
            self.assertTrue(row["deterministic"], name)
            self.assertEqual(row["repeats"], 2)
            self.assertEqual((row["experiences"], row["replays"], row["updates"]), (0, 0, 0))
            self.assertGreater(row["cpu_us_per_export"], 0.0)
            self.assertGreater(row["peak_rss_kib"], 0)
            self.assertGreater(row["package_bytes"], 0)
            self.assertGreater(row["evidence_bytes"], 0)
        self.assertGreaterEqual(pilot["rows"]["synthetic_environment_seed0"]["alerts"], 1)
        self.assertEqual(pilot["rows"]["i0_val_fixture_seed0"]["evaluator_records"], 1)
        self.assertEqual(pilot["rows"]["i0_val_fixture_seed0"]["evaluator_truth_records"], 1)
        print("manifest", json.dumps({"rows": pilot["rows"]}, sort_keys=True))
        header = ("| scenario | split | seed | records | resident | evaluator | "
                  "evaluator truth | alerts | fragments | unavailable | package bytes | "
                  "evidence bytes | repeats | deterministic | CPU us/export | peak RSS KiB | "
                  "experiences | replays | updates |")
        print("pilot-table")
        print(header)
        print("|" + "---|" * 19)
        for name in sorted(pilot["rows"]):
            row = pilot["rows"][name]
            values = [name, row["split"], row["seed"], row["records"], row["resident_records"],
                      row["evaluator_records"], row["evaluator_truth_records"], row["alerts"],
                      row["fragments"], row["unavailable_markers"], row["package_bytes"],
                      row["evidence_bytes"], row["repeats"],
                      str(row["deterministic"]).lower(), row["cpu_us_per_export"],
                      row["peak_rss_kib"], row["experiences"], row["replays"], row["updates"]]
            print("| " + " | ".join(str(value) for value in values) + " |")


if __name__ == "__main__":
    unittest.main()
