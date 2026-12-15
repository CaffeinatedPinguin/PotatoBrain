"""Tests for the long real I0 observation package (p89b)."""
from __future__ import annotations
import hashlib, json, tempfile, unittest
from pathlib import Path
from lab import obs_export, obs_package, trace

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
            print("obs-package-sample-start")
            print((out / "report.md").read_text(encoding="utf-8")[:1400])
            print("obs-package-sample-end")
            self.assertNotIn(str(root), (out / "manifest.json").read_text(encoding="utf-8"))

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


if __name__ == "__main__":
    unittest.main()
