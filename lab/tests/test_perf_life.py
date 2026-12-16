"""Perf-life protocol: real measurement mechanics, scaling, refusal and comparison."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from lab import perf_life


class PerfLifeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = perf_life.evaluate(
            "val", configs=("i0",), ticks=40, seeds=(0, 1), populations=(1, 2),
            machine="unit-test", commit="deadbeef", dirty="no", image="python:3.13.18-slim")

    def test_rows_measure_cpu_rss_state_throughput_and_separate_counters(self):
        report = self.report
        self.assertEqual(report["split"], "val")
        self.assertEqual(report["privileged"], [])
        self.assertIsNone(report["ceiling_oracle"])
        self.assertFalse(report["resident_algorithm_changes"])
        rows = report["rows"]
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["seed"] for row in rows}, {0, 1})
        for row in rows:
            self.assertEqual(row["config"], "i0")
            self.assertEqual((row["world"], row["ticks"]), (0, 40))
            self.assertEqual(row["cpu_per_tick_us"]["samples"], 40)
            self.assertGreater(row["cpu_us_mean"], 0.0)
            self.assertLessEqual(row["cpu_us_mean"], row["cpu_us_max"])
            self.assertLessEqual(row["cpu_us_p95"], row["cpu_us_p99"])
            self.assertLessEqual(row["cpu_us_p99"], row["cpu_us_max"])
            self.assertGreater(row["rss_current_kib"], 0)
            self.assertGreater(row["rss_peak_kib"], 0)
            self.assertGreaterEqual(row["rss_peak_kib"], row["rss_current_kib"])
            self.assertIsInstance(row["rss_peak_reset"], bool)
            self.assertGreater(row["state_size_bytes"], 0)
            self.assertEqual(row["state_scope"], "full_i0_resident")
            self.assertGreater(row["throughput_ticks_s"], 0.0)
            self.assertGreater(row["wall_s"], 0.0)
            self.assertGreaterEqual(row["experiences"], 32)
            self.assertEqual(row["replays"], 0)
            self.assertGreater(row["updates"], 0)
            self.assertGreater(row["predictions"], 0)
            self.assertGreater(row["cpu_total_ms"], row["cpu_ticks_total_ms"])
        summary = report["summary"][0]
        self.assertEqual(summary["config"], "i0")
        self.assertEqual(summary["runs"], 2)
        self.assertEqual(set(summary["per_seed"]), {"0", "1"})
        self.assertEqual(summary["ticks"], 40)

    def test_state_size_is_serialized_on_disk_and_grows_with_life(self):
        short = perf_life._I0Runner("val", 0, 0, 40)
        short.run()
        size_short = short.state_bytes()["state_size_bytes"]
        long = perf_life._I0Runner("val", 0, 0, 140)
        long.run()
        size_long = long.state_bytes()["state_size_bytes"]
        self.assertGreater(size_short, 0)
        self.assertGreater(size_long, size_short)
        self.assertGreater(len(long.resident.agent.model.log), 32)

    def test_cpu_percentiles_use_measured_tick_samples(self):
        samples = [value * 1000 for value in range(1, 101)] * 100  # 1..100 us ticks
        stats = perf_life._cpu_stats(samples)
        self.assertEqual(stats["samples"], 10000)
        self.assertAlmostEqual(stats["mean"], 50.5)
        self.assertAlmostEqual(stats["p95"], 95.0)
        self.assertAlmostEqual(stats["p99"], 99.0)
        self.assertAlmostEqual(stats["max"], 100.0)

    def test_population_scaling_runs_all_residents_and_reports_per_resident(self):
        scaling = self.report["scaling"]
        self.assertEqual([row["population"] for row in scaling], [1, 2])
        for row in scaling:
            self.assertEqual(row["config"], "i0")
            self.assertEqual(row["total_ticks"], row["population"] * 40)
            self.assertEqual(row["residents"], row["population"])
            self.assertGreater(row["wall_s"], 0.0)
            self.assertGreater(row["throughput_ticks_s"], 0.0)
            self.assertGreater(row["rss_current_kib"], 0)
            self.assertGreater(row["rss_peak_kib"], 0)
            self.assertGreater(row["rss_current_per_resident_kib"], 0)
            self.assertGreater(row["rss_delta_per_resident_kib"], 0)
            self.assertAlmostEqual(row["wall_s_per_resident"],
                                   row["wall_s"] / row["population"])
        self.assertEqual(scaling[1]["total_ticks"], 80)

    def test_hardware_manifest_and_proc_parsers(self):
        report = self.report
        self.assertEqual(report["manifest"]["commit"], "deadbeef")
        self.assertEqual(report["manifest"]["machine"], "unit-test")
        self.assertEqual(report["manifest"]["image"], "python:3.13.18-slim")
        self.assertTrue(report["manifest"]["python"])
        self.assertTrue(report["manifest"]["loadavg_before"])
        self.assertTrue(report["manifest"]["loadavg_after"])
        hardware = report["hardware"]
        self.assertTrue(hardware["cpu_model"])
        self.assertGreaterEqual(hardware["logical_cores"], 1)
        self.assertGreater(hardware["memory_total_kib"], 0)
        cpu = perf_life._parse_cpuinfo(
            "processor\t: 0\nmodel name\t: Sample CPU\nphysical id\t: 0\ncore id\t: 0\n"
            "processor\t: 1\nmodel name\t: Sample CPU\nphysical id\t: 0\ncore id\t: 1\n")
        self.assertEqual(cpu["cpu_model"], "Sample CPU")
        self.assertEqual(cpu["logical_cores"], 2)
        self.assertEqual(cpu["physical_cores"], 2)
        mem = perf_life._parse_meminfo("MemTotal: 4096 kB\nMemAvailable: 2048 kB\n")
        self.assertEqual(mem["MemTotal"], 4096)
        self.assertEqual(mem["MemAvailable"], 2048)
        fake = json.loads(json.dumps(self.report))
        fake["hardware"]["memory_total_kib"] = 8 * 1024 * 1024
        self.assertIn("8.0 GiB", perf_life.render_comparison([fake]).splitlines()[2])

    def test_comparison_uses_per_config_ticks_and_never_requested_ticks(self):
        report = json.loads(json.dumps(self.report))
        report["ticks"] = 2000
        report["summary"][0]["ticks"] = 122
        row = perf_life.render_comparison([report]).splitlines()[2]
        self.assertIn("| 122 |", row)
        self.assertNotIn("| 2000 |", row)
        report["summary"][0]["ticks"] = None
        row = perf_life.render_comparison([report]).splitlines()[2]
        self.assertIn("| n/a |", row)
        self.assertNotIn("| 2000 |", row)

    def test_comparison_table_is_machine_by_configuration(self):
        other = json.loads(json.dumps(self.report))
        other["manifest"]["machine"] = "second-host"
        other["manifest"]["commit"] = "cafebabe"
        table = perf_life.render_comparison([self.report, other])
        lines = table.splitlines()
        self.assertIn("| machine |", lines[0])
        self.assertIn("config", lines[0])
        self.assertEqual(len(lines), 4)
        self.assertIn("unit-test", lines[2])
        self.assertIn("second-host", lines[3])
        self.assertIn("cafebabe", lines[3])
        self.assertIn("| i0 |", lines[2])

    def test_test_split_refused_and_cli_writes_no_output(self):
        for split in ("test", "train"):
            with self.assertRaises(ValueError):
                perf_life.evaluate(split, configs=("i0",), ticks=10, seeds=(0,),
                                   populations=(1,))
        with self.assertRaises(ValueError):
            perf_life.evaluate("val", configs=("i0",), ticks=10, seeds=(0,),
                               populations=(1,), scale_config="i1")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "refused.json"
            code = perf_life.main([
                "--split", "test", "--configs", "i0", "--ticks", "10", "--seeds", "0",
                "--populations", "1", "--out", str(out)])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())
            ok = Path(tmp) / "ok.json"
            code = perf_life.main([
                "--split", "val", "--configs", "i0", "--ticks", "12", "--seeds", "0",
                "--populations", "1", "--machine", "cli", "--commit", "abc",
                "--dirty", "no", "--image", "img", "--out", str(ok)])
            self.assertEqual(code, 0)
            payload = json.loads(ok.read_text(encoding="utf-8"))
            self.assertEqual(payload["manifest"]["machine"], "cli")
            self.assertEqual(payload["rows"][0]["ticks"], 12)

    def test_optional_existing_configurations_run_when_available(self):
        optional = [name for name in ("i0_sf", "i1") if name in perf_life.CONFIGS]
        if not optional:
            self.skipTest("no optional configuration available")
        report = perf_life.evaluate(
            "val", configs=tuple(optional), ticks=8, seeds=(0,), populations=(1,),
            machine="unit-test", commit="deadbeef", dirty="no", image="img")
        by_config = {row["config"]: row for row in report["rows"]}
        self.assertEqual(set(by_config), set(optional))
        for name in optional:
            row = by_config[name]
            self.assertGreater(row["ticks"], 0)
            self.assertEqual(row["cpu_per_tick_us"]["samples"], row["ticks"])
            self.assertGreater(row["cpu_us_mean"], 0.0)
            self.assertGreater(row["rss_peak_kib"], 0)
            self.assertGreater(row["throughput_ticks_s"], 0.0)
            self.assertGreaterEqual(row["experiences"], 0)
            self.assertGreaterEqual(row["updates"], 0)
            self.assertIn("replays", row)


if __name__ == "__main__":
    unittest.main()

