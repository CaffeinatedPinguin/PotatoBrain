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

    def test_sf_runner_uses_budget_job_context_model_and_saves(self):
        from lab import skill_sf_i0
        from lab.skill_belief import TrackedContext
        short = perf_life._I0SFRunner("val", 0, 0, 30)
        short.run()
        counts_short = short.counts()
        self.assertIsInstance(short.agent.model, TrackedContext)
        self.assertIsInstance(short.agent.sf_budget, skill_sf_i0.BudgetSFJob)
        self.assertEqual(counts_short["setup_experiences"], 96)
        self.assertEqual(counts_short["life_experiences"], 96)
        self.assertEqual(counts_short["experiences"],
                         counts_short["setup_experiences"] + counts_short["life_experiences"])
        self.assertGreater(counts_short["setup_model_updates"], 0)
        self.assertGreater(counts_short["life_model_updates"], 0)
        self.assertEqual(counts_short["model_updates"],
                         counts_short["setup_model_updates"]
                         + counts_short["life_model_updates"])
        self.assertGreater(counts_short["sf_invalidations"], 0)
        self.assertGreater(counts_short["sf_update_nodes"], 0)
        self.assertGreaterEqual(short.agent.sf_budget.generation, 2)
        self.assertGreater(counts_short["sf_budget_nodes"], 0)
        self.assertGreater(short.agent.sf_budget.ticks, 0)
        self.assertGreater(short.agent.sf_budget.transitions.cache.nodes, 0)
        self.assertTrue(counts_short["sf_ready"])
        self.assertGreater(counts_short["sf_budget_breakdown"]["gpi"], 0)
        self.assertLess(counts_short["sf_fallback_ticks"], short.ticks)
        state = short.state_bytes()
        self.assertGreater(state["state_size_bytes"], 0)
        self.assertEqual(state["state_scope"], "full_i0_sf_budget_resident")
        self.assertIn("sf_budget_cpu_us", counts_short)
        self.assertLessEqual(counts_short["combined_nodes_max_per_tick"], 16)

    def test_i1_runner_runs_all_six_stages_with_counters_and_state(self):
        runner = perf_life._I1Runner("val", 0, 0, 8)
        samples = runner.run()
        counts = runner.counts()
        self.assertEqual(counts["stages"], ["stage1", "stage2", "stage3", "stage4",
                                            "stage5", "stage6"])
        self.assertGreater(len(samples), 100)
        self.assertGreater(sum(samples) / len(samples) / 1000.0, 1.0)
        self.assertGreater(counts["experiences"], 0)
        self.assertGreater(counts["updates"], 0)
        self.assertGreaterEqual(counts["replays"], 0)
        self.assertGreater(counts["memory_contexts"], 0)
        self.assertGreater(counts["memory_observations"], 0)
        self.assertGreater(counts["voi_memory_size"], 0)
        state = runner.state_bytes()
        self.assertGreater(state["state_size_bytes"], 0)
        self.assertEqual(state["state_scope"], "full_i1_components_via_skill_save_tags")

    def test_world_cost_formula_fit_and_report_uses_manifest_hardware(self):
        entry = {"config": "i0", "cpu_us_mean": 1000.0}  # 1 ms per tick
        hardware = {"logical_cores": 4}
        cost = perf_life.world_cost(entry, hardware, world_tick_us=10.0,
                                    tick_rate=10.0, populations=(1, 10),
                                    shares=(0.4, 0.5))
        self.assertAlmostEqual(cost["resident_cpu_s_per_tick"], 0.001)
        self.assertAlmostEqual(cost["world_tick_cpu_s_per_tick"], 0.00001)
        first, tenth = cost["cases"]
        self.assertAlmostEqual(first["cpu_s_per_clock_s"], 10 * (0.001 + 0.00001))
        self.assertAlmostEqual(first["one_core_percent"], 100 * (0.001 + 0.00001) * 10)
        self.assertAlmostEqual(first["all_cores_percent"],
                               100 * (0.001 + 0.00001) * 10 / 4)
        self.assertAlmostEqual(tenth["cpu_s_per_clock_s"], 10 * (0.01 + 0.00001))
        self.assertEqual(cost["fit"]["40%"]["all_cores_residents"], 159)
        self.assertEqual(cost["fit"]["50%"]["all_cores_residents"], 199)
        self.assertEqual(cost["fit"]["40%"]["one_core_residents"], 39)
        faster = perf_life.world_cost(entry, hardware, 10.0, 20.0, (1,), (0.4, 0.5))
        self.assertAlmostEqual(faster["cases"][0]["cpu_s_per_clock_s"],
                               2 * cost["cases"][0]["cpu_s_per_clock_s"])
        self.assertEqual(faster["fit"]["40%"]["all_cores_residents"], 79)
        report = self.report
        self.assertEqual(report["manifest"]["tick_rate_hz"], 10.0)
        self.assertEqual(report["manifest"]["hardware"]["logical_cores"],
                         report["hardware"]["logical_cores"])
        self.assertTrue(report["world_costs"])
        self.assertEqual(report["world_costs"][0]["config"], "i0")
        self.assertIn("all_cores_percent", report["world_costs"][0]["cases"][0])
        self.assertIn("| config | tick rate Hz | residents |",
                      perf_life.render_world_costs(report))
        with self.assertRaises(ValueError):
            perf_life.world_cost(entry, hardware, 10.0, 0.0)
        with self.assertRaises(ValueError):
            perf_life.evaluate("val", configs=("i0",), ticks=4, seeds=(0,), populations=(1,),
                               tick_rate=0.0)

    def test_manifest_records_uptime_load_and_sequential_measurement(self):
        manifest = self.report["manifest"]
        self.assertTrue(manifest["measurement_sequential"])
        self.assertTrue(manifest["loadavg_before"])
        self.assertTrue(manifest["loadavg_after"])
        self.assertNotEqual(manifest["uptime_before"], "unknown")
        self.assertNotEqual(manifest["uptime_after"], "unknown")
        self.assertGreaterEqual(float(manifest["uptime_after"]),
                                float(manifest["uptime_before"]))
        self.assertIn("world_tick", self.report)
        self.assertGreater(self.report["world_tick"]["world_tick_cpu_us_mean"], 0.0)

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
            self.assertGreater(row["measurement_samples"], 0)
            self.assertEqual(row["cpu_per_tick_us"]["samples"], row["measurement_samples"])
            self.assertEqual(row["samples"], row["measurement_samples"])
            self.assertGreater(row["internal_ops"], 0)
            self.assertGreater(row["cpu_us_mean"], 0.0)
            self.assertGreater(row["rss_peak_kib"], 0)
            self.assertGreater(row["throughput_ticks_s"], 0.0)
            self.assertGreaterEqual(row["process_cpu_total_ms"], row["cpu_ticks_total_ms"])
            self.assertGreaterEqual(row["cpu_unmeasured_ms"], 0.0)
            self.assertGreater(row["resident_cpu_ms"], 0.0)
            self.assertGreater(row["sample_cpu_ms"], 0.0)
            self.assertLessEqual(row["resident_cpu_ms"], row["process_cpu_total_ms"])
            if name == "i1":
                self.assertNotEqual(row["measurement_samples"], row["ticks"])
            self.assertGreater(row["state_save_cpu_ms"], 0.0)
            self.assertGreater(row["state_size_bytes"], 0)
            self.assertGreaterEqual(row["experiences"], 0)
            self.assertGreaterEqual(row["updates"], 0)
            self.assertIn("replays", row)

    def test_rows_separate_real_ticks_samples_ops_and_report_process_cpu(self):
        row = self.report["rows"][0]
        self.assertEqual(row["ticks"], 40)
        self.assertEqual(row["measurement_samples"], 40)
        self.assertGreater(row["internal_ops"], row["ticks"])
        self.assertAlmostEqual(
            row["cpu_unmeasured_ms"],
            max(0.0, row["process_cpu_total_ms"] - row["cpu_ticks_total_ms"]),
            places=6)
        self.assertGreater(row["cpu_total_ms"], row["cpu_ticks_total_ms"])
        self.assertGreater(row["state_save_cpu_ms"], 0.0)
        self.assertGreater(row["state_size_bytes"], 0)
        self.assertGreater(row["cpu_us_p99"], 0.0)
        self.assertGreater(row["rss_peak_kib"], 0)
        self.assertGreaterEqual(row["cpu_beyond_setup_save_ms"], 0.0)
        self.assertGreater(row["resident_cpu_ms"], 0.0)
        self.assertGreater(row["sample_cpu_ms"], 0.0)
        self.assertEqual(row["sample_cpu_ms"], row["cpu_ticks_total_ms"])
        self.assertEqual(row["process_cpu_ms"], row["process_cpu_total_ms"])
        self.assertLessEqual(row["resident_cpu_ms"], row["process_cpu_total_ms"])
        self.assertLessEqual(row["sample_cpu_ms"], row["process_cpu_total_ms"])
        self.assertAlmostEqual(row["resident_cpu_us_per_real_tick"],
                               row["resident_cpu_ms"] * 1000.0 / row["ticks"],
                               places=6)

    def test_shared_tick_population_loop_is_not_sequential_replay(self):
        for row in self.report["scaling"]:
            self.assertTrue(row["shared_loop"])
            self.assertTrue(row["shared_tick_loop"])
            self.assertTrue(row["shared_world"])
            self.assertEqual(row["shared_ticks"], 40)
            self.assertEqual(row["measurement_samples"], 40)
            self.assertEqual(row["ticks_per_resident"], 40)
            self.assertEqual(row["total_ticks"], row["population"] * 40)
            self.assertAlmostEqual(row["cpu_us_mean_per_resident"],
                                   row["cpu_us_mean"] / row["population"])
            self.assertGreaterEqual(row["process_cpu_total_ms"],
                                    row["cpu_samples_total_ms"])
            self.assertGreaterEqual(row["cpu_unmeasured_ms"], 0.0)
            self.assertGreater(row["cpu_us_p99"], 0.0)
            self.assertGreater(row["rss_delta_per_resident_kib"], 0.0)
            self.assertGreater(row["resident_cpu_ms_total"], 0.0)
            self.assertGreater(row["resident_cpu_ms_per_resident"], 0.0)
            self.assertLessEqual(row["resident_cpu_ms_total"],
                                 row["process_cpu_total_ms"])
            self.assertLessEqual(row["cpu_samples_total_ms"],
                                 row["process_cpu_total_ms"])

    def test_world_cost_is_marked_lower_bound_not_full_world(self):
        self.assertFalse(self.report["world_tick"]["full_world_simulation_cost"])
        self.assertIn("NOT", self.report["world_tick"]["scope"])
        self.assertFalse(self.report["full_world_cost_measured"])
        entry = self.report["world_costs"][0]
        self.assertFalse(entry["full_world_cost_measured"])
        self.assertTrue(entry["world_cost_is_lower_bound"])
        self.assertIn("not_full_world", entry["world_cost_scope"])
        self.assertEqual(entry["load_limits"]["mean_target_range"], [0.30, 0.40])
        self.assertEqual(entry["load_limits"]["hard_limit"], 0.50)
        self.assertIn("30%", entry["fit"])
        self.assertIn("40%", entry["fit"])
        self.assertIn("50%", entry["fit"])
        case = entry["cases"][0]
        self.assertIn("fraction_of_hard_limit", case)
        self.assertIn("meets_hard_limit_50", case)
        self.assertEqual(self.report["target"]["hard_load_limit"], 0.50)
        self.assertGreater(self.report["hardware"]["memory_total_kib"], 0)
        self.assertIn("resident_cpu_us_per_real_tick",
                      self.report["summary"][0])
        self.assertIn("resident_cpu_us_per_real_tick",
                      self.report["world_costs"][0]["resident_cpu_source"])

    def test_world_cost_uses_real_tick_resident_cpu_and_marks_unmeasured_population(self):
        entry = {"config": "i1d", "cpu_us_mean": 5000.0,
                 "resident_cpu_us_per_real_tick": 100.0}
        cost = perf_life.world_cost(
            entry, {"logical_cores": 4}, world_tick_us=10.0, tick_rate=10.0,
            populations=(1, 4), shares=(0.4,), measured_populations=(1,))
        self.assertAlmostEqual(cost["resident_cpu_s_per_tick"], 0.0001)
        self.assertIn("resident-only CPU / real ticks", cost["resident_cpu_source"])
        self.assertEqual(cost["measured_populations"], [1])
        self.assertEqual(cost["unmeasured_populations"], [4])
        first, other = cost["cases"]
        self.assertTrue(first["population_measured"])
        self.assertFalse(other["population_measured"])
        self.assertIn("not measured", other["measurement_status"])
        self.assertAlmostEqual(first["cpu_s_per_clock_s"],
                               10.0 * (0.0001 + 0.00001))
        self.assertNotAlmostEqual(other["cpu_s_per_clock_s"],
                                  10.0 * (4 * 0.005 + 0.00001))

    def test_i1d_runner_runs_actual_integrated_life_and_state(self):
        if "i1d" not in perf_life.CONFIGS:
            self.skipTest("i1d configuration unavailable")
        runner = perf_life._I1DRunner("val", 0, 0, 8)
        samples = runner.run()
        counts = runner.counts()
        self.assertIn("stage1", counts["stages"])
        self.assertIn("stage6", counts["stages"])
        self.assertGreater(len(samples), 100)
        self.assertGreater(runner.real_ticks, 0)
        self.assertNotEqual(len(samples), runner.real_ticks)
        self.assertGreater(runner.resident_cpu_ns, 0)
        self.assertGreater(runner.sf_cpu_ns, 0)
        self.assertGreaterEqual(runner.resident_cpu_ns, runner.sf_cpu_ns)
        self.assertGreater(counts["experiences"], 0)
        self.assertGreater(counts["updates"], 0)
        self.assertGreater(counts["model_updates"], 0)
        self.assertGreaterEqual(counts["replays"], 0)
        self.assertGreater(counts["sf_builds"], 0)
        self.assertGreaterEqual(counts["sf_reuses"], 0)
        self.assertGreaterEqual(counts["sf_knowledge_changes"], 0)
        self.assertGreater(counts["memory_contexts"], 0)
        self.assertGreater(counts["memory_observations"], 0)
        self.assertGreater(counts["latent_causes"], 0)
        self.assertGreater(counts["internal_ops"], 0)
        state = runner.state_bytes()
        self.assertGreater(state["state_size_bytes"], 0)
        self.assertEqual(state["state_scope"], "full_i1d_resident_pickle")
        self.assertGreater(state["state_save_cpu_ms"], 0.0)
        self.assertGreaterEqual(state["state_save_wall_s"], 0.0)
        self.assertGreater(state["state_restore_cpu_ms"], 0.0)
        self.assertGreater(state["state_restore_wall_s"], 0.0)
        self.assertTrue(state["state_restore_ok"])

    def test_shared_tick_coordinator_interleaves_residents_by_round(self):
        coordinator = perf_life._SharedTicks()
        events = []

        def worker(name):
            def run():
                for step in range(3):
                    coordinator.clock()
                    events.append((name, step))
                    coordinator.clock()
            return run

        samples, wall_s = coordinator.execute([worker("A"), worker("B")])
        self.assertGreater(wall_s, 0.0)
        self.assertGreaterEqual(len(samples), 3)
        for step in range(3):
            current = [index for index, (_, value) in enumerate(events) if value == step]
            self.assertEqual(len(current), 2)
            if step:
                previous = [index for index, (_, value) in enumerate(events)
                            if value == step - 1]
                self.assertLess(max(previous), min(current))

    def test_i1d_shared_population_separates_cpu_save_restore_and_load(self):
        import time
        from lab.skill_needs import TICKS as NEEDS_TICKS
        row = perf_life._measure_scaling("i1d", "val", 0, 4, 2)
        self.assertIs(perf_life.i1_life.time, time)
        self.assertIs(perf_life.skill_i0.time, time)
        self.assertEqual(row["config"], "i1d")
        self.assertEqual((row["population"], row["residents"]), (2, 2))
        self.assertTrue(row["shared_loop"])
        self.assertTrue(row["shared_tick_loop"])
        self.assertTrue(row["shared_world"])
        self.assertEqual(row["measurement_samples"], row["samples"])
        self.assertEqual(row["measurement_samples"], row["shared_ticks"])
        self.assertGreater(row["shared_ticks"], 0)
        self.assertEqual(row["total_ticks"], sum(row["real_ticks_per_resident"]))
        self.assertGreater(row["ticks_per_resident"], 0)
        self.assertGreater(row["organism_cpu_ms_total"], 0.0)
        self.assertGreater(row["world_cpu_ms_total"], 0.0)
        self.assertGreaterEqual(row["diagnostics_cpu_ms_total"], 0.0)
        self.assertAlmostEqual(
            row["organism_cpu_ms_total"] + row["world_cpu_ms_total"]
            + row["diagnostics_cpu_ms_total"],
            row["loop_process_cpu_ms_total"], places=3)
        self.assertGreater(row["state_save_cpu_ms_total"], 0.0)
        self.assertGreater(row["state_restore_cpu_ms_total"], 0.0)
        self.assertGreater(row["state_save_wall_s"], 0.0)
        self.assertGreater(row["state_restore_wall_s"], 0.0)
        self.assertTrue(row["state_restore_ok"])
        self.assertGreater(row["state_size_bytes_per_resident"], 0)
        self.assertLessEqual(row["state_size_bytes_per_resident"],
                             row["state_size_bytes_total"])
        self.assertEqual(row["shared_loop_cpu_ms_total"],
                         row["loop_process_cpu_ms_total"])
        self.assertGreaterEqual(row["process_cpu_total_ms"],
                                row["shared_loop_cpu_ms_total"])
        self.assertGreaterEqual(row["gated_tick_calls_by_function"]["_needs_phase"],
                                4 * NEEDS_TICKS * row["population"])
        for ticks in row["real_ticks_per_resident"]:
            self.assertGreaterEqual(ticks, 4 * NEEDS_TICKS)
        for key in ("experiences", "updates", "internal_ops"):
            self.assertGreater(row[key], 0)
        self.assertGreaterEqual(row["replays"], 0)
        self.assertGreater(row["cpu_us_p99"], 0.0)
        self.assertGreaterEqual(row["rss_peak_kib"], row["rss_current_kib"])
        self.assertGreater(row["rss_delta_kib"], 0)
        self.assertGreater(row["rss_delta_per_resident_kib"], 0)
        load = perf_life.population_cost_load([row], {"logical_cores": 4}, 10.0)
        self.assertEqual(load["rows"][0]["population"], 2)
        categories = load["rows"][0]["categories"]
        process = categories["process"]
        expected = 10.0 * 2 * (row["process_cpu_total_ms"] / 1000.0
                               / row["total_ticks"])
        self.assertEqual(process["cpu_ms_total"], row["process_cpu_total_ms"])
        self.assertAlmostEqual(process["cpu_s_per_clock_s"], expected)
        self.assertAlmostEqual(process["all_cores_percent"], 100 * expected / 4)
        self.assertAlmostEqual(process["fraction_of_hard_limit"],
                               (expected / 4) / 0.5)
        self.assertIn("within_mean_target_30_40", process)
        self.assertIn("meets_hard_limit_50", process)
        shared_loop = categories["shared_loop"]
        expected_loop = 10.0 * 2 * (row["shared_loop_cpu_ms_total"] / 1000.0
                                    / row["total_ticks"])
        self.assertEqual(shared_loop["cpu_ms_total"],
                         row["shared_loop_cpu_ms_total"])
        self.assertAlmostEqual(shared_loop["cpu_s_per_clock_s"], expected_loop)
        with self.assertRaises(ValueError):
            perf_life.population_cost_load([row], {"logical_cores": 4}, 0.0)

    def test_life_growth_checkpoints_reuse_one_uninterrupted_resident(self):
        rows = perf_life._measure_life_growth("i0", "val", 0, 4, lengths=(1, 2))
        self.assertEqual([row["length_x"] for row in rows], [1, 2])
        first, second = rows
        self.assertGreater(first["ticks"], 0)
        self.assertGreater(second["ticks"], first["ticks"])
        self.assertGreater(second["state_size_bytes"], first["state_size_bytes"])
        self.assertGreaterEqual(second["experiences"], first["experiences"])
        self.assertGreater(second["cumulative_organism_cpu_ms"], 0.0)
        self.assertGreater(second["cumulative_world_cpu_ms"], 0.0)
        self.assertGreater(first["state_save_cpu_ms"], 0.0)
        self.assertGreater(first["state_restore_cpu_ms"], 0.0)
        self.assertTrue(first["state_restore_ok"])
        self.assertTrue(second["state_restore_ok"])
        self.assertGreater(first["rss_peak_kib"], 0)

    def test_i1d_test_split_refused_by_evaluate_and_cli(self):
        with self.assertRaises(ValueError):
            perf_life.evaluate("test", configs=("i1d",), ticks=4, seeds=(0,),
                               populations=(1,), life_growth=False)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "refused-i1d.json"
            code = perf_life.main([
                "--split", "test", "--configs", "i1d", "--ticks", "1", "--seeds", "0",
                "--populations", "1", "--scale-config", "i1d", "--out", str(out)])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())

    def test_i1d_row_keeps_sf_cpu_and_separates_organism_world_diagnostics(self):
        if "i1d" not in perf_life.CONFIGS:
            self.skipTest("i1d configuration unavailable")
        row = perf_life._measure_row("i1d", "val", 0, 2)
        self.assertGreater(row["sf_cpu_ms"], 0.0)
        self.assertGreaterEqual(row["resident_cpu_ms"], row["sf_cpu_ms"])
        self.assertEqual(row["organism_cpu_ms"], row["resident_cpu_ms"])
        self.assertGreater(row["run_cpu_ms"], 0.0)
        self.assertGreaterEqual(row["world_cpu_ms"], 0.0)
        self.assertGreaterEqual(row["diagnostics_cpu_ms"], 0.0)
        self.assertAlmostEqual(
            row["run_cpu_ms"],
            row["organism_cpu_ms"] + row["world_cpu_ms"] + row["diagnostics_cpu_ms"],
            places=4)

    def test_i1d_injected_clock_wraps_both_resident_and_sf(self):
        if "i1d" not in perf_life.CONFIGS:
            self.skipTest("i1d configuration unavailable")
        runner = perf_life._I1DRunner("val", 0, 0, 2)
        samples = runner.run(clock=lambda: 0)
        self.assertTrue(samples)
        self.assertEqual(runner.resident_cpu_ns, 0)
        self.assertEqual(runner.sf_cpu_ns, 0)
        self.assertGreater(runner.real_ticks, 0)

    def test_worker_test_split_refused_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "refused-worker.json"
            code = perf_life.main([
                "--split", "test", "--worker", "row", "--worker-config", "i0",
                "--ticks", "2", "--seeds", "0", "--out", str(out)])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
