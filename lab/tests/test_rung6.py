"""Acceptance tests for LAB-009: rung 6 memory/planner and A10 planning cost."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from lab import a10, grid, grid_eval, rung6
from lab.e3a import E3a
from lab.e3b import E3b


class BoundedPlannerTest(unittest.TestCase):
    def test_matches_optimal_and_resumes_in_single_node_steps(self):
        episode = E3b(9).episode("val", 0)
        expected = grid.plan(episode.walls, 9, episode.start, episode.heading, episode.target)
        args = (episode.walls, 9, episode.start, episode.heading, episode.target)
        planner = rung6.BoundedPlanner(*args, budget=4096)
        self.assertEqual((planner.run(), planner.status), (expected, "found"))
        resumed = rung6.BoundedPlanner(*args, budget=4096)
        while resumed.status == "searching":
            before = resumed.nodes
            resumed.step(1)
            self.assertLessEqual(resumed.nodes - before, 1)
        self.assertEqual((resumed.status, resumed.plan), ("found", expected))
    def test_budget_exhaustion_cancel_resume_and_bounded_alternative(self):
        episode = E3b(9).episode("val", 0)
        expected = grid.plan(episode.walls, 9, episode.start, episode.heading, episode.target)
        args = (episode.walls, 9, episode.start, episode.heading, episode.target)
        limited = rung6.BoundedPlanner(*args, budget=3)
        self.assertIsNone(limited.run())
        self.assertEqual((limited.status, limited.nodes), ("exhausted", 3))
        cancelled = rung6.BoundedPlanner(*args, budget=4096)
        cancelled.step(2)
        self.assertEqual(cancelled.cancel(), "cancelled")
        self.assertEqual(cancelled.resume().run(), expected)
        bfs = rung6.BoundedPlanner(*args, budget=4096, heuristic=lambda cell: 0)
        self.assertEqual(bfs.run(), expected)


class AgentTest(unittest.TestCase):
    def test_rung6_reaches_threshold_and_is_deterministic(self):
        for env, size in ((E3a, 5), (E3a, 9), (E3b, 5), (E3b, 9)):
            first = grid_eval.evaluate(env(size), rung6.Rung6Agent(), "val", 20)
            second = grid_eval.evaluate(env(size), rung6.Rung6Agent(), "val", 20)
            self.assertGreaterEqual(first.success, 0.95, (env, size, first))
            self.assertEqual(first.trace_sha256, second.trace_sha256)
            self.assertGreater(first.cpu_us_per_act, 0)
    def test_controls_are_deterministic_and_resettable(self):
        e3a = E3a(9).episode("val", 0).begin()
        while e3a.forced:
            e3a.step(grid.FORWARD)
        for observation in (e3a.observation(), E3b(9).episode("val", 0).begin().observation()):
            for cls in (rung6.WallFollowerAgent, rung6.SmallAutomatonAgent):
                agent = cls()
                first = agent.act(observation)
                self.assertEqual(first, cls().act(observation))
                agent.reset()
                self.assertEqual(agent.act(observation), first)
                self.assertIn(first, (grid.FORWARD, grid.TURN_LEFT, grid.TURN_RIGHT))
    def test_only_val_is_accepted(self):
        with self.assertRaises(ValueError):
            rung6.run_e3(1, split="test")


class A10Test(unittest.TestCase):
    def test_val_maps_are_deterministic_and_private_map_scales(self):
        first = a10.val_map(128, index=0, branching=4, length=96)
        second = a10.val_map(128, index=0, branching=4, length=96)
        self.assertEqual((first.cells, first.start, first.target), (second.cells, first.start, second.target))
        self.assertEqual((first.start, first.target), ((first.start[0], 2), (first.start[0], 98)))
        with self.assertRaises(ValueError):
            a10.val_map(128, branching=5)
        for size in (128, 512, 1024, 4096):
            self.assertGreaterEqual(a10.PrivateMap(size).memory_bytes(), size * size)
    def test_stale_plan_demo_really_invalidates_and_replans(self):
        demo = a10.stale_plan_demo(128)
        self.assertTrue(demo["old_plan_reached_before"])
        self.assertTrue(demo["old_plan_bumped"])
        self.assertTrue(demo["old_plan_failed"])
        self.assertEqual(demo["replanned_status"], "found")
        self.assertGreater(demo["new_plan_length"], demo["old_plan_length"])
        self.assertTrue(demo["detoured"])
        self.assertTrue(demo["new_plan_reached"])
    def test_node_budget_curve_includes_large_maps_and_failures(self):
        self.assertEqual(set(a10.DEFAULT_BUDGET_SIZES), {128, 512, 1024, 4096})
        self.assertEqual(a10.DEFAULT_NODE_BUDGETS, (64, 256, 1024, 4096, 16384))
        rows = a10.run_benchmark(sizes=(128,), repeats=1, pending_counts=(1,), lengths=[32],
                                 budget_sizes=(128, 512, 1024, 4096), node_budgets=(1, 4096))["node_budget"]
        self.assertEqual({(r["size"], r["algorithm"], r["budget"]) for r in rows},
                         {(s, a, b) for s in (128, 512, 1024, 4096)
                          for a in ("astar", "bounded_bfs") for b in (1, 4096)})
        for row in rows:
            self.assertEqual(row["tasks"], 4)
            self.assertIn("median_us", row)
            if row["budget"] == 1:
                self.assertEqual((row["found"], row["success"], row["spl"], row["exhausted"]), (0, 0.0, 0.0, 4))
        self.assertTrue(any(r["budget"] == 4096 and r["found"] > 0 for r in rows))
        self.assertTrue(any(r["budget"] == 4096 and r["exhausted"] > 0 for r in rows))
    def test_benchmark_contract_same_budget_and_stale_fields(self):
        result = a10.run_benchmark(sizes=(128, 512), repeats=1, pending_counts=(1, 4), lengths=[32],
                                   budget_sizes=(128,), node_budgets=(1,))
        self.assertEqual((result["split"], result["map_sizes"]), ("val", [128, 512]))
        for size in (128, 512, 1024, 4096):
            self.assertGreaterEqual(result["private_map_memory"][str(size)]["measured_bytes"], size * size)
        length_rows = result["plan_length"]
        self.assertEqual({(r["size"], r["algorithm"]) for r in length_rows},
                         {(s, a) for s in (128, 512) for a in ("astar", "bounded_bfs")})
        for group in {(r["size"], r["requested_length"]) for r in length_rows}:
            budgets = {r["budget"] for r in length_rows if (r["size"], r["requested_length"]) == group}
            self.assertEqual(len(budgets), 1)
        for row in length_rows + result["branching"]:
            self.assertEqual(row["status"], "found")
            if "requested_length" in row:
                self.assertEqual(row["plan_length"], 32)
            self.assertLessEqual(max(row["mean_us"], row["median_us"], row["p95_us"]), row["max_us"])
            self.assertGreater(row["peak_kib"], 0)
        branch_rows = result["branching"]
        self.assertEqual({(r["size"], r["branching"], r["algorithm"]) for r in branch_rows},
                         {(s, b, a) for s in (128, 512) for b in (2, 3, 4) for a in ("astar", "bounded_bfs")})
        for group in {(r["size"], r["branching"]) for r in branch_rows}:
            budgets = {r["budget"] for r in branch_rows if (r["size"], r["branching"]) == group}
            self.assertEqual(len(budgets), 1)
        for row in result["pending_plans"]:
            self.assertEqual(row["completed"], row["pending"])
            self.assertGreater((row["calls"], row["expanded_nodes"], row["peak_kib"]), (0, 0, 0))
            self.assertLessEqual(row["median_us"], row["max_us"])
        self.assertEqual([r["pending"] for r in result["pending_plans"] if r["size"] == 128], [1, 4])
        stale = {r["size"]: r for r in result["stale_plan"]}
        for size in (128, 512):
            resume = stale[size]["resume"]
            self.assertEqual((resume["status_after_cancel"], resume["status_after_resume"],
                              resume["plan_length"]), ("cancelled", "found", size - 6))
            old = stale[size]["stale"]
            self.assertEqual((old["old_plan_bumped"], old["old_plan_failed"], old["replanned_status"],
                              old["detoured"], old["new_plan_reached"]), (True, True, "found", True, True))
    def test_report_tables_are_rendered_from_manifest(self):
        root = Path(__file__).resolve().parents[2]
        manifest = root / "docs/results/lab-009/a10-val-manifest.txt"
        report = (root / "docs/results/lab-009-planning.md").read_text(encoding="utf-8")
        rendered = a10.render_manifest_report(str(manifest))
        self.assertIn(rendered, report)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = a10.main(["--render-tables", str(manifest)])
        self.assertEqual(code, 0)
        tables = [block for block in buffer.getvalue().split("\n\n") if block.startswith("|")]
        self.assertEqual(len(tables), 6)
        for table in tables:
            self.assertIn(table, report)

    def test_cli_records_one_step_manifest_and_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, manifest = Path(tmp) / "run.json", Path(tmp) / "manifest.txt"
            code = a10.main(["--out", str(out), "--manifest", str(manifest), "--sizes", "128",
                             "--budget-sizes", "128", "--pending", "1", "--budgets", "1",
                             "--repeats", "1", "--e3-episodes", "1", "--pilot"])
            self.assertEqual(code, 0)
            record = json.loads(out.read_text(encoding="utf-8"))
            meta = record["manifest"]
            e3 = record.pop("e3")
            data = {k: v for k, v in record.items() if k != "manifest"}
            self.assertEqual((meta["result_sha256"], meta["e3_result_sha256"], meta["pilot"]),
                             (a10.result_checksum(data), a10.result_checksum(e3), "yes"))
            text = manifest.read_text(encoding="utf-8")
            self.assertIn(meta["result_sha256"], text)
            self.assertIn(meta["e3_result_sha256"], text)
            self.assertTrue(all(title in text for title in (
                "## plan_length", "## node_budget", "## stale_plan", "## e3_rows",
                "clean_command: C=$(git rev-parse --verify HEAD) || exit 1")))
    def test_clean_rerun_refuses_unknown_commit_or_dirty_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.json"
            for module in (a10, rung6):
                for commit, dirty in (("unknown", "no"), ("abc", "yes"), ("abc", "unknown")):
                    with self.assertRaises(RuntimeError):
                        module.write_record({}, str(out), None, "cmd", "img", False, commit=commit, dirty=dirty)
            manifest = Path(tmp) / "e3.txt"
            meta = rung6.write_record({"split": "val", "episodes": 1, "rows": []}, str(out),
                                      str(manifest), "cmd", "img", True, commit="abc", dirty="yes")
            self.assertIn(meta["result_sha256"], manifest.read_text(encoding="utf-8"))
            self.assertIn("## e3_rows", manifest.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
