"""Acceptance tests for LAB-007: grid manifest CLI, refusals, determinism and summary."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from lab import grid_run, grid_summary

FIELDS = {
    "commit", "dirty", "image", "experiment", "python", "platform", "cpu_model", "config",
    "split", "episodes", "agent_seed", "success", "spl", "trace_sha256", "cpu_us_per_act",
    "peak_rss_kib",
}


class GridRunTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.tmp = Path(self._temporary.name)
        self.experiments = self.tmp / "experiments"
        self.experiments.mkdir()

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def run_manifest(self, name: str, *argv: str) -> dict[str, object]:
        out = self.tmp / name
        code = grid_run.main([*argv, "--out", str(out)], experiments_dir=self.experiments)
        self.assertEqual(code, 0)
        return json.loads(out.read_text(encoding="utf-8"))

    def refused(self, *argv: str) -> None:
        out = self.tmp / "refused.json"
        code = grid_run.main([*argv, "--out", str(out)], experiments_dir=self.experiments)
        self.assertNotEqual(code, 0, argv)
        self.assertFalse(out.exists(), argv)

    def test_manifest_has_the_contract_fields_and_bounds(self) -> None:
        manifest = self.run_manifest(
            "a.json", "--env", "e3a", "--agent", "memory", "--size", "5",
            "--split", "val", "--episodes", "10",
        )
        self.assertEqual(set(manifest), FIELDS)
        self.assertEqual(manifest["config"], {"env": "e3a", "agent": "memory", "size": 5})
        self.assertEqual((manifest["episodes"], manifest["split"]), ([0, 10], "val"))
        self.assertGreaterEqual(manifest["spl"], 0.0)
        self.assertLessEqual(manifest["spl"], manifest["success"])
        self.assertLessEqual(manifest["success"], 1.0)
        self.assertTrue(manifest["trace_sha256"])

    def test_same_configuration_is_deterministic(self) -> None:
        argv = ("--env", "e3b", "--agent", "greedy", "--size", "5", "--split", "val", "--episodes", "10")
        first = self.run_manifest("first.json", *argv)
        second = self.run_manifest("second.json", *argv)
        self.assertEqual(first["trace_sha256"], second["trace_sha256"])
        self.assertEqual(first["success"], second["success"])

    def test_invalid_combinations_are_refused(self) -> None:
        for env, agent in (
            ("e3a", "planner"), ("e3a", "greedy"), ("e3b", "memory"), ("e3b", "memoryless")
        ):
            self.refused("--env", env, "--agent", agent, "--size", "5", "--split", "val", "--episodes", "2")
        for size, episodes in (("4", "2"), ("5", "0")):
            self.refused("--env", "e3a", "--agent", "random", "--size", size, "--split", "val", "--episodes", episodes)

    def test_test_split_needs_a_registered_clean_run(self) -> None:
        base = ["--env", "e3a", "--agent", "random", "--size", "5", "--split", "test", "--episodes", "2"]
        (self.experiments / "EXP-001-demo.md").write_text("# demo\n", encoding="utf-8")
        full = ["--commit", "abc", "--image", "image"]
        for extra in (
            [],
            ["--experiment", "EXP-999", *full, "--dirty", "no"],
            ["--experiment", "EXP-001", "--commit", "unknown", "--image", "image", "--dirty", "no"],
            ["--experiment", "EXP-001", *full, "--image", "unknown", "--dirty", "no"],
            ["--experiment", "EXP-001", *full, "--dirty", "yes"],
        ):
            self.refused(*base, *extra)
        accepted = self.run_manifest("accepted.json", *base, "--experiment", "EXP-001", *full, "--dirty", "no")
        self.assertEqual(accepted["experiment"], "EXP-001")

    def test_summary_normalizes_against_random_and_the_reference(self) -> None:
        def manifest(agent: str, success: float, spl: float) -> dict[str, object]:
            return {"config": {"env": "e3b", "agent": agent, "size": 5},
                    "success": success, "spl": spl, "cpu_us_per_act": 1.5}

        text = grid_summary.markdown(
            [manifest("random", 0.1, 0.1), manifest("planner", 1.0, 0.5), manifest("greedy", 0.3, 0.3)]
        )
        self.assertIn("| e3b | 5 | random | 1 | 0.100 | 0.100 | 0.000 | 1.50 |", text)
        self.assertIn("| e3b | 5 | planner | 1 | 1.000 | 0.500 | 1.000 | 1.50 |", text)
        self.assertIn("| e3b | 5 | greedy | 1 | 0.300 | 0.300 | 0.500 | 1.50 |", text)
