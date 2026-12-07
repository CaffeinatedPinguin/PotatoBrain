"""Acceptance tests for LAB-001: determinism, control agents, leak and CLI refusals."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lab import run
from lab.env import CueRecall, SPLITS, episode_seed

MANIFEST_FIELDS = {
    "commit",
    "dirty",
    "image",
    "experiment",
    "python",
    "platform",
    "cpu_model",
    "config",
    "split",
    "episodes",
    "agent_seed",
    "accuracy",
    "trace_sha256",
    "cpu_us_per_act",
    "peak_rss_kib",
}


class LabTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.tmp = Path(self._temporary.name)
        self.experiments = self.tmp / "experiments"
        self.experiments.mkdir()

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def manifest(self, name: str, *argv: str) -> dict[str, object]:
        out = self.tmp / name
        code = run.main([*argv, "--out", str(out)], experiments_dir=self.experiments)
        self.assertEqual(code, 0)
        return json.loads(out.read_text(encoding="utf-8"))

    def test_same_configuration_gives_the_same_trace_and_accuracy(self) -> None:
        argv = ["--agent", "random", "--delay", "20", "--split", "val", "--episodes", "200"]
        first = self.manifest("first.json", *argv)
        second = self.manifest("second.json", *argv)
        self.assertEqual(first["trace_sha256"], second["trace_sha256"])
        self.assertEqual(first["accuracy"], second["accuracy"])

    def test_same_configuration_in_two_processes_ignores_hash_seed(self) -> None:
        root = Path(__file__).resolve().parents[2]
        argv = [
            sys.executable,
            "-m",
            "lab.run",
            "--agent",
            "random",
            "--delay",
            "20",
            "--split",
            "val",
            "--episodes",
            "200",
        ]
        results = []
        for number, hash_seed in enumerate(("0", "12345")):
            out = self.tmp / f"process-{number}.json"
            subprocess.run(
                [*argv, "--out", str(out)],
                cwd=root,
                env={**os.environ, "PYTHONHASHSEED": hash_seed},
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            results.append(json.loads(out.read_text(encoding="utf-8")))
        self.assertEqual(results[0]["trace_sha256"], results[1]["trace_sha256"])
        self.assertEqual(results[0]["accuracy"], results[1]["accuracy"])

    def test_scripted_memory_scores_one(self) -> None:
        for delay in (5, 20, 60):
            result = run.evaluate("scripted_memory", delay, "val", 100)
            self.assertEqual(result.accuracy, 1.0, delay)

    def test_control_agents_score_at_chance(self) -> None:
        for agent in ("reactive", "random"):
            for delay in (5, 20, 60):
                result = run.evaluate(agent, delay, "val", 10000)
                self.assertGreaterEqual(result.accuracy, 0.235, (agent, delay))
                self.assertLessEqual(result.accuracy, 0.265, (agent, delay))

    def test_changing_the_cue_changes_only_the_cue_tick(self) -> None:
        environment = CueRecall(delay=20)
        first = environment.episode("val", 7, cue=0)
        second = environment.episode("val", 7, cue=1)
        observations_first = first.observations()
        observations_second = second.observations()
        self.assertEqual(len(observations_first), 22)
        self.assertNotEqual(observations_first[0], observations_second[0])
        self.assertEqual(observations_first[1:], observations_second[1:])

    def test_split_seeds_do_not_intersect(self) -> None:
        ranges = {split: {episode_seed(split, index) for index in range(10000)} for split in SPLITS}
        self.assertEqual(len(ranges["train"]), 10000)
        self.assertFalse(ranges["train"] & ranges["val"])
        self.assertFalse(ranges["train"] & ranges["test"])
        self.assertFalse(ranges["val"] & ranges["test"])

    def test_episode_seed_of_train_zero_is_a_stable_golden_value(self) -> None:
        self.assertEqual(episode_seed("train", 0), 1464622340668593185)

    def test_splits_do_not_share_episode_observations(self) -> None:
        # Delay 60 gives long sequences, so a shared episode would show up as identical observations.
        environment = CueRecall(delay=60)
        sequences = {
            split: {
                bytes(
                    value
                    for observation in environment.episode(split, index).observations()
                    for value in observation
                )
                for index in range(1000)
            }
            for split in SPLITS
        }
        self.assertEqual(len(sequences["train"]), 1000)
        self.assertFalse(sequences["train"] & sequences["val"])
        self.assertFalse(sequences["train"] & sequences["test"])
        self.assertFalse(sequences["val"] & sequences["test"])

    def test_agent_seed_changes_the_random_trace(self) -> None:
        first = run.evaluate("random", 20, "val", 100, agent_seed=1)
        second = run.evaluate("random", 20, "val", 100, agent_seed=2)
        self.assertNotEqual(first.trace_sha256, second.trace_sha256)

    def test_evaluate_refuses_the_test_split_without_allow_test(self) -> None:
        with self.assertRaises(ValueError):
            run.evaluate("scripted_memory", 5, "test", 3)

    def test_timings_and_memory_are_measured(self) -> None:
        result = run.evaluate("scripted_memory", 20, "val", 2000)
        self.assertGreater(result.cpu_us_per_act, 0.0)
        self.assertLess(result.cpu_us_per_act, 1000.0)
        self.assertGreater(result.peak_rss_kib, 0)

    def test_test_split_needs_a_registered_clean_run(self) -> None:
        base = ["--agent", "random", "--delay", "5", "--split", "test", "--episodes", "3"]
        (self.experiments / "EXP-001-demo.md").write_text("# demo\n", encoding="utf-8")
        full = ["--commit", "abc", "--image", "image"]
        refusals = [
            [],
            ["--experiment", "EXP-999", *full, "--dirty", "no"],
            ["--experiment", "*", *full, "--dirty", "no"],
            ["--experiment", "EXP-001", "--commit", "unknown", "--image", "image", "--dirty", "no"],
            ["--experiment", "EXP-001", *full, "--image", "unknown", "--dirty", "no"],
            ["--experiment", "EXP-001", *full, "--dirty", "yes"],
        ]
        for number, extra in enumerate(refusals):
            out = self.tmp / f"refused-{number}.json"
            code = run.main([*base, *extra, "--out", str(out)], experiments_dir=self.experiments)
            self.assertNotEqual(code, 0, extra)
            self.assertFalse(out.exists(), extra)
        out = self.tmp / "accepted.json"
        code = run.main(
            [*base, "--experiment", "EXP-001", *full, "--dirty", "no", "--out", str(out)],
            experiments_dir=self.experiments,
        )
        self.assertEqual(code, 0)
        self.assertTrue(out.exists())

    def test_manifest_has_every_field(self) -> None:
        manifest = self.manifest(
            "manifest.json", "--agent", "random", "--delay", "5", "--split", "val", "--episodes", "5"
        )
        self.assertEqual(set(manifest), MANIFEST_FIELDS)
        self.assertEqual(manifest["config"], {"env": "cue_recall", "agent": "random", "delay": 5, "k": 4})
        self.assertEqual(manifest["episodes"], [0, 5])
        self.assertEqual(manifest["split"], "val")
        self.assertIsNone(manifest["experiment"])

    def test_invalid_arguments_fail_without_output(self) -> None:
        configurations = [
            ["--agent", "random", "--delay", "5", "--split", "val", "--episodes", "0"],
            ["--agent", "random", "--delay", "-1", "--split", "val", "--episodes", "1"],
            ["--agent", "missing", "--delay", "5", "--split", "val", "--episodes", "1"],
        ]
        for number, configuration in enumerate(configurations):
            out = self.tmp / f"invalid-{number}.json"
            code = run.main([*configuration, "--out", str(out)], experiments_dir=self.experiments)
            self.assertNotEqual(code, 0, configuration)
            self.assertFalse(out.exists(), configuration)


if __name__ == "__main__":
    unittest.main()
