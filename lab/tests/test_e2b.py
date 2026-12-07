"""Acceptance tests for LAB-005c E2b: a hidden significant tick and fresh symbols."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lab import run
from lab.e2b import E2b
from lab.env import SPLITS, derive_seed


class E2bTest(unittest.TestCase):
    def test_episode_is_deterministic_and_seeded(self) -> None:
        environment = E2b(5)
        first = environment.episode("val", 7)
        self.assertEqual(first, environment.episode("val", 7))
        self.assertEqual(first.seed, derive_seed("e2b", "val", 7))
        self.assertEqual(first.length, 6)
        self.assertEqual(len(first.symbols), 6)
        self.assertTrue(0 <= first.tau <= 5)
        self.assertNotEqual(first.symbols, environment.episode("train", 7).symbols)

    def test_every_tick_has_a_fresh_symbol_and_only_the_end_pays(self) -> None:
        episode = E2b(4).episode("val", 3)
        seen = []
        for tick in range(episode.length):
            observation = episode.observation(tick)
            self.assertEqual(observation[4:], (0, 0))
            self.assertEqual(sum(observation[:4]), 1)
            seen.append(observation[:4].index(1))
            self.assertEqual(
                episode.reward(tick, episode.symbols[episode.tau]),
                int(tick == episode.length - 1),
            )
            wrong = (episode.symbols[episode.tau] + 1) % 4
            self.assertEqual(episode.reward(tick, wrong), 0)
        self.assertEqual(tuple(seen), episode.symbols)
        self.assertGreater(len(set(episode.symbols)), 1)
        with self.assertRaises(IndexError):
            episode.observation(episode.length)

    def test_tau_override_changes_only_tau(self) -> None:
        environment = E2b(20)
        for index in range(50):
            episode = environment.episode("val", index)
            other = environment.episode("val", index, tau=(episode.tau + 1) % 21)
            self.assertNotEqual(other.tau, episode.tau)
            self.assertEqual(other.symbols, episode.symbols)
            self.assertEqual(other.seed, episode.seed)
            self.assertEqual(
                [other.observation(tick) for tick in range(other.length)],
                [episode.observation(tick) for tick in range(episode.length)],
            )

    def test_tau_is_drawn_uniformly_from_its_range(self) -> None:
        environment = E2b(10)
        counts = [0] * 11
        for index in range(4000):
            counts[environment.episode("val", index).tau] += 1
        self.assertTrue(all(count > 250 for count in counts), counts)

    def test_split_episodes_do_not_intersect(self) -> None:
        environment = E2b(5)
        seeds = {
            split: {environment.episode(split, index).seed for index in range(1000)}
            for split in SPLITS
        }
        for split in SPLITS:
            self.assertEqual(len(seeds[split]), 1000)
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            self.assertFalse(seeds[left] & seeds[right])

    def test_bad_split_delay_index_and_tau_are_refused(self) -> None:
        calls = (
            lambda: E2b(-1),
            lambda: E2b(0, k=0),
            lambda: E2b(5).episode("eval", 0),
            lambda: E2b(5).episode("val", -1),
            lambda: E2b(5).episode("val", 0, tau=6),
            lambda: E2b(5).episode("val", 0, tau=-1),
        )
        for call in calls:
            with self.assertRaises(ValueError):
                call()


class TickOnly:
    """Correct on tick ``wanted`` and wrong elsewhere; proves which tick is credited."""

    def __init__(self, wanted: int) -> None:
        self.wanted = wanted
        self.tick = 0

    def reset(self) -> None:
        self.tick = 0

    def act(self, observation: tuple[int, ...]) -> int:
        symbols = observation[:-2]
        symbol = max(range(len(symbols)), key=symbols.__getitem__)
        action = symbol if self.tick == self.wanted else (symbol + 1) % len(symbols)
        self.tick += 1
        return action

    def observe(self, reward: int, done: bool) -> None:
        pass


class RunnerE2bTest(unittest.TestCase):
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

    def test_reactive_scores_one_and_random_scores_chance(self) -> None:
        reactive = run.evaluate("reactive", 5, "val", 400, env_name="e2b")
        self.assertEqual(reactive.accuracy, 1.0)
        random = run.evaluate("random", 5, "val", 4000, env_name="e2b").accuracy
        self.assertGreaterEqual(random, 0.2)
        self.assertLessEqual(random, 0.3)

    def test_only_the_action_from_the_hidden_tick_counts(self) -> None:
        for wanted in (0, 5):
            with mock.patch("lab.run.make_agent", side_effect=lambda *a, **k: TickOnly(wanted)):
                accuracy = run.evaluate("reactive", 5, "val", 3000, env_name="e2b").accuracy
            self.assertGreaterEqual(accuracy, 0.14, wanted)
            self.assertLessEqual(accuracy, 0.2, wanted)

    def test_manifest_and_scripted_memory_refusal(self) -> None:
        manifest = self.manifest(
            "e2b.json", "--env", "e2b", "--agent", "reactive",
            "--delay", "5", "--split", "val", "--episodes", "100",
        )
        self.assertEqual(
            manifest["config"], {"env": "e2b", "agent": "reactive", "delay": 5, "k": 4}
        )
        self.assertEqual(manifest["accuracy"], 1.0)

        out = self.tmp / "refused.json"
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = run.main(
                ["--env", "e2b", "--agent", "scripted_memory", "--delay", "5",
                 "--split", "val", "--episodes", "3", "--out", str(out)],
                experiments_dir=self.experiments,
            )
        self.assertNotEqual(code, 0)
        self.assertFalse(out.exists())
        self.assertNotIn("Traceback", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
