"""Acceptance tests for LAB-008 E4: hidden rule changes, adaptation and controls."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from lab import run
from lab.e4 import TICKS, E4
from lab.env import SPLITS, derive_seed

RATE = 0.007


class E4Test(unittest.TestCase):
    def test_episode_is_deterministic_seeded_and_the_rule_returns(self) -> None:
        environment = E4(RATE)
        first = environment.episode("val", 7)
        self.assertEqual(first, environment.episode("val", 7))
        self.assertEqual(first.seed, derive_seed("e4", "val", 7))
        self.assertEqual(first.length, TICKS)
        self.assertTrue(all(0 <= rule < environment.k for rule in first.rules))
        self.assertNotEqual(first.rules, E4(RATE).episode("train", 7).rules)
        returned = False
        for index in range(10):
            rules = environment.episode("val", index).rules
            seen = {rules[0]}
            changed = False
            for previous, current in zip(rules, rules[1:]):
                if current != previous:
                    changed = True
                if changed and current in seen:
                    returned = True
                    break
                seen.add(current)
            if returned:
                break
        self.assertTrue(returned)

    def test_change_rate_controls_changes_and_zero_means_fixed_rule(self) -> None:
        fixed = E4(0.0).episode("val", 3)
        self.assertEqual(len(set(fixed.rules)), 1)
        often = E4(1.0).episode("val", 3)
        self.assertTrue(all(a != b for a, b in zip(often.rules, often.rules[1:])))
        slow = E4(0.01).episode("val", 1).rules
        fast = E4(0.1).episode("val", 1).rules
        self.assertLess(sum(a != b for a, b in zip(slow, slow[1:])),
                        sum(a != b for a, b in zip(fast, fast[1:])))

    def test_hidden_rule_never_changes_the_observation(self) -> None:
        environment = E4(RATE)
        rules_a = (0,) * TICKS
        rules_b = tuple(tick % environment.k for tick in range(TICKS))
        first = environment.episode("val", 5, rules=rules_a)
        second = environment.episode("val", 5, rules=rules_b)
        observations = [first.observation(t) for t in range(first.length)]
        self.assertEqual(observations, [second.observation(t) for t in range(second.length)])
        self.assertEqual(set(observations), {(0,)})
        self.assertNotEqual([first.reward(t, 0) for t in range(5)],
                            [second.reward(t, 0) for t in range(5)])
        with self.assertRaises(IndexError):
            first.observation(first.length)
        with self.assertRaises(IndexError):
            first.reward(-1, 0)

    def test_splits_have_disjoint_seeds_and_episodes(self) -> None:
        environment = E4(RATE)
        seeds = {split: {environment.episode(split, i).seed for i in range(200)} for split in SPLITS}
        for split in SPLITS:
            self.assertEqual(len(seeds[split]), 200)
        self.assertFalse(seeds["train"] & seeds["val"])
        self.assertFalse((seeds["train"] | seeds["val"]) & seeds["test"])
        self.assertNotEqual(environment.episode("train", 0), environment.episode("val", 0))

    def test_invalid_arguments_and_overrides_are_refused(self) -> None:
        calls = (
            lambda: E4(-0.1), lambda: E4(1.1), lambda: E4(math.nan), lambda: E4(0.1, k=1),
            lambda: E4(0.1).episode("eval", 0), lambda: E4(0.1).episode("val", -1),
            lambda: E4(0.1).episode("val", 0, rules=(0,)),
            lambda: E4(0.1).episode("val", 0, rules=(8,) * TICKS),
        )
        for call in calls:
            with self.assertRaises(ValueError):
                call()


class ControlTest(unittest.TestCase):
    def test_scripted_agent_reaches_95_percent_of_the_oracle(self) -> None:
        result = run.evaluate("adaptive", 0, "val", 200, env_name="e4", change_rate=RATE)
        self.assertGreaterEqual(result.accuracy, 0.95, result.accuracy)
        again = run.evaluate("adaptive", 0, "val", 20, env_name="e4", change_rate=RATE)
        repeat = run.evaluate("adaptive", 0, "val", 20, env_name="e4", change_rate=RATE)
        self.assertEqual(again.trace_sha256, repeat.trace_sha256)
        self.assertEqual(again.accuracy, repeat.accuracy)

    def test_frozen_control_stays_at_most_0_2(self) -> None:
        result = run.evaluate("frozen", 0, "val", 200, env_name="e4", change_rate=RATE)
        self.assertLessEqual(result.accuracy, 0.2, result.accuracy)

    def test_random_agent_is_within_three_sigma_of_the_analytic_level(self) -> None:
        episodes = 120
        result = run.evaluate("random", 0, "val", episodes, env_name="e4", change_rate=RATE)
        level = 1 / 8
        sigma = math.sqrt(level * (1 - level) / (episodes * TICKS))
        self.assertLessEqual(abs(result.accuracy - level), 3 * sigma, result.accuracy)


class RunnerE4Test(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name)
        self.experiments = self.tmp / "experiments"
        self.experiments.mkdir()

    def test_cli_records_e4_config_and_refuses_bad_combinations(self) -> None:
        out = self.tmp / "e4.json"
        code = run.main(
            ["--env", "e4", "--agent", "adaptive", "--change-rate", str(RATE),
             "--split", "val", "--episodes", "4", "--out", str(out)],
            experiments_dir=self.experiments,
        )
        self.assertEqual(code, 0)
        manifest = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(
            manifest["config"],
            {"env": "e4", "agent": "adaptive", "change_rate": RATE, "k": 8},
        )
        self.assertEqual(manifest["episodes"], [0, 4])
        self.assertGreaterEqual(manifest["accuracy"], 0.9)
        for rate in ("0", "0.001"):
            ok = self.tmp / f"rate-{rate}.json"
            code = run.main(
                ["--env", "e4", "--agent", "adaptive", "--change-rate", rate,
                 "--split", "val", "--episodes", "1", "--out", str(ok)],
                experiments_dir=self.experiments,
            )
            self.assertEqual(code, 0, rate)
            self.assertTrue(ok.exists(), rate)
        refusals = (
            ["--env", "e4", "--agent", "adaptive", "--split", "val", "--episodes", "1"],
            ["--env", "e4", "--agent", "adaptive", "--delay", "5", "--change-rate", "0.1",
             "--split", "val", "--episodes", "1"],
            ["--env", "e4", "--agent", "reactive", "--change-rate", "0.1",
             "--split", "val", "--episodes", "1"],
            ["--env", "e1", "--agent", "adaptive", "--delay", "5",
             "--split", "val", "--episodes", "1"],
            ["--env", "e1", "--agent", "random", "--delay", "5", "--change-rate", "0.1",
             "--split", "val", "--episodes", "1"],
        )
        for number, argv in enumerate(refusals):
            bad = self.tmp / f"refused-{number}.json"
            self.assertNotEqual(run.main([*argv, "--out", str(bad)],
                                         experiments_dir=self.experiments), 0, argv)
            self.assertFalse(bad.exists(), argv)


if __name__ == "__main__":
    unittest.main()
