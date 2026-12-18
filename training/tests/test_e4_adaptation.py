"""Behavior tests for W7 probabilistic E4 adaptation (torch tests skip in runtime image)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from training import e4_adaptation as w7

try:
    import torch  # noqa: F401

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False


class EnvironmentTest(unittest.TestCase):
    def test_episode_is_seeded_probabilistic_and_changes_rule_then_returns(self) -> None:
        first = w7.make_episode("val", 7)
        second = w7.make_episode("val", 7)
        self.assertEqual(first, second)
        self.assertEqual(first.length, w7.TICKS)
        self.assertEqual([tick for tick, _ in first.changes], [500, 1500])
        self.assertEqual([kind for _, kind in first.changes], ["change", "reversal"])
        self.assertNotEqual(first.rules[0], first.rules[500])
        self.assertEqual(first.rules[0], first.rules[1500])
        self.assertEqual(len(first.chance), w7.TICKS)
        self.assertTrue(all(0.0 <= value < 1.0 for value in first.chance))
        correct = sum(first.reward(tick, first.rules[tick]) for tick in range(1000))
        self.assertGreater(correct, 740)
        self.assertLess(correct, 860)
        for tick in range(0, 500, 37):
            wrong = (first.rules[tick] + 1) % first.k
            self.assertEqual(first.reward(tick, wrong), 0)
        self.assertNotEqual(first.seed, w7.make_episode("train", 7).seed)

    def test_splits_are_validated_and_test_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            w7.make_episode("test", 0)
        with self.assertRaises(ValueError):
            w7.make_episode("eval", 0)
        with self.assertRaises(ValueError):
            w7.make_episode("val", 0, p=1.5)


class ControlTest(unittest.TestCase):
    def test_controls_adapt_and_ceiling_is_marked_oracle(self) -> None:
        episode = w7.make_episode("val", 0)
        results = {name: w7.run_control(name, episode, seed=0)
                   for name in (*w7.SIMPLE_ARMS, "ceiling")}

        def accuracy(name):
            matches = results[name]["matches"]
            return sum(matches) / len(matches)

        ceiling = results["ceiling"]
        ceiling_rate = sum(ceiling["rewards"]) / episode.length
        self.assertAlmostEqual(ceiling_rate, w7.P, delta=0.1)
        self.assertTrue(all(a == r for a, r in zip(ceiling["actions"], episode.rules)))
        self.assertLess(accuracy("random"), 0.25)
        self.assertLess(accuracy("frozen"), 0.7)
        self.assertGreater(accuracy("window"), accuracy("frozen") + 0.2)
        self.assertGreater(accuracy("counter"), 0.25)
        self.assertGreater(accuracy("wsls"), 0.25)
        self.assertLess(accuracy("overwrite"), 0.1)
        frozen_after_change = sum(results["frozen"]["matches"][500:1500]) / 1000.0
        window_after_change = sum(results["window"]["matches"][500:1500]) / 1000.0
        self.assertLess(frozen_after_change, 0.05)
        self.assertGreater(window_after_change, 0.8)

    def test_decision_rule_margin_and_ceiling_limit(self) -> None:
        arms = ("random", "window", "gru_frozen", "ceiling")

        def rows(gru, ceiling):
            values = {"random": 0.1, "window": 0.4, "gru_frozen": gru, "ceiling": ceiling}
            return [{"model_seed": seed, "episode": 0, "arm": arm, "reward_rate": value,
                     "action_accuracy": value, "experiences": 1, "updates": 0,
                     "weight_updates": 0, "state_bytes": 0, "cpu_us_per_act": 0.0}
                    for seed in (0, 1) for arm, value in values.items()]

        paired, decision = w7._paired_and_decision(rows(0.65, 0.8), arms, [0, 1])
        self.assertAlmostEqual(paired["gru_frozen"]["median_minus_best_simple"], 0.25)
        self.assertEqual(decision["outcome"], "positive_keep_gru_arm")
        self.assertEqual(decision["winner"], "gru_frozen")
        _, limited = w7._paired_and_decision(rows(0.65, 0.55), arms, [0, 1])
        self.assertEqual(limited["outcome"], "ceiling_limited_inconclusive")
        _, negative = w7._paired_and_decision(rows(0.55, 0.8), arms, [0, 1])
        self.assertEqual(negative["outcome"], "negative_keep_simple_controls")
        self.assertIsNone(negative["winner"])


class CliTest(unittest.TestCase):
    def test_cli_refuses_test_and_api_refuses_test(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "bad.json"
            code = w7.main(["--split", "test", "--out", str(bad)])
            self.assertNotEqual(code, 0)
            self.assertFalse(bad.exists())
        with self.assertRaises(ValueError):
            w7.evaluate("test", episodes=1, model_seeds=(0,), arms=("random",),
                        train_episodes=1, train_updates=1)


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class GruMechanismTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.arms = w7.GRU_ARMS + ("random", "window", "ceiling")
        cls.report = w7.evaluate(
            "val", episodes=1, model_seeds=(0,), arms=cls.arms,
            train_episodes=1, train_start=2, train_window=10, train_batch=2,
            train_updates=1, plastic_every=25, plastic_lr=0.01,
            probe_every=200, probe_len=10, commit="local", dirty="yes",
            image="test-image")
        cls.by_arm = {row["arm"]: row for row in cls.report["rows"]}

    def test_gru_modes_update_weights_and_record_streams(self) -> None:
        frozen = self.by_arm["gru_frozen"]
        reset = self.by_arm["gru_reset"]
        plastic = self.by_arm["gru_plastic"]
        self.assertEqual(frozen["weight_updates"], 0)
        self.assertEqual(frozen["weight_delta"], 0.0)
        self.assertEqual(reset["weight_updates"], 0)
        self.assertGreater(plastic["weight_updates"], 0)
        self.assertGreater(plastic["weight_delta"], 0.0)
        self.assertEqual(reset["weights_bytes"], 0)
        self.assertGreater(plastic["weights_bytes"], frozen["hidden_bytes"])
        for row in self.report["rows"]:
            self.assertEqual(row["experiences"], w7.TICKS)
            self.assertEqual(row["replays"], 0)
            self.assertIn("cpu_us", row)
            self.assertIn("state_bytes", row)
        self.assertTrue(self.by_arm["ceiling"]["oracle"])
        self.assertFalse(self.by_arm["ceiling"]["agent"])
        for arm in self.arms:
            if arm != "ceiling":
                self.assertFalse(self.by_arm[arm]["oracle"])
                self.assertTrue(self.by_arm[arm]["agent"])

    def test_same_hidden_state_and_reset_probes_are_recorded(self) -> None:
        plastic = self.by_arm["gru_plastic"]
        probe = plastic["probe"]
        self.assertGreater(probe["n"], 0)
        self.assertLessEqual(probe["agree"], probe["n"])
        self.assertLessEqual(probe["frozen_rule"], probe["n"])
        self.assertLessEqual(probe["plastic_rule"], probe["n"])
        self.assertEqual(probe["n"], len(range(0, w7.TICKS, 200)))
        reset_probe = plastic["reset_probe"]
        self.assertEqual(set(reset_probe),
                         {"keep", "reset_state", "reset_weights", "reset_both"})
        for value in reset_probe.values():
            self.assertGreaterEqual(value["reward_rate"], 0.0)
            self.assertLessEqual(value["reward_rate"], 1.0)
            self.assertGreaterEqual(value["action_accuracy"], 0.0)
            self.assertLessEqual(value["action_accuracy"], 1.0)

    def test_report_summary_decision_and_cli_output(self) -> None:
        self.assertEqual(len(self.report["rows"]), len(self.arms))
        self.assertEqual(self.report["config"]["margin"], 0.2)
        self.assertIn(self.report["decision"]["outcome"],
                      {"positive_keep_gru_arm", "negative_keep_simple_controls",
                       "ceiling_limited_inconclusive"})
        self.assertIn("gru_plastic", self.report["paired"])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "w7.json"
            code = w7.main(["--split", "val", "--episodes", "1", "--model-seeds", "0",
                            "--arms", "random", "--train-episodes", "1",
                            "--train-window", "10", "--train-batch", "2",
                            "--train-updates", "1", "--out", str(out)])
            self.assertEqual(code, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertIs(report["test_refused"], True)
            self.assertEqual(report["split"], "val")


if __name__ == "__main__":
    unittest.main()
