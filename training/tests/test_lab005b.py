"""LAB-005b: one reward source, discounted returns and the pilot report artefacts."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from lab.e2 import E2
from lab.env import CueRecall
from training import rl_env

try:
    import torch

    from training import rl

    HAVE_TORCH = True
except ImportError:  # the runtime image has no torch
    HAVE_TORCH = False

ROOT = pathlib.Path(__file__).resolve().parents[2]


class SharedRewardTest(unittest.TestCase):
    def test_score_matches_the_environment_credit_at_the_credited_tick(self) -> None:
        for task, tick in (("e1", -1), ("e2", 0)):
            x, score = rl_env.batch(task, "val", 7, 6, 5)
            environment = CueRecall(5) if task == "e1" else E2(5)
            targets, wrongs = [], []
            for index in range(6):
                episode = environment.episode("val", 7 + index)
                target = episode.cue if task == "e1" else episode.symbol
                wrong = (target + 1) % 4
                targets.append(target)
                wrongs.append(wrong)
                self.assertEqual(
                    float(episode.reward(episode.length - 1, target)), 1.0
                )
                self.assertEqual(
                    float(episode.reward(episode.length - 1, wrong)), 0.0
                )
            actions = np.tile(np.asarray(wrongs), (x.shape[0], 1))
            actions[tick] = targets
            np.testing.assert_array_equal(score(actions), np.ones(6, np.float32))
            actions[tick] = wrongs
            np.testing.assert_array_equal(score(actions), np.zeros(6, np.float32))


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class ReturnsTest(unittest.TestCase):
    def test_end_reward_is_discounted_over_ticks(self) -> None:
        got = rl.returns(torch.tensor([2.0, 4.0]), 4, 0.5)
        expected = torch.tensor(
            [[0.25, 0.5], [0.5, 1.0], [1.0, 2.0], [2.0, 4.0]], dtype=torch.float32
        )
        self.assertEqual(tuple(got.shape), (4, 2))
        self.assertLessEqual(float((got - expected).abs().max()), 1e-6)

    def test_update_uses_the_shared_returns(self) -> None:
        net = rl.make_net(0)
        optimizer = torch.optim.SGD(net.parameters(), lr=0.0)
        x, score = rl_env.batch("e2", "train", 0, 4, 2)
        actions = rl.rollout(net, x, torch.Generator().manual_seed(1))
        captured = {}
        original = rl.returns

        def spy(rewards, ticks, gamma):
            captured["values"] = original(rewards, ticks, gamma)
            return captured["values"]

        rl.returns = spy
        try:
            rl.update(net, optimizer, x, actions, score(actions), gamma=0.9)
        finally:
            rl.returns = original
        self.assertEqual(tuple(captured["values"].shape), (x.shape[0], 4))


class PilotArtifactsTest(unittest.TestCase):
    def test_scaling_default_and_evaluation_schedule(self) -> None:
        text = (ROOT / "training" / "rl_pilot.sh").read_text(encoding="utf-8")
        self.assertIn("SCALING_UPDATES=${SCALING_UPDATES:-2000}", text)
        self.assertIn('--eval-every "$SCALING_UPDATES"', text)

    def test_report_renders_zero_and_names_the_scaling_updates(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name)
            learn = root / "learn-e2-d0-s0"
            learn.mkdir()
            (learn / "manifest.json").write_text(
                json.dumps(
                    {
                        "updates_done": 100,
                        "target_reached_update": 0,
                        "episodes_to_target": 0,
                        "final_val_reward": 1.0,
                        "env_wall_s": 1.0,
                        "rollout_wall_s": 1.0,
                        "update_wall_s": 1.0,
                        "eval_wall_s": 1.0,
                        "env_steps_per_s": 100.0,
                        "peak_rss_kib": 1024,
                    }
                ),
                encoding="utf-8",
            )
            scale = root / "scale-n1-1"
            scale.mkdir()
            (scale / "manifest.json").write_text(
                json.dumps(
                    {"updates_done": 2000, "env_steps": 1000, "env_steps_per_s": 100.0}
                ),
                encoding="utf-8",
            )
            (root / "scaling.txt").write_text("1 12.5\n", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(ROOT / "training" / "rl_pilot_report.py"), str(root)],
                capture_output=True,
                text=True,
                cwd=ROOT,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("| e2-d0-s0 | 100 | 0 | 0 |", result.stdout)
            self.assertIn("2000 updates", result.stdout)
            self.assertIn("container start", result.stdout)
            self.assertIn("evaluation", result.stdout)


if __name__ == "__main__":
    unittest.main()
