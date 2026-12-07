"""LAB-005: E1/E2 RL batches, the actor-critic and the zero-delay sanity check."""

from __future__ import annotations

import unittest

import numpy as np

from lab.e2 import E2
from lab.env import CueRecall
from training import rl_env

try:
    import torch

    from training import rl

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False


class RlEnvTest(unittest.TestCase):
    def test_batches_match_the_environments_and_scores_agree(self) -> None:
        for task, tick, length in (("e1", -1, 7), ("e2", 0, 6)):
            x, score = rl_env.batch(task, "val", 7, 16, 5)
            self.assertEqual((x.shape, x.dtype), ((length, 16, 6), np.float32))
            targets = []
            for index in range(16):
                environment = CueRecall(5) if task == "e1" else E2(5)
                episode = environment.episode("val", 7 + index)
                np.testing.assert_array_equal(
                    x[:, index], np.asarray([episode.observation(t) for t in range(length)], np.float32)
                )
                targets.append(episode.cue if task == "e1" else episode.symbol)
            targets = np.asarray(targets)
            actions = np.tile((targets + 1) % 4, (length, 1))
            actions[tick] = targets
            np.testing.assert_array_equal(score(actions), np.ones(16, np.float32))
            actions = np.tile(targets, (length, 1))
            actions[tick] = (targets + 1) % 4
            self.assertFalse(score(actions).any())

    def test_only_train_and_val_are_allowed(self) -> None:
        for task, split in (("e1", "test"), ("e2", "test"), ("e1", "other"),
                            ("e2", "other"), ("e3", "val")):
            with self.assertRaises(ValueError):
                rl_env.batch(task, split, 0, 2, 1)


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class RlTest(unittest.TestCase):
    def test_rollout_is_gradient_free_and_reproducible(self) -> None:
        net = rl.make_net(0)
        self.assertFalse(net.value.weight.detach().any() or net.value.bias.detach().any())
        x, _ = rl_env.batch("e2", "train", 0, 8, 3)
        first = rl.rollout(net, x, torch.Generator().manual_seed(7))
        second = rl.rollout(net, x, torch.Generator().manual_seed(7))
        self.assertEqual((first.shape, first.dtype), ((4, 8), np.int64))
        np.testing.assert_array_equal(first, second)
        self.assertFalse(any(parameter.grad is not None for parameter in net.parameters()))

    def test_actor_critic_learns_e2_without_delay(self) -> None:
        net = rl.make_net(0)
        optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
        generator = torch.Generator().manual_seed(0)
        for update in range(300):
            x, score = rl_env.batch("e2", "train", update * 32, 32, 0)
            actions = rl.rollout(net, x, generator)
            rl.update(net, optimizer, x, actions, score(actions))
        x, score = rl_env.batch("e2", "val", 0, 128, 0)
        actions, _ = rl.greedy(net, x)
        self.assertGreaterEqual(float(score(actions).mean()), 0.9)

if __name__ == "__main__":
    unittest.main()
