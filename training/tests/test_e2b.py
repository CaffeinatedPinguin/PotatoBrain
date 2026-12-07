"""LAB-005c: E2b batches and scores credit each episode's hidden tick."""

from __future__ import annotations

import unittest

import numpy as np

from lab.e2b import E2b
from training import rl_env, rl_run


class RlEnvE2bTest(unittest.TestCase):
    def test_batch_matches_the_environment(self) -> None:
        x, _ = rl_env.batch("e2b", "val", 5, 8, 3)
        self.assertEqual((x.shape, x.dtype), ((4, 8, 6), np.float32))
        environment = E2b(3)
        for index in range(8):
            episode = environment.episode("val", 5 + index)
            np.testing.assert_array_equal(
                x[:, index],
                np.asarray([episode.observation(tick) for tick in range(4)], np.float32),
            )

    def test_score_uses_each_episodes_tau(self) -> None:
        x, score = rl_env.batch("e2b", "val", 5, 32, 7)
        self.assertEqual(x.shape, (8, 32, 6))
        environment = E2b(7)
        every_tick = np.zeros((8, 32), np.int64)
        only_tau = np.zeros((8, 32), np.int64)
        episodes = []
        for index in range(32):
            episode = environment.episode("val", 5 + index)
            episodes.append(episode)
            every_tick[:, index] = episode.symbols
            only_tau[:, index] = (episode.symbols[episode.tau] + 1) % 4
            only_tau[episode.tau, index] = episode.symbols[episode.tau]
        np.testing.assert_array_equal(score(every_tick), np.ones(32, np.float32))
        np.testing.assert_array_equal(score(only_tau), np.ones(32, np.float32))
        self.assertFalse(score((every_tick + 1) % 4).any())
        actions = np.random.default_rng(0).integers(0, 4, (8, 32))
        direct = [
            episode.reward(7, int(actions[episode.tau, index]))
            for index, episode in enumerate(episodes)
        ]
        np.testing.assert_array_equal(score(actions), np.asarray(direct, np.float32))

    def test_bad_tasks_and_splits_are_refused(self) -> None:
        for task, split in (("e2b", "test"), ("e2b", "other"), ("e3", "val")):
            with self.assertRaises(ValueError):
                rl_env.batch(task, split, 0, 2, 1)


class RlRunTaskTest(unittest.TestCase):
    def test_parser_accepts_e2b(self) -> None:
        args = rl_run._parser().parse_args(["--task", "e2b", "--delay", "0", "--out", "out"])
        self.assertEqual(args.task, "e2b")


if __name__ == "__main__":
    unittest.main()
