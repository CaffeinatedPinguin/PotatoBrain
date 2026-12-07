"""LAB-004: GruAgent matches the batched policy and resets its private state."""

from __future__ import annotations

import unittest

import numpy as np

from lab.env import CueRecall
from runtime import policy
from runtime.agent import GruAgent
from runtime.tests.test_policy import weights


class GruAgentTest(unittest.TestCase):
    def test_matches_policy_tick_by_tick_and_resets(self) -> None:
        live = policy.Policy(weights())
        agent = GruAgent(live)
        episode = CueRecall(3, 4).episode("val", 0)
        hidden = live.start(1)
        for tick in range(episode.length):
            observation = episode.observation(tick)
            expected, hidden = live.step(np.asarray(observation, np.float32)[None], hidden)
            self.assertEqual(agent.act(observation), int(expected[0].argmax()))
        agent.reset()
        expected, _ = live.step(np.asarray(episode.observation(0), np.float32)[None],
                                live.start(1))
        self.assertEqual(agent.act(episode.observation(0)), int(expected[0].argmax()))


if __name__ == "__main__":
    unittest.main()
