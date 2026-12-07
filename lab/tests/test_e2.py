"""Acceptance tests for LAB-005 E2: determinism, visibility, credit and controls."""

from __future__ import annotations

import unittest

from lab.agents import RandomAgent, ReactiveAgent
from lab.e2 import E2
from lab.env import derive_seed


class E2Test(unittest.TestCase):
    def test_episodes_are_deterministic_and_seeded(self) -> None:
        environment = E2(5)
        first = environment.episode("val", 7)
        self.assertEqual(first, environment.episode("val", 7))
        self.assertEqual(first.seed, derive_seed("e2", "val", 7))
        self.assertEqual(first.length, 6)
        self.assertNotEqual(first, environment.episode("train", 7))

    def test_visibility_and_credit_hold_for_every_tick(self) -> None:
        episode = E2(4).episode("val", 3)
        wrong = (episode.symbol + 1) % 4
        symbol = tuple(1 if value == episode.symbol else 0 for value in range(4))
        for tick in range(episode.length):
            self.assertEqual(episode.observation(tick), symbol + (int(tick == 0), 0))
            self.assertEqual(episode.reward(tick, wrong), 0)
            self.assertEqual(episode.reward(tick, episode.symbol), int(tick == episode.length - 1))
        with self.assertRaises(IndexError):
            episode.observation(episode.length)

    def test_known_assignment_and_random_controls(self) -> None:
        environment = E2(5)
        for agent, low, high in ((ReactiveAgent(), 1.0, 1.0), (RandomAgent(seed=3), 0.23, 0.27)):
            total = 0
            for index in range(4000):
                episode = environment.episode("val", index)
                agent.reset()
                first = None
                for tick in range(episode.length):
                    action = agent.act(episode.observation(tick))
                    first = action if tick == 0 else first
                    total += episode.reward(tick, first)
            self.assertGreaterEqual(total / 4000, low)
            self.assertLessEqual(total / 4000, high)

    def test_bad_split_delay_index_and_symbol_are_refused(self) -> None:
        for call in (lambda: E2(-1), lambda: E2(0, k=0), lambda: E2(5).episode("eval", 0),
                     lambda: E2(5).episode("val", -1), lambda: E2(5).episode("val", 0, symbol=4)):
            with self.assertRaises(ValueError):
                call()

if __name__ == "__main__":
    unittest.main()
