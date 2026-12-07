"""Acceptance tests for E3b: determinism, geometry filter, sessions, agents and evaluator."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from lab import grid, grid_agents, grid_eval
from lab.e3b import E3b
from lab.env import SPLITS
from lab.tests.test_grid import cell_distances

SCRIPT = """
import hashlib, json
from lab.e3b import E3b
rows = []
for size in (5, 9, 15):
    for index in range(10):
        e = E3b(size).episode("val", index)
        rows.append([e.size, sorted(e.walls), e.start, e.heading, e.target,
                     e.optimal, e.budget, e.seed])
print(hashlib.sha256(json.dumps(rows).encode()).hexdigest())
"""


class EpisodeTest(unittest.TestCase):
    def test_episodes_are_deterministic_and_need_detours(self):
        for size in (5, 9, 15):
            environment = E3b(size)
            for index in range(10):
                episode = environment.episode("val", index)
                self.assertEqual(episode, environment.episode("val", index))
                self.assertNotIn(episode.target, episode.walls)
                reach = cell_distances(episode.walls, size, episode.start)
                self.assertEqual(len(reach), size * size - len(episode.walls))
                manhattan = abs(episode.target[0] - episode.start[0]) + abs(
                    episode.target[1] - episode.start[1]
                )
                self.assertGreaterEqual(reach[episode.target], manhattan + 2)
                path = grid.plan(
                    episode.walls, size, episode.start, episode.heading, episode.target
                )
                self.assertEqual(
                    (episode.optimal, episode.budget), (len(path), 2 * len(path) + 4)
                )

    def test_observation_success_bump_budget_and_done(self):
        episode = E3b(9).episode("val", 0)
        session = episode.begin()
        observation = session.observation()
        self.assertEqual(len(observation), 85)
        self.assertEqual(observation[-4:], (*episode.start, episode.heading, 0))
        for row in range(9):
            for col in range(9):
                expected = 2 if (row, col) == episode.target else int((row, col) in episode.walls)
                self.assertEqual(observation[row * 9 + col], expected)
        for action in grid.plan(episode.walls, 9, episode.start, episode.heading, episode.target):
            reward, done = session.step(action)
        self.assertEqual((reward, done), (1, True))
        with self.assertRaises(RuntimeError):
            session.step(action)
        small = E3b(5).episode("val", 3)
        row, col = small.start
        heading = next(
            h
            for h in range(4)
            if not 0 <= row + grid.DIRECTIONS[h][0] < 5
            or not 0 <= col + grid.DIRECTIONS[h][1] < 5
            or (row + grid.DIRECTIONS[h][0], col + grid.DIRECTIONS[h][1]) in small.walls
        )
        session = replace(small, heading=heading).begin()
        self.assertEqual(session.step(grid.FORWARD), (0, False))
        self.assertEqual(session.observation()[-4:], (row, col, heading, 1))
        session = small.begin()
        for _ in range(small.budget):
            reward, done = session.step(grid.TURN_LEFT)
        self.assertEqual((reward, done), (0, True))
        with self.assertRaises(RuntimeError):
            session.step(grid.TURN_LEFT)

    def test_splits_do_not_share_episodes(self):
        environment = E3b(5)
        seeds = {split: {environment.episode(split, i).seed for i in range(80)} for split in SPLITS}
        for split in SPLITS:
            self.assertEqual(len(seeds[split]), 80)
        self.assertFalse(seeds["train"] & seeds["val"])
        self.assertFalse((seeds["train"] | seeds["val"]) & seeds["test"])
        self.assertNotEqual(environment.episode("train", 0), environment.episode("val", 0))

    def test_same_episode_in_two_processes_ignores_the_hash_seed(self):
        root = Path(__file__).resolve().parents[2]
        digests = []
        for hash_seed in ("0", "12345"):
            process = subprocess.run(
                [sys.executable, "-c", SCRIPT],
                cwd=root,
                env={**os.environ, "PYTHONHASHSEED": hash_seed},
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            digests.append(process.stdout.strip())
        self.assertEqual(digests[0], digests[1])

    def test_invalid_arguments_are_rejected(self):
        for size in (3, 4, 6, -5):
            with self.assertRaises(ValueError):
                E3b(size)
        with self.assertRaises(ValueError):
            E3b(5).episode("holdout", 0)
        with self.assertRaises(ValueError):
            E3b(5).episode("val", -1)


class AgentTest(unittest.TestCase):
    def test_planner_is_optimal_repeatable_and_test_needs_allow(self):
        for size in (5, 9, 15):
            result = grid_eval.evaluate(E3b(size), grid_agents.PlannerAgent(), "val", 20)
            self.assertEqual((result.success, result.spl), (1.0, 1.0))
            self.assertGreater(result.cpu_us_per_act, 0)
            self.assertGreater(result.peak_rss_kib, 0)
            again = grid_eval.evaluate(E3b(size), grid_agents.PlannerAgent(), "val", 20)
            self.assertEqual(result.trace_sha256, again.trace_sha256)
        with self.assertRaises(ValueError):
            grid_eval.evaluate(E3b(5), grid_agents.PlannerAgent(), "test", 1)
        allowed = grid_eval.evaluate(E3b(5), grid_agents.PlannerAgent(), "test", 1, allow_test=True)
        self.assertEqual(allowed.success, 1.0)
        with self.assertRaises(ValueError):
            grid_eval.evaluate(E3b(5), grid_agents.PlannerAgent(), "val", 0)

    def test_greedy_is_memoryless(self):
        observation = E3b(9).episode("val", 0).begin().observation()
        agent = grid_agents.GreedyAgent()
        first = agent.act(observation)
        self.assertEqual({agent.act(observation) for _ in range(5)}, {first})
        self.assertEqual(grid_agents.GreedyAgent().act(observation), first)

    def test_greedy_stays_below_the_control_threshold(self):
        for size in (5, 9, 15):
            result = grid_eval.evaluate(E3b(size), grid_agents.GreedyAgent(), "val", 20)
            self.assertLessEqual(result.success, 0.5, (size, result))

    def test_cpu_time_counts_only_non_forced_steps(self):
        class Session:
            def __init__(self) -> None:
                self.forced, self.steps = True, 0

            def observation(self) -> tuple[int, ...]:
                return (self.steps,)

            def step(self, action: int) -> tuple[int, bool]:
                self.steps += 1
                self.forced = self.steps < 3
                return int(self.steps == 5), self.steps >= 5

        class Episode:
            optimal = 1

            def begin(self) -> Session:
                return Session()

        class Environment:
            def episode(self, split: str, index: int) -> Episode:
                return Episode()

        class Agent:
            def reset(self) -> None:
                pass

            def act(self, observation: tuple[int, ...]) -> int:
                return grid.FORWARD

            def observe(self, reward: int, done: bool) -> None:
                pass

        # Three forced steps cost 10000 ns each, two query steps 1000 ns each.
        clock = [0, 10_000, 10_000, 20_000, 20_000, 30_000, 30_000, 31_000, 31_000, 32_000]
        with mock.patch.object(grid_eval.time, "process_time_ns", side_effect=lambda: clock.pop(0)):
            result = grid_eval.evaluate(Environment(), Agent(), "val", 1)
        self.assertEqual(result.cpu_us_per_act, 1.0)
        self.assertEqual(result.success, 1.0)

    def test_evaluate_resets_before_every_episode(self):
        class Probe:
            def __init__(self) -> None:
                self.inner, self.resets = grid_agents.PlannerAgent(), 0

            def reset(self) -> None:
                self.resets += 1
                self.inner.reset()

            def act(self, observation: tuple[int, ...]) -> int:
                return self.inner.act(observation)

            def observe(self, reward: int, done: bool) -> None:
                self.inner.observe(reward, done)

        probe = Probe()
        grid_eval.evaluate(E3b(5), probe, "val", 3)
        self.assertEqual(probe.resets, 3)


if __name__ == "__main__":
    unittest.main()
