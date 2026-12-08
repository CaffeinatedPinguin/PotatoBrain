"""Acceptance tests for G-1b: jittered pair position and shortcut controls."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lab.mem import MemoryEpisode, MemoryTask
from lab.mem_agents import FixedOffset, FrequentKey
from lab.mem_eval import evaluate, shortcut_table

KEYS, VALUES = 32, 4


def _hot(symbol: int, size: int) -> tuple[int, ...]:
    return tuple(int(index == symbol) for index in range(size))


def _pair(key: int, value: int) -> tuple[int, ...]:
    return _hot(key, KEYS) + _hot(value, VALUES) + (1, 0)


def _query(key: int) -> tuple[int, ...]:
    return _hot(key, KEYS) + (0,) * VALUES + (0, 1)


class _FixedTask:
    keys = values = 2
    pairs, delay, spread, overwrites = 1, 3, 0, 0

    def episode(self, split: str, index: int) -> MemoryEpisode:
        pairs = ((0, 0, 1), (0, 1, 1)) if split == "val" else ((0, 1, 1), (0, 0, 1))
        return MemoryEpisode(2, 2, ((0, 0, 0), (0, 0, 0)) + pairs, 0, 1, False)


class SpreadTest(unittest.TestCase):
    def test_last_pair_distance_is_delay_plus_spread(self) -> None:
        gaps = set()
        for index in range(300):
            episode = MemoryTask(1, 5, spread=8).episode("val", index)
            ticks = [n for n, o in enumerate(episode.observations()) if o[-2] == 1]
            gaps.add(episode.length - 1 - ticks[-1])
        self.assertTrue(gaps <= set(range(6, 15)), gaps)
        self.assertGreaterEqual(len(gaps), 5)

    def test_spread_zero_keeps_a_fixed_distance(self) -> None:
        for index in range(100):
            episode = MemoryTask(1, 5, spread=0).episode("val", index)
            ticks = [n for n, o in enumerate(episode.observations()) if o[-2] == 1]
            self.assertEqual(episode.length - 1 - ticks[-1], 6)

    def test_negative_spread_and_offset_are_refused(self) -> None:
        self.assertRaises(ValueError, MemoryTask, 1, 0, 0, 32, 4, 0, -1)
        self.assertRaises(ValueError, FixedOffset, -1)


class ShortcutAgentTest(unittest.TestCase):
    def test_frequent_key_counts_and_newest_tie(self) -> None:
        agent = FrequentKey()
        for observation in (_pair(3, 1), _pair(5, 2), _query(3)):
            answer = agent.act(observation)
        self.assertEqual(answer, 2)  # tie on one write: the newest key (5) wins
        agent = FrequentKey()
        for observation in (_pair(3, 1), _pair(5, 2), _pair(3, 3), _query(5)):
            answer = agent.act(observation)
        self.assertEqual(answer, 3)  # key 3 is written twice, so its current value answers


class ShortcutTableTest(unittest.TestCase):
    def test_keys_and_one_pair_retention_point(self) -> None:
        table = shortcut_table(MemoryTask(1, 5), "val", 100)
        self.assertEqual(set(table), {"random", "reactive", "first_pair", "last_value",
                                      "frequent_key", "fixed_offset", "latch", "slot4", "full"})
        for name in ("first_pair", "last_value", "frequent_key", "full"):
            self.assertEqual(table[name], 1.0, name)
        self.assertTrue(0.15 < table["random"] < 0.35)

    def test_controls_read_the_task_width(self) -> None:
        table = shortcut_table(MemoryTask(4, 5, keys=8, values=2), "val", 200)
        self.assertEqual(table["full"], 1.0)
        self.assertIn("reactive", table)
        self.assertTrue(0.25 < table["reactive"] < 0.75, table["reactive"])

    def test_shortcuts_lose_with_many_pairs(self) -> None:
        for pairs in (4, 8):
            table = shortcut_table(MemoryTask(pairs, 5), "val", 200)
            for name in ("first_pair", "last_value", "frequent_key", "fixed_offset"):
                self.assertLess(table[name], 0.6, (pairs, name, table[name]))

    def test_fixed_offset_is_closed_by_spread(self) -> None:
        closed = shortcut_table(MemoryTask(1, 5, spread=8), "val", 200)["fixed_offset"]
        self.assertLess(closed, 0.6)
        reopened = shortcut_table(MemoryTask(1, 5, spread=0), "val", 200)["fixed_offset"]
        self.assertEqual(reopened, 1.0)


class FixedOffsetSelectionTest(unittest.TestCase):
    def test_fast_path_matches_per_offset_evaluation(self) -> None:
        task, episodes = MemoryTask(1, 5), 60
        offsets = range(1, task.delay + task.spread + task.pairs + task.overwrites + 2)
        expected = max(evaluate(task, FixedOffset(o), "val", episodes) for o in offsets)
        self.assertEqual(shortcut_table(task, "val", episodes)["fixed_offset"], expected)

    def test_selection_and_test_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for experiment in (None, "exp-000", "EXP-12", "EXP-0001"):
                self.assertRaises(ValueError, shortcut_table, _FixedTask(), "test", 4, experiment)
            self.assertRaises(ValueError, shortcut_table, _FixedTask(), "test", 4, "EXP-000",
                              experiments_dir=directory)
            Path(directory, "EXP-000-position.md").write_text("entry\n", encoding="utf-8")
            table = shortcut_table(_FixedTask(), "test", 4, "EXP-000", experiments_dir=directory)
            self.assertEqual(table["fixed_offset"], 0.0)  # val picked offset 1, not test's best
