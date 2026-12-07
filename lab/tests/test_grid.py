"""Tests for lab.grid: perfect mazes, movement and optimal planning."""

from __future__ import annotations

import random
import unittest
from collections import deque

from lab import grid


def cell_distances(walls, size, start):
    seen = {start: 0}
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        for dr, dc in grid.DIRECTIONS:
            nxt = (row + dr, col + dc)
            if 0 <= nxt[0] < size and 0 <= nxt[1] < size and nxt not in walls:
                if nxt not in seen:
                    seen[nxt] = seen[(row, col)] + 1
                    queue.append(nxt)
    return seen


class GridTest(unittest.TestCase):
    def test_maze_is_a_connected_tree_of_rooms(self):
        for size in (5, 9, 15):
            rooms = {(row, col) for row in range(0, size, 2) for col in range(0, size, 2)}
            walls = grid.maze(size, random.Random(size))
            free = set(cell_distances(walls, size, (0, 0)))
            self.assertTrue(rooms <= free and rooms.isdisjoint(walls))
            self.assertEqual(len(free), 2 * len(rooms) - 1)

    def test_moves_turns_bumps_and_bad_arguments(self):
        for size in (0, 3, 4, 6):
            with self.assertRaises(ValueError):
                grid.maze(size, random.Random(0))
        with self.assertRaises(ValueError):
            grid.move(frozenset(), 5, (1, 1), 0, 3)
        self.assertEqual(grid.move(frozenset(), 5, (1, 1), 1, 0), ((1, 2), 1, False))
        self.assertEqual(grid.move(frozenset({(1, 2)}), 5, (1, 1), 1, 0), ((1, 1), 1, True))
        self.assertEqual(grid.move(frozenset(), 5, (1, 1), 0, 1), ((1, 1), 3, False))
        self.assertEqual(grid.move(frozenset(), 5, (1, 1), 3, 2), ((1, 1), 0, False))
        self.assertEqual(grid.move(frozenset(), 5, (0, 0), 0, 0), ((0, 0), 0, True))

    def test_plan_is_optimal_on_a_manual_corridor(self):
        corridor = {(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)}
        walls = frozenset({(row, col) for row in range(5) for col in range(5)} - corridor)
        self.assertEqual(grid.plan(walls, 5, (0, 0), 1, (0, 2)), [0, 0])
        self.assertEqual(grid.plan(walls, 5, (0, 0), 2, (2, 2)), [1, 0, 0, 2, 0, 0])
        self.assertEqual(grid.plan(walls, 5, (2, 2), 3, (2, 2)), [])
        self.assertIsNone(grid.plan(frozenset({(0, 1), (1, 0)}), 5, (0, 0), 0, (4, 4)))


if __name__ == "__main__":
    unittest.main()
