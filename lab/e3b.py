"""E3b: fully visible mazes with dead ends; a geometry filter keeps only planning tasks.

The filter is independent of any agent: the shortest cell path to the target must beat the
start-target Manhattan distance by at least two cells.  Episodes are deterministic for
``(size, split, index)`` and seeds come from :func:`lab.env.derive_seed`.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

from . import grid
from .env import SPLITS, derive_seed

ATTEMPTS = 100
Cell, Walls = grid.Cell, grid.Walls


def _cell_distances(walls: Walls, size: int, start: Cell) -> dict[Cell, int]:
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


@dataclass(frozen=True)
class Episode:
    """Immutable episode contents; agents never receive it."""

    size: int
    walls: Walls
    start: Cell
    heading: int
    target: Cell
    optimal: int
    budget: int
    seed: int

    def begin(self) -> Session:
        return Session(self)


class Session:
    """One episode in progress: the map is static, only the pose and the bump flag change."""

    def __init__(self, episode: Episode) -> None:
        self._episode = episode
        self._map = tuple(
            2 if (row, col) == episode.target else 1 if (row, col) in episode.walls else 0
            for row in range(episode.size)
            for col in range(episode.size)
        )
        (self._row, self._col), self._heading = episode.start, episode.heading
        self._bumped = self._steps = 0
        self._done = False

    def observation(self) -> tuple[int, ...]:
        return self._map + (self._row, self._col, self._heading, self._bumped)

    def step(self, action: int) -> tuple[int, bool]:
        if self._done:
            raise RuntimeError("the episode is already finished")
        pos, heading, bumped = grid.move(
            self._episode.walls, self._episode.size, (self._row, self._col), self._heading, action
        )
        (self._row, self._col), self._heading, self._bumped = pos, heading, int(bumped)
        self._steps += 1
        reached = pos == self._episode.target
        self._done = reached or self._steps >= self._episode.budget
        return int(reached), self._done


class E3b:
    """Fully visible maze environment; ``episode`` is deterministic for a split and index."""

    def __init__(self, size: int) -> None:
        if not isinstance(size, int) or size < 5 or size % 2 == 0:
            raise ValueError("size must be an odd integer of at least 5")
        self.size = size

    def episode(self, split: str, index: int) -> Episode:
        if split not in SPLITS:
            raise ValueError(f"unknown split: {split!r}")
        if not isinstance(index, int) or index < 0:
            raise ValueError("episode index must be a non-negative integer")
        base = derive_seed("e3b", self.size, split, index)
        for attempt in range(ATTEMPTS):
            seed = derive_seed(base, attempt)
            rng = random.Random(seed)
            walls = grid.maze(self.size, rng)
            free = [
                (row, col)
                for row in range(self.size)
                for col in range(self.size)
                if (row, col) not in walls
            ]
            start, heading = free[rng.randrange(len(free))], rng.randrange(4)
            distance = _cell_distances(walls, self.size, start)
            targets = [
                cell
                for cell in free
                if distance[cell] >= abs(cell[0] - start[0]) + abs(cell[1] - start[1]) + 2
            ]
            if targets:
                target = targets[rng.randrange(len(targets))]
                path = grid.plan(walls, self.size, start, heading, target)
                if path is not None:
                    return Episode(
                        self.size, walls, start, heading, target, len(path),
                        2 * len(path) + 4, seed,
                    )
        raise RuntimeError(f"no episode for size {self.size} at {split}/{index}")
