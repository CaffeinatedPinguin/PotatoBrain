"""E3a: limited directional view (17-cell cone) and a tour followed by a return task.

A cell is visible only when every cell crossed by the segment from the agent cell centre to
its centre is visible and free.  When that segment passes exactly through a cell corner, both
cells sharing the crossed edge are checked, so a wall on either side occludes the cell.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

from . import grid
from .env import SPLITS, derive_seed

ATTEMPTS = 100
Cell, Walls = grid.Cell, grid.Walls
UNKNOWN, FREE, WALL, TARGET = grid.UNKNOWN, grid.FREE, grid.WALL, grid.TARGET


def _inside(cell: Cell, size: int) -> bool: return 0 <= cell[0] < size and 0 <= cell[1] < size


def _line(d: int, l: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Cells to check at every forward step toward ``(d, l)``, indexed from 1 to ``d - 1``.

    The segment runs from the agent cell centre to the ``(d, l)`` centre.  At forward step
    ``x`` its right coordinate is ``l * x / d``; that point lies in one cell, or exactly on the
    boundary between two cells when it is a half-integer, in which case both are returned.
    """
    steps: list[tuple[tuple[int, int], ...]] = []
    for x in range(1, d):
        twice = 2 * l * x
        if twice % d == 0 and (twice // d) % 2:
            first = (twice - d) // (2 * d)
            cells = ((x, first), (x, first + 1))
        else:
            cells = ((x, (twice + d) // (2 * d)),)
        steps.append(cells)
    return tuple(steps)


_LINES = {offset: _line(*offset) for offset in grid.VIEW_LAYOUT}

def view(walls: Walls, size: int, target: Cell, pos: Cell, heading: int) -> tuple[int, ...]:
    """The 17 cone codes in front of ``pos``: 0 unknown, 1 free, 2 wall, 3 target.

    A cell is clear only when every cell crossed by the centre-to-centre segment, including
    both cells when it passes through their shared edge, was already visible and is free.
    """
    forward, right = grid.DIRECTIONS[heading], grid.DIRECTIONS[(heading + 1) % 4]
    visible: dict[Cell, bool] = {}
    codes: list[int] = []
    for d, l in grid.VIEW_LAYOUT:
        cell = (pos[0] + d * forward[0] + l * right[0], pos[1] + d * forward[1] + l * right[1])
        clear = True
        for step in _LINES[(d, l)]:
            for x, y in step:
                middle = (pos[0] + x * forward[0] + y * right[0], pos[1] + x * forward[1] + y * right[1])
                if not visible.get(middle, False) or middle in walls or not _inside(middle, size):
                    clear = False
                    break
            if not clear:
                break
        visible[cell] = clear
        if not clear:
            codes.append(UNKNOWN)
        elif cell == target:
            codes.append(TARGET)
        elif not _inside(cell, size) or cell in walls:
            codes.append(WALL)
        else:
            codes.append(FREE)
    return tuple(codes)


def cell_distances(walls: Walls, size: int, start: Cell) -> dict[Cell, int]:
    seen, queue = {start: 0}, deque([start])
    while queue:
        row, col = queue.popleft()
        for dr, dc in grid.DIRECTIONS:
            nxt = (row + dr, col + dc)
            if _inside(nxt, size) and nxt not in walls and nxt not in seen:
                seen[nxt] = seen[(row, col)] + 1
                queue.append(nxt)
    return seen


def _free_cells(walls: Walls, size: int) -> list[Cell]:
    return [(row, col) for row in range(size) for col in range(size) if (row, col) not in walls]

def _tour(walls: Walls, size: int, start: Cell, heading: int, end: Cell, end_heading: int):
    """Full DFS walk with a look-around at every new cell, then the walk to the query start."""
    actions: list[int] = []
    visited: set[Cell] = set()

    def face(current: int, wanted: int) -> int:
        diff = (wanted - current) % 4
        if diff == 1:
            actions.append(grid.TURN_RIGHT)
        elif diff == 2:
            actions.extend((grid.TURN_RIGHT, grid.TURN_RIGHT))
        elif diff == 3:
            actions.append(grid.TURN_LEFT)
        return wanted

    def walk(cell: Cell, current: int) -> int:
        visited.add(cell)
        actions.extend((grid.TURN_RIGHT,) * 4)
        row, col = cell
        for direction, (dr, dc) in enumerate(grid.DIRECTIONS):
            nxt = (row + dr, col + dc)
            if _inside(nxt, size) and nxt not in walls and nxt not in visited:
                current = face(current, direction)
                actions.append(grid.FORWARD)
                current = walk(nxt, direction)
                current = face(current, (direction + 2) % 4)
                actions.append(grid.FORWARD)
        return current

    current = walk(start, heading)
    path = grid.plan(walls, size, start, current, end)
    if path is None:
        return None
    actions.extend(path)
    pos = start
    for action in path:
        pos, current, _ = grid.move(walls, size, pos, current, action)
    face(current, end_heading)
    return tuple(actions)


@dataclass(frozen=True)
class Episode:
    """Immutable episode contents; agents never receive it."""

    size: int
    walls: Walls
    start: Cell
    heading: int
    target: Cell
    tour: tuple[int, ...]
    query_pos: Cell
    query_heading: int
    optimal: int
    budget: int
    seed: int

    def begin(self) -> Session:
        return Session(self)


class Session:
    """Forced tour, then a budgeted query phase; only query actions can succeed."""

    def __init__(self, episode: Episode) -> None:
        self._episode = episode
        (self._row, self._col), self._heading = episode.start, episode.heading
        self._index = self._steps = self._bumped = 0
        self._last_action = 3
        self._done = False

    @property
    def forced(self) -> bool:
        return self._index < len(self._episode.tour)

    def observation(self) -> tuple[int, ...]:
        episode = self._episode
        codes = view(episode.walls, episode.size, episode.target, (self._row, self._col), self._heading)
        return codes + (int(not self.forced), self._last_action, self._bumped)

    def step(self, action: int) -> tuple[int, bool]:
        if self._done:
            raise RuntimeError("the episode is already finished")
        episode, forced = self._episode, self.forced
        if forced:
            action = episode.tour[self._index]
            self._index += 1
        pos, heading, bumped = grid.move(
            episode.walls, episode.size, (self._row, self._col), self._heading, action
        )
        (self._row, self._col), self._heading = pos, heading
        self._last_action, self._bumped = action, int(bumped)
        if forced:
            return 0, False
        self._steps += 1
        reached = pos == episode.target
        self._done = reached or self._steps >= episode.budget
        return int(reached), self._done


class E3a:
    """Limited-view maze environment; ``episode`` is deterministic for a split and index."""

    def __init__(self, size: int) -> None:
        if not isinstance(size, int) or size < 5 or size % 2 == 0:
            raise ValueError("size must be an odd integer of at least 5")
        self.size = size

    def episode(self, split: str, index: int) -> Episode:
        if split not in SPLITS:
            raise ValueError(f"unknown split: {split!r}")
        if not isinstance(index, int) or index < 0:
            raise ValueError("episode index must be a non-negative integer")
        base = derive_seed("e3a", self.size, split, index)
        for attempt in range(ATTEMPTS):
            seed = derive_seed(base, attempt)
            rng = random.Random(seed)
            walls = grid.maze(self.size, rng)
            free = _free_cells(walls, self.size)
            start, heading = free[rng.randrange(len(free))], rng.randrange(4)
            target = free[rng.randrange(len(free))]
            if target == start:
                continue
            distances = cell_distances(walls, self.size, target)
            farthest = max(distances.values())
            options = []
            for pos in free:
                if 2 * distances[pos] < farthest:
                    continue
                near = max(abs(pos[0] - target[0]), abs(pos[1] - target[1])) <= 3
                if not near or not any(TARGET in view(walls, self.size, target, pos, h) for h in range(4)):
                    options.append(pos)
            if not options:
                continue
            query_pos, query_heading = options[rng.randrange(len(options))], rng.randrange(4)
            tour = _tour(walls, self.size, start, heading, query_pos, query_heading)
            optimal = grid.plan(walls, self.size, query_pos, query_heading, target)
            if tour is None or optimal is None:
                continue
            return Episode(
                self.size, walls, start, heading, target, tour, query_pos, query_heading,
                len(optimal), 2 * len(optimal) + 4, seed,
            )
        raise RuntimeError(f"no episode for size {self.size} at {split}/{index}")
