"""E3a: limited directional view (17-cell cone) and a tour followed by a return task.

A cell is visible only when every cell whose closed unit square meets the segment from the
agent cell centre to its centre is in the grid, free and, when it belongs to ``VIEW_LAYOUT``,
itself visible.  A square that only touches the segment at a corner still counts, so the two
cells beside a diagonal break and all four cells around a crossed corner are required.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from fractions import Fraction

from . import grid
from .env import SPLITS, derive_seed

ATTEMPTS = 100
Cell, Walls = grid.Cell, grid.Walls
UNKNOWN, FREE, WALL, TARGET = grid.UNKNOWN, grid.FREE, grid.WALL, grid.TARGET


def _inside(cell: Cell, size: int) -> bool: return 0 <= cell[0] < size and 0 <= cell[1] < size


_HALF = Fraction(1, 2)
_LAYOUT = frozenset(grid.VIEW_LAYOUT)


def _touches(d: int, l: int, x: int, y: int) -> bool:
    """Whether the closed square around ``(x, y)`` meets the segment ``(0, 0)`` to ``(d, l)``.

    Slab clipping on exact fractions: for each axis the segment parameter must stay inside
    the interval where the coordinate lies within half a cell of the square centre.  A single
    shared parameter (a corner touch) counts, so no rounding is ever involved.
    """
    low, high = Fraction(0), Fraction(1)
    for extent, centre in ((d, x), (l, y)):
        if extent == 0:
            if not centre - _HALF <= 0 <= centre + _HALF:
                return False
            continue
        left, right = sorted(((centre - _HALF) / extent, (centre + _HALF) / extent))
        low, high = max(low, left), min(high, right)
    return low <= high


def _required(d: int, l: int) -> tuple[tuple[int, int], ...]:
    """Cells, other than the agent and target, whose closed square meets the centre segment.

    Coordinates are ``(forward, side)`` offsets from the agent.  For ``(1, 1)`` the two cells
    are ``(1, 0)`` and ``(0, 1)``; for ``(3, 1)`` both cells beside the crossed corner,
    ``(2, 0)`` and ``(2, 1)``, are required as well.
    """
    cells = []
    for x in range(d + 1):
        for y in range(min(0, l), max(0, l) + 1):
            if (x, y) not in ((0, 0), (d, l)) and _touches(d, l, x, y):
                cells.append((x, y))
    return tuple(cells)


_REQUIRED = {offset: _required(*offset) for offset in grid.VIEW_LAYOUT}


def view(walls: Walls, size: int, target: Cell, pos: Cell, heading: int) -> tuple[int, ...]:
    """The 17 cone codes in front of ``pos``: 0 unknown, 1 free, 2 wall, 3 target.

    A cell is clear only when every required cell is in the grid, is not a wall and, when it
    belongs to ``VIEW_LAYOUT``, is itself clear.  Required cells outside the layout are
    checked for bounds and walls, but not for their own visibility.
    """
    forward, right = grid.DIRECTIONS[heading], grid.DIRECTIONS[(heading + 1) % 4]

    def at(x: int, y: int) -> Cell:
        return (pos[0] + x * forward[0] + y * right[0], pos[1] + x * forward[1] + y * right[1])

    clear: dict[tuple[int, int], bool] = {}

    def is_clear(offset: tuple[int, int]) -> bool:
        if offset in clear:
            return clear[offset]
        clear[offset] = False  # guard; the required graph is acyclic
        for x, y in _REQUIRED[offset]:
            cell = at(x, y)
            if not _inside(cell, size) or cell in walls or ((x, y) in _LAYOUT and not is_clear((x, y))):
                return False
        clear[offset] = True
        return True

    codes: list[int] = []
    for offset in grid.VIEW_LAYOUT:
        cell = at(*offset)
        if not is_clear(offset):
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
