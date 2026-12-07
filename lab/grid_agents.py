"""Observation-only agents for the grid environments.

An observation is the maze row by row (0 free, 1 wall, 2 target) then row, col, heading and
the last bump flag.  No agent imports the environment module, so agents see observations only.
"""

from __future__ import annotations

import math
import random

from . import grid


def _visible(observation: tuple[int, ...]):
    size = math.isqrt(len(observation) - 4)
    if size < 1 or size * size + 4 != len(observation):
        raise ValueError("observation is not a square maze plus four pose values")
    codes = observation[: size * size]
    walls = frozenset((i // size, i % size) for i, code in enumerate(codes) if code == 1)
    target = codes.index(2)
    row, col, heading, _bumped = observation[-4:]
    return size, walls, (target // size, target % size), row, col, heading


class RandomGridAgent:
    """Draws uniformly from the three actions of its own seeded stream."""

    def __init__(self, seed: int = 0) -> None:
        self._random = random.Random(seed)

    def reset(self) -> None:
        pass

    def act(self, observation: tuple[int, ...]) -> int:
        return self._random.randrange(3)

    def observe(self, reward: int, done: bool) -> None:
        pass


class GreedyAgent:
    """Stateless control: walk toward the free neighbour closest to the target.

    Every decision uses the current observation alone, so equal observations give equal
    actions.  Dead ends trap it, which is what the planning task should expose.
    """

    def reset(self) -> None:
        pass

    def act(self, observation: tuple[int, ...]) -> int:
        size, walls, target, row, col, heading = _visible(observation)
        options = [
            (abs(row + dr - target[0]) + abs(col + dc - target[1]), direction)
            for direction, (dr, dc) in enumerate(grid.DIRECTIONS)
            if 0 <= row + dr < size and 0 <= col + dc < size
            and (row + dr, col + dc) not in walls
        ]
        if not options:
            return grid.FORWARD
        direction = min(options)[1]
        if direction == heading:
            return grid.FORWARD
        return grid.TURN_LEFT if direction == (heading + 3) % 4 else grid.TURN_RIGHT

    def observe(self, reward: int, done: bool) -> None:
        pass


class PlannerAgent:
    """Reference: plans with the map from the observation, so it reaches the target optimally."""

    def reset(self) -> None:
        pass

    def act(self, observation: tuple[int, ...]) -> int:
        size, walls, target, row, col, heading = _visible(observation)
        actions = grid.plan(walls, size, (row, col), heading, target)
        return actions[0] if actions else grid.FORWARD

    def observe(self, reward: int, done: bool) -> None:
        pass


def _view(observation: tuple[int, ...]) -> tuple[int, ...]:
    return observation[: grid.VIEW_SIZE]


class MemorylessViewAgent:
    """Control without map memory: only the current cone, target first then the left-hand rule."""

    def reset(self) -> None:
        pass

    def act(self, observation: tuple[int, ...]) -> int:
        codes = _view(observation)
        if grid.TARGET in codes:
            forward, right = grid.VIEW_LAYOUT[codes.index(grid.TARGET)]
            if forward > 0 and forward >= abs(right):
                return grid.FORWARD
            return grid.TURN_RIGHT if right > 0 else grid.TURN_LEFT
        left = codes[grid.VIEW_INDEX[(0, -1)]]
        front = codes[grid.VIEW_INDEX[(1, 0)]]
        if left in (grid.FREE, grid.TARGET):
            return grid.TURN_LEFT
        if front in (grid.FREE, grid.TARGET):
            return grid.FORWARD
        return grid.TURN_RIGHT

    def observe(self, reward: int, done: bool) -> None:
        pass


class MapMemoryAgent:
    """Reference with a private odometry map; unknown cells stay unknown and are passable.

    A bump invalidates the current plan, which is rebuilt from the updated map in the query
    phase, so the agent never repeats a step the map now knows is blocked.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._pos: grid.Cell = (0, 0)
        self._heading = self._bumped = 0
        self._walls: set[grid.Cell] = set()
        self._free: set[grid.Cell] = set()
        self._target: grid.Cell | None = None
        self._plan: list[int] = []

    def _sync(self, observation: tuple[int, ...]) -> None:
        last, bumped = observation[grid.LAST_ACTION], observation[grid.BUMPED]
        if last == grid.TURN_LEFT:
            self._heading = (self._heading + 3) % 4
        elif last == grid.TURN_RIGHT:
            self._heading = (self._heading + 1) % 4
        elif last == grid.FORWARD and not bumped:
            dr, dc = grid.DIRECTIONS[self._heading]
            self._pos = (self._pos[0] + dr, self._pos[1] + dc)

    def _record(self, observation: tuple[int, ...]) -> None:
        dr, dc = grid.DIRECTIONS[self._heading]
        rr, rc = grid.DIRECTIONS[(self._heading + 1) % 4]
        for index, (forward, right) in enumerate(grid.VIEW_LAYOUT):
            code = observation[index]
            if code == grid.UNKNOWN:
                continue
            cell = (self._pos[0] + forward * dr + right * rr, self._pos[1] + forward * dc + right * rc)
            if code == grid.WALL:
                self._walls.add(cell)
                self._free.discard(cell)
            else:
                self._free.add(cell)
                self._walls.discard(cell)
                if code == grid.TARGET:
                    self._target = cell

    def _plan_to_target(self) -> list[int]:
        if self._target is None or self._pos == self._target:
            return []
        cells = self._walls | {self._pos, self._target}
        row0, col0 = min(c[0] for c in cells), min(c[1] for c in cells)
        size = max(max(c[0] for c in cells) - row0, max(c[1] for c in cells) - col0) + 1
        shift = lambda cell: (cell[0] - row0, cell[1] - col0)
        walls = frozenset(shift(cell) for cell in self._walls)
        return grid.plan(walls, size, shift(self._pos), self._heading, shift(self._target)) or []

    def act(self, observation: tuple[int, ...]) -> int:
        self._sync(observation)
        self._record(observation)
        if observation[grid.BUMPED]:
            self._plan = []
        if observation[grid.QUERY] and not self._plan:
            self._plan = self._plan_to_target()
        return self._plan.pop(0) if self._plan else grid.FORWARD

    def observe(self, reward: int, done: bool) -> None:
        pass
