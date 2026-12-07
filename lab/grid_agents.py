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
