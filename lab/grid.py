"""Shared grid core: perfect mazes, movement and BFS planning for E3a and E3b."""

from __future__ import annotations

import random
from collections import deque

FORWARD, TURN_LEFT, TURN_RIGHT = 0, 1, 2
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # N, E, S, W
Cell = tuple[int, int]
Walls = frozenset[Cell]

# Shared E3a observation layout: (forward, right) offsets of the 17-cell vision cone.
VIEW_LAYOUT: tuple[tuple[int, int], ...] = (
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
    (2, -2), (2, -1), (2, 0), (2, 1), (2, 2),
    (3, -3), (3, -2), (3, -1), (3, 0), (3, 1), (3, 2), (3, 3),
)
VIEW_SIZE = len(VIEW_LAYOUT)
VIEW_INDEX = {offset: index for index, offset in enumerate(VIEW_LAYOUT)}
QUERY, LAST_ACTION, BUMPED = VIEW_SIZE, VIEW_SIZE + 1, VIEW_SIZE + 2
UNKNOWN, FREE, WALL, TARGET = 0, 1, 2, 3


def maze(size: int, rng: random.Random) -> Walls:
    """Carve a perfect maze with an iterative randomized depth-first search."""
    if not isinstance(size, int) or size < 5 or size % 2 == 0:
        raise ValueError("size must be an odd integer of at least 5")
    walls = {(row, col) for row in range(size) for col in range(size)}
    rooms = [(row, col) for row in range(0, size, 2) for col in range(0, size, 2)]
    walls.difference_update(rooms)
    room_set = set(rooms)
    seen = {rooms[rng.randrange(len(rooms))]}
    stack = list(seen)
    while stack:
        row, col = stack[-1]
        choices = [
            (row + dr, col + dc)
            for dr, dc in ((2, 0), (0, 2), (-2, 0), (0, -2))
            if (row + dr, col + dc) in room_set - seen
        ]
        if not choices:
            stack.pop()
            continue
        nrow, ncol = choices[rng.randrange(len(choices))]
        walls.discard(((row + nrow) // 2, (col + ncol) // 2))
        seen.add((nrow, ncol))
        stack.append((nrow, ncol))
    return frozenset(walls)


def move(walls: Walls, size: int, pos: Cell, heading: int, action: int) -> tuple[Cell, int, bool]:
    """Apply one action; a forward step into a wall keeps the position and reports a bump."""
    if action not in (FORWARD, TURN_LEFT, TURN_RIGHT):
        raise ValueError(f"unknown action: {action}")
    if not 0 <= heading < 4:
        raise ValueError(f"heading outside 0..3: {heading}")
    row, col = pos
    if action != FORWARD:
        return (row, col), (heading + (3 if action == TURN_LEFT else 1)) % 4, False
    dr, dc = DIRECTIONS[heading]
    nxt = (row + dr, col + dc)
    if 0 <= nxt[0] < size and 0 <= nxt[1] < size and nxt not in walls:
        return nxt, heading, False
    return (row, col), heading, True


def plan(walls: Walls, size: int, pos: Cell, heading: int, target: Cell) -> list[int] | None:
    """Shortest actions to ``target``; ``[]`` when there, ``None`` when unreachable."""
    if pos == target:
        return []
    start = (pos, heading)
    came: dict[tuple[Cell, int], tuple[tuple[Cell, int] | None, int]] = {start: (None, 0)}
    queue, goal = deque([start]), None
    while queue and goal is None:
        state = queue.popleft()
        for action in (FORWARD, TURN_LEFT, TURN_RIGHT):
            nxt, nxt_heading, bumped = move(walls, size, *state, action)
            nxt_state = (nxt, nxt_heading)
            if bumped or nxt_state in came:
                continue
            came[nxt_state] = (state, action)
            if nxt == target:
                goal = nxt_state
                break
            queue.append(nxt_state)
    if goal is None:
        return None
    actions: list[int] = []
    while came[goal][0] is not None:
        actions.append(came[goal][1])
        goal = came[goal][0]
    actions.reverse()
    return actions
