"""S0 tasks: verified depths, dependency chains and practice for the skill world."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

from lab.env import SPLITS, derive_seed
from lab.skill import BITS, OPS, Item, World, items, practice_items, world


@dataclass(frozen=True)
class Task:
    start: Item
    goal: Item
    depth: int


def _check(split: str, index: int) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def shortest_path(env: World, start: Item, goal: Item) -> list[int] | None:
    """One shortest operation list (lowest operation first), ``[]`` when start == goal."""
    if start == goal:
        return []
    paths, queue = {start: []}, deque([start])
    while queue:
        node = queue.popleft()
        for op in range(OPS):
            nxt = env.apply(node, op)
            if nxt not in paths:
                paths[nxt] = paths[node] + [op]
                if nxt == goal:
                    return paths[nxt]
                queue.append(nxt)
    return None


def _depths(env: World, start: Item) -> dict[Item, int]:
    seen, queue = {start: 0}, deque([start])
    while queue:
        node = queue.popleft()
        for op in range(OPS):
            nxt = env.apply(node, op)
            if nxt not in seen:
                seen[nxt] = seen[node] + 1
                queue.append(nxt)
    return seen


def tasks(split: str, index: int, depth: int, count: int) -> list[Task]:
    """Up to ``count`` deterministic tasks of exactly ``depth``; ``[]`` when there are none.

    Goals are taken round-robin over the shuffled starts, so more tasks do not mean one start.
    ``count`` is not part of the seed, so a smaller list is a prefix of the larger list.
    """
    _check(split, index)
    if depth < 1 or count < 0:
        raise ValueError("depth must be positive and count non-negative")
    env, practice_set = world(split, index), practice_items(split, index)
    starts = [item for item in items() if item not in practice_set]
    rng = random.Random(derive_seed("skill-tasks", split, index, depth))
    rng.shuffle(starts)
    goals_by_start = []
    for start in starts:
        goals = [item for item, gap in _depths(env, start).items() if gap == depth]
        rng.shuffle(goals)
        goals_by_start.append((start, goals))
    found: list[Task] = []
    round_index = 0
    while len(found) < count:
        added = False
        for start, goals in goals_by_start:
            if round_index < len(goals):
                found.append(Task(start, goals[round_index], depth))
                added = True
                if len(found) >= count:
                    return found
        if not added:
            break
        round_index += 1
    return found


def practice(split: str, index: int, count: int) -> list[tuple[Item, int]]:
    """Up to ``count`` distinct deterministic ``(item, operation)`` practice pairs.

    The order is one seeded permutation of all pairs with ``count`` as a prefix, so a smaller
    practice set is contained in a larger one. Each block of ``OPS`` pairs uses distinct items
    and all operations, so a small ``count`` still covers the operations evenly.
    """
    _check(split, index)
    if count < 0:
        raise ValueError("count must be a non-negative integer")
    pool = sorted(practice_items(split, index))
    rng = random.Random(derive_seed("skill-practice-pairs", split, index))
    rng.shuffle(pool)
    ops = list(range(OPS))
    rng.shuffle(ops)
    ordered: list[tuple[Item, int]] = []
    for shift in range(OPS):
        ordered.extend((item, ops[(position + shift) % OPS])
                       for position, item in enumerate(pool))
    return ordered[:count]


def _distances(env: World, start: Item, goal: Item) -> tuple[dict[Item, int], dict[Item, int]] | None:
    """Forward and backward BFS distances, or None when ``goal`` is unreachable."""
    forward = _depths(env, start)
    if goal not in forward:
        return None
    predecessors: dict[Item, list[Item]] = {}
    for node in items():
        for op in range(OPS):
            predecessors.setdefault(env.apply(node, op), []).append(node)
    backward, queue = {goal: 0}, deque([goal])
    while queue:
        node = queue.popleft()
        for previous in predecessors.get(node, []):
            if previous not in backward:
                backward[previous] = backward[node] + 1
                queue.append(previous)
    return forward, backward


def shortest_paths(env: World, start: Item, goal: Item) -> list[list[int]]:
    """Every shortest operation list, ``[[]]`` when ``start == goal``, ``[]`` when unreachable.

    Enumerates paths, so it is meant for small examples and tests; ``chain_bounds`` does not use it.
    """
    if start == goal:
        return [[]]
    distances = _distances(env, start, goal)
    if distances is None:
        return []
    forward, backward = distances
    depth = forward[goal]
    found: list[list[int]] = []

    def walk(node: Item, path: list[int]) -> None:
        if node == goal:
            found.append(list(path))
            return
        for op in range(OPS):
            nxt = env.apply(node, op)
            if forward.get(nxt) == len(path) + 1 and backward.get(nxt) == depth - len(path) - 1:
                path.append(op)
                walk(nxt, path)
                path.pop()

    walk(start, [])
    return found


def chain_bounds(env: World, start: Item, goal: Item) -> tuple[int, int] | None:
    """Minimum and maximum ``chain_length`` over every shortest path, or None when unreachable.

    The bounds are computed by dynamic programming over the shortest-path DAG instead of
    enumerating every path: a state is ``(item, last-chain-depth per bit)`` and each state returns
    the min/max chain of its completions. States merge whenever different orders reach the same
    item and the same "which bit was last changed" chain values.
    """
    if start == goal:
        return (0, 0)
    distances = _distances(env, start, goal)
    if distances is None:
        return None
    forward, backward = distances
    depth = forward[goal]
    memo: dict[tuple[Item, tuple[int, ...]], tuple[int, int]] = {}

    def bounds(node: Item, changed: tuple[int, ...]) -> tuple[int, int]:
        key = (node, changed)
        if key in memo:
            return memo[key]
        if node == goal:
            memo[key] = (0, 0)
            return memo[key]
        low, high = depth + 1, 0
        for op in range(OPS):
            nxt = env.apply(node, op)
            if forward.get(nxt) != forward[node] + 1:
                continue
            if backward.get(nxt) != depth - forward[node] - 1:
                continue
            rule = env.rules[op]
            if node[rule.condition] == rule.value:
                current = changed[rule.condition] + 1 if changed[rule.condition] else 1
                updated = changed[:rule.target] + (current,) + changed[rule.target + 1:]
            else:
                current, updated = 0, changed
            child_low, child_high = bounds(nxt, updated)
            low = min(low, max(current, child_low))
            high = max(high, max(current, child_high))
        memo[key] = (low, high)
        return memo[key]

    return bounds(start, (0,) * BITS)


def chain_length(env: World, start: Item, path: list[int]) -> int:
    """Longest dependency chain: a step depends on the last step that changed its condition bit."""
    item, changed, depths, longest = start, {}, [], 0
    for op in path:
        rule, current = env.rules[op], 0
        if item[rule.condition] == rule.value:
            parent = changed.get(rule.condition)
            current = depths[parent] + 1 if parent is not None else 1
            changed[rule.target] = len(depths)
        depths.append(current)
        longest = max(longest, current)
        item = rule.apply(item)
    return longest
