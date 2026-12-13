"""S0 tasks: verified depths, dependency chains and practice for the skill world."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

from lab.env import SPLITS, derive_seed
from lab.skill import OPS, Item, World, items, practice_items, world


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
    """One shortest operation list (lowest operation first), or None."""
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
    """Up to ``count`` deterministic tasks of exactly ``depth``; ``[]`` when there are none."""
    _check(split, index)
    if depth < 1 or count < 0:
        raise ValueError("depth must be positive and count non-negative")
    env, practice_set = world(split, index), practice_items(split, index)
    starts = [item for item in items() if item not in practice_set]
    rng = random.Random(derive_seed("skill-tasks", split, index, depth, count))
    rng.shuffle(starts)
    found: list[Task] = []
    for start in starts:
        goals = [item for item, gap in _depths(env, start).items() if gap == depth]
        rng.shuffle(goals)
        found += [Task(start, goal, depth) for goal in goals]
        if len(found) >= count:
            return found[:count]
    return found


def practice(split: str, index: int, count: int) -> list[tuple[Item, int]]:
    """Up to ``count`` distinct deterministic ``(item, operation)`` practice pairs."""
    _check(split, index)
    if count < 0:
        raise ValueError("count must be a non-negative integer")
    pool = sorted(practice_items(split, index))
    rng = random.Random(derive_seed("skill-practice-pairs", split, index, count))
    chosen = rng.sample(range(len(pool) * OPS), min(count, len(pool) * OPS))
    return [(pool[k // OPS], k % OPS) for k in chosen]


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
