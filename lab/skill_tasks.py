"""S0 tasks: verified depths, dependency chains and practice for the skill world."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

from lab.env import SPLITS, derive_seed
from lab.skill import (BITS, OPS, Item, World, composition_roles, composition_world, detour_ops,
                       detour_roles, detour_world, items, practice_items, world)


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


def tasks(split: str, index: int, depth: int, count: int, env: World | None = None) -> list[Task]:
    """Up to ``count`` deterministic tasks of exactly ``depth``; ``[]`` when there are none.

    Goals are taken round-robin over the shuffled starts, so more tasks do not mean one start.
    ``count`` is not part of the seed, so a smaller list is a prefix of the larger list. ``env``
    overrides the world (an S8 renamed B keeps the same practice starts).
    """
    _check(split, index)
    if depth < 1 or count < 0:
        raise ValueError("depth must be positive and count non-negative")
    practice_set = practice_items(split, index)
    env = world(split, index) if env is None else env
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


def _hamming(left: Item, right: Item) -> int:
    return sum(a != b for a, b in zip(left, right))


def all_shortest_paths_detour(env: World, start: Item, goal: Item) -> bool | None:
    """True when every shortest path has a step that increases the Hamming distance to ``goal``.

    ``False`` for ``start == goal`` and ``None`` when the goal is unreachable. The dynamic program
    walks the shortest-path DAG; a Hamming-increasing edge covers every completion below it.
    """
    if start == goal:
        return False
    distances = _distances(env, start, goal)
    if distances is None:
        return None
    forward, backward = distances
    depth = forward[goal]
    memo: dict[Item, bool] = {}

    def every(node: Item) -> bool:
        if node in memo:
            return memo[node]
        if node == goal:
            memo[node] = False
            return False
        found = True
        for op in range(OPS):
            nxt = env.apply(node, op)
            if (forward.get(nxt) != forward[node] + 1
                    or backward.get(nxt) != depth - forward[node] - 1):
                continue
            if _hamming(nxt, goal) > _hamming(node, goal):
                continue
            if not every(nxt):
                found = False
                break
        memo[node] = found
        return found

    return every(start)


def detour_tasks(split: str, index: int, depth: int, count: int) -> list[Task]:
    """Up to ``count`` detour tasks: every shortest path is a forced chain of ``depth`` with a
    Hamming-increasing step. Only the seeded chain pattern outside practice is tried, and a task is
    kept after the BFS distance, ``chain_bounds`` and ``all_shortest_paths_detour`` agree. ``count``
    is not part of the seed, so a smaller list is a prefix of the larger list.
    """
    _check(split, index)
    if count < 0:
        raise ValueError("count must be a non-negative integer")
    env = detour_world(split, index, depth)
    if count == 0:
        return []
    start_bit, chain, fixed, _ = detour_roles(split, index, depth)
    ops = detour_ops(split, index, depth)
    practice_set = practice_items(split, index)
    pattern = [item for item in items() if item not in practice_set
               and item[start_bit] == 0 and item[fixed] == 0
               and all(item[bit] == 0 for bit in chain)]
    random.Random(derive_seed("skill-detour-tasks", split, index, depth)).shuffle(pattern)
    found: list[Task] = []
    for start in pattern:
        goal = start
        for op in ops:
            goal = env.apply(goal, op)
        if _depths(env, start).get(goal) != depth:
            continue
        if chain_bounds(env, start, goal) != (depth, depth):
            continue
        if all_shortest_paths_detour(env, start, goal) is not True:
            continue
        found.append(Task(start, goal, depth))
        if len(found) >= count:
            break
    return found


COMPOSITION_DEPTHS = (4, 8)  # one forced chain, both forced chains
COMPOSITION_OPEN_DEPTHS = (3, 6)  # the same tasks after the detour step, one or both gadgets
COMPOSITION_GOAL = (0, 1, 1)  # one gadget: detour off, both chain bits set


def _with_config(item: Item, roles, configs) -> Item:
    """Return ``item`` with each gadget's three active bits set to its config."""
    result = list(item)
    for bits, config in zip(roles, configs):
        for bit, value in zip(bits[:3], config):
            result[bit] = value
    return tuple(result)


def _single_starts(roles, spare: Item = (0,) * BITS) -> tuple[Item, Item]:
    """The two starts where one gadget is ready and the other is already at its goal."""
    configs = (((0, 0, 0), COMPOSITION_GOAL), (COMPOSITION_GOAL, (0, 0, 0)))
    return tuple(_with_config(spare, roles, config) for config in configs)


def _spare_items(roles) -> tuple[Item, ...]:
    """The four items with both gadgets ready and the two spare bits free."""
    found = []
    for first in (0, 1):
        for second in (0, 1):
            item = [0] * BITS
            item[roles[0][3]], item[roles[1][3]] = first, second
            found.append(tuple(item))
    return tuple(found)


def composition_practice_items(split: str, index: int) -> frozenset[Item]:
    """Practice items: the usual half plus two single-chain starts, never both gadgets ready."""
    _check(split, index)
    roles = composition_roles(split, index)
    return (practice_items(split, index) | frozenset(_single_starts(roles))
            ) - frozenset(_spare_items(roles))


def composition_practice(split: str, index: int, count: int) -> list[tuple[Item, int]]:
    """Up to ``count`` pairs: single-chain starts first, seeded practice next, never both ready.

    The four states with both gadgets ready are absent, so a two-chain task never appears in
    practice; ``count`` is a prefix, a smaller list is contained in a larger one.
    """
    _check(split, index)
    if count < 0:
        raise ValueError("count must be a non-negative integer")
    roles, allowed = composition_roles(split, index), composition_practice_items(split, index)
    ordered = [(item, op) for item in _single_starts(roles) for op in range(OPS)]
    seen = set(ordered)
    ordered.extend((item, op) for item, op in practice(split, index, (1 << (BITS - 1)) * OPS)
                   if item in allowed and (item, op) not in seen)
    return ordered[:count]


def composition_open_tasks(split: str, index: int, depth: int, count: int) -> list[Task]:
    """Up to ``count`` tasks whose remaining path has no step away from the goal.

    The start is a composition start with the detour operation already applied, so the path left
    is a forced decrease of ``depth`` steps: 3 for one gadget and 6 for both (the composition
    depths 4 and 8 minus one detour step per gadget). This is the control in which a one-step
    selector is not ruled out by construction. Starts are outside composition practice, the BFS
    distance matches ``depth``, and ``all_shortest_paths_detour`` must be False (Hamming equal to
    depth makes every shortest path free of an increasing step); ``count`` is a prefix length.
    """
    _check(split, index)
    if depth not in COMPOSITION_OPEN_DEPTHS:
        raise ValueError("composition open depth must be 3 (one gadget) or 6 (both)")
    if count < 0:
        raise ValueError("count must be a non-negative integer")
    if count == 0:
        return []
    env, roles = composition_world(split, index), composition_roles(split, index)
    practice_set = composition_practice_items(split, index)
    open_gadget = (1, 0, 0)  # detour already taken: detour bit 1, both chain bits 0
    configs = (((open_gadget, COMPOSITION_GOAL), (COMPOSITION_GOAL, open_gadget))
               if depth == 3 else ((open_gadget, open_gadget),))
    candidates = [Task(_with_config(spare, roles, config),
                       _with_config(spare, roles, (COMPOSITION_GOAL, COMPOSITION_GOAL)), depth)
                  for spare in _spare_items(roles) for config in configs]
    random.Random(derive_seed("skill-composition-open", split, index, depth)).shuffle(candidates)
    found = [task for task in candidates
             if task.start not in practice_set
             and _depths(env, task.start).get(task.goal) == depth
             and all_shortest_paths_detour(env, task.start, task.goal) is False]
    return found[:count]


def composition_tasks(split: str, index: int, depth: int, count: int) -> list[Task]:
    """Up to ``count`` verified tasks: depth 4 uses one chain, depth 8 uses both.

    Depth 4 starts with one gadget ready and the other at its goal; depth 8 starts with both
    ready. Starts are outside composition practice; ``count`` is not part of the seed, so a
    smaller list is a prefix of the larger list.
    """
    _check(split, index)
    if depth not in COMPOSITION_DEPTHS:
        raise ValueError("composition depth must be 4 (one chain) or 8 (two chains)")
    if count < 0:
        raise ValueError("count must be a non-negative integer")
    if count == 0:
        return []
    env, roles = composition_world(split, index), composition_roles(split, index)
    practice_set = composition_practice_items(split, index)
    goal = (COMPOSITION_GOAL, COMPOSITION_GOAL)
    candidates = []
    for spare in _spare_items(roles):
        configs = (((0, 0, 0), (0, 0, 0)),) if depth == 8 else (
            ((0, 0, 0), COMPOSITION_GOAL), (COMPOSITION_GOAL, (0, 0, 0)))
        candidates.extend(Task(_with_config(spare, roles, config),
                               _with_config(spare, roles, goal), depth) for config in configs)
    random.Random(derive_seed("skill-composition-tasks", split, index, depth)).shuffle(candidates)
    found = [task for task in candidates
             if task.start not in practice_set and _depths(env, task.start).get(task.goal) == depth]
    return found[:count]
