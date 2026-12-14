"""S5 dependency world: two goals share one resource, so completing one first costs steps.

Both goal steps read the resource (1); the seeded consumer's step enables a spend that flips the
resource to 0 and blocks the other step until a charge flips it back. The control reads an always-1
sensor, so the resource is not shared and both orders cost the same. Practice excludes the start's
read signature (the S3 flaw); rules keep the S0 one-condition form.
"""

from __future__ import annotations

import random
from collections import deque, namedtuple

from lab.env import SPLITS, derive_seed
from lab.skill import BITS, OPS, Rule, World, items
from lab.skill_tasks import Task, practice, shortest_paths

DEPENDENCY_DEPTH = 3  # two goal steps and one resource toggle
PRACTICE_PAIRS = (1 << (BITS - 1)) * OPS  # the prefix-stable pool of ``practice``
Roles = namedtuple("Roles", "resource goals sensor inert spare consumer")


def _check(split, index):
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def dependency_roles(split, index):
    """Seeded roles; ``consumer`` is the goal whose step enables spending the resource."""
    _check(split, index)
    bits = random.Random(derive_seed("skill-dependency", split, index)).sample(range(BITS), BITS)
    consumer = random.Random(derive_seed("skill-dependency-side", split, index)).randrange(2)
    return Roles(bits[0], (bits[1], bits[2]), bits[3], bits[4], tuple(bits[5:]), consumer)


def dependency_ops(split, index):
    """Two goal steps, the spend, the charge, then four unused operations."""
    _check(split, index)
    return tuple(random.Random(derive_seed("skill-dependency-ops", split, index))
                 .sample(range(OPS), OPS))


def dependency_world(split, index, control=False):
    """The S5 world; ``control`` replaces the resource read with an always-1 sensor."""
    roles, ops = dependency_roles(split, index), dependency_ops(split, index)
    source = roles.sensor if control else roles.resource
    spend = roles.sensor if control else roles.goals[roles.consumer]
    rules = {ops[0]: Rule(source, 1, roles.goals[0]),
             ops[1]: Rule(source, 1, roles.goals[1]),
             ops[2]: Rule(spend, 1, roles.resource),
             ops[3]: Rule(roles.resource, 0, roles.resource)}
    for position in range(4):
        rules[ops[4 + position]] = Rule(roles.inert, 1, roles.spare[position % 3])
    return World(tuple(rules[op] for op in range(OPS)))


def dependency_read_bits(split, index, control=False):
    """Bits a rule condition reads; a practice item must differ from the start in one."""
    roles = dependency_roles(split, index)
    return ({roles.sensor, roles.resource, roles.inert} if control else
            {roles.resource, roles.goals[roles.consumer], roles.inert})


def dependency_practice(split, index, count, control=False):
    """Up to ``count`` random pairs; no item repeats the start's read-bit signature."""
    _check(split, index)
    if count < 0:
        raise ValueError("count must be a non-negative integer")
    roles, read = dependency_roles(split, index), dependency_read_bits(split, index, control)
    start = [0] * BITS
    start[roles.resource] = start[roles.sensor] = 1
    allowed = {item for item in items() if any(item[bit] != start[bit] for bit in read)}
    return [pair for pair in practice(split, index, PRACTICE_PAIRS)
            if pair[0] in allowed][:count]


def consumer_first_depth(env, start, goal, consumer_step, spend_op, other_step):
    """Shortest path applying the consumer step and then the spend before the other step."""
    seen = {(start, False, False)}
    queue = deque([(start, False, False, 0)])
    while queue:
        item, stepped, spent, depth = queue.popleft()
        for op in range(OPS):
            if op == other_step and not spent:
                continue
            nxt = env.apply(item, op)
            state = (nxt, stepped or op == consumer_step,
                     spent or (stepped and op == spend_op))
            if nxt == goal:
                return depth + 1
            if state not in seen:
                seen.add(state)
                queue.append((*state, depth + 1))
    return None


def dependency_tasks(split, index, depth, count, control=False):
    """Up to ``count`` verified depth-3 tasks; the control keeps the starts and goals.

    Every shortest path sets both goals and only then spends; the consumer-first order costs two
    extra steps and its prefix is not the goal. The control reaches the goal in either order in
    the same depth. ``count`` is not part of the seed, so smaller lists are prefixes.
    """
    _check(split, index)
    if depth != DEPENDENCY_DEPTH:
        raise ValueError(f"dependency depth must be {DEPENDENCY_DEPTH}")
    if count < 0:
        raise ValueError("count must be a non-negative integer")
    if count == 0:
        return []
    env, roles, ops = (dependency_world(split, index, control), dependency_roles(split, index),
                       dependency_ops(split, index))
    consumer_step, other_step = ops[roles.consumer], ops[1 - roles.consumer]
    starts = []
    for spare in ((a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)):
        item = [0] * BITS
        item[roles.resource] = item[roles.sensor] = 1
        for bit, value in zip(roles.spare, spare):
            item[bit] = value
        starts.append(tuple(item))
    random.Random(derive_seed("skill-dependency-tasks", split, index, int(control))).shuffle(starts)
    found = []
    for start in starts:
        goal = list(start)
        goal[roles.goals[0]] = goal[roles.goals[1]] = 1
        goal[roles.resource] = 0
        goal = tuple(goal)
        paths = shortest_paths(env, start, goal)
        order = consumer_first_depth(env, start, goal, consumer_step, ops[2], other_step)
        if not paths or any(len(path) != DEPENDENCY_DEPTH for path in paths):
            continue
        if order is None or (control and order != DEPENDENCY_DEPTH):
            continue
        if not control and order <= DEPENDENCY_DEPTH:
            continue
        found.append(Task(start, goal, DEPENDENCY_DEPTH))
        if len(found) >= count:
            break
    return found
