"""Skill-acquisition world (S0/S1): items are bit vectors, operations follow hidden rules.

Operation ``op`` flips bit ``target`` of an item when its bit ``condition`` equals ``value``
and otherwise changes nothing. Each bit is the target of exactly one operation, so flips can
undo each other and chains arise; the general agents are not told this. The world and the items
derive from ``(split, index)``; agents see items and the results of operations, never the rules.
A family-aware reference (``HistoryAgent``) is allowed to assume the one-target-per-bit structure; the
S2 variant (``detour_world``) targets one bit twice and one bit never, so that holds only for ``world``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from lab.env import SPLITS, derive_seed

BITS = 8
OPS = 8
Item = tuple[int, ...]


@dataclass(frozen=True)
class Rule:
    condition: int
    value: int
    target: int

    def apply(self, item: Item) -> Item:
        if item[self.condition] != self.value:
            return item
        return item[: self.target] + (1 - item[self.target],) + item[self.target + 1:]


@dataclass(frozen=True)
class World:
    rules: tuple[Rule, ...]

    def apply(self, item: Item, op: int) -> Item:
        return self.rules[op].apply(item)


def world(split: str, index: int) -> World:
    """The hidden rules of world ``index`` of ``split``."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if index < 0:
        raise ValueError("world index must be non-negative")
    rng = random.Random(derive_seed("skill-world", split, index))
    targets = rng.sample(range(BITS), OPS)
    return World(tuple(
        Rule(rng.choice([bit for bit in range(BITS) if bit != target]), rng.randrange(2), target)
        for target in targets))


def items() -> tuple[Item, ...]:
    """All ``2 ** BITS`` items in a fixed order."""
    return tuple(tuple((code >> bit) & 1 for bit in range(BITS)) for code in range(1 << BITS))


def practice_items(split: str, index: int) -> frozenset[Item]:
    """The half of all items available in the practice phase; test tasks start outside it."""
    rng = random.Random(derive_seed("skill-practice", split, index))
    return frozenset(rng.sample(items(), 1 << (BITS - 1)))


DETOUR_DEPTHS = (4, 5, 6, 7, 8)


def detour_roles(split: str, index: int, depth: int
                 ) -> tuple[int, tuple[int, ...], int, tuple[int, ...]]:
    """Detour world roles: the detour/start bit, the chain bits, a fixed bit and the free bits."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")
    if not isinstance(depth, int) or depth not in DETOUR_DEPTHS:
        raise ValueError("detour depth must be one of 4, 5, 6, 7, 8")
    rng = random.Random(derive_seed("skill-detour", split, index, depth))
    chosen = rng.sample(range(BITS), depth - 1)
    rest = tuple(bit for bit in range(BITS) if bit not in chosen)
    return chosen[0], tuple(chosen[1:]), rest[0], rest[1:]


def detour_ops(split: str, index: int, depth: int) -> tuple[int, ...]:
    """Operation indices of the forced chain, in order; the index order is not the chain order."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")
    if not isinstance(depth, int) or depth not in DETOUR_DEPTHS:
        raise ValueError("detour depth must be one of 4, 5, 6, 7, 8")
    rng = random.Random(derive_seed("skill-detour-ops", split, index, depth))
    return tuple(rng.sample(range(OPS), depth))


def detour_world(split: str, index: int, depth: int = 4) -> World:
    """S2 variant whose unique forced chain leaves the goal and returns to it.

    The chain flips the detour bit while the first chain bit is 0, walks the chain and restores the
    detour bit once the last chain bit is 1; unused operations never fire and the seeded operation
    permutation hides the chain order. The old ``world`` is unchanged.
    """
    detour, chain, fixed, free = detour_roles(split, index, depth)
    ops = detour_ops(split, index, depth)
    unused = tuple(op for op in range(OPS) if op not in ops)
    rules = {op: Rule(fixed, 1, bit) for op, bit in zip(unused, free)}
    rules[ops[0]] = Rule(chain[0], 0, detour)
    rules[ops[1]] = Rule(detour, 1, chain[0])
    for position in range(2, depth - 1):
        rules[ops[position]] = Rule(chain[position - 2], 1, chain[position - 1])
    rules[ops[-1]] = Rule(chain[-1], 1, detour)
    return World(tuple(rules[op] for op in range(OPS)))


def composition_roles(split: str, index: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Two depth-4 detour gadgets on disjoint bit sets; each is ``(detour, chain, chain, spare)``.

    The spare bit is never targeted or read, so a gadget changes only its own three active bits.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")
    bits = random.Random(derive_seed("skill-composition", split, index)).sample(range(BITS), BITS)
    return tuple(bits[:4]), tuple(bits[4:])


def composition_ops(split: str, index: int) -> tuple[int, ...]:
    """Operation indices of both gadgets: the first four for gadget 0, the last four for gadget 1."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")
    rng = random.Random(derive_seed("skill-composition-ops", split, index))
    return tuple(rng.sample(range(OPS), OPS))


def composition_world(split: str, index: int) -> World:
    """S3 variant with two independent depth-4 detour gadgets on disjoint bits.

    Each gadget's unique shortest path flips its detour bit away from the goal and restores it at
    the end. The gadgets share no bit, so changing one never changes the other; a task that needs
    both is solved only by interleaving the two forced chains.
    """
    roles, ops = composition_roles(split, index), composition_ops(split, index)
    rules = {}
    for gadget, bits in enumerate(roles):
        detour, first, second = bits[:3]
        head, step, walk, restore = ops[4 * gadget:4 * gadget + 4]
        rules[head] = Rule(first, 0, detour)
        rules[step] = Rule(detour, 1, first)
        rules[walk] = Rule(first, 1, second)
        rules[restore] = Rule(second, 1, detour)
    return World(tuple(rules[op] for op in range(OPS)))
