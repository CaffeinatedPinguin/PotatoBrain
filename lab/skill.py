"""Skill-acquisition world (S0/S1): items are bit vectors, operations follow hidden rules.

Operation ``op`` flips bit ``target`` of an item when its bit ``condition`` equals ``value``
and otherwise changes nothing. Each bit is the target of exactly one operation, so flips can
undo each other and chains arise; the general agents are not told this. The world and the items
derive from ``(split, index)``; agents see items and the results of operations, never the rules.
A family-aware reference (``HistoryAgent``) is allowed to assume the one-target-per-bit structure.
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
