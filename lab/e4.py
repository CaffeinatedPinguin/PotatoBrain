"""E4: a hidden rule changes without a signal and can return.

The observation is constant; rewards are the only clue.  There are ``k`` rules (the correct
action); after tick 0 a seeded stream changes the rule with probability ``change_rate`` to a
different rule, so it can return.  The seed does not depend on ``change_rate``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .env import SPLITS, derive_seed

TICKS = 2500
OBSERVATION = (0,)


@dataclass(frozen=True)
class Episode:
    """Immutable episode contents; the rule sequence is never handed to an agent."""

    split: str
    index: int
    change_rate: float
    k: int
    rules: tuple[int, ...]
    seed: int

    @property
    def length(self) -> int:
        return len(self.rules)

    def observation(self, tick: int) -> tuple[int, ...]:
        """The same constant observation on every tick: no rule or change signal."""
        if not 0 <= tick < self.length:
            raise IndexError(f"tick {tick} outside episode of length {self.length}")
        return OBSERVATION

    def reward(self, tick: int, action: int) -> int:
        """1 on any tick whose action equals the current hidden rule."""
        if not 0 <= tick < self.length:
            raise IndexError(f"tick {tick} outside episode of length {self.length}")
        return int(action == self.rules[tick])


@dataclass(frozen=True)
class E4:
    """Non-stationary rule environment; ``change_rate`` is the chance per tick of change."""

    change_rate: float
    k: int = 8

    def __post_init__(self) -> None:
        if not isinstance(self.k, int) or self.k < 2:
            raise ValueError("k must be an integer of at least 2")
        if (not isinstance(self.change_rate, (int, float))
                or not math.isfinite(self.change_rate) or not 0.0 <= self.change_rate <= 1.0):
            raise ValueError("change_rate must be finite and in [0, 1]")

    def episode(
        self, split: str, index: int, rules: tuple[int, ...] | None = None
    ) -> Episode:
        """Build ``(split, index)``; ``rules`` is only needed by leak tests."""
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        if not isinstance(index, int) or index < 0:
            raise ValueError("episode index must be a non-negative integer")
        seed = derive_seed("e4", split, index)
        if rules is not None:
            if len(rules) != TICKS or any(
                not isinstance(rule, int) or not 0 <= rule < self.k for rule in rules
            ):
                raise ValueError("rules must be TICKS integers in 0..k-1")
            sequence = tuple(rules)
        else:
            rule_stream = random.Random(derive_seed(seed, "rule"))
            change_stream = random.Random(derive_seed(seed, "changes"))
            current = rule_stream.randrange(self.k)
            sequence_list = [current]
            for _ in range(TICKS - 1):
                if change_stream.random() < self.change_rate:
                    step = change_stream.randrange(self.k - 1)
                    current = (current + 1 + step) % self.k
                sequence_list.append(current)
            sequence = tuple(sequence_list)
        return Episode(split, index, self.change_rate, self.k, sequence, seed)
