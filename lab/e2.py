"""Deterministic credit-assignment environment (E2): symbol visible, first action credited."""

from __future__ import annotations

import random
from dataclasses import dataclass

from lab.env import SPLITS, derive_seed

@dataclass(frozen=True)
class Episode:
    split: str
    index: int
    delay: int
    k: int
    symbol: int
    seed: int

    @property
    def length(self) -> int:
        return self.delay + 1

    def observation(self, tick: int) -> tuple[int, ...]:
        """One-hot symbol, ``is_first`` and a reserved zero (six numbers)."""
        if not 0 <= tick < self.length:
            raise IndexError(f"tick {tick} outside episode of length {self.length}")
        return tuple(1 if value == self.symbol else 0 for value in range(self.k)) + (int(tick == 0), 0)

    def reward(self, tick: int, first_action: int) -> int:
        """1 only on the last tick, when the first action names the symbol."""
        return int(tick == self.delay and first_action == self.symbol)


@dataclass(frozen=True)
class E2:
    """E2 environment: a symbol visible throughout, one credited first action."""

    delay: int
    k: int = 4

    def __post_init__(self) -> None:
        if self.delay < 0:
            raise ValueError("delay must be non-negative")
        if self.k < 1:
            raise ValueError("k must be positive")

    def episode(self, split: str, index: int, symbol: int | None = None) -> Episode:
        """Episode ``(split, index)``; ``symbol`` is only needed by leak tests."""
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        if index < 0:
            raise ValueError("episode index must be non-negative")
        if symbol is not None and not 0 <= symbol < self.k:
            raise ValueError("symbol outside the symbol range")
        seed = derive_seed("e2", split, index)
        if symbol is None:
            symbol = random.Random(derive_seed(seed, "symbol")).randrange(self.k)
        return Episode(split, index, self.delay, self.k, symbol, seed)

