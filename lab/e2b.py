"""Deterministic credit-assignment environment (E2b): a hidden significant tick."""

from __future__ import annotations

import random
from dataclasses import dataclass

from lab.env import SPLITS, derive_seed


@dataclass(frozen=True)
class Episode:
    """Immutable episode contents; both the symbols and the credited tick are hidden."""

    split: str
    index: int
    delay: int
    k: int
    symbols: tuple[int, ...]
    tau: int
    seed: int

    @property
    def length(self) -> int:
        return self.delay + 1

    def observation(self, tick: int) -> tuple[int, ...]:
        """One-hot of the tick's symbol and two reserved zeros (six numbers)."""
        if not 0 <= tick < self.length:
            raise IndexError(f"tick {tick} outside episode of length {self.length}")
        symbol = self.symbols[tick]
        return tuple(1 if value == symbol else 0 for value in range(self.k)) + (0, 0)

    def reward(self, tick: int, tau_action: int) -> int:
        """1 only on the last tick, when the action from tick ``tau`` names ``symbols[tau]``."""
        return int(tick == self.delay and tau_action == self.symbols[self.tau])


@dataclass(frozen=True)
class E2b:
    """E2b environment: a fresh symbol every tick, one hidden tick that gets credited.

    ``decisions`` limits the hidden tick to ``0..decisions-1``; symbols never change.
    """

    delay: int
    k: int = 4
    decisions: int | None = None

    def __post_init__(self) -> None:
        if self.delay < 0:
            raise ValueError("delay must be non-negative")
        if self.k < 1:
            raise ValueError("k must be positive")
        if self.decisions is not None and not 1 <= self.decisions <= self.delay + 1:
            raise ValueError("decisions must be in 1..delay+1")

    def episode(self, split: str, index: int, tau: int | None = None) -> Episode:
        """Episode ``(split, index)``; ``tau`` is only needed by leak tests."""
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        if index < 0:
            raise ValueError("episode index must be non-negative")
        if tau is not None and not 0 <= tau <= self.delay:
            raise ValueError("tau outside the episode range")
        seed = derive_seed("e2b", split, index)
        if tau is None:
            range_ = self.decisions if self.decisions is not None else self.delay + 1
            tau = random.Random(derive_seed(seed, "tau")).randrange(range_)
        symbol_stream = random.Random(derive_seed(seed, "symbols"))
        symbols = tuple(symbol_stream.randrange(self.k) for _ in range(self.delay + 1))
        return Episode(split, index, self.delay, self.k, symbols, tau, seed)
