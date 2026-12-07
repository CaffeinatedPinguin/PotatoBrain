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

    ``decisions`` limits the hidden tick to ``first..first+decisions-1``; ``None`` runs to
    the end. ``first`` only shifts that window; symbols and observations never change.
    """

    delay: int
    k: int = 4
    decisions: int | None = None
    first: int = 0

    def __post_init__(self) -> None:
        if self.delay < 0:
            raise ValueError("delay must be non-negative")
        if self.k < 1:
            raise ValueError("k must be positive")
        if not 0 <= self.first <= self.delay:
            raise ValueError("first must be in 0..delay")
        if self.decisions is not None and (
            self.decisions < 1 or self.first + self.decisions > self.delay + 1
        ):
            raise ValueError("decisions must be positive and first+decisions at most delay+1")

    def episode(self, split: str, index: int, tau: int | None = None) -> Episode:
        """Episode ``(split, index)``; ``tau`` is only needed by leak tests."""
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        if index < 0:
            raise ValueError("episode index must be non-negative")
        stop = self.first + self.decisions if self.decisions is not None else self.delay + 1
        window = range(self.first, stop)
        if tau is not None and tau not in window:
            raise ValueError("tau outside the credited window")
        seed = derive_seed("e2b", split, index)
        if tau is None:
            tau = window.start + random.Random(derive_seed(seed, "tau")).randrange(len(window))
        symbol_stream = random.Random(derive_seed(seed, "symbols"))
        symbols = tuple(symbol_stream.randrange(self.k) for _ in range(self.delay + 1))
        return Episode(split, index, self.delay, self.k, symbols, tau, seed)
