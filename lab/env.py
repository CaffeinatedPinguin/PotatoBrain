"""Deterministic cue-recall environment (E1).

An episode is a cue tick, ``delay`` distractor ticks and one query tick.  The episode seed is
derived from the split name and index with SHA-256, so it is stable across processes for the
recorded Python version; the stdlib ``random`` stream itself is not guaranteed across versions.
The cue and the distractors draw from two separate seeded streams.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

SPLITS = ("train", "val", "test")


def derive_seed(*parts: object) -> int:
    """Derive a stable 64-bit seed from stringified parts, never from ``hash()``."""
    material = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def episode_seed(split: str, index: int) -> int:
    """Seed of episode ``index`` of ``split``; independent of delay and of Python hashing."""
    if index < 0:
        raise ValueError("episode index must be non-negative")
    return derive_seed("cue_recall", split, index)


def _one_hot(symbol: int, k: int) -> tuple[int, ...]:
    return tuple(1 if value == symbol else 0 for value in range(k))


@dataclass(frozen=True)
class Episode:
    """Immutable episode contents; the runner never hands it to an agent."""

    split: str
    index: int
    delay: int
    k: int
    cue: int
    distractors: tuple[int, ...]
    seed: int

    @property
    def length(self) -> int:
        return self.delay + 2

    def observation(self, tick: int) -> tuple[int, ...]:
        """Observation at ``tick``: ``k`` one-hot values, ``is_cue``, ``is_query``."""
        if tick < 0 or tick >= self.length:
            raise IndexError(f"tick {tick} outside episode of length {self.length}")
        if tick == 0:
            return _one_hot(self.cue, self.k) + (1, 0)
        if tick <= self.delay:
            return _one_hot(self.distractors[tick - 1], self.k) + (0, 0)
        return (0,) * self.k + (0, 1)

    def is_query(self, tick: int) -> bool:
        return tick == self.delay + 1

    def reward(self, tick: int, action: int) -> int:
        """Only the query action counts; 1 when it names the cue."""
        return int(self.is_query(tick) and action == self.cue)

    def observations(self) -> tuple[tuple[int, ...], ...]:
        return tuple(self.observation(tick) for tick in range(self.length))


@dataclass(frozen=True)
class CueRecall:
    """E1 environment: a cue, ``delay`` distractors, then a query."""

    delay: int
    k: int = 4

    def __post_init__(self) -> None:
        if self.delay < 0:
            raise ValueError("delay must be non-negative")
        if self.k < 1:
            raise ValueError("k must be positive")

    def episode(self, split: str, index: int, cue: int | None = None) -> Episode:
        """Build the episode for ``(split, index)``.

        ``cue`` is only needed by leak tests: overriding it must change the cue tick and nothing else.
        """
        if cue is not None and not 0 <= cue < self.k:
            raise ValueError("cue outside the symbol range")
        seed = episode_seed(split, index)
        if cue is None:
            cue = random.Random(derive_seed(seed, "cue")).randrange(self.k)
        distractor_stream = random.Random(derive_seed(seed, "distractor"))
        distractors = tuple(distractor_stream.randrange(self.k) for _ in range(self.delay))
        return Episode(split, index, self.delay, self.k, cue, distractors, seed)


# The task names the environment ``cue_recall(delay, k=4)``.
cue_recall = CueRecall
