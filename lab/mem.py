"""Deterministic key-value memory task (G-1): pairs, overwrites, delay and a jittered start."""

from __future__ import annotations

import random
from dataclasses import dataclass

from lab.env import SPLITS, derive_seed


def _one_hot(symbol: int, size: int) -> tuple[int, ...]:
    return tuple(int(index == symbol) for index in range(size))


@dataclass(frozen=True)
class MemoryEpisode:
    keys: int
    values: int
    sequence: tuple[tuple[int, int, int], ...]
    query_key: int
    answer: int
    rewritten: bool

    @property
    def length(self) -> int: return len(self.sequence) + 1

    def observation(self, tick: int) -> tuple[int, ...]:
        if not 0 <= tick < self.length:
            raise IndexError(f"tick {tick} outside episode of length {self.length}")
        if tick == self.length - 1:
            return _one_hot(self.query_key, self.keys) + (0,) * self.values + (0, 1)
        key, value, is_pair = self.sequence[tick]
        return _one_hot(key, self.keys) + _one_hot(value, self.values) + (is_pair, 0)

    def is_query(self, tick: int) -> bool: return tick == self.length - 1

    def reward(self, tick: int, action: int) -> int: return int(self.is_query(tick) and action == self.answer)

    def observations(self) -> tuple[tuple[int, ...], ...]:
        return tuple(self.observation(tick) for tick in range(self.length))


@dataclass(frozen=True)
class MemoryTask:
    pairs: int
    delay: int
    overwrites: int = 0
    keys: int = 32
    values: int = 4
    jitter: int = 8
    spread: int = 8

    def __post_init__(self) -> None:
        if not 1 <= self.pairs <= self.keys or min(self.keys, self.values) < 1:
            raise ValueError("need 1 <= pairs <= keys and positive keys/values")
        if min(self.delay, self.overwrites, self.jitter, self.spread) < 0:
            raise ValueError("delay, overwrites, jitter and spread must be non-negative")
        if self.overwrites and self.values < 2:
            raise ValueError("overwrites need at least two values")

    def episode(self, split: str, index: int) -> MemoryEpisode:
        """Episode ``(split, index)``; separate streams seed prefix, keys, values, noise, query, spread."""
        if split not in SPLITS or index < 0:
            raise ValueError(f"bad split {split!r} or index {index}")
        seed = derive_seed("memory_task", split, index)
        streams = {
            name: random.Random(derive_seed(seed, name))
            for name in ("prefix", "keys", "values", "distractors", "query", "spread")
        }
        noise = streams["distractors"]

        def distractor() -> tuple[int, int, int]:
            return noise.randrange(self.keys), noise.randrange(self.values), 0

        prefix = streams["prefix"].randint(0, self.jitter)
        chosen = streams["keys"].sample(range(self.keys), self.pairs)
        store: dict[int, int] = {}
        sequence = [distractor() for _ in range(prefix)]
        for key in chosen:
            store[key] = streams["values"].randrange(self.values)
            sequence.append((key, store[key], 1))
        overwritten: list[int] = []
        for _ in range(self.overwrites):
            key = chosen[streams["keys"].randrange(self.pairs)]
            value = streams["values"].randrange(self.values - 1)
            value = (value + 1) if value >= store[key] else value
            store[key] = value
            overwritten.append(key)
            sequence.append((key, value, 1))
        extra = streams["spread"].randint(0, self.spread)
        sequence.extend(distractor() for _ in range(self.delay + extra))
        # The query key is uniform over every shown key, never only over the overwritten ones:
        # otherwise a single overwrite would make the freshest pair the answer (a recency shortcut).
        query_key = chosen[streams["query"].randrange(self.pairs)]
        rewritten = query_key in set(overwritten)
        return MemoryEpisode(
            self.keys, self.values, tuple(sequence), query_key, store[query_key], rewritten
        )
