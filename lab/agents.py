"""Observation-only control agents for E1.

Each agent implements ``reset()``, ``act(observation) -> int`` and ``observe(reward, done)``.  It
sees only the current observation (a tuple), then the reward and the episode-end flag.
"""

from __future__ import annotations

import random
from typing import Any

Observation = tuple[int, ...]


class RandomAgent:
    """Ignores observations and draws uniformly from its own seeded stream."""

    def __init__(self, seed: int = 0, k: int = 4) -> None:
        self.k = k
        self._random = random.Random(seed)

    def reset(self) -> None:
        pass

    def act(self, observation: Observation) -> int:
        return self._random.randrange(self.k)

    def observe(self, reward: int, done: bool) -> None:
        pass


class ReactiveAgent:
    """Uses only the current observation; at the all-zero query it falls back to symbol 0."""

    def reset(self) -> None:
        pass

    def act(self, observation: Observation) -> int:
        symbols = observation[:-2]
        return max(range(len(symbols)), key=symbols.__getitem__)

    def observe(self, reward: int, done: bool) -> None:
        pass


class ScriptedMemoryAgent:
    """Stores the symbol seen while ``is_cue`` is set and reports it at the query."""

    def __init__(self) -> None:
        self._cue: int | None = None

    def reset(self) -> None:
        self._cue = None

    def act(self, observation: Observation) -> int:
        if observation[-2] == 1:
            symbols = observation[:-2]
            self._cue = max(range(len(symbols)), key=symbols.__getitem__)
        return 0 if self._cue is None else self._cue

    def observe(self, reward: int, done: bool) -> None:
        pass


AGENTS = ("random", "reactive", "scripted_memory")


def make_agent(name: str, seed: int = 0, k: int = 4) -> Any:
    """Build one of the three control agents."""
    if name == "random":
        return RandomAgent(seed=seed, k=k)
    if name == "reactive":
        return ReactiveAgent()
    if name == "scripted_memory":
        return ScriptedMemoryAgent()
    raise ValueError(f"unknown agent: {name}")
