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


class AdaptiveAgent:
    """Win-stay, lose-shift scripted agent: keeps a rewarded action, cycles after a miss."""

    def __init__(self, k: int = 4) -> None:
        self.k = k
        self._action = 0

    def reset(self) -> None:
        self._action = 0

    def act(self, observation: Observation) -> int:
        return self._action

    def observe(self, reward: int, done: bool) -> None:
        if not reward:
            self._action = (self._action + 1) % self.k


class FrozenAgent:
    """Finds the first rewarded rule from rewards, then keeps it forever (no adaptation)."""

    def __init__(self, k: int = 4) -> None:
        self.k = k
        self._action = 0
        self._latched = False

    def reset(self) -> None:
        self._action = 0
        self._latched = False

    def act(self, observation: Observation) -> int:
        return self._action

    def observe(self, reward: int, done: bool) -> None:
        if self._latched:
            return
        if reward:
            self._latched = True
        else:
            self._action = (self._action + 1) % self.k


AGENTS = ("random", "reactive", "scripted_memory")  # controls evaluated on E1-E3
E4_AGENTS = ("adaptive", "frozen")


def make_agent(name: str, seed: int = 0, k: int = 4) -> Any:
    """Build one of the control or scripted agents."""
    if name == "random":
        return RandomAgent(seed=seed, k=k)
    if name == "reactive":
        return ReactiveAgent()
    if name == "scripted_memory":
        return ScriptedMemoryAgent()
    if name == "adaptive":
        return AdaptiveAgent(k=k)
    if name == "frozen":
        return FrozenAgent(k=k)
    raise ValueError(f"unknown agent: {name}")
