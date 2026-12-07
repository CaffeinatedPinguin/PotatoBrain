"""Observation-only agents for the G-1 key-value memory task; they see observations only."""

from __future__ import annotations

import random


def _hot(block: tuple[int, ...]) -> int:
    return block.index(1) if 1 in block else 0


class _ObservationAgent:
    def __init__(self, keys: int = 32, values: int = 4) -> None:
        self.keys = keys
        self.values = values

    def reset(self) -> None: pass

    def observe(self, reward: int, done: bool) -> None: pass

    def _key(self, observation: tuple[int, ...]) -> int: return _hot(observation[: self.keys])

    def _value(self, observation: tuple[int, ...]) -> int: return _hot(observation[self.keys : self.keys + self.values])


class RandomAgent(_ObservationAgent):
    def __init__(self, seed: int = 0, keys: int = 32, values: int = 4) -> None:
        super().__init__(keys, values)
        self._random = random.Random(seed)

    def act(self, observation: tuple[int, ...]) -> int:
        return self._random.randrange(self.values)


class ReactiveAgent(_ObservationAgent):
    def act(self, observation: tuple[int, ...]) -> int:
        return self._value(observation)


class LatchAutomaton(_ObservationAgent):
    def __init__(self, keys: int = 32, values: int = 4) -> None:
        super().__init__(keys, values)
        self._pair: tuple[int, int] | None = None

    def reset(self) -> None: self._pair = None

    def act(self, observation: tuple[int, ...]) -> int:
        if observation[-2] == 1:
            self._pair = (self._key(observation), self._value(observation))
        if observation[-1] == 1 and self._pair and self._pair[0] == self._key(observation):
            return self._pair[1]
        return 0


class _Store(_ObservationAgent):
    def __init__(self, keys: int = 32, values: int = 4) -> None:
        super().__init__(keys, values)
        self._store: dict[int, int] = {}

    def reset(self) -> None: self._store.clear()

    def _remember(self, key: int, value: int) -> None:
        self._store[key] = value

    def act(self, observation: tuple[int, ...]) -> int:
        if observation[-2] == 1:
            self._remember(self._key(observation), self._value(observation))
        if observation[-1] == 1:
            return self._store.get(self._key(observation), 0)
        return 0


class SlotMemory(_Store):
    def __init__(self, slots: int = 4, keys: int = 32, values: int = 4) -> None:
        super().__init__(keys, values)
        self.slots = slots
        self._order: list[int] = []

    def reset(self) -> None: self._store.clear(); self._order.clear()

    def _remember(self, key: int, value: int) -> None:
        if key in self._order:
            self._order.remove(key)
        self._order.append(key)
        super()._remember(key, value)
        if len(self._order) > self.slots:
            del self._store[self._order.pop(0)]


class FullStore(_Store):
    """Remembers every observed pair; the best possible observation-only agent."""
