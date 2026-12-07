"""Observation-only GruAgent wrapper around the NumPy runtime policy (never imports torch)."""

from __future__ import annotations

import numpy as np


class GruAgent:
    """One agent over a shared policy; its hidden state is private and ``reset`` zeroes it."""

    def __init__(self, policy) -> None:
        self._policy = policy
        self._hidden = policy.start(1)

    def reset(self) -> None:
        self._hidden = self._policy.start(1)

    def act(self, observation) -> int:
        """Feed one observation and return the argmax action as a plain integer."""
        x = np.asarray(observation, dtype=np.float32).reshape(1, -1)
        output, self._hidden = self._policy.step(x, self._hidden)
        return int(np.argmax(output[0]))

    def observe(self, reward: int, done: bool) -> None:
        pass
