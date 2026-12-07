"""NumPy inference policy over the GRU-64 benchmark step."""

from __future__ import annotations

import numpy as np

from bench import gru
from runtime import checkpoint

HIDDEN = 64


class Policy:
    """A prepared shared-weight GRU; ``step`` never mutates the hidden state passed in."""

    def __init__(self, weights: dict) -> None:
        self._step = gru.prepare(weights, "shared")
        self.inputs = int(weights["weight_ih"].shape[1])
        self.outputs = int(weights["weight_out"].shape[0])

    def start(self, agents: int) -> np.ndarray:
        if isinstance(agents, bool) or not isinstance(agents, (int, np.integer)) or agents < 1:
            raise ValueError("agents must be a positive integer")
        return np.zeros((int(agents), HIDDEN), dtype=np.float32)

    def step(self, x, h, reset=None) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float32)
        h = np.asarray(h, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.inputs:
            raise ValueError(f"x must have shape (agents, {self.inputs})")
        if h.shape != (x.shape[0], HIDDEN):
            raise ValueError(f"h must have shape ({x.shape[0]}, {HIDDEN})")
        if reset is None:
            state = h
        else:
            reset = np.asarray(reset)
            if reset.shape != (x.shape[0],):
                raise ValueError(f"reset must have shape ({x.shape[0]},)")
            state = np.where(reset.reshape(-1, 1), np.float32(0.0), h)
        return self._step.step(x, state)


def load_policy(path) -> Policy:
    """Load a validated checkpoint and wrap it in a policy."""
    return Policy(checkpoint.load(path))
