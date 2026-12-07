"""NumPy inference policy over a shared-weight GRU step of any allowed hidden size."""

from __future__ import annotations

import numpy as np

from runtime import checkpoint

HIDDEN = 64


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-values))


class Policy:
    """A prepared shared-weight GRU; ``step`` never mutates the hidden state passed in.

    The hidden size comes from the weight shapes, so a policy built from any validated
    checkpoint of 32, 64, 128 or 256 units runs without extra configuration.
    """

    def __init__(self, weights: dict) -> None:
        self.hidden = int(weights["weight_hh"].shape[1])
        if self.hidden < 1:
            raise ValueError("hidden must be a positive integer")
        self.inputs = int(weights["weight_ih"].shape[1])
        self.outputs = int(weights["weight_out"].shape[0])
        # Transposes are part of preparation so the timed ``step`` only multiplies.
        self._weight_ih = np.ascontiguousarray(weights["weight_ih"].T)
        self._weight_hh = np.ascontiguousarray(weights["weight_hh"].T)
        self._bias_ih = np.ascontiguousarray(weights["bias_ih"])
        self._bias_hh = np.ascontiguousarray(weights["bias_hh"])
        self._weight_out = np.ascontiguousarray(weights["weight_out"].T)
        self._bias_out = np.ascontiguousarray(weights["bias_out"])

    def start(self, agents: int) -> np.ndarray:
        if isinstance(agents, bool) or not isinstance(agents, (int, np.integer)) or agents < 1:
            raise ValueError("agents must be a positive integer")
        return np.zeros((int(agents), self.hidden), dtype=np.float32)

    def step(self, x, h, reset=None) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float32)
        h = np.asarray(h, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.inputs:
            raise ValueError(f"x must have shape (agents, {self.inputs})")
        if h.shape != (x.shape[0], self.hidden):
            raise ValueError(f"h must have shape ({x.shape[0]}, {self.hidden})")
        if reset is None:
            state = h
        else:
            reset = np.asarray(reset)
            if reset.shape != (x.shape[0],):
                raise ValueError(f"reset must have shape ({x.shape[0]},)")
            state = np.where(reset.reshape(-1, 1), np.float32(0.0), h)
        gate_x = x @ self._weight_ih + self._bias_ih
        gate_h = state @ self._weight_hh + self._bias_hh
        hidden = self.hidden
        gate_reset = _sigmoid(gate_x[:, :hidden] + gate_h[:, :hidden])
        update = _sigmoid(gate_x[:, hidden: 2 * hidden] + gate_h[:, hidden: 2 * hidden])
        candidate = np.tanh(
            gate_x[:, 2 * hidden:] + gate_reset * gate_h[:, 2 * hidden:]
        )
        state = (np.float32(1.0) - update) * candidate + update * state
        return state @ self._weight_out + self._bias_out, state


def load_policy(path) -> Policy:
    """Load a validated checkpoint and wrap it in a policy."""
    return Policy(checkpoint.load(path))
