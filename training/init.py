"""Deterministic NumPy initialisation using the ``torch.nn.GRU`` default range."""

from __future__ import annotations

import numpy as np

HIDDEN = 64
BOUND = 1.0 / 8.0


def _positive(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def init_weights(seed: int, inputs: int, outputs: int) -> dict:
    """Uniform(-1/8, 1/8) weights for the six arrays of one GRU-64 policy."""
    inputs, outputs = _positive(inputs, "inputs"), _positive(outputs, "outputs")
    rng = np.random.default_rng(seed)

    def uniform(*shape: int) -> np.ndarray:
        return rng.uniform(-BOUND, BOUND, shape).astype(np.float32)

    gate = 3 * HIDDEN
    return {
        "weight_ih": uniform(gate, inputs),
        "weight_hh": uniform(gate, HIDDEN),
        "bias_ih": uniform(gate),
        "bias_hh": uniform(gate),
        "weight_out": uniform(outputs, HIDDEN),
        "bias_out": uniform(outputs),
    }
