"""GRU-64 forward pass in NumPy, matching ``torch.nn.GRU`` (PyTorch 2.15).

The equations follow the PyTorch documentation (2.15, ``torch.nn.GRU``)::

    r_t = sigmoid(W_ir x_t + b_ir + W_hr h_{t-1} + b_hr)
    z_t = sigmoid(W_iz x_t + b_iz + W_hz h_{t-1} + b_hz)
    n_t = tanh(W_in x_t + b_in + r_t * (W_hn h_{t-1} + b_hn))
    h_t = (1 - z_t) * n_t + z_t * h_{t-1}

Gate weights inside ``weight_ih``/``weight_hh`` are ordered r, z, n, exactly as in PyTorch.
Verified against https://docs.pytorch.org/docs/2.15/generated/torch.nn.GRU.html.
This module never imports torch: it is the runtime path.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

INPUTS = 101
HIDDEN = 64
OUTPUTS = 6
PRECISION = "float32"
LAYOUTS = ("shared", "individual")
# The benchmark reuses one cyclic pool instead of generating a row per iteration.
POOL_TICKS = 256

Weights = dict[str, np.ndarray]


class Step(Protocol):
    """One prepared inference path; construction happens in :func:`prepare`, not in ``step``."""

    def start(self, h0: np.ndarray) -> np.ndarray:
        """Runtime-native hidden state for the first tick (a copy of ``h0``)."""

    def step(
        self, x: np.ndarray, h: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """One tick: ``(agents, INPUTS)`` and ``h`` in, ``(agents, OUTPUTS)`` and new ``h`` out."""


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-values))


def _initial_weights(rng: np.random.Generator) -> Weights:
    bound = 1.0 / np.sqrt(HIDDEN)
    gate = 3 * HIDDEN
    return {
        "weight_ih": rng.uniform(-bound, bound, (gate, INPUTS)).astype(np.float32),
        "weight_hh": rng.uniform(-bound, bound, (gate, HIDDEN)).astype(np.float32),
        "bias_ih": rng.uniform(-bound, bound, gate).astype(np.float32),
        "bias_hh": rng.uniform(-bound, bound, gate).astype(np.float32),
        "weight_out": rng.uniform(-bound, bound, (OUTPUTS, HIDDEN)).astype(np.float32),
        "bias_out": rng.uniform(-bound, bound, OUTPUTS).astype(np.float32),
    }


def make_weights(seed: int, agents: int, layout: str) -> Weights | list[Weights]:
    """Build weights from one explicit seed; ``individual`` gives one set per agent."""
    weight_stream = np.random.SeedSequence(seed).spawn(3)[0]
    if layout == "shared":
        return _initial_weights(np.random.default_rng(weight_stream))
    if layout != "individual":
        raise ValueError(f"unknown weights layout {layout!r}")
    return [
        _initial_weights(np.random.default_rng(child))
        for child in weight_stream.spawn(agents)
    ]


def make_inputs(seed: int, agents: int, ticks: int = POOL_TICKS) -> np.ndarray:
    """Cyclic input pool ``(ticks, agents, INPUTS)`` from a seed-derived stream."""
    stream = np.random.SeedSequence(seed).spawn(3)[1]
    rng = np.random.default_rng(stream)
    return rng.uniform(-1.0, 1.0, (ticks, agents, INPUTS)).astype(np.float32)


def make_h0(seed: int, agents: int) -> np.ndarray:
    """Initial hidden state ``(agents, HIDDEN)`` from a seed-derived stream."""
    stream = np.random.SeedSequence(seed).spawn(3)[2]
    rng = np.random.default_rng(stream)
    return rng.uniform(-0.1, 0.1, (agents, HIDDEN)).astype(np.float32)


def array_sha256(*arrays: np.ndarray) -> str:
    """Stable SHA-256 over arrays: shape, then little-endian float32 bytes."""
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array, dtype="<f4")
        digest.update(repr(contiguous.shape).encode("ascii"))
        digest.update(b"|")
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def params_sha256(params: Weights) -> str:
    return array_sha256(
        params["weight_ih"],
        params["weight_hh"],
        params["bias_ih"],
        params["bias_hh"],
        params["weight_out"],
        params["bias_out"],
    )


def weights_sha256(weights: Weights | list[Weights], layout: str) -> str:
    if layout == "shared":
        return params_sha256(weights)  # type: ignore[arg-type]
    digest = hashlib.sha256()
    for params in weights:  # type: ignore[union-attr]
        digest.update(params_sha256(params).encode("ascii"))
    return digest.hexdigest()


def _step_individual(params: Weights, x: np.ndarray, h: np.ndarray) -> np.ndarray:
    gate_x = params["weight_ih"] @ x + params["bias_ih"]
    gate_h = params["weight_hh"] @ h + params["bias_hh"]
    reset = _sigmoid(gate_x[:HIDDEN] + gate_h[:HIDDEN])
    update = _sigmoid(gate_x[HIDDEN : 2 * HIDDEN] + gate_h[HIDDEN : 2 * HIDDEN])
    candidate = np.tanh(gate_x[2 * HIDDEN :] + reset * gate_h[2 * HIDDEN :])
    return (np.float32(1.0) - update) * candidate + update * h


def _head(params: Weights, h: np.ndarray) -> np.ndarray:
    return h @ params["weight_out"].T + params["bias_out"]


class _SharedStep:
    """Shared weights: one batched matrix product per tick, batch size is the agent count."""

    def __init__(self, params: Weights) -> None:
        # Transposes are part of preparation so the timed ``step`` only multiplies.
        self._weight_ih = np.ascontiguousarray(params["weight_ih"].T)
        self._weight_hh = np.ascontiguousarray(params["weight_hh"].T)
        self._bias_ih = np.ascontiguousarray(params["bias_ih"])
        self._bias_hh = np.ascontiguousarray(params["bias_hh"])
        self._weight_out = np.ascontiguousarray(params["weight_out"].T)
        self._bias_out = np.ascontiguousarray(params["bias_out"])

    def start(self, h0: np.ndarray) -> np.ndarray:
        return np.array(h0, dtype=np.float32, copy=True)

    def step(self, x: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gate_x = x @ self._weight_ih + self._bias_ih
        gate_h = h @ self._weight_hh + self._bias_hh
        reset = _sigmoid(gate_x[:, :HIDDEN] + gate_h[:, :HIDDEN])
        update = _sigmoid(gate_x[:, HIDDEN : 2 * HIDDEN] + gate_h[:, HIDDEN : 2 * HIDDEN])
        candidate = np.tanh(gate_x[:, 2 * HIDDEN :] + reset * gate_h[:, 2 * HIDDEN :])
        hidden = (np.float32(1.0) - update) * candidate + update * h
        return hidden @ self._weight_out + self._bias_out, hidden


class _IndividualStep:
    """One weight set per agent; each tick loops over agents with batch 1."""

    def __init__(self, weights: list[Weights]) -> None:
        self._weights = list(weights)

    def start(self, h0: np.ndarray) -> np.ndarray:
        return np.array(h0, dtype=np.float32, copy=True)

    def step(self, x: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        count = len(self._weights)
        if count != x.shape[0]:
            raise ValueError("an individual layout needs one weight set per agent")
        outputs = np.empty((count, OUTPUTS), dtype=np.float32)
        hidden = h.copy()
        for index, params in enumerate(self._weights):
            agent_hidden = _step_individual(params, x[index], hidden[index])
            hidden[index] = agent_hidden
            outputs[index] = _head(params, agent_hidden)
        return outputs, hidden


def prepare(weights: Weights | list[Weights], layout: str) -> Step:
    """Build everything a tick needs; call once before warmup, then only call ``step``."""
    if layout == "shared":
        return _SharedStep(weights)  # type: ignore[arg-type]
    if layout == "individual":
        return _IndividualStep(weights)  # type: ignore[arg-type]
    raise ValueError(f"unknown weights layout {layout!r}")


def forward(
    weights: Weights | list[Weights],
    inputs: np.ndarray,
    h0: np.ndarray,
    layout: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Convenience loop over :func:`prepare`; return outputs ``(T, A, OUTPUTS)`` and final ``h``."""
    step = prepare(weights, layout)
    hidden = step.start(h0)
    outputs = np.empty((inputs.shape[0], inputs.shape[1], OUTPUTS), dtype=np.float32)
    for tick in range(inputs.shape[0]):
        outputs[tick], hidden = step.step(inputs[tick], hidden)
    return outputs, hidden
