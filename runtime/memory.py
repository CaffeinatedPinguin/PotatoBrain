"""Explicit-memory GRU-64 policy (LAB-006): NumPy inference and the ``ala-grumem`` format.

Each agent owns four float32 memory values (a copy of the observation symbol field).  Every
tick writes memory first, then feeds ``[observation(6), memory(4)]`` to the GRU-64 and reads
its four outputs.  Variant 5a writes on ``is_cue`` with a fixed rule and has no write
parameters; variant 5b writes through a learned scalar sigmoid gate.  This module never
imports torch: it is the runtime path.
"""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np

from bench import gru

FORMAT = "ala-grumem"
VERSION = 1
HIDDEN = 64
OBSERVATIONS = 6
MEMORY = 4
INPUTS = OBSERVATIONS + MEMORY
OUTPUTS = 4
DTYPE = "float32"
GATE_ORDER = ["r", "z", "n"]
RESET = "zeros"
VARIANTS = ("5a", "5b")
BASE_KEYS = ("weight_ih", "weight_hh", "bias_ih", "bias_hh", "weight_out", "bias_out")
GATE_KEYS = ("gate_weight_x", "gate_weight_h", "gate_bias")


class CheckpointError(ValueError):
    """A checkpoint is missing, malformed or inconsistent with its metadata."""


def _shape(key: str) -> tuple[int, ...]:
    shapes = {
        "weight_ih": (3 * HIDDEN, INPUTS),
        "weight_hh": (3 * HIDDEN, HIDDEN),
        "bias_ih": (3 * HIDDEN,),
        "bias_hh": (3 * HIDDEN,),
        "weight_out": (OUTPUTS, HIDDEN),
        "bias_out": (OUTPUTS,),
        "gate_weight_x": (OBSERVATIONS,),
        "gate_weight_h": (HIDDEN,),
        "gate_bias": (),
    }
    return shapes[key]


def _meta(variant: str) -> dict:
    return {
        "format": FORMAT,
        "version": VERSION,
        "variant": variant,
        "inputs": INPUTS,
        "hidden": HIDDEN,
        "outputs": OUTPUTS,
        "memory": MEMORY,
        "dtype": DTYPE,
        "gate_order": list(GATE_ORDER),
        "reset": RESET,
    }


def weights_variant(weights: dict) -> str:
    """``"5a"`` for the six GRU arrays, ``"5b"`` when the three gate arrays are present."""
    if not isinstance(weights, dict):
        raise CheckpointError("weights must be a dict")
    keys = set(weights)
    if keys == set(BASE_KEYS):
        return "5a"
    if keys == set(BASE_KEYS + GATE_KEYS):
        return "5b"
    raise CheckpointError(f"weights must have exactly {BASE_KEYS}, optionally plus {GATE_KEYS}")


def _check_arrays(weights: dict, variant: str) -> None:
    keys = set(BASE_KEYS) | (set(GATE_KEYS) if variant == "5b" else set())
    for key in sorted(keys):
        array = weights[key]
        if not isinstance(array, np.ndarray):
            raise CheckpointError(f"{key} must be a numpy array")
        if array.dtype != np.float32:
            raise CheckpointError(f"{key} must be float32, got {array.dtype}")
        if array.shape != _shape(key):
            raise CheckpointError(f"{key} must have shape {_shape(key)}, got {array.shape}")
        if not np.isfinite(array).all():
            raise CheckpointError(f"{key} contains NaN or Inf")


def _read_meta(raw: np.ndarray) -> dict:
    if not isinstance(raw, np.ndarray) or raw.ndim != 0 or raw.dtype.kind != "U":
        raise CheckpointError("meta must be a 0-d unicode array")
    try:
        meta = json.loads(str(raw))
    except ValueError as exc:
        raise CheckpointError(f"meta is not valid JSON: {exc}") from exc
    if not isinstance(meta, dict):
        raise CheckpointError("meta must be a JSON object")
    return meta


def _check_meta(meta: dict) -> str:
    variant = meta.get("variant")
    if variant not in VARIANTS:
        raise CheckpointError("meta variant must be '5a' or '5b'")
    if meta != _meta(variant):
        raise CheckpointError("meta does not match the ala-grumem v1 layout")
    return variant


def save(path, weights: dict) -> None:
    """Write ``weights`` to exactly ``path``; reject a partial or malformed weight set."""
    variant = weights_variant(weights)
    _check_arrays(weights, variant)
    payload = {key: weights[key] for key in sorted(weights)}
    payload["meta"] = np.array(json.dumps(_meta(variant)))
    target = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(target))
    fd, temporary = tempfile.mkstemp(dir=directory, prefix=".ala-grumem-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez(handle, **payload)
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def load(path) -> dict:
    """Read and validate a checkpoint; any failure is reported as ``CheckpointError``."""
    try:
        with open(os.fspath(path), "rb") as handle:
            with np.load(handle, allow_pickle=False) as archive:
                names = set(archive.files)
                if "meta" not in names:
                    raise CheckpointError("meta is missing")
                variant = _check_meta(_read_meta(archive["meta"]))
                wanted = set(BASE_KEYS) | (set(GATE_KEYS) if variant == "5b" else set())
                wanted.add("meta")
                if names != wanted:
                    raise CheckpointError(
                        f"unexpected entries: missing={sorted(wanted - names)}, "
                        f"extra={sorted(names - wanted)}"
                    )
                arrays = {key: archive[key] for key in wanted - {"meta"}}
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"cannot read checkpoint {path!r}: {exc}") from exc
    _check_arrays(arrays, variant)
    return arrays


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-values))


class Policy:
    """One shared-weight explicit-memory GRU; ``step`` never mutates the state passed in."""

    def __init__(self, weights: dict) -> None:
        self.variant = weights_variant(weights)
        _check_arrays(weights, self.variant)
        self._params = {key: np.array(value, dtype=np.float32, copy=True)
                        for key, value in weights.items()}
        self._step = gru.prepare({key: self._params[key] for key in BASE_KEYS}, "shared")
        self.inputs = INPUTS
        self.outputs = OUTPUTS

    def start(self, agents: int = 1) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(agents, bool) or not isinstance(agents, (int, np.integer)) or agents < 1:
            raise ValueError("agents must be a positive integer")
        return (np.zeros((int(agents), HIDDEN), dtype=np.float32),
                np.zeros((int(agents), MEMORY), dtype=np.float32))

    def gate(self, observations, hidden) -> np.ndarray:
        """The 5b write gate ``sigmoid(w_x . obs + w_h . h + b)`` for each agent."""
        if self.variant != "5b":
            raise ValueError("variant 5a has no learned gate")
        observations = np.asarray(observations, dtype=np.float32)
        hidden = np.asarray(hidden, dtype=np.float32)
        if observations.ndim != 2 or observations.shape[1] != OBSERVATIONS:
            raise ValueError(f"observations must have shape (agents, {OBSERVATIONS})")
        if hidden.shape != (observations.shape[0], HIDDEN):
            raise ValueError(f"hidden must have shape ({observations.shape[0]}, {HIDDEN})")
        values = (observations @ self._params["gate_weight_x"]
                  + hidden @ self._params["gate_weight_h"] + self._params["gate_bias"])
        return _sigmoid(values).astype(np.float32)

    def step(self, observations, hidden, memory, replace_memory=None
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        observations = np.asarray(observations, dtype=np.float32)
        hidden = np.asarray(hidden, dtype=np.float32)
        memory = np.asarray(memory, dtype=np.float32)
        if observations.ndim != 2 or observations.shape[1] != OBSERVATIONS:
            raise ValueError(f"observations must have shape (agents, {OBSERVATIONS})")
        agents = observations.shape[0]
        if hidden.shape != (agents, HIDDEN) or memory.shape != (agents, MEMORY):
            raise ValueError(f"hidden and memory must have {agents} agents")
        if self.variant == "5a":
            memory = np.where(observations[:, 4:5] > 0.5, observations[:, :MEMORY], memory)
        else:
            gate = self.gate(observations, hidden)[:, None]
            memory = gate * observations[:, :MEMORY] + (np.float32(1.0) - gate) * memory
        if replace_memory is not None:
            memory = np.asarray(replace_memory, dtype=np.float32)
            if memory.shape != (agents, MEMORY):
                raise ValueError(f"replace_memory must have shape ({agents}, {MEMORY})")
        outputs, hidden = self._step.step(np.concatenate([observations, memory], axis=1), hidden)
        return outputs, hidden, memory


class MemoryAgent:
    """One agent over a shared policy; its memory and hidden state are private and reset to zero."""

    def __init__(self, policy: Policy) -> None:
        self._policy = policy
        self.reset()

    def reset(self) -> None:
        self._hidden, self._memory = self._policy.start(1)

    def act(self, observation) -> int:
        x = np.asarray(observation, dtype=np.float32).reshape(1, -1)
        output, self._hidden, self._memory = self._policy.step(x, self._hidden, self._memory)
        return int(np.argmax(output[0]))

    def observe(self, reward: int, done: bool) -> None:
        pass
