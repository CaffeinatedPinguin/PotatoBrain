"""Versioned GRU checkpoints: one pickle-free ``.npz`` file with JSON metadata."""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np

FORMAT = "ala-gru"
VERSION = 1
HIDDEN = 64
ALLOWED_HIDDEN = (32, 64, 128, 256)
DTYPE = "float32"
GATE_ORDER = ["r", "z", "n"]
RESET = "zeros"
KEYS = ("weight_ih", "weight_hh", "bias_ih", "bias_hh", "weight_out", "bias_out")


class CheckpointError(ValueError):
    """A checkpoint is missing, malformed or inconsistent with its metadata."""


def _allowed_hidden(hidden: int) -> int:
    if hidden not in ALLOWED_HIDDEN:
        raise CheckpointError(f"hidden must be one of {ALLOWED_HIDDEN}, got {hidden}")
    return hidden


def _shape(key: str, inputs: int, outputs: int, hidden: int) -> tuple[int, ...]:
    if key == "weight_ih":
        return (3 * hidden, inputs)
    if key == "weight_hh":
        return (3 * hidden, hidden)
    if key in ("bias_ih", "bias_hh"):
        return (3 * hidden,)
    if key == "weight_out":
        return (outputs, hidden)
    return (outputs,)


def _check_arrays(arrays: dict, inputs: int, outputs: int, hidden: int) -> None:
    for key in KEYS:
        array = arrays[key]
        if not isinstance(array, np.ndarray):
            raise CheckpointError(f"{key} must be a numpy array")
        if array.dtype != np.float32:
            raise CheckpointError(f"{key} must be float32, got {array.dtype}")
        expected = _shape(key, inputs, outputs, hidden)
        if array.shape != expected:
            raise CheckpointError(f"{key} must have shape {expected}, got {array.shape}")
        if not np.isfinite(array).all():
            raise CheckpointError(f"{key} contains NaN or Inf")


def _meta_int(meta: dict, key: str) -> int:
    value = meta.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise CheckpointError(f"meta {key} must be an integer")
    return value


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


def _check_meta(meta: dict) -> tuple[int, int, int]:
    expected = {"format": FORMAT, "dtype": DTYPE, "gate_order": GATE_ORDER, "reset": RESET}
    for name, value in expected.items():
        if meta.get(name) != value:
            raise CheckpointError(f"meta {name} must be {value!r}, got {meta.get(name)!r}")
    if _meta_int(meta, "version") != VERSION:
        raise CheckpointError(f"meta version must be {VERSION}")
    hidden = _allowed_hidden(_meta_int(meta, "hidden"))
    inputs, outputs = _meta_int(meta, "inputs"), _meta_int(meta, "outputs")
    if inputs < 1 or outputs < 1:
        raise CheckpointError("meta inputs and outputs must be at least 1")
    return inputs, outputs, hidden


def save(path, weights: dict) -> None:
    """Write ``weights`` to exactly ``path`` through a temporary file and ``os.replace``."""
    if not isinstance(weights, dict) or set(weights) != set(KEYS):
        raise CheckpointError(f"weights must have exactly the keys {KEYS}")
    weight_ih, weight_out = weights["weight_ih"], weights["weight_out"]
    if (not isinstance(weight_ih, np.ndarray) or weight_ih.ndim != 2
            or weight_ih.shape[0] % 3 != 0):
        raise CheckpointError("weight_ih must have shape (3 * hidden, inputs)")
    hidden = _allowed_hidden(int(weight_ih.shape[0] // 3))
    if (not isinstance(weight_out, np.ndarray) or weight_out.ndim != 2
            or weight_out.shape[1] != hidden):
        raise CheckpointError(f"weight_out must have shape (outputs, {hidden})")
    inputs, outputs = int(weight_ih.shape[1]), int(weight_out.shape[0])
    if inputs < 1 or outputs < 1:
        raise CheckpointError("inputs and outputs must be at least 1")
    _check_arrays(weights, inputs, outputs, hidden)
    meta = {
        "format": FORMAT,
        "version": VERSION,
        "inputs": inputs,
        "hidden": hidden,
        "outputs": outputs,
        "dtype": DTYPE,
        "gate_order": list(GATE_ORDER),
        "reset": RESET,
    }
    payload = {key: weights[key] for key in KEYS}
    payload["meta"] = np.array(json.dumps(meta))
    target = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(target))
    fd, temporary = tempfile.mkstemp(dir=directory, prefix=".ala-gru-", suffix=".tmp")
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
                wanted = set(KEYS) | {"meta"}
                if names != wanted:
                    raise CheckpointError(
                        f"unexpected entries: missing={sorted(wanted - names)}, "
                        f"extra={sorted(names - wanted)}"
                    )
                meta = _read_meta(archive["meta"])
                inputs, outputs, hidden = _check_meta(meta)
                arrays = {key: archive[key] for key in KEYS}
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"cannot read checkpoint {path!r}: {exc}") from exc
    _check_arrays(arrays, inputs, outputs, hidden)
    return arrays
