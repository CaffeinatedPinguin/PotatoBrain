"""Minimal frozen-reference GRU-64 trainer: one forward and one backward pass in NumPy.

Only GRU 64 is supported: the module is kept as the regression reference for the default
size, and any other hidden size is refused before training. The equations are the ones in
``bench/gru.py``; this module only adds manual BPTT and ``torch.optim.Adam`` arithmetic for
the last-tick cross-entropy loss. There is no autograd and no layering: it exists to check
the PyTorch candidate.
"""

from __future__ import annotations

import math

import numpy as np

HIDDEN = 64
BETAS = (0.9, 0.999)
EPS = 1e-8
KEYS = ("weight_ih", "weight_hh", "bias_ih", "bias_hh", "weight_out", "bias_out")


def _check_hidden(weights: dict) -> None:
    if int(weights["weight_hh"].shape[1]) != HIDDEN:
        raise ValueError(f"numpy_trainer supports hidden {HIDDEN} only")


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-values))


def _forward(weights: dict, x: np.ndarray):
    """Run the whole batch through time; return last-tick logits and the cache."""
    _check_hidden(weights)
    ticks, agents, _ = x.shape
    width = 3 * HIDDEN
    gate_x = (
        x.reshape(ticks * agents, -1) @ weights["weight_ih"].T + weights["bias_ih"]
    ).reshape(ticks, agents, width)
    hidden = np.zeros((agents, HIDDEN), dtype=np.float32)
    resets, updates, candidates, gates_h, states = [], [], [], [], []
    for tick in range(ticks):
        gate_h = hidden @ weights["weight_hh"].T + weights["bias_hh"]
        reset = _sigmoid(gate_x[tick, :, :HIDDEN] + gate_h[:, :HIDDEN])
        update = _sigmoid(gate_x[tick, :, HIDDEN : 2 * HIDDEN] + gate_h[:, HIDDEN : 2 * HIDDEN])
        candidate = np.tanh(gate_x[tick, :, 2 * HIDDEN :] + reset * gate_h[:, 2 * HIDDEN :])
        hidden = (np.float32(1.0) - update) * candidate + update * hidden
        resets.append(reset)
        updates.append(update)
        candidates.append(candidate)
        gates_h.append(gate_h)
        states.append(hidden)
    logits = hidden @ weights["weight_out"].T + weights["bias_out"]
    return logits, (resets, updates, candidates, gates_h, states)


def _cross_entropy(logits: np.ndarray, targets: np.ndarray):
    agents = logits.shape[0]
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    total = exponentials.sum(axis=1, keepdims=True)
    loss = -shifted[np.arange(agents), targets].mean() + np.log(total).mean()
    grad = exponentials / total
    grad[np.arange(agents), targets] -= np.float32(1.0)
    grad /= np.float32(agents)
    return float(loss), grad


def _backward(weights: dict, x: np.ndarray, cache, dlogits: np.ndarray) -> dict:
    resets, updates, candidates, gates_h, states = cache
    ticks, agents, _ = x.shape
    width = 3 * HIDDEN
    grads = {key: np.zeros_like(weights[key], dtype=np.float32) for key in KEYS}
    grads["weight_out"] = dlogits.T @ states[-1]
    grads["bias_out"] = dlogits.sum(axis=0)
    dhidden = dlogits @ weights["weight_out"]
    dgate_x = np.empty((agents, width), dtype=np.float32)
    for tick in range(ticks - 1, -1, -1):
        previous = states[tick - 1] if tick else np.zeros_like(states[0])
        reset, update = resets[tick], updates[tick]
        candidate, gate_h = candidates[tick], gates_h[tick]
        dupdate = dhidden * (previous - candidate)
        dcandidate = dhidden * (np.float32(1.0) - update)
        dhidden = dhidden * update
        dcandidate = dcandidate * (np.float32(1.0) - candidate * candidate)
        dreset = (dcandidate * gate_h[:, 2 * HIDDEN :]) * reset * (np.float32(1.0) - reset)
        dupdate = dupdate * update * (np.float32(1.0) - update)
        dgate_x[:, :HIDDEN] = dreset
        dgate_x[:, HIDDEN : 2 * HIDDEN] = dupdate
        dgate_x[:, 2 * HIDDEN :] = dcandidate
        dgate_h = np.concatenate((dreset, dupdate, dcandidate * reset), axis=1)
        grads["bias_ih"] += dgate_x.sum(axis=0)
        grads["bias_hh"] += dgate_h.sum(axis=0)
        grads["weight_ih"] += dgate_x.T @ x[tick]
        grads["weight_hh"] += dgate_h.T @ previous
        dhidden = dhidden + dgate_h @ weights["weight_hh"]
    return grads


def loss_and_grads(weights: dict, x, targets):
    """Mean last-tick cross entropy and gradients with the same keys and shapes as ``weights``."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.int64)
    logits, cache = _forward(weights, x)
    loss, dlogits = _cross_entropy(logits, targets)
    return loss, _backward(weights, x, cache, dlogits)


class Trainer:
    """Adam over a private copy of ``weights``; identical steps to ``torch.optim.Adam``."""

    def __init__(self, weights: dict, lr: float) -> None:
        _check_hidden(weights)
        self._weights = {
            key: np.array(weights[key], dtype=np.float32, copy=True) for key in KEYS
        }
        self._lr = float(lr)
        self._first = {key: np.zeros_like(value) for key, value in self._weights.items()}
        self._second = {key: np.zeros_like(value) for key, value in self._weights.items()}
        self._step = 0

    def update(self, x, targets) -> float:
        loss, grads = loss_and_grads(self._weights, x, targets)
        self._step += 1
        correction1 = 1.0 - BETAS[0] ** self._step
        correction2 = math.sqrt(1.0 - BETAS[1] ** self._step)
        for key in KEYS:
            grad = grads[key]
            self._first[key] = BETAS[0] * self._first[key] + (1.0 - BETAS[0]) * grad
            self._second[key] = BETAS[1] * self._second[key] + (1.0 - BETAS[1]) * (grad * grad)
            denominator = np.sqrt(self._second[key]) / correction2 + EPS
            self._weights[key] -= (self._lr / correction1) * self._first[key] / denominator
        return loss

    def logits(self, x) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        logits, _ = _forward(self._weights, x)
        return logits

    def weights(self) -> dict:
        return {key: value.copy() for key, value in self._weights.items()}
