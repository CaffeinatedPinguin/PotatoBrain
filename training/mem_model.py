"""PyTorch mirror of the explicit-memory GRU-64 (LAB-006).

The NumPy runtime in :mod:`runtime.memory` and this module use the same equations: memory is
written before the GRU step, the GRU sees ``[observation(6), memory(4)]`` and the 5b gate is a
scalar sigmoid of the current observation and the previous hidden state.
"""

from __future__ import annotations

import numpy as np
import torch

from runtime.memory import HIDDEN, INPUTS, MEMORY, OBSERVATIONS, OUTPUTS

GATE = ("gate_weight_x", "gate_weight_h", "gate_bias")


class Net(torch.nn.Module):
    """A GRU-64 over ``[observation, memory]``; 5b learns the scalar write gate with the GRU."""

    def __init__(self, variant: str, inputs: int = INPUTS, outputs: int = OUTPUTS) -> None:
        super().__init__()
        if variant not in ("5a", "5b"):
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.gru = torch.nn.GRU(inputs, HIDDEN)
        self.linear = torch.nn.Linear(HIDDEN, outputs)
        if variant == "5b":
            self.gate_weight_x = torch.nn.Parameter(torch.zeros(OBSERVATIONS))
            self.gate_weight_h = torch.nn.Parameter(torch.zeros(HIDDEN))
            self.gate_bias = torch.nn.Parameter(torch.zeros(()))

    def forward(self, observations):
        """``(ticks, agents, 6)`` -> logits, hidden and memory traces, each stacked by tick."""
        if observations.ndim != 3 or observations.shape[2] != OBSERVATIONS:
            raise ValueError(f"observations must have shape (ticks, agents, {OBSERVATIONS})")
        ticks, agents, _ = observations.shape
        hidden = torch.zeros(1, agents, HIDDEN, dtype=observations.dtype)
        memory = torch.zeros(agents, MEMORY, dtype=observations.dtype)
        logits, hidden_trace, memory_trace = [], [], []
        for tick in range(ticks):
            current = observations[tick]
            symbols = current[:, :MEMORY]
            if self.variant == "5a":
                memory = torch.where(current[:, 4:5] > 0.5, symbols, memory)
            else:
                gate = torch.sigmoid(current @ self.gate_weight_x
                                     + hidden[0] @ self.gate_weight_h + self.gate_bias)
                memory = gate[:, None] * symbols + (1.0 - gate[:, None]) * memory
            out, hidden = self.gru(torch.cat([current, memory], dim=-1)[None], hidden)
            logits.append(self.linear(out[0]))
            hidden_trace.append(hidden[0])
            memory_trace.append(memory)
        return torch.stack(logits), torch.stack(hidden_trace), torch.stack(memory_trace)


def add_gate_weights(weights: dict, seed: int) -> dict:
    """Add small deterministic 5b gate parameters to a GRU-64 weight dict."""
    rng = np.random.default_rng([int(seed), 5])
    weights["gate_weight_x"] = rng.uniform(-0.125, 0.125, OBSERVATIONS).astype(np.float32)
    weights["gate_weight_h"] = rng.uniform(-0.125, 0.125, HIDDEN).astype(np.float32)
    weights["gate_bias"] = np.zeros((), np.float32)
    return weights


def _tensor(array: np.ndarray) -> torch.Tensor:
    value = np.asarray(array, dtype=np.float32)
    return torch.from_numpy(value if value.ndim == 0 else np.ascontiguousarray(value))


def from_weights(weights: dict, variant: str | None = None) -> Net:
    """Build a ``Net`` and copy every array from a checkpoint weight dict."""
    if variant is None:
        variant = "5b" if "gate_bias" in weights else "5a"
    net = Net(variant, int(weights["weight_ih"].shape[1]), int(weights["weight_out"].shape[0]))
    with torch.no_grad():
        for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            getattr(net.gru, name + "_l0").copy_(_tensor(weights[name]))
        net.linear.weight.copy_(_tensor(weights["weight_out"]))
        net.linear.bias.copy_(_tensor(weights["bias_out"]))
        if variant == "5b":
            for name in GATE:
                getattr(net, name).copy_(_tensor(weights[name]))
    return net


def to_weights(net: Net) -> dict:
    """Return float32 copies under the checkpoint names."""
    with torch.no_grad():
        arrays = {name: getattr(net.gru, name + "_l0")
                  for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")}
        arrays["weight_out"] = net.linear.weight
        arrays["bias_out"] = net.linear.bias
        if net.variant == "5b":
            for name in GATE:
                arrays[name] = getattr(net, name)
        return {key: value.detach().cpu().numpy().astype(np.float32, copy=True)
                for key, value in arrays.items()}
