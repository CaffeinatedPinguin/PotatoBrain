"""PyTorch mirror of the runtime GRU policy, on exactly the same weights."""

from __future__ import annotations

import numpy as np
import torch

HIDDEN = 64


class Net(torch.nn.Module):
    """A ``torch.nn.GRU(inputs, hidden)`` followed by a linear head."""

    def __init__(self, inputs: int, outputs: int, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.gru = torch.nn.GRU(inputs, hidden)
        self.linear = torch.nn.Linear(hidden, outputs)

    def forward(self, x, h=None):
        hidden, h = self.gru(x, h)
        return self.linear(hidden), h


def _tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))


def from_weights(weights: dict) -> Net:
    """Build a ``Net`` of the weight's hidden size and copy all six arrays into it."""
    net = Net(
        weights["weight_ih"].shape[1],
        weights["weight_out"].shape[0],
        weights["weight_hh"].shape[1],
    )
    with torch.no_grad():
        for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            getattr(net.gru, name + "_l0").copy_(_tensor(weights[name]))
        net.linear.weight.copy_(_tensor(weights["weight_out"]))
        net.linear.bias.copy_(_tensor(weights["bias_out"]))
    return net


def to_weights(net: Net) -> dict:
    """Return float32 copies of all six arrays, using the checkpoint names."""
    with torch.no_grad():
        arrays = {
            "weight_ih": net.gru.weight_ih_l0,
            "weight_hh": net.gru.weight_hh_l0,
            "bias_ih": net.gru.bias_ih_l0,
            "bias_hh": net.gru.bias_hh_l0,
            "weight_out": net.linear.weight,
            "bias_out": net.linear.bias,
        }
        return {
            key: value.detach().cpu().numpy().astype(np.float32, copy=True)
            for key, value in arrays.items()
        }
