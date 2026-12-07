"""``torch.nn.GRU`` reference path: loads exactly the NumPy arrays from :mod:`bench.gru`."""

from __future__ import annotations

import numpy as np
import torch

from . import gru

_TORCH_KEYS = {
    "weight_ih": "weight_ih_l0",
    "weight_hh": "weight_hh_l0",
    "bias_ih": "bias_ih_l0",
    "bias_hh": "bias_hh_l0",
}


def configure(threads: int) -> None:
    """Make the thread setting real before any inference."""
    torch.set_num_threads(threads)


def _module(params: dict[str, np.ndarray]) -> torch.nn.GRU:
    module = torch.nn.GRU(gru.INPUTS, gru.HIDDEN, bias=True)
    with torch.no_grad():
        for source, target in _TORCH_KEYS.items():
            getattr(module, target).copy_(torch.from_numpy(np.ascontiguousarray(params[source])))
    module.eval()
    return module


def _tensor(value: object) -> torch.Tensor:
    """NumPy rows are converted here (once per tick); an already prepared tensor is reused."""
    if isinstance(value, torch.Tensor):
        return value
    return torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))


def _numpy(value: object) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


class _SharedStep:
    """One module and one head tensor per run; ``step`` only multiplies and activates."""

    def __init__(self, params: dict[str, np.ndarray]) -> None:
        self._module = _module(params)
        self._weight_out = torch.from_numpy(np.ascontiguousarray(params["weight_out"]))
        self._bias_out = torch.from_numpy(np.ascontiguousarray(params["bias_out"]))

    def start(self, h0: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(h0, dtype=np.float32)).clone()

    @torch.inference_mode()
    def step(self, x: object, h: object) -> tuple[torch.Tensor, torch.Tensor]:
        row = _tensor(x)
        hidden = _tensor(h)
        output, next_hidden = self._module(row.unsqueeze(0), hidden.unsqueeze(0))
        output = output.squeeze(0)
        next_hidden = next_hidden.squeeze(0)
        return output @ self._weight_out.T + self._bias_out, next_hidden


class _IndividualStep:
    """One module and one head tensor per agent; each tick loops with batch 1."""

    def __init__(self, weights: list[dict[str, np.ndarray]]) -> None:
        self._agents = [
            (
                _module(params),
                torch.from_numpy(np.ascontiguousarray(params["weight_out"])),
                torch.from_numpy(np.ascontiguousarray(params["bias_out"])),
            )
            for params in weights
        ]

    def start(self, h0: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(h0, dtype=np.float32)).clone()

    @torch.inference_mode()
    def step(self, x: object, h: object) -> tuple[torch.Tensor, torch.Tensor]:
        rows = _tensor(x)
        hidden = _tensor(h)
        outputs = []
        next_hidden = []
        for index, (module, weight_out, bias_out) in enumerate(self._agents):
            output, agent_hidden = module(
                rows[index : index + 1].unsqueeze(0),
                hidden[index : index + 1].unsqueeze(0),
            )
            outputs.append(output.squeeze(0) @ weight_out.T + bias_out)
            next_hidden.append(agent_hidden.squeeze(0))
        return torch.cat(outputs, dim=0), torch.cat(next_hidden, dim=0)


def prepare(
    weights: dict[str, np.ndarray] | list[dict[str, np.ndarray]], layout: str
) -> object:
    """Same contract as :func:`bench.gru.prepare`, backed by ``torch.nn.GRU``."""
    if layout == "shared":
        return _SharedStep(weights)  # type: ignore[arg-type]
    if layout == "individual":
        return _IndividualStep(weights)  # type: ignore[arg-type]
    raise ValueError(f"unknown weights layout {layout!r}")


def forward(
    weights: dict[str, np.ndarray] | list[dict[str, np.ndarray]],
    inputs: np.ndarray,
    h0: np.ndarray,
    layout: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference loop over :func:`prepare`; converts to NumPy for the parity tests."""
    step = prepare(weights, layout)
    hidden = step.start(h0)
    outputs = np.empty((inputs.shape[0], inputs.shape[1], gru.OUTPUTS), dtype=np.float32)
    for tick in range(inputs.shape[0]):
        row, hidden = step.step(inputs[tick], hidden)  # type: ignore[attr-defined]
        outputs[tick] = _numpy(row)
    return outputs, _numpy(hidden)
