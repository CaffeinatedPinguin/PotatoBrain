"""PyTorch ladder models: a plain GRU and two explicit key-value slot memories."""

from __future__ import annotations

import numpy as np
import torch

from training import init

KEYS, VALUES = 32, 4
OBSERVATIONS = KEYS + VALUES + 2
ARCHS = ("gru", "slots-rule", "slots-gate")
BOUND = 1.0 / 8.0


class LadderNet(torch.nn.Module):
    """GRU over observations; slot architectures append a 4-wide memory read per tick.

    Rule slots write the current value at the current key only for pairs; gated slots mix it
    with ``sigmoid(linear(observation))`` every tick. Both read before writing. The memory is
    a ``32 x 4`` table indexed by key, so fewer slots than keys is rejected.
    """

    def __init__(self, arch: str, hidden: int = 64, slots: int = KEYS) -> None:
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"unknown arch {arch!r}")
        if slots < KEYS:
            raise ValueError(f"slots must be at least {KEYS} (memory is indexed by key)")
        self.arch, self.slots = arch, slots
        inputs = OBSERVATIONS if arch == "gru" else OBSERVATIONS + VALUES
        self.gru = torch.nn.GRU(inputs, hidden)
        self.linear = torch.nn.Linear(hidden, VALUES)
        self.gate = torch.nn.Linear(OBSERVATIONS, 1) if arch == "slots-gate" else None

    @torch.no_grad()
    def copy_seed_weights(self, seed: int) -> "LadderNet":
        """Copy the NumPy ``init_weights`` arrays (plus a seeded gate) into this module."""
        weights = init.init_weights(seed, self.gru.input_size, VALUES, self.gru.hidden_size)
        for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            getattr(self.gru, name + "_l0").copy_(torch.from_numpy(weights[name]))
        self.linear.weight.copy_(torch.from_numpy(weights["weight_out"]))
        self.linear.bias.copy_(torch.from_numpy(weights["bias_out"]))
        if self.gate is not None:
            rng = np.random.default_rng(seed + 1)
            for target, shape in ((self.gate.weight, (1, OBSERVATIONS)), (self.gate.bias, (1,))):
                target.copy_(torch.from_numpy(rng.uniform(-BOUND, BOUND, shape).astype(np.float32)))
        return self

    def _reads(self, x: torch.Tensor) -> torch.Tensor:
        """Read at every tick, always before that tick's write; shape ``(T, B, 4)``."""
        key, value = x[..., :KEYS], x[..., KEYS:KEYS + VALUES]
        memory = torch.zeros(x.shape[1], KEYS, VALUES, dtype=x.dtype, device=x.device)
        reads = []
        for tick in range(x.shape[0]):
            slot = key[tick].unsqueeze(-1)  # (B, KEYS, 1)
            reads.append((memory * key[tick].unsqueeze(-1)).sum(dim=1))
            if self.arch == "slots-rule":
                slot = slot * x[tick, :, KEYS + VALUES].reshape(-1, 1, 1)
            else:
                slot = slot * torch.sigmoid(self.gate(x[tick])).reshape(-1, 1, 1)
            memory = memory * (1 - slot) + slot * value[tick].unsqueeze(1)
        return torch.stack(reads, dim=0)

    def forward(self, x: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """Logits ``(B, 4)`` gathered at each episode's query tick."""
        inputs = x if self.arch == "gru" else torch.cat([x, self._reads(x)], dim=-1)
        out, _ = self.gru(inputs)
        return self.linear(out[query, torch.arange(x.shape[1], device=x.device)])

    @torch.no_grad()
    def memory_reads(self, x: torch.Tensor) -> torch.Tensor:
        """The slot read at every tick; only meaningful for the two slot architectures."""
        return self._reads(x)
