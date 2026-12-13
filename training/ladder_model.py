"""PyTorch ladder models: a plain GRU and three explicit key-value slot memories."""

from __future__ import annotations

import numpy as np
import torch

from training import init

KEYS, VALUES = 32, 4
OBSERVATIONS = KEYS + VALUES + 2
ARCHS = ("gru", "slots-rule", "slots-gate", "slots-bounded")
BOUNDED_SLOTS = 16
BOUND = 1.0 / 8.0
# One bounded row: int64 key, float32 value vector and int64 write age (see ``_bounded_reads``).
BOUNDED_ROW_BYTES = 8 + VALUES * 4 + 8


def state_bytes(arch: str, hidden: int, slots: int | None = None) -> int:
    """Inference state in bytes: the float32 GRU hidden vector plus the architecture memory."""
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}")
    if arch == "gru":
        memory = 0
    elif arch == "slots-bounded":
        memory = (BOUNDED_SLOTS if slots is None else slots) * BOUNDED_ROW_BYTES
    else:
        memory = KEYS * VALUES * 4
    return 4 * hidden + memory


class LadderNet(torch.nn.Module):
    """GRU over observations; slot architectures append a 4-wide memory read per tick.

    Rule slots write the current value at the current key only for pairs; gated slots mix it
    with ``sigmoid(linear(observation))`` every tick. Both read before writing and index a
    full ``32 x 4`` table by key, so fewer slots than keys is rejected. Bounded slots hold
    ``(key, value)`` pairs in at most ``slots`` rows and evict the least recently written one.
    """

    def __init__(self, arch: str, hidden: int = 64, slots: int | None = None) -> None:
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"unknown arch {arch!r}")
        default = BOUNDED_SLOTS if arch == "slots-bounded" else KEYS
        self.slots = default if slots is None else slots
        if arch == "slots-bounded":
            if not 1 <= self.slots <= KEYS:
                raise ValueError(f"slots must be in 1..{KEYS}")
        elif self.slots < KEYS:
            raise ValueError(f"slots must be at least {KEYS} (memory is indexed by key)")
        self.arch = arch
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
        if self.arch == "slots-bounded":
            return self._bounded_reads(x)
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

    @torch.no_grad()
    def _bounded_reads(self, x: torch.Tensor) -> torch.Tensor:
        """Content-addressed reads from ``self.slots`` ``(key, value)`` rows; ``(T, B, 4)``.

        A tick with ``is_pair`` writes the current key and value: an existing key keeps its
        row, otherwise a free row is used, otherwise the least recently written row is
        evicted. Reads happen before writes and are zero when the key is absent. Every tick
        runs one vectorised step over the whole batch; only the tick loop is sequential.
        """
        keys, values = x[..., :KEYS], x[..., KEYS:KEYS + VALUES]
        is_pair = x[..., KEYS + VALUES]
        batch, slots = x.shape[1], self.slots
        slot_keys = torch.full((batch, slots), -1, dtype=torch.long, device=x.device)
        slot_values = torch.zeros(batch, slots, VALUES, dtype=x.dtype, device=x.device)
        ages = torch.zeros(batch, slots, dtype=torch.long, device=x.device)
        clock = torch.zeros(batch, dtype=torch.long, device=x.device)
        reads = []
        for tick in range(x.shape[0]):
            key_block = keys[tick]
            key = key_block.argmax(dim=-1)  # the key block is one-hot
            valid = key_block.sum(dim=-1) > 0  # padded ticks carry no key
            match = (slot_keys == key.unsqueeze(-1)) & valid.unsqueeze(-1)
            reads.append((match.to(x.dtype).unsqueeze(-1) * slot_values).sum(dim=1))
            write = (is_pair[tick] > 0) & valid
            if not bool(write.any()):
                continue
            free = slot_keys < 0
            evictable = torch.where(free, torch.full_like(ages, torch.iinfo(torch.long).max), ages)
            target = torch.where(
                match.any(dim=-1), match.to(torch.long).argmax(dim=-1),
                torch.where(free.any(dim=-1), free.to(torch.long).argmax(dim=-1),
                            evictable.argmin(dim=-1)))
            clock = clock + write.to(torch.long)
            target = target.unsqueeze(-1)
            slot_keys = slot_keys.scatter(
                1, target,
                torch.where(write, key, slot_keys.gather(1, target).squeeze(-1)).unsqueeze(-1))
            take = target.unsqueeze(-1).expand(batch, 1, VALUES)
            written = torch.where(write.view(batch, 1, 1), values[tick].view(batch, 1, VALUES),
                                  slot_values.gather(1, take))
            slot_values = slot_values.scatter(1, take, written)
            new_age = torch.where(write, clock, ages.gather(1, target).squeeze(-1))
            ages = ages.scatter(1, target, new_age.unsqueeze(-1))
        return torch.stack(reads, dim=0)

    def forward(self, x: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """Logits ``(B, 4)`` gathered at each episode's query tick."""
        inputs = x if self.arch == "gru" else torch.cat([x, self._reads(x)], dim=-1)
        out, _ = self.gru(inputs)
        return self.linear(out[query, torch.arange(x.shape[1], device=x.device)])

    @torch.no_grad()
    def memory_reads(self, x: torch.Tensor) -> torch.Tensor:
        """The slot read at every tick; only meaningful for the slot architectures."""
        return self._reads(x)
