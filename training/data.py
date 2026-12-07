"""Cue-recall batches for the E1 training loop (NumPy + ``lab.env``)."""

from __future__ import annotations

import numpy as np

from lab.env import CueRecall

OBSERVATIONS = 6
SPLITS = ("train", "val")


def batch(split: str, start: int, size: int, delay: int, inputs: int = 6):
    """Return ``x`` ``(delay + 2, size, inputs)`` float32 and ``targets`` int64 ``(size,)``.

    Episodes are ``start .. start + size - 1`` of ``CueRecall(delay, k=4)``; the six
    observation fields go into the first columns and the rest stay zero. Only the
    ``train`` and ``val`` splits exist here, so ``test`` can never leak into training.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if inputs < OBSERVATIONS:
        raise ValueError(f"inputs must be at least {OBSERVATIONS}")
    environment = CueRecall(delay, k=4)
    x = np.zeros((delay + 2, size, inputs), dtype=np.float32)
    targets = np.empty(size, dtype=np.int64)
    for index in range(size):
        episode = environment.episode(split, start + index)
        x[:, index, :OBSERVATIONS] = np.asarray(episode.observations(), dtype=np.float32)
        targets[index] = episode.cue
    return x, targets
