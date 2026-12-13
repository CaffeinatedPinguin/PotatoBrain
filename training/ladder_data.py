"""Memory-task batches for the difficulty ladder; NumPy only, ``test`` always refused."""

from __future__ import annotations

from typing import Any

import numpy as np

SPLITS = ("train", "val")
OBSERVATIONS = 38  # 32 key bits + 4 value bits + is_pair + is_query


def _check(split: str, start: int, count: int) -> None:
    if split == "test":
        raise ValueError("the test split is reserved for calibration and is always refused")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if start < 0 or count < 1:
        raise ValueError("start must be non-negative and count positive")


def batch(task: Any, split: str, start: int, count: int):
    """Return ``x (T, count, 38)`` float32 right-padded, ``query (count,)``, ``target (count,)``.

    ``T`` is the longest episode in the batch; ticks after an episode's query stay zero. The
    query index is the last real tick, so padding at the end never moves a query.
    """
    _check(split, start, count)
    episodes = [task.episode(split, start + index) for index in range(count)]
    width = max(episode.length for episode in episodes)
    x = np.zeros((width, count, OBSERVATIONS), dtype=np.float32)
    query, target = np.empty(count, dtype=np.int64), np.empty(count, dtype=np.int64)
    for index, episode in enumerate(episodes):
        x[: episode.length, index] = np.asarray(episode.observations(), dtype=np.float32)
        query[index] = episode.length - 1
        target[index] = episode.answer
    return x, query, target
