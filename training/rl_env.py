"""Training batches and end-of-episode scores for E1 and E2."""

from __future__ import annotations

import numpy as np

from lab.e2 import E2
from lab.env import CueRecall

OBSERVATIONS = 6
TASKS = ("e1", "e2")
SPLITS = ("train", "val")


def batch(task: str, split: str, start: int, size: int, delay: int):
    """Return ``x`` ``(T, size, 6)`` float32 and a score closure that hides the target.

    The score asks ``Episode.reward`` with E1's last action or E2's tick-0 action, so the
    learner never sees the target and both environments share one credit rule.
    """
    if task not in TASKS or split not in SPLITS or delay < 0 or size < 1:
        raise ValueError(f"bad batch arguments: {task!r}, {split!r}, {delay}, {size}")
    environment = CueRecall(delay, k=4) if task == "e1" else E2(delay, k=4)
    ticks = delay + (2 if task == "e1" else 1)
    x = np.empty((ticks, size, OBSERVATIONS), dtype=np.float32)
    episodes = []
    for index in range(size):
        episode = environment.episode(split, start + index)
        episodes.append(episode)
        x[:, index] = np.asarray(
            [episode.observation(tick) for tick in range(ticks)], dtype=np.float32
        )
    credited = -1 if task == "e1" else 0

    def score(actions) -> np.ndarray:
        actions = np.asarray(actions)
        if actions.shape[1:] != (size,):
            raise ValueError(f"actions must have shape (T, {size})")
        return np.asarray(
            [
                episode.reward(episode.length - 1, int(actions[credited, index]))
                for index, episode in enumerate(episodes)
            ],
            dtype=np.float32,
        )

    return x, score
