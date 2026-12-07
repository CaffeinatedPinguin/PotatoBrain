"""Training batches and end-of-episode scores for E1, E2 and E2b."""

from __future__ import annotations

import numpy as np

from lab.e2 import E2
from lab.e2b import E2b
from lab.env import CueRecall

OBSERVATIONS = 6
TASKS = ("e1", "e2", "e2b")
SPLITS = ("train", "val")


def visible_symbols(x) -> np.ndarray:
    """The one-hot symbol shown on every tick and episode; ``(T, size)`` int64."""
    return np.argmax(np.asarray(x)[..., :4], axis=-1)


def batch(
    task: str,
    split: str,
    start: int,
    size: int,
    delay: int,
    decisions: int | None = None,
    first: int = 0,
):
    """Return ``x`` ``(T, size, 6)`` float32 and a score closure that hides the target.

    The score asks ``Episode.reward`` with E1's last action, E2's tick-0 action or E2b's
    action from the episode's hidden ``tau``, so the learner never sees the target and all
    environments share one credit rule. ``decisions`` and ``first`` narrow E2b's window only.
    """
    if task not in TASKS or split not in SPLITS or delay < 0 or size < 1:
        raise ValueError(f"bad batch arguments: {task!r}, {split!r}, {delay}, {size}")
    if decisions is not None and task != "e2b":
        raise ValueError("decisions only apply to e2b")
    if first != 0 and task != "e2b":
        raise ValueError("first only applies to e2b")
    if task == "e1":
        environment = CueRecall(delay, k=4)
    elif task == "e2":
        environment = E2(delay, k=4)
    else:
        environment = E2b(delay, k=4, decisions=decisions, first=first)
    ticks = delay + (2 if task == "e1" else 1)
    x = np.empty((ticks, size, OBSERVATIONS), dtype=np.float32)
    episodes = []
    for index in range(size):
        episode = environment.episode(split, start + index)
        episodes.append(episode)
        x[:, index] = np.asarray(
            [episode.observation(tick) for tick in range(ticks)], dtype=np.float32
        )

    def credited_tick(episode) -> int:
        if task == "e1":
            return episode.length - 1
        if task == "e2":
            return 0
        return episode.tau

    def score(actions) -> np.ndarray:
        actions = np.asarray(actions)
        if actions.shape[1:] != (size,):
            raise ValueError(f"actions must have shape (T, {size})")
        return np.asarray(
            [
                episode.reward(episode.length - 1, int(actions[credited_tick(episode), index]))
                for index, episode in enumerate(episodes)
            ],
            dtype=np.float32,
        )

    return x, score
