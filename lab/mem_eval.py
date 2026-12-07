"""Evaluation of observation-only agents on the G-1 memory task."""

from __future__ import annotations

from typing import Any

from lab.env import SPLITS


def _check(split: str, episodes: int, allow_test: bool) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test" and not allow_test:
        raise ValueError("the test split needs allow_test=True")
    if episodes < 1:
        raise ValueError("episodes must be positive")


def _play(agent: Any, episode: Any) -> int:
    """Run one episode; the agent is reset first and sees observations and rewards only."""
    agent.reset()
    total = 0
    for tick in range(episode.length):
        reward = episode.reward(tick, agent.act(episode.observation(tick)))
        total += reward
        agent.observe(reward, tick == episode.length - 1)
    return total


def evaluate(task: Any, agent: Any, split: str, episodes: int, allow_test: bool = False) -> float:
    """Fraction of episodes answered correctly; ``test`` needs ``allow_test=True``."""
    _check(split, episodes, allow_test)
    return sum(_play(agent, task.episode(split, index)) for index in range(episodes)) / episodes


def evaluate_by_rewrite(
    task: Any, agent: Any, split: str, episodes: int, allow_test: bool = False
) -> dict[str, float | None]:
    """Effectiveness over all episodes and split by whether the queried key was overwritten.

    Keys: ``all``, ``rewritten`` (the queried key was overwritten) and ``kept`` (it was not);
    a group with no episodes is ``None`` instead of a fake average. ``test`` needs
    ``allow_test=True``, exactly as in :func:`evaluate`.
    """
    _check(split, episodes, allow_test)
    hits = {"all": 0, "rewritten": 0, "kept": 0}
    counts = {"all": 0, "rewritten": 0, "kept": 0}
    for index in range(episodes):
        episode = task.episode(split, index)
        group = "rewritten" if episode.rewritten else "kept"
        reward = _play(agent, episode)
        for name in ("all", group):
            hits[name] += reward
            counts[name] += 1
    return {name: (hits[name] / counts[name] if counts[name] else None) for name in hits}
