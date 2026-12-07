"""Evaluation of observation-only agents on the G-1 memory task."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from lab.env import SPLITS
from lab.mem_agents import (
    FirstPair,
    FixedOffset,
    FrequentKey,
    FullStore,
    LatchAutomaton,
    LastValue,
    RandomAgent,
    ReactiveAgent,
    SlotMemory,
)


def _check(split: str, episodes: int, experiment: str | None, experiments_dir: Path | str | None) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        if experiment is None or not re.fullmatch(r"EXP-\d{3}", experiment):
            raise ValueError("the test split needs experiment='EXP-NNN'")
        directory = Path(experiments_dir or Path(__file__).resolve().parent.parent / "docs" / "experiments")
        if not any(directory.glob(f"{experiment}-*.md")):
            raise ValueError(f"no entry file {experiment}-*.md in {directory}")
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


def evaluate(task: Any, agent: Any, split: str, episodes: int, experiment: str | None = None,
             *, experiments_dir: Path | str | None = None) -> float:
    """Fraction of episodes answered correctly; ``test`` needs a registered ``experiment``."""
    _check(split, episodes, experiment, experiments_dir)
    return sum(_play(agent, task.episode(split, index)) for index in range(episodes)) / episodes


def evaluate_by_rewrite(task: Any, agent: Any, split: str, episodes: int, experiment: str | None = None,
                        *, experiments_dir: Path | str | None = None) -> dict[str, float | None]:
    """Effectiveness over all episodes and split by whether the queried key was overwritten.

    Keys: ``all``, ``rewritten`` (the queried key was overwritten) and ``kept`` (it was not);
    a group with no episodes is ``None`` instead of a fake average. ``test`` needs
    a registered ``experiment="EXP-NNN"``, exactly as in :func:`evaluate`.
    """
    _check(split, episodes, experiment, experiments_dir)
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


def _offset_hits(task: Any, split: str, episodes: int, offsets: range) -> dict[int, int]:
    """Hits of every offset in one pass: each episode is read once for all offsets."""
    hits = dict.fromkeys(offsets, 0)
    for index in range(episodes):
        episode = task.episode(split, index)
        for offset in offsets:
            position = episode.length - 1 - offset
            block = episode.observation(position)[task.keys:task.keys + task.values] if position >= 0 else ()
            hits[offset] += (block.index(1) if 1 in block else 0) == episode.answer
    return hits


def shortcut_table(task: Any, split: str, episodes: int, experiment: str | None = None,
                   *, experiments_dir: Path | str | None = None) -> dict[str, float]:
    """Accuracy of trivial observation-only shortcuts on one memory task.

    ``fixed_offset`` covers the positional offsets ``1`` to
    ``delay + spread + pairs + overwrites + 1``; one ``val`` pass counts them all and applies
    the best to ``split`` (the maximum for ``val``), never looking at ``test``. Every control
    is built with the task's ``keys`` and ``values``.
    """
    _check(split, episodes, experiment, experiments_dir)

    def score(agent: Any) -> float:
        return evaluate(task, agent, split, episodes, experiment, experiments_dir=experiments_dir)

    offsets = range(1, task.delay + task.spread + task.pairs + task.overwrites + 2)
    val_hits = _offset_hits(task, "val", episodes, offsets)
    return {
        "random": score(RandomAgent(0, task.keys, task.values)),
        "reactive": score(ReactiveAgent(task.keys, task.values)),
        "first_pair": score(FirstPair(task.keys, task.values)),
        "last_value": score(LastValue(task.keys, task.values)),
        "frequent_key": score(FrequentKey(task.keys, task.values)),
        "fixed_offset": (max(val_hits.values()) / episodes if split == "val"
                         else score(FixedOffset(max(val_hits, key=val_hits.get),
                                                task.keys, task.values))),
        "latch": score(LatchAutomaton(task.keys, task.values)),
        "slot4": score(SlotMemory(4, task.keys, task.values)),
        "full": score(FullStore(task.keys, task.values)),
    }
