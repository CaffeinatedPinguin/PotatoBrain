"""P4 failure screening: does a memory of failed plans help beyond observing the result?

The feature model already returns the observed result for an exactly seen ``(item, operation)`` pair,
so a memory of failed pairs (variant b) only duplicates its exact table and is not run. The counted
variant (c) suppresses a predicted flip pattern only while failures outnumber its confirmations.
``ideal`` (d) plans with the true rules. Errors and repeats are counted on a separate base model fed
the same observations, so every variant uses one definition; ``suppressed`` and
``suppressed_correct`` count withheld predictions and how many of them were right.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from pathlib import Path

from lab.env import SPLITS
from lab.skill import Item, world
from lab.skill_agents import IdealAgent, ModelAgent
from lab.skill_eval import _peak_rss_kib
from lab.skill_tasks import practice, tasks as make_tasks

AGENTS = ("replan", "general", "ideal")
FIELDS = ("solved", "errors", "repeated", "suppressed", "suppressed_correct",
          "decisions", "experiences", "nodes", "memory")


def _flips(before: Item, after: Item) -> tuple[int, ...]:
    return tuple(int(a != b) for a, b in zip(before, after))


class GeneralFailureAgent(ModelAgent):
    """(c) Count failures and confirmations per (operation, predicted flip pattern).

    A prediction is withheld only while failures outnumber confirmations, so a later correct
    prediction of the same pattern lifts the suppression.
    """

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.observed: dict[tuple[int, tuple[int, ...]], tuple[int, int]] = {}

    def record(self, item: Item, op: int, predicted: Item, actual: Item) -> None:
        key = (op, _flips(item, predicted))
        failures, confirmations = self.observed.get(key, (0, 0))
        self.observed[key] = ((failures + 1, confirmations) if predicted != actual
                              else (failures, confirmations + 1))

    def predict(self, item: Item, op: int) -> Item | None:
        result = super().predict(item, op)
        if result is None or item in self._results.get(op, {}):
            return result  # no prediction, or an exact observed pair
        failures, confirmations = self.observed.get((op, _flips(item, result)), (0, 0))
        return None if failures > confirmations else result


def play(env, agent, base, tasks, limit: int) -> dict:
    """Play ``tasks`` while learning; measure every prediction against the base model."""
    stats = dict.fromkeys(FIELDS, 0)
    signatures = set()
    for task in tasks:
        item = task.start
        for _ in range(limit):
            if item == task.goal:
                break
            op = agent.act(item, task.goal)
            stats["nodes"] += getattr(agent, "nodes", 0)
            base_predicted = base.predict(item, op)
            result = env.apply(item, op)
            predicted = agent.predict(item, op)
            if base_predicted is not None:
                if base_predicted != result:
                    stats["errors"] += 1
                    signature = (op, _flips(item, base_predicted), _flips(item, result))
                    stats["repeated"] += signature in signatures
                    signatures.add(signature)
                if predicted is None:
                    stats["suppressed"] += 1
                    stats["suppressed_correct"] += base_predicted == result
            record = getattr(agent, "record", None)
            if record is not None and base_predicted is not None:
                record(item, op, base_predicted, result)
            agent.observe(item, op, result)
            base.observe(item, op, result)
            stats["decisions"] += 1
            stats["experiences"] += 1
            item = result
        stats["solved"] += item == task.goal
    stats["memory"] = len(agent.observed) if hasattr(agent, "observed") else 0
    return stats


def summarize(rows):
    """Per (depth, practice, agent) medians over worlds and seeds."""
    cells = {}
    for row in rows:
        cells.setdefault((row["depth"], row["practice"], row["agent"]), []).append(row)
    summary = []
    for (depth, size, name), group in sorted(cells.items()):
        entry = {"depth": depth, "practice": size, "agent": name, "cells": len(group)}
        for field in FIELDS:
            entry[f"{field}_median"] = statistics.median(row[field] for row in group)
        entry["solved_min"] = min(row["solved"] for row in group)
        entry["solved_max"] = max(row["solved"] for row in group)
        summary.append(entry)
    return summary


def evaluate(split, worlds, count, depths, practices, seeds, agents=AGENTS, *,
             commit="unknown", dirty="unknown", image="unknown"):
    """Run every variant on the same worlds, tasks and practice pairs; return rows and summary."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; no P4 experiment is registered")
    if worlds < 1 or count < 1 or not depths or min(depths) < 1:
        raise ValueError("worlds, task count and depths must be positive")
    if not practices or min(practices) < 0:
        raise ValueError("practice must be non-negative")
    if not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of integers")
    if not agents or any(name not in AGENTS for name in agents):
        raise ValueError(f"unknown agents; available: {', '.join(AGENTS)}")
    rows = []
    for depth in depths:
        environments = {w: world(split, w) for w in range(worlds)}
        generated = {w: make_tasks(split, w, depth, count) for w in range(worlds)}
        for size in practices:
            pairs = {w: practice(split, w, size) for w in range(worlds)}
            for seed in seeds:
                for name in agents:
                    stats = dict.fromkeys(FIELDS, 0)
                    tasks_played = 0
                    for w in range(worlds):
                        env, tasks = environments[w], generated[w]
                        agent = (IdealAgent(env, seed) if name == "ideal" else
                                 {"replan": ModelAgent, "general": GeneralFailureAgent}[name](seed))
                        base = ModelAgent(seed)
                        for item, op in pairs[w]:
                            result = env.apply(item, op)
                            agent.observe(item, op, result)
                            base.observe(item, op, result)
                        prepare = getattr(agent, "prepare", None)
                        if prepare is not None:
                            prepare()
                        base.prepare()
                        result = play(env, agent, base, tasks, 2 * depth)
                        tasks_played += len(tasks)
                        for field in FIELDS:
                            stats[field] += result[field]
                        stats["experiences"] += len(pairs[w])
                    rows.append({
                        "depth": depth, "practice": size, "seed": seed, "agent": name,
                        "tasks": tasks_played,
                        "solved": stats["solved"] / tasks_played if tasks_played else None,
                        **{field: stats[field] for field in FIELDS if field != "solved"}})
    return {"split": split, "worlds": worlds, "tasks": count, "depths": list(depths),
            "practice": list(practices), "seeds": list(seeds), "agents": list(agents),
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "peak_rss_kib": _peak_rss_kib(),
            "results": rows, "summary": summarize(rows)}


def main(argv=None):
    """Run the screening into ``--out`` (default ``lab/runs/p4-failure-val.json``)."""
    parser = argparse.ArgumentParser(prog="python -m lab.skill_failure", description=__doc__)
    parser.add_argument("--out", default="lab/runs/p4-failure-val.json")
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--dirty", choices=("yes", "no", "unknown"), default="unknown")
    parser.add_argument("--image", default="unknown")
    args = parser.parse_args(argv)
    try:
        report = evaluate("val", 30, 4, [4], [0, 8, 16, 32], [0, 1, 2], agents=AGENTS,
                          commit=args.commit, dirty=args.dirty, image=args.image)
    except ValueError as error:
        print(f"lab.skill_failure: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
