"""P3: hierarchical planning with subgoals discovered from simpler solved tasks.

The world is the P2 16-bit chain (8 chain bits, one trigger, spare bits, 8 distractor rules). A
task gives a start and a full goal item. Flat planners search the whole horizon; the hierarchical
planner first reaches conditions learned from successful shorter plans, then plans from there.

The resident sees items, operations and goals only. ``discover`` reads successful plans and the
items along them, never the rules, the bit roles or the horizon. A candidate subgoal is the set of
literals ``(bit, value)`` that changed at an intermediate step; the library keeps conditions
reached in at least ``MIN_SUPPORT`` tasks and the planner reaches them from the least to the most
specific.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from lab.env import SPLITS, derive_seed
from lab.skill_backward import (BITS, Goal, IdealModel, Task, backward_plan, backward_world,
                                forward_plan, reaches)

HORIZON, DISTRACTORS, BUDGET, MIN_SUPPORT = 8, 8, 128, 2
DISCOVERY_DEPTHS, DISCOVERY_TASKS = (2, 3, 4, 5), 8
PLANNERS = ("forward", "backward", "hierarchy", "goal-split", "hierarchy-random", "oracle")
UNKNOWN = "unknown"


@dataclass(frozen=True)
class Subgoal:
    """A condition and the number of successful plans that reached it."""

    goal: Goal
    support: int


def _check(split: str, index: int) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def chain_world(split: str, index: int):
    """The P2 16-bit chain world shared by discovery and evaluation tasks."""
    return backward_world(split, index, HORIZON, DISTRACTORS)


def prefix_tasks(split: str, index: int, depth: int, count: int, seed: int = 0) -> list[Task]:
    """Tasks whose unique shortest plan is the first ``depth`` chain operations.

    Bits after ``depth`` start at their goal values, so a shorter task stops at ``depth``.
    ``count`` is not part of the seed, so a smaller list is a prefix of the larger list.
    """
    _check(split, index)
    if not isinstance(depth, int) or not 1 <= depth <= HORIZON:
        raise ValueError(f"depth must be between 1 and {HORIZON}")
    if not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    env, bits, ops, values = chain_world(split, index)
    rng = random.Random(derive_seed("skill-hierarchy-tasks", split, index, depth, seed))
    found = []
    for _ in range(count):
        start = [rng.randrange(2) for _ in range(BITS)]
        for position, bit in enumerate(bits[:depth]):
            start[bit] = 1 - values[position]
        for position in range(depth, HORIZON):
            start[bits[position]] = values[position]
        start[bits[HORIZON]] = env.rules[ops[0]].value
        goal = list(start)
        for position, bit in enumerate(bits[:depth]):
            goal[bit] = values[position]
        found.append(Task(tuple(start), tuple(goal), depth, tuple(bits[:depth])))
    return found


def full_goal(task: Task) -> Goal:
    """The task goal as constraints on every bit; planners receive only this and the start."""
    return Goal(tuple(range(len(task.start))), task.goal)


def other_tasks(split: str, index: int, count: int, seed: int = 0) -> list[Task]:
    """Discovery tasks with random starts and random goals, reachable by a random 1..5 op walk.

    The control for the crafted prefix tasks: nothing ties these tasks to the hard task's chain
    prefixes, and the resident still sees only their starts, goals and operation results.
    """
    _check(split, index)
    if not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    env, _, _, _ = chain_world(split, index)
    rng = random.Random(derive_seed("skill-hierarchy-other", split, index, seed))
    found = []
    while len(found) < count:
        start = tuple(rng.randrange(2) for _ in range(BITS))
        goal = start
        for _ in range(rng.randint(1, 5)):
            goal = env.apply(goal, rng.randrange(len(env.rules)))
        if goal != start:
            found.append(Task(start, goal, 0, ()))
    return found


def goal_split(start, goal, seed: int = 0) -> list[Subgoal]:
    """Split the goal delta into random parts and shuffle them; a no-discovery control.

    The parts are chosen from the goal itself, so they need no successful plan; the seeded order
    replaces the chain order that the nested prefix tasks provide.
    """
    delta = [(bit, goal[bit]) for bit in range(len(start)) if start[bit] != goal[bit]]
    rng = random.Random(derive_seed("skill-hierarchy-split", seed, start, goal))
    rng.shuffle(delta)
    size = max(1, len(delta) // 4)
    parts = [delta[position:position + size] for position in range(0, len(delta), size)]
    return [Subgoal(Goal(tuple(bit for bit, _ in part), tuple(value for _, value in part)), 0)
            for part in parts]


def discover(model, tasks: list[Task], budget: int = BUDGET,
             min_support: int = MIN_SUPPORT) -> tuple[list[Subgoal], dict]:
    """Subgoals from intermediate conditions of successful plans, with the discovery cost.

    ``model`` exposes ``ops`` and ``predict`` only. A condition is the tuple of ``(bit, value)``
    pairs that differ from the task start at an intermediate state; its support is the number of
    tasks that reached it. More specific conditions come first.
    """
    if budget < 1 or min_support < 1:
        raise ValueError("budget and min_support must be positive")
    started, nodes, solved, steps = time.process_time_ns(), 0, 0, 0
    support: Counter = Counter()
    for task in tasks:
        path, expanded = forward_plan(model, task.start, full_goal(task), budget)
        nodes += expanded
        if path is None:
            continue
        solved, steps = solved + 1, steps + len(path)
        item, reached = task.start, set()
        for op in path[:-1]:
            item = model.predict(item, op)
            changed = tuple((bit, value) for bit, value in enumerate(item)
                            if value != task.start[bit])
            if changed:
                reached.add(changed)
        for changed in reached:
            support[changed] += 1
    library = [Subgoal(Goal(tuple(bit for bit, _ in changed),
                            tuple(value for _, value in changed)), count)
               for changed, count in support.items() if count >= min_support]
    library.sort(key=lambda item: (-len(item.goal.bits), -item.support,
                                   item.goal.bits, item.goal.values))
    return library, {"tasks": len(tasks), "solved": solved, "nodes": nodes,
                     "ms": (time.process_time_ns() - started) / 1e6, "experiences": steps,
                     "candidates": len(support), "library": len(library)}


def hierarchical_plan(model, start, goal: Goal, subgoals: list[Subgoal],
                      limit: int, ordered: bool = False) -> tuple[list[int] | None, int]:
    """Reach the subgoals in turn, then the goal, under one node budget.

    ``ordered`` keeps the given order (the goal-split control); otherwise the least specific
    condition is reached first.
    """
    used, current, plan = 0, start, []
    chosen = subgoals if ordered else sorted(
        subgoals, key=lambda item: (len(item.goal.bits), item.goal.bits))
    for subgoal in chosen:
        remaining = limit - used
        if remaining <= 0:
            return None, used
        path, expanded = forward_plan(model, current, subgoal.goal, remaining)
        used += expanded
        if path is None:
            return None, used
        plan += path
        for op in path:
            current = model.predict(current, op)
    tail, expanded = forward_plan(model, current, goal, limit - used)
    return (plan + tail, used + expanded) if tail is not None else (None, used + expanded)


def true_waypoints(split: str, index: int, task: Task) -> list[Subgoal]:
    """The true states after two, four and six chain steps; the oracle control only."""
    env, _, ops, _ = chain_world(split, index)
    item, states = task.start, []
    for op in ops[:HORIZON]:
        item = env.apply(item, op)
        states.append(item)
    return [Subgoal(Goal(tuple(range(BITS)), states[step - 1]), 0) for step in (2, 4, 6)]


def _search(planner: str, env, model, task: Task, goal: Goal, budget: int,
            prefix: list[Subgoal], other: list[Subgoal], split: str, index: int, seed: int):
    started = time.process_time_ns()
    if planner == "forward":
        path, nodes = forward_plan(model, task.start, goal, budget)
    elif planner == "backward":
        path, nodes = backward_plan(model, task.start, goal, budget)
    elif planner == "goal-split":
        path, nodes = hierarchical_plan(model, task.start, goal,
                                        goal_split(task.start, task.goal, seed), budget, True)
    else:
        chosen = {"hierarchy": prefix, "hierarchy-random": other}.get(
            planner, true_waypoints(split, index, task))
        path, nodes = hierarchical_plan(model, task.start, goal, chosen, budget)
    elapsed = time.process_time_ns() - started
    hit = path is not None and reaches(env, task, goal, path)
    return hit, nodes, elapsed


def evaluate(split: str = "val", worlds: int = 10, tasks: int = 8, seeds=(0, 1, 2),
             budget: int = BUDGET, discovery_depths=DISCOVERY_DEPTHS,
             discovery_tasks: int = DISCOVERY_TASKS, min_support: int = MIN_SUPPORT, *,
             commit: str = UNKNOWN, dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    """Run every planner on held-out tasks after one discovery pass per world."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; no P3 experiment is registered")
    if worlds < 1 or tasks < 1 or discovery_tasks < 1 or not seeds:
        raise ValueError("worlds, tasks, discovery tasks and seeds must be positive")
    if budget < 1 or min_support < 1 or not discovery_depths:
        raise ValueError("budget and min_support must be positive and depths non-empty")
    rows, discovery = [], []
    for index in range(worlds):
        env, _, _, _ = chain_world(split, index)
        model = IdealModel(env)
        prefix_training = [task for depth in discovery_depths
                           for task in prefix_tasks(split, index, depth, discovery_tasks)]
        other_training = other_tasks(split, index, len(prefix_training))
        libraries, stats = {}, {}
        for source, training in (("prefix", prefix_training), ("other", other_training)):
            libraries[source], stats[source] = discover(model, training, budget, min_support)
            stats[source].update(source=source, world=index, subgoals=[
                {"bits": list(subgoal.goal.bits), "values": list(subgoal.goal.values),
                 "support": subgoal.support} for subgoal in libraries[source]])
            discovery.append(stats[source])
        for seed in seeds:
            generated = prefix_tasks(split, index, HORIZON, tasks, seed)
            for planner in PLANNERS:
                cells = [_search(planner, env, model, task, full_goal(task), budget,
                                 libraries["prefix"], libraries["other"], split, index, seed)
                         for task in generated]
                rows.append({"world": index, "seed": seed, "planner": planner,
                             "tasks": len(cells), "solved": sum(cell[0] for cell in cells)
                             / len(cells), "nodes": sum(cell[1] for cell in cells) / len(cells),
                             "ms": sum(cell[2] for cell in cells) / len(cells) / 1e6})
    summary = []
    for planner in PLANNERS:
        cells = [row for row in rows if row["planner"] == planner]
        total = sum(row["tasks"] for row in cells)
        summary.append({"planner": planner, "tasks": total,
                        "solved": sum(row["solved"] * row["tasks"] for row in cells) / total,
                        "nodes": sum(row["nodes"] * row["tasks"] for row in cells) / total,
                        "ms": sum(row["ms"] * row["tasks"] for row in cells) / total})
    found = {}
    for source in ("prefix", "other"):
        cells = [item for item in discovery if item["source"] == source]
        total = sum(item["tasks"] for item in cells)
        found[source] = {"tasks": total,
                         "solved": sum(item["solved"] for item in cells) / total,
                         "nodes": sum(item["nodes"] for item in cells) / total,
                         "ms": sum(item["ms"] for item in cells) / total,
                         "experiences": sum(item["experiences"] for item in cells),
                         "candidates": sum(item["candidates"] for item in cells),
                         "library": sum(item["library"] for item in cells)}
    return {"split": split, "worlds": worlds, "tasks": tasks, "seeds": list(seeds),
            "budget": budget, "horizon": HORIZON, "distractors": DISTRACTORS,
            "discovery_depths": list(discovery_depths),
            "discovery_tasks": discovery_tasks, "min_support": min_support,
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "discovery": discovery, "discovery_summary": found,
            "results": rows, "summary": summary}


def _ints(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m lab.skill_hierarchy",
                                     description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    for name, default in (("worlds", "10"), ("tasks", "8"), ("seeds", "0,1,2"),
                          ("budget", str(BUDGET)),
                          ("discovery-depths", ",".join(map(str, DISCOVERY_DEPTHS))),
                          ("discovery-tasks", str(DISCOVERY_TASKS)),
                          ("min-support", str(MIN_SUPPORT)), ("commit", UNKNOWN),
                          ("image", UNKNOWN)):
        parser.add_argument(f"--{name}", default=default)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--out", required=True)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = evaluate(args.split, int(args.worlds), int(args.tasks), _ints(args.seeds),
                          int(args.budget), _ints(args.discovery_depths),
                          int(args.discovery_tasks), int(args.min_support),
                          commit=args.commit, dirty=args.dirty, image=args.image)
    except ValueError as error:
        print(f"lab.skill_hierarchy: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
