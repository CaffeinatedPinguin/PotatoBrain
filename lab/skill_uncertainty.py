"""P5 screening: one operation's rule is drawn from two known hypotheses.

The S0 world with one ambiguous operation: both hypotheses flip the same target bit when the shared
condition bit is 0 or 1, so exactly one fires. Both rule sets and the prior are given (learning them
is S0/S1) and the agent never sees the drawn variant. ``cheap`` and ``expensive`` share rules, tasks
and draws and differ only in the step limit, the error cost.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from collections import namedtuple
from pathlib import Path

from lab.env import SPLITS, derive_seed
from lab.skill import OPS, Item, Rule, World, items, world
from lab.skill_agents import RandomAgent
from lab.skill_tasks import shortest_path

COSTS = ("cheap", "expensive")
SLACK = {"cheap": 3, "expensive": 1}  # steps above the two-step optimum
PRIOR = 0.8  # probability that hypothesis 0 is drawn
MAX_NODES = 256  # the whole 8-bit state space
AGENTS = ("most_likely", "informative", "knows", "random")
Task = namedtuple("Task", "start goal limit")


def pair(split: str, index: int) -> tuple[int, tuple[Rule, Rule], tuple[World, World]]:
    """The ambiguous operation, its hypotheses (highest prior first) and the two full worlds."""
    base = world(split, index)
    for op in random.Random(derive_seed("skill-uncertainty-op", split, index)).sample(range(OPS), OPS):
        condition, target = base.rules[op].condition, base.rules[op].target
        owner = next(other for other in range(OPS) if base.rules[other].target == condition)
        if base.rules[owner].condition == target:  # one order would lose its second step
            continue
        hypotheses = (Rule(condition, 0, target), Rule(condition, 1, target))
        rules, models = list(base.rules), []
        for rule in hypotheses:
            rules[op] = rule
            models.append(World(tuple(rules)))
        return op, hypotheses, (models[0], models[1])
    raise ValueError(f"world {index} of {split!r} has no usable ambiguous operation")


def tasks(split: str, index: int, cost: str, count: int) -> list[Task]:
    """Up to ``count`` two-step tasks whose shortest paths differ in the first operation."""
    if cost not in COSTS:
        raise ValueError(f"unknown cost {cost!r}; available: {', '.join(COSTS)}")
    if not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    _, hypotheses, models = pair(split, index)
    condition, target = hypotheses[0].condition, hypotheses[0].target
    rules = world(split, index).rules
    owner = next(op for op in range(OPS) if rules[op].target == condition)
    starts = [item for item in items() if item[condition] == 1 and item[target] == 0
              and item[rules[owner].condition] == rules[owner].value]
    random.Random(derive_seed("skill-uncertainty-tasks", split, index)).shuffle(starts)
    found: list[Task] = []
    for start in starts:
        goal = list(start)
        goal[condition], goal[target] = 0, 1
        first, second = (shortest_path(models[h], start, tuple(goal)) for h in (0, 1))
        if (first is None or second is None or len(first) != 2 or len(second) != 2
                or first[0] == second[0]):
            continue
        found.append(Task(start, tuple(goal), 2 + SLACK[cost]))
        if len(found) >= count:
            break
    return found


def _plan(model: World, item: Item, goal: Item) -> tuple[list[int] | None, int]:
    if item == goal:
        return [], 0
    paths, queue, expanded = {item: []}, [item], 0
    for node in queue:
        if expanded >= MAX_NODES:
            break
        expanded += 1
        for op in range(OPS):
            nxt = model.apply(node, op)
            if nxt not in paths:
                paths[nxt] = paths[node] + [op]
                if nxt == goal:
                    return paths[nxt], expanded
                queue.append(nxt)
    return None, expanded


class _HypothesisAgent:
    def __init__(self, models, seed: int = 0) -> None:
        self.models, self.alive = tuple(models), list(range(len(models)))
        self.rng, self.nodes, self.info = random.Random(seed), 0, 0

    def observe(self, item: Item, op: int, result: Item) -> None:
        self.alive = [h for h in self.alive if self.models[h].apply(item, op) == result] or self.alive

    def _plan(self, h: int, item: Item, goal: Item) -> list[int] | None:
        path, nodes = _plan(self.models[h], item, goal)
        self.nodes += nodes
        return path


class MostLikelyAgent(_HypothesisAgent):
    """(a): plan under the most probable surviving hypothesis and replan after an error."""

    def act(self, item: Item, goal: Item) -> int:
        path = self._plan(self.alive[0], item, goal)
        return path[0] if path else self.rng.randrange(OPS)


class InformativeAgent(_HypothesisAgent):
    """(b): when the hypotheses disagree on the first plan step, take the probing action first."""

    def act(self, item: Item, goal: Item) -> int:
        if item == goal:
            return 0
        plans = [self._plan(h, item, goal) for h in self.alive]
        usable = [path for path in plans if path]
        if not usable:
            return self.rng.randrange(OPS)
        firsts = {path[0] for path in usable}
        probe = [op for op in range(OPS)
                 if len({self.models[h].apply(item, op) for h in self.alive}) > 1]
        if len(firsts) > 1 and probe:
            self.info += 1
            return probe[0]
        self.info += int(bool(probe) and probe[0] == usable[0][0])
        return usable[0][0]


def play(name: str, models, true: int, task: Task, seed: int = 0) -> dict[str, int]:
    player = (RandomAgent(seed) if name == "random" else
              MostLikelyAgent((models[true],), seed) if name == "knows" else
              {"most_likely": MostLikelyAgent, "informative": InformativeAgent}[name](models, seed))
    item, steps = task.start, 0
    while steps < task.limit and item != task.goal:
        op = player.act(item, task.goal)
        result = models[true].apply(item, op)
        player.observe(item, op, result)
        item, steps = result, steps + 1
    return {"solved": int(item == task.goal), "steps": steps,
            "nodes": getattr(player, "nodes", 0), "info": getattr(player, "info", 0)}


def evaluate(split, cost, worlds, count, seeds, *, commit="unknown", dirty="unknown",
             image="unknown"):
    """Every agent, seed and world; each row is the mean per episode over its tasks."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; no P5 experiment is registered")
    if cost not in COSTS:
        raise ValueError(f"unknown cost {cost!r}; available: {', '.join(COSTS)}")
    if worlds < 1 or count < 1:
        raise ValueError("worlds and count must be positive integers")
    seeds = tuple(seeds)
    if not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of integers")
    started, rows = time.process_time(), []
    for seed in seeds:
        for name in AGENTS:
            totals = {"tasks": 0, "solved": 0, "steps": 0, "nodes": 0, "info": 0}
            for w in range(worlds):
                models = pair(split, w)[2]
                for position, task in enumerate(tasks(split, w, cost, count)):
                    draw = random.Random(derive_seed("skill-uncertainty-variant",
                                                     split, w, position)).random()
                    result = play(name, models, int(draw >= PRIOR), task, seed)
                    totals["tasks"] += 1
                    for key in ("solved", "steps", "nodes", "info"):
                        totals[key] += result[key]
            total = totals["tasks"]
            rows.append({"cost": cost, "agent": name, "seed": seed, "tasks": total,
                         **{key: totals[key] / total if total else None
                            for key in ("solved", "steps", "nodes", "info")}})
    return {"split": split, "cost": cost, "worlds": worlds, "tasks": count,
            "seeds": list(seeds), "prior": PRIOR, "slack": SLACK[cost],
            "agents": list(AGENTS), "cpu_s": round(time.process_time() - started, 3),
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "results": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.skill_uncertainty", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--cost", choices=COSTS, required=True)
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--tasks", type=int, default=1)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--dirty", default="unknown")
    parser.add_argument("--image", default="unknown")
    parser.add_argument("--out", required=True)
    try:
        args = parser.parse_args(argv)
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        report = evaluate(args.split, args.cost, args.worlds, args.tasks, seeds,
                          commit=args.commit, dirty=args.dirty, image=args.image)
    except ValueError as error:
        print(f"lab.skill_uncertainty: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
