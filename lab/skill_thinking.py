"""p1: resumable search against a per-decision node limit in a changing skill world.

One tick is one decision. ``limit`` re-searches from the current item every tick with ``B``
expanded nodes and explores when no plan exists; ``resume`` keeps one BFS queue, spends ``B`` nodes
per tick and waits until a plan is found, then executes it; ``full`` runs BFS without a
per-decision limit (the 8-bit space caps it) and stops at the first plan. A world event flips one
targeted bit per tick, with the same draw for every variant.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from collections import deque
from pathlib import Path

from lab.env import derive_seed
from lab.skill import OPS, Item, composition_world, detour_world
from lab.skill_agents import ModelAgent
from lab.skill_tasks import composition_practice, composition_tasks, detour_tasks, practice

BUDGETS, PROBABILITIES = (4, 16, 64), (0.0, 1 / 16, 1 / 4)
VARIANTS, FAMILIES = ("limit", "resume", "full"), ("composition", "detour")
UNLIMITED, DEPTH, TICKS, PRACTICE = 256, 8, 96, 96  # 256 = no decision limit, not a per-tick scan


class Rules:
    """Perfect predictor for the ideal-rules control; it never observes or learns."""

    def __init__(self, env):
        self.env, self.tried = env, set()

    def predict(self, item: Item, op: int) -> Item:
        return self.env.apply(item, op)


class Searcher:
    """BFS over predicted results; ``step`` expands at most ``budget`` nodes."""

    def __init__(self, model, root: Item, goal: Item):
        self.model, self.root, self.goal = model, root, goal
        self.paths, self.queue, self.plan = {root: ()}, deque([root]), None
        self.expanded = self.last_nodes = 0

    def step(self, budget: int) -> bool:
        start = self.expanded
        while self.queue and self.expanded - start < budget:
            node = self.queue.popleft()
            self.expanded += 1
            for op in range(OPS):
                result = self.model.predict(node, op)
                if result is None or result in self.paths:
                    continue
                self.paths[result] = self.paths[node] + (op,)
                if result == self.goal:
                    self.plan, self.last_nodes = self.paths[result], self.expanded - start
                    return True
                self.queue.append(result)
        self.last_nodes = self.expanded - start
        return False


class Thinker:
    """The three variants; ``limit`` and ``full`` act every tick, ``resume`` may wait."""

    def __init__(self, model, budget: int, mode: str, seed: int = 0):
        self.model, self.budget, self.mode = model, budget, mode
        self.rng, self.search, self.plan, self.expected = random.Random(seed), None, (), None
        self.last_nodes = self.restarts = 0

    def _restart(self, item: Item, goal: Item) -> None:
        if self.search is not None:
            self.restarts += 1
        self.search, self.plan, self.expected = Searcher(self.model, item, goal), (), None

    def _act(self, item: Item) -> int:
        op, self.plan = self.plan[0], self.plan[1:]
        self.expected = self.model.predict(item, op)
        if not self.plan:
            self.search = None
        return op

    def decide(self, item: Item, goal: Item) -> int | None:
        self.last_nodes = 0
        if self.mode != "resume":
            self.search = Searcher(self.model, item, goal)
            self.search.step(self.budget)
            self.last_nodes = self.search.last_nodes
            if self.search.plan:
                return self.search.plan[0]
            untried = [op for op in range(OPS) if (item, op) not in getattr(self.model, "tried", ())]
            return self.rng.choice(untried or list(range(OPS)))
        if self.plan:
            if item != self.expected:
                self._restart(item, goal)
            else:
                return self._act(item)
        if self.search is None or self.search.root != item:
            self._restart(item, goal)
        self.search.step(self.budget)
        self.last_nodes = self.search.last_nodes
        if self.search.plan is None:
            return None
        self.plan, self.expected = self.search.plan, item
        return self._act(item)


def resume(model, budget):
    return Thinker(model, budget, "resume")


def _model(split: str, world: int, seed: int, env, family: str) -> ModelAgent:
    agent = ModelAgent(seed)
    pairs = (composition_practice(split, world, PRACTICE) if family == "composition"
             else practice(split, world, PRACTICE))
    for item, op in pairs:
        agent.observe(item, op, env.apply(item, op))
    agent.prepare()
    return agent


def _events(split: str, world: int, position: int, active: tuple[int, ...], ticks: int):
    rng = random.Random(derive_seed("p1-events", split, world, position))
    return [(rng.random(), rng.choice(active)) for _ in range(ticks)]


def _play(env, task, thinker, probability: float, draws, ticks: int):
    item, nodes, cpu_ns = task.start, [], 0
    for tick in range(ticks):
        if item == task.goal:
            return True, tick, nodes, cpu_ns
        started = time.process_time_ns()
        op = thinker.decide(item, task.goal)
        cpu_ns += time.process_time_ns() - started
        nodes.append(thinker.last_nodes)
        if op is not None:
            item = env.apply(item, op)
        chance, bit = draws[tick]
        if chance < probability:
            item = item[:bit] + (1 - item[bit],) + item[bit + 1:]
    return item == task.goal, ticks, nodes, cpu_ns


def evaluate(split: str = "val", worlds: int = 30, count: int = 1, seeds=(0, 1, 2),
             ticks: int = TICKS, probabilities=PROBABILITIES, family: str = "detour",
             commit="local", dirty="yes", image="python:3.13.18-slim") -> dict:
    if split != "val":
        raise ValueError("only val is allowed; the screening does not use train or test")
    if family not in FAMILIES:
        raise ValueError("family must be composition or detour")
    make_tasks = composition_tasks if family == "composition" else detour_tasks
    envs = {w: (composition_world(split, w) if family == "composition"
                else detour_world(split, w, DEPTH)) for w in range(worlds)}
    generated = {w: make_tasks(split, w, DEPTH, count) for w in range(worlds)}
    jobs = [(w, pos, task) for w in envs for pos, task in enumerate(generated[w])]
    if not jobs:
        raise ValueError("no tasks generated")
    active = {w: tuple(sorted({rule.target for rule in envs[w].rules})) for w in envs}
    draws = {(w, pos): _events(split, w, pos, active[w], ticks) for w, pos, _ in jobs}
    models = {(kind, seed, w): (Rules(envs[w]) if kind == "ideal"
                                else _model(split, w, seed, envs[w], family))
              for kind in ("ideal", "learned") for seed in seeds for w in envs}
    rows = []
    for kind in ("ideal", "learned"):
        for probability in probabilities:
            for variant in VARIANTS:
                for budget in (BUDGETS if variant != "full" else (UNLIMITED,)):
                    for seed in seeds:
                        tasks = solved = ticks_solved = ticks_max = 0
                        nodes = ticks_count = nodes_max = cpu_ns = 0
                        for w, pos, task in jobs:
                            thinker = Thinker(models[(kind, seed, w)], budget, variant, seed)
                            hit, used, node_list, cpu = _play(envs[w], task, thinker,
                                                              probability, draws[(w, pos)], ticks)
                            tasks += 1
                            solved += hit
                            ticks_solved += used if hit else 0
                            ticks_max = max(ticks_max, used if hit else 0)
                            nodes += sum(node_list)
                            ticks_count += len(node_list)
                            nodes_max = max(nodes_max, max(node_list, default=0))
                            cpu_ns += cpu
                        rows.append({
                            "knowledge": kind, "p": probability, "variant": variant,
                            "budget": budget, "seed": seed, "tasks": tasks, "solved": solved,
                            "ticks_solved": ticks_solved, "ticks_max": ticks_max,
                            "nodes": nodes, "ticks": ticks_count, "nodes_max": nodes_max,
                            "cpu_ns": cpu_ns})
    summary = {}
    for row in rows:
        key = row["knowledge"], row["p"], row["variant"], row["budget"]
        cell = summary.setdefault(key, {name: 0 for name in
                                        ("tasks", "solved", "ticks_solved", "ticks_max",
                                         "nodes", "ticks", "nodes_max", "cpu_ns")})
        for name in ("tasks", "solved", "ticks_solved", "nodes", "ticks", "cpu_ns"):
            cell[name] += row[name]
        cell["ticks_max"] = max(cell["ticks_max"], row["ticks_max"])
        cell["nodes_max"] = max(cell["nodes_max"], row["nodes_max"])
    summary_rows = []
    for (kind, probability, variant, budget), cell in sorted(summary.items()):
        summary_rows.append({
            "knowledge": kind, "p": probability, "variant": variant, "budget": budget,
            "tasks": cell["tasks"], "solved_rate": cell["solved"] / cell["tasks"],
            "ticks_mean_solved": (cell["ticks_solved"] / cell["solved"]
                                  if cell["solved"] else None),
            "ticks_max_solved": cell["ticks_max"] if cell["solved"] else None,
            "nodes_mean_per_tick": cell["nodes"] / cell["ticks"],
            "nodes_max_per_tick": cell["nodes_max"],
            "nodes_per_task": cell["nodes"] / cell["tasks"],
            "cpu_us_per_tick": cell["cpu_ns"] / cell["ticks"] / 1000.0,
            "cpu_us_per_task": cell["cpu_ns"] / cell["tasks"] / 1000.0})
    return {"split": split, "worlds": worlds, "tasks_per_world": count, "depth": DEPTH,
            "family": family, "ticks": ticks, "practice": PRACTICE, "seeds": list(seeds),
            "budgets": list(BUDGETS), "probabilities": list(probabilities),
            "worlds_without_tasks": sum(not generated[w] for w in generated),
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "results": rows, "summary": summary_rows}


def _parser():
    parser = argparse.ArgumentParser(prog="python -m lab.skill_thinking", description=__doc__)
    parser.add_argument("--split", choices=("val",), default="val")
    parser.add_argument("--family", choices=FAMILIES, default="detour")
    parser.add_argument("--worlds", type=int, default=30)
    parser.add_argument("--tasks", type=int, default=1)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--commit", default="local")
    parser.add_argument("--dirty", default="yes")
    parser.add_argument("--image", default="python:3.13.18-slim")
    parser.add_argument("--out", required=True)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, args.tasks, seeds, args.ticks,
                          family=args.family, commit=args.commit, dirty=args.dirty,
                          image=args.image)
    except ValueError as error:
        print(f"lab.skill_thinking: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
