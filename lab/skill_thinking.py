"""p1: resumable search against a per-decision node limit in a changing skill world.

One tick is one decision. ``limit`` re-searches from the current item every tick with ``B``
expanded nodes and explores when no plan exists; ``resume`` keeps one BFS queue, spends ``B`` nodes
per tick and waits until a plan is found, then executes it; ``full`` runs BFS without a
per-decision limit (the 8-bit space caps it) and stops at the first plan. A world event flips one
targeted bit per tick, with the same draw for every variant.

p1b adds a 2×2 grid: ``oneshot_*`` restarts the BFS from zero every tick and ``resume_*`` keeps the
queue; ``*_wait`` does nothing without a plan and ``*_explore`` takes the existing exploratory
action. All four execute a found plan through the same code path as ``resume``.

p1c adds an imposed routine event and ``reuse`` (re-root the tree at a new tree node).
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
REFERENCES, GRID = ("limit", "resume", "full"), (
    "oneshot_wait", "oneshot_explore", "resume_wait", "resume_explore")
VARIANTS, FAMILIES = REFERENCES, ("composition", "detour")
MODES = REFERENCES + GRID + ("reuse",)
UNLIMITED, DEPTH, TICKS, PRACTICE = 256, 8, 96, 96  # 256 = no decision limit, not a per-tick scan


class Rules:
    """Perfect predictor for the ideal-rules control; it never observes or learns."""

    def __init__(self, env):
        self.env, self.tried = env, set()

    def predict(self, item: Item, op: int) -> Item:
        return self.env.apply(item, op)


class Searcher:
    """Resumable BFS over predicted results; ``step`` expands at most ``budget`` nodes.

    With ``bit=None`` states are items and the goal is ``goal``. With ``bit`` set the state is
    ``(item, left)`` and the goal is a state that returned to the bit 1 after leaving it at 0,
    so the one loop serves both thinking and needs refill planning.
    """

    def __init__(self, model, root: Item, goal: Item, bit: int | None = None):
        self.model, self.root, self.goal, self.bit = model, root, goal, bit
        self.paths, self.queue, self.plan = {root: ()}, deque([root]), None
        self.expanded = self.last_nodes = 0
        self.rerooted = False
        self.predictions = {}
        self.verify_cursor = 0
        self.verify_phase = False

    def _call(self, item: Item, op: int):
        predict = getattr(self.model, "predict", self.model)
        return predict(item, op)

    def _predict(self, node, op: int):
        item = node if self.bit is None else node[0]
        result = self._call(item, op)
        self.predictions[(item, op)] = result
        return result

    def _state(self, node, result):
        return result if self.bit is None else (result, node[1] or result[self.bit] == 0)

    def _is_goal(self, state) -> bool:
        if self.bit is None:
            return state == self.goal
        return bool(state[1] and state[0][self.bit] == 1)

    def verify_slice(self, budget: int) -> int:
        """Verification predictions to check from ``budget`` leaving room for search."""
        if budget <= 0 or not self.predictions:
            return 0
        self.verify_phase = not self.verify_phase
        return 1 if self.verify_phase else 0

    def verify(self, limit: int | None = None) -> tuple[bool, int, bool]:
        """Check recorded predictions against the current model.

        Without ``limit`` every prediction is checked. With ``limit`` the check advances a
        cursor over at most ``limit`` predictions (wrapping) and reports
        ``(changed, checked, incomplete)`` with ``incomplete`` when not all were checked.
        """
        items = list(self.predictions.items())
        total = len(items)
        if total == 0:
            self.verify_cursor = 0
            return False, 0, False
        if limit is None:
            checked = 0
            for (item, op), result in items:
                checked += 1
                if self._call(item, op) != result:
                    self.verify_cursor = 0
                    return True, checked, False
            self.verify_cursor = 0
            return False, checked, False
        limit = max(0, min(int(limit), total))
        if limit == 0:
            return False, 0, True
        start = self.verify_cursor % total
        checked = 0
        for offset in range(limit):
            (item, op), result = items[(start + offset) % total]
            checked += 1
            if self._call(item, op) != result:
                self.verify_cursor = 0
                return True, checked, False
        self.verify_cursor = (start + checked) % total
        return False, checked, limit < total

    def changed(self) -> bool:
        """Whether predictions recorded by the search differ from the current model."""
        return self.verify()[0]

    def __eq__(self, other):
        if not isinstance(other, Searcher):
            return NotImplemented
        fields = ("root", "goal", "bit", "paths", "queue", "plan", "expanded",
                  "last_nodes", "rerooted", "predictions", "verify_cursor", "verify_phase")
        return all(getattr(self, name, None) == getattr(other, name, None)
                   for name in fields)

    def step(self, budget: int) -> bool:
        start = self.expanded
        while self.queue and self.expanded - start < budget:
            node = self.queue.popleft()
            self.expanded += 1
            for op in range(OPS):
                result = self._predict(node, op)
                if result is None:
                    continue
                state = self._state(node, result)
                if state in self.paths:
                    continue
                self.paths[state] = self.paths[node] + (op,)
                if self._is_goal(state):
                    self.plan, self.last_nodes = self.paths[state], self.expanded - start
                    return True
                self.queue.append(state)
        self.last_nodes = self.expanded - start
        return False

    def reroot(self, item: Item) -> bool:
        """Re-root at ``item``; keep its predicted subtree (valid edges, maybe non-shortest)."""
        prefix = self.paths.get(item)
        if prefix is None:
            return False
        kept = {node: path[len(prefix):] for node, path in self.paths.items()
                if path[:len(prefix)] == prefix}
        self.paths, self.queue = kept, deque(node for node in self.queue if node in kept)
        self.root, self.expanded, self.rerooted = item, 0, True
        self.plan = kept.get(self.goal)
        return True


class Thinker:
    """The p1 references and the p1b grid; a found plan is always executed the same way."""

    def __init__(self, model, budget: int, mode: str, seed: int = 0):
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        self.model, self.budget, self.mode = model, budget, mode
        self.rng, self.search, self.plan, self.expected = random.Random(seed), None, (), None
        self.plan_predictions = ()
        self.pending_verify = ()
        self.last_nodes = self.restarts = self.reused = self.mismatches = 0

    def _restart(self, item: Item, goal: Item) -> None:
        if self.search is not None:
            self.restarts += 1
        self.search, self.plan, self.expected = Searcher(self.model, item, goal), (), None
        self.plan_predictions = ()
        self.pending_verify = ()

    def _set_plan(self, item: Item, plan) -> None:
        """Start ``plan`` and record the predicted transitions it is built on."""
        self.plan, self.expected = tuple(plan), item
        paths = (self.search.paths if self.search is not None
                 and self.search.root == item else {})
        by_path = {tuple(path): node for node, path in paths.items()}
        state, prefix, steps = item, (), []
        for op in self.plan:
            prefix += (op,)
            nxt = by_path.get(prefix)
            if nxt is None:
                break
            steps.append((state, op, nxt))
            state = nxt
        self.plan_predictions = tuple(steps)

    def _reuse(self, item: Item) -> bool:
        if self.search is None or not self.search.reroot(item):
            return False
        self.reused += 1
        return True

    def _act(self, item: Item) -> int:
        op, self.plan = self.plan[0], self.plan[1:]
        self.expected = self.model.predict(item, op)
        if self.plan_predictions:
            self.plan_predictions = self.plan_predictions[1:]
        if not self.plan:
            self.search = None
        return op

    def _explore(self, item: Item) -> int:
        untried = [op for op in range(OPS) if (item, op) not in getattr(self.model, "tried", ())]
        return self.rng.choice(untried or list(range(OPS)))

    def decide(self, item: Item, goal: Item) -> int | None:
        self.last_nodes = 0
        if self.mode in ("limit", "full"):
            search = Searcher(self.model, item, goal)
            search.step(UNLIMITED if self.mode == "full" else self.budget)
            self.last_nodes = search.last_nodes
            return search.plan[0] if search.plan else self._explore(item)
        if self.plan:
            if item != self.expected:
                self.mismatches += 1
                if self.mode != "reuse" or not self._reuse(item):
                    self._restart(item, goal)
                elif self.search.plan is not None:
                    self._set_plan(item, self.search.plan)
                    return self._act(item)
                else:
                    self.plan, self.expected, self.plan_predictions = (), None, ()
            else:
                return self._act(item)
        if self.mode.startswith("resume") or self.mode == "reuse":
            if self.search is None:
                self._restart(item, goal)
            elif self.search.root != item:
                self.mismatches += 1
                if self.mode != "reuse" or not self._reuse(item):
                    self._restart(item, goal)
            elif self.search.plan is None:
                limit = self.search.verify_slice(self.budget - self.last_nodes)
                if limit:
                    changed, checked, _ = self.search.verify(limit)
                    self.last_nodes += checked
                    if changed:
                        self._restart(item, goal)
        else:
            self.search = Searcher(self.model, item, goal)  # one-shot: no tree to keep
        if self.search.plan is None:
            remaining = max(0, self.budget - self.last_nodes)
            if remaining:
                self.search.step(remaining)
                self.last_nodes += self.search.last_nodes
        if (self.search.plan is None and self.mode == "reuse" and self.search.rerooted
                and not self.search.queue):
            # a re-rooted subtree can miss edges that came from the old root: fall back once
            self._restart(item, goal)
            self.search.step(self.budget - self.last_nodes)  # only the unused part of the cap
            self.last_nodes += self.search.last_nodes
        if self.search.plan is None:
            return self._explore(item) if self.mode.endswith("explore") else None
        self._set_plan(item, self.search.plan)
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


def _routine_event(split: str, world: int, position: int, ops: tuple[int, ...], ticks: int):
    """p1c: one fixed routine operation per task and a shared fire chance per tick."""
    rng = random.Random(derive_seed("p1c-chances", split, world, position))
    return (random.Random(derive_seed("p1c-routine", split, world, position)).choice(ops),
            [(rng.random(),) for _ in range(ticks)])


def _play(env, task, thinker, probability: float, draws, ticks: int, routine=None):
    item, nodes, cpu_ns, changes = task.start, [], 0, 0
    for tick in range(ticks):
        if item == task.goal:
            return True, tick, nodes, cpu_ns, thinker.restarts, changes
        started = time.process_time_ns()
        op = thinker.decide(item, task.goal)
        cpu_ns += time.process_time_ns() - started
        nodes.append(thinker.last_nodes)
        if op is not None:
            item = env.apply(item, op)
        if draws[tick][0] < probability:
            if routine is None:
                bit = draws[tick][1]
                moved = item[:bit] + (1 - item[bit],) + item[bit + 1:]
            else:
                moved = env.apply(item, routine)
            if moved != item:
                changes += 1
            item = moved
    return item == task.goal, ticks, nodes, cpu_ns, thinker.restarts, changes


def evaluate(split: str = "val", worlds: int = 30, count: int = 1, seeds=(0, 1, 2),
             ticks: int = TICKS, probabilities=PROBABILITIES, family: str = "detour",
             commit="local", dirty="yes", image="python:3.13.18-slim",
             variants=VARIANTS, budgets=BUDGETS, knowledge=("ideal", "learned"),
             event: str = "flip") -> dict:
    if split != "val":
        raise ValueError("only val is allowed; the screening does not use train or test")
    if family not in FAMILIES:
        raise ValueError("family must be composition or detour")
    if not variants or any(variant not in MODES for variant in variants):
        raise ValueError("unknown variant")
    if not budgets or any(budget < 1 for budget in budgets):
        raise ValueError("budgets must be positive")
    knowledge = tuple(knowledge)
    if not knowledge or any(kind not in ("ideal", "learned") for kind in knowledge):
        raise ValueError("knowledge must be ideal or learned")
    if event not in ("flip", "routine"):
        raise ValueError("event must be flip or routine")
    make_tasks = composition_tasks if family == "composition" else detour_tasks
    envs = {w: (composition_world(split, w) if family == "composition"
                else detour_world(split, w, DEPTH)) for w in range(worlds)}
    generated = {w: make_tasks(split, w, DEPTH, count) for w in range(worlds)}
    jobs = [(w, pos, task) for w in envs for pos, task in enumerate(generated[w])]
    if not jobs:
        raise ValueError("no tasks generated")
    active = {w: tuple(sorted({rule.target for rule in envs[w].rules})) for w in envs}
    routines, draws = {}, {}
    for w, pos, _ in jobs:
        if event == "routine":
            ops = tuple(op for op in range(OPS) if envs[w].rules[op].target in active[w])
            routines[(w, pos)], draws[(w, pos)] = _routine_event(split, w, pos, ops, ticks)
        else:
            draws[(w, pos)] = _events(split, w, pos, active[w], ticks)
    models = {(kind, seed, w): (Rules(envs[w]) if kind == "ideal"
                                else _model(split, w, seed, envs[w], family))
              for kind in knowledge for seed in seeds for w in envs}
    rows = []
    for kind in knowledge:
        for probability in probabilities:
            for variant in variants:
                for budget in ((UNLIMITED,) if variant == "full" else budgets):
                    for seed in seeds:
                        tasks = solved = ticks_solved = ticks_max = 0
                        nodes = ticks_count = nodes_max = cpu_ns = restarts = 0
                        changes = reused = mismatches = 0
                        for w, pos, task in jobs:
                            thinker = Thinker(models[(kind, seed, w)], budget, variant, seed)
                            hit, used, node_list, cpu, restarts_task, changed = _play(
                                envs[w], task, thinker, probability, draws[(w, pos)], ticks,
                                routines.get((w, pos)))
                            tasks += 1
                            solved += hit
                            ticks_solved += used if hit else 0
                            ticks_max = max(ticks_max, used if hit else 0)
                            nodes += sum(node_list)
                            ticks_count += len(node_list)
                            nodes_max = max(nodes_max, max(node_list, default=0))
                            cpu_ns += cpu
                            restarts += restarts_task
                            changes += changed
                            reused += thinker.reused
                            mismatches += thinker.mismatches
                        rows.append({
                            "knowledge": kind, "p": probability, "variant": variant,
                            "budget": budget, "seed": seed, "tasks": tasks, "solved": solved,
                            "ticks_solved": ticks_solved, "ticks_max": ticks_max,
                            "nodes": nodes, "ticks": ticks_count, "nodes_max": nodes_max,
                            "cpu_ns": cpu_ns, "restarts": restarts, "changes": changes,
                            "reused": reused, "mismatches": mismatches})
    summary = {}
    for row in rows:
        key = row["knowledge"], row["p"], row["variant"], row["budget"]
        cell = summary.setdefault(key, {name: 0 for name in
                                        ("tasks", "solved", "ticks_solved", "ticks_max",
                                         "nodes", "ticks", "nodes_max", "cpu_ns", "restarts",
                                         "changes", "reused", "mismatches")})
        for name in ("tasks", "solved", "ticks_solved", "nodes", "ticks", "cpu_ns", "restarts",
                     "changes", "reused", "mismatches"):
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
            "cpu_us_per_task": cell["cpu_ns"] / cell["tasks"] / 1000.0,
            "restarts_per_task": cell["restarts"] / cell["tasks"],
            "changes_per_task": cell["changes"] / cell["tasks"],
            "reuse_share": (cell["reused"] / cell["mismatches"]
                            if cell["mismatches"] else 0.0),
            "reused_per_task": cell["reused"] / cell["tasks"]})
    return {"split": split, "worlds": worlds, "tasks_per_world": count, "depth": DEPTH,
            "family": family, "ticks": ticks, "practice": PRACTICE, "seeds": list(seeds),
            "budgets": list(budgets), "probabilities": list(probabilities),
            "variants": list(variants), "knowledge": list(knowledge), "event": event,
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
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--budgets", default=",".join(str(budget) for budget in BUDGETS))
    parser.add_argument("--probabilities", default=",".join(str(p) for p in PROBABILITIES))
    parser.add_argument("--knowledge", default="ideal,learned")
    parser.add_argument("--event", choices=("flip", "routine"), default="flip")
    parser.add_argument("--commit", default="local")
    parser.add_argument("--dirty", default="yes")
    parser.add_argument("--image", default="python:3.13.18-slim")
    parser.add_argument("--out", required=True)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        variants = [part for part in args.variants.split(",") if part.strip()]
        budgets = [int(part) for part in args.budgets.split(",") if part.strip()]
        probabilities = [float(part) for part in args.probabilities.split(",") if part.strip()]
        knowledge = [part for part in args.knowledge.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, args.tasks, seeds, args.ticks,
                          probabilities, family=args.family, commit=args.commit,
                          dirty=args.dirty, image=args.image, variants=variants,
                          budgets=budgets, knowledge=knowledge, event=args.event)
    except ValueError as error:
        print(f"lab.skill_thinking: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
