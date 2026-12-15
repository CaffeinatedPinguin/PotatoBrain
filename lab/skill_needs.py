"""N1 needs: two decaying needs, each refilled by leaving and re-reaching a goal bit.

The S0 world is unchanged. The agent sees the levels, the goal bits and the results of its own
actions; policies differ only in which need they service. All learned policies share one frozen
model built from the same practice stream; the oracle uses the true rules.
"""

import argparse
import hashlib
import json
import random
import sys
import time
from collections import deque, namedtuple
from pathlib import Path
from statistics import median

from lab.env import SPLITS, derive_seed
from lab.skill import BITS, OPS, Item, items, world
from lab.skill_agents import IdealAgent
from lab.skill_model import FeatureModelAgent
from lab.skill_tasks import practice
from lab.skill_thinking import Searcher

MAX_LEVEL = 4  # a need at 0 is a failure; a refill sets it back to MAX_LEVEL
TICKS = 120
PRACTICE = 96
PLAN_NODES = 2 * (1 << BITS)  # the refill search has two layers: before and after leaving
STRATEGIES = ("fixed", "greedy", "plan", "oracle", "random")


NeedsTask = namedtuple("NeedsTask", "start bits")


def _check(split: str, index: int) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; only val is screened")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def _refillable(states: list[Item], bit: int) -> bool:
    """A connected component where the bit takes both values has a leave-and-return path to it."""
    return {node[bit] for node in states} == {0, 1}


def needs_task(split: str, index: int) -> NeedsTask:
    """A seeded start and two bits that change in its component."""
    _check(split, index)
    rng, env = random.Random(derive_seed("skill-needs", split, index)), world(split, index)
    for _ in range(64):
        start = tuple(rng.randrange(2) for _ in range(BITS))
        seen, queue, found = {start}, deque([start]), [start]
        while queue:
            node = queue.popleft()
            for op in range(OPS):
                nxt = env.apply(node, op)
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
                    found.append(nxt)
        bits = [bit for bit in range(BITS) if _refillable(found, bit)]
        if len(bits) >= 2:
            rng.shuffle(bits)
            chosen = tuple(bits[:2])
            if all(refill_plan(env.apply, state, bit)[0] is not None
                   for state in found for bit in chosen):
                return NeedsTask(start, chosen)
    raise ValueError(f"world {index} has no start with two refillable bits")


def refill_plan(predict, item: Item, bit: int,
                limit: int = PLAN_NODES) -> tuple[list[int] | None, int]:
    """Shortest predicted path that leaves ``bit`` at 0 and returns it to 1; reports expanded states."""
    if limit is None:
        limit = PLAN_NODES
    search = Searcher(predict, (item, item[bit] == 0), None, bit=bit)
    search.step(max(0, limit))
    plan = None if search.plan is None else list(search.plan)
    return plan, search.expanded


class PlanCache:
    """Refill plans of one frozen model, computed once per visited state."""
    def __init__(self, predict, bits: tuple[int, int]):
        self.predict, self.bits = predict, bits
        self.cache: dict[tuple[int, Item], list[int] | None] = {}
        self.pending: dict[tuple[int, Item], Searcher] = {}
        self.nodes = 0
        self.verify_nodes = 0
        self.last_verify_nodes = 0
        self.last_verify_ns = 0

    def _search(self, item: Item, bit: int) -> Searcher:
        return Searcher(self, (item, item[bit] == 0), None, bit=bit)

    def path(self, item: Item, position: int,
             limit: int | None = None) -> list[int] | None:
        key = (self.bits[position], item)
        self.last_verify_nodes = self.last_verify_ns = 0
        if key in self.cache:
            return self.cache[key]
        bit = key[0]
        if limit is None:
            search = self._search(item, bit)
            search.step(PLAN_NODES)
            self.nodes += search.expanded
            self.cache[key] = None if search.plan is None else list(search.plan)
            self.pending.pop(key, None)
            return self.cache[key]
        if limit <= 0:
            return None
        budget = limit
        search = self.pending.get(key)
        if search is not None:
            verify_limit = search.verify_slice(budget)
            if verify_limit:
                started = time.process_time_ns()
                changed, checked, _ = search.verify(verify_limit)
                self.last_verify_ns = time.process_time_ns() - started
                self.nodes += checked
                self.verify_nodes += checked
                self.last_verify_nodes = checked
                budget -= checked
            else:
                changed = False
            if changed:
                # the model changed while this search was deferred: the partial tree is stale
                self.cache.clear()
                self.pending.clear()
                search = None
        if search is None:
            search = self._search(item, bit)
            self.pending[key] = search
        remaining = PLAN_NODES - search.expanded
        step_budget = min(budget, remaining)
        if step_budget > 0:
            search.step(step_budget)
            self.nodes += search.last_nodes
        if search.plan is not None:
            found = list(search.plan)
            self.cache[key] = found
            del self.pending[key]
            return found
        if not search.queue or search.expanded >= PLAN_NODES:
            self.cache[key] = None
            del self.pending[key]
        return None


def select_need(strategy, levels, lengths, rng, turn=0):
    """Which need to service; ``fixed`` rotates, ``greedy`` takes the lower level, ``plan`` the
    smallest level minus plan length, falling back to the level when a plan is missing."""
    if strategy == "fixed":
        return turn
    if strategy == "greedy":
        return 0 if levels[0] <= levels[1] else 1
    if strategy == "random":
        return rng.randrange(2)
    if strategy in ("plan", "oracle"):
        if lengths[0] is None or lengths[1] is None:
            return 0 if levels[0] <= levels[1] else 1
        slack = [level - length for level, length in zip(levels, lengths)]
        return min(range(2), key=lambda i: (slack[i], levels[i], i))
    raise ValueError(f"unknown strategy {strategy!r}")


def _turn(turn: int, target: int, refilled: list[bool]) -> int:
    """Flip the fixed rotation only when the selected need itself was refilled."""
    return 1 - turn if refilled[target] else turn


def run(env, task: NeedsTask, cache: PlanCache, strategy: str, seed: int,
        ticks: int = TICKS, max_level: int = MAX_LEVEL) -> dict:
    """Play one task: decay, choose, act, refill; returns the alive share and failure count."""
    item, turn = task.start, 0
    levels, failed = [max_level] * 2, [False] * 2
    satisfied = [item[bit] == 1 for bit in task.bits]
    rng = random.Random(seed)
    alive = failures = refills = unknown = 0
    for _ in range(ticks):
        for i in range(2):
            if levels[i] > 0:
                levels[i] -= 1
                if levels[i] == 0 and not failed[i]:
                    failures, failed[i] = failures + 1, True
        alive += levels[0] > 0 and levels[1] > 0
        paths = [cache.path(item, i) for i in range(2)]
        lengths = [None if path is None else len(path) for path in paths]
        target = select_need(strategy, levels, lengths, rng, turn)
        unknown += paths[target] is None
        item = env.apply(item, paths[target][0] if paths[target] else rng.randrange(OPS))
        refilled = [False, False]
        for i, bit in enumerate(task.bits):
            on = item[bit] == 1
            if on and not satisfied[i]:
                levels[i], failed[i], refilled[i] = max_level, False, True
            satisfied[i] = on
        refills += sum(refilled)
        turn = _turn(turn, target, refilled)
    return {"strategy": strategy, "seed": seed, "alive": alive / ticks, "failures": failures,
            "refills": refills, "unknown": unknown, "turn": turn}


def summarize(rows: list[dict], seeds) -> list[dict]:
    """Per-seed mean over worlds, then the median over seeds."""
    summary = []
    for name in STRATEGIES:
        data = [row for row in rows if row["strategy"] == name]
        per_seed = []
        for seed in seeds:
            runs = [row for row in data if row["seed"] == seed]
            per_seed.append({key: sum(row[key] for row in runs) / len(runs)
                             for key in ("alive", "failures", "refills", "unknown")})
        summary.append({"strategy": name, "runs": len(data),
                        "alive": median([entry["alive"] for entry in per_seed]),
                        "alive_min": min(row["alive"] for row in data),
                        "alive_max": max(row["alive"] for row in data),
                        "failures": median([entry["failures"] for entry in per_seed]),
                        "refills": median([entry["refills"] for entry in per_seed]),
                        "unknown": median([entry["unknown"] for entry in per_seed])})
    return summary


def evaluate(split: str, worlds: int, seeds=(0, 1, 2), practice_pairs: int = PRACTICE,
             ticks: int = TICKS, max_level: int = MAX_LEVEL) -> dict:
    """Run every policy on the same worlds, task and frozen model; ``test`` is refused."""
    _check(split, 0)
    if worlds < 1 or ticks < 1 or practice_pairs < 0 or max_level < 1:
        raise ValueError("need positive worlds/ticks/level and non-negative practice")
    seeds = tuple(seeds)
    if not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of integers")
    rows, plan_rows = [], {"learned_nodes": 0, "oracle_nodes": 0}
    started = time.process_time()
    for index in range(worlds):
        env, task = world(split, index), needs_task(split, index)
        stream = practice(split, index, practice_pairs)
        model = FeatureModelAgent(0)
        for item, op in stream:
            model.observe(item, op, env.apply(item, op))
        model.prepare()
        stream_sha = hashlib.sha256(repr(stream).encode()).hexdigest()[:16]
        model_sha = hashlib.sha256(repr([(item, op, model.predict(item, op))
                                         for item in items() for op in range(OPS)]
                                        ).encode()).hexdigest()[:16]
        learned, oracle = PlanCache(model.predict, task.bits), PlanCache(
            IdealAgent(env, 0).predict, task.bits)
        for seed in seeds:
            for strategy in STRATEGIES:
                row = run(env, task, oracle if strategy == "oracle" else learned, strategy,
                          seed, ticks, max_level)
                row.update({"world": index, "stream_sha": stream_sha,
                            "model_sha": None if strategy == "oracle" else model_sha})
                rows.append(row)
        plan_rows["learned_nodes"] += learned.nodes
        plan_rows["oracle_nodes"] += oracle.nodes
    summary = summarize(rows, seeds)
    rates = {entry["strategy"]: entry["alive"] for entry in summary}
    learned = ("fixed", "greedy", "plan")
    best = max(rates[name] for name in learned)
    weakest = min(rates[name] for name in learned)
    gap = best - rates["random"]
    return {"split": split, "worlds": worlds, "seeds": list(seeds),
            "practice": practice_pairs, "ticks": ticks, "max_level": max_level,
            "cpu_s": time.process_time() - started,
            "results": rows, "summary": summary, "plans": plan_rows,
            "calibration": {"oracle": rates["oracle"], "best_learned": best,
                            "random": rates["random"], "best_minus_random": gap,
                            "oracle_below_one": rates["oracle"] < 1.0,
                            "all_learned_above_random": weakest > rates["random"],
                            "inconclusive": gap < 0.2}}


def _parser():
    parser = argparse.ArgumentParser(prog="python -m lab.skill_needs", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=30)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--practice", type=int, default=PRACTICE)
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--max-level", type=int, default=MAX_LEVEL)
    parser.add_argument("--out", required=True)
    return parser


def main(argv=None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, seeds, args.practice, args.ticks, args.max_level)
    except ValueError as error:
        print(f"lab.skill_needs: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
