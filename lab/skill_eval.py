"""S0 evaluation: task checks and skill acquisition per agent, seed, depth and practice.

``test`` is refused on purpose: no S0/S1 experiment is registered yet, so no ``EXP-NNN`` entry
and gate could legitimise it (``intelligence-lab.md``).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

from lab.env import SPLITS
from lab.skill import OPS, world
from lab.skill_agents import AGENTS, RandomAgent
from lab.skill_tasks import chain_bounds, practice, tasks as make_tasks

BUDGET = 2  # applications per depth
PRIOR = 0.2  # minimum usable (history - random) gap
UNKNOWN = "unknown"


def normalized(agent, random, history):
    """(agent - random) / (history - random), or None when the gap is below PRIOR."""
    if agent is None or random is None or history is None or history - random < PRIOR:
        return None
    return (agent - random) / (history - random)


def _median(values):
    """Median of the numbers, or None for an empty list."""
    ordered = sorted(values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _hamming(left, right):
    return sum(a != b for a, b in zip(left, right))


def _greedy_true(env, item, goal):
    return min(range(OPS), key=lambda op: _hamming(env.apply(item, op), goal))


def _play(env, task, policy, limit):
    item = task.start
    for step in range(limit):
        if item == task.goal:
            return True
        item = env.apply(item, policy(item, task.goal, step))
    return item == task.goal


def _share(hits, total):
    return hits / total if total else None


def _task_checks(split, worlds, count, depths):
    checks = {}
    for depth in depths:
        no_tasks = total = random_hits = greedy_hits = fixed_hits = hamming = pinned = 0
        minimums, maximums = {}, {}
        for w in range(worlds):
            env, generated = world(split, w), make_tasks(split, w, depth, count)
            if not generated:
                no_tasks += 1
                continue
            for position, task in enumerate(generated):
                total += 1
                bounds = chain_bounds(env, task.start, task.goal) or (0, 0)
                minimum, maximum = bounds
                minimums[minimum] = minimums.get(minimum, 0) + 1
                maximums[maximum] = maximums.get(maximum, 0) + 1
                pinned += minimum == depth
                hamming += _hamming(task.start, task.goal) == depth
                solver, limit = RandomAgent(f"{split}-{w}-{position}"), BUDGET * depth
                random_hits += _play(env, task, lambda i, g, s: solver.act(i, g), limit)
                greedy_hits += _play(env, task, lambda i, g, s: _greedy_true(env, i, g), limit)
                fixed_hits += _play(env, task, lambda i, g, s: s % OPS, limit)
        checks[str(depth)] = {
            "tasks": total,
            "worlds_without_tasks": no_tasks,
            "chain_lengths": {"min": {str(k): minimums[k] for k in sorted(minimums)},
                              "max": {str(k): maximums[k] for k in sorted(maximums)}},
            "min_chain_equals_depth": _share(pinned, total),
            "solved_by": {"random_walk_control": _share(random_hits, total),
                          "greedy_true": _share(greedy_hits, total),
                          "fixed_ops": _share(fixed_hits, total)},
            "hamming_equals_depth": _share(hamming, total),
        }
    return checks


def _peak_rss_kib():
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows-only fallback
        return 0
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        value //= 1024
    return int(value)


def summarize(rows):
    """Per (depth, practice, agent) medians, the normalisation and the reference-beaten flags."""
    cells: dict[tuple[int, int], dict[str, list[float]]] = {}
    for row in rows:
        cells.setdefault((row["depth"], row["practice"]), {}).setdefault(
            row["agent"], []).append(row["solved"])
    summary, beaten = [], []
    for depth, size in sorted(cells):
        by_agent = cells[(depth, size)]
        medians = {name: _median([value for value in values if value is not None])
                   for name, values in by_agent.items()}
        random_rate, history = medians.get("random"), medians.get("history")
        cell_beaten = False
        for name in sorted(by_agent):
            solved = medians[name]
            beats = (name not in ("history", "random") and solved is not None
                     and history is not None and solved > history)
            cell_beaten = cell_beaten or beats
            summary.append({
                "depth": depth, "practice": size, "agent": name,
                "seeds": len(by_agent[name]), "solved_median": solved,
                "normalized": normalized(solved, random_rate, history),
                "beats_reference": beats, "ceiling": history is not None and history >= 1.0,
            })
        if cell_beaten:
            beaten.append({"depth": depth, "practice": size})
    return summary, beaten


def evaluate(split, worlds, count, depths, practices, agents, seeds=(0,), *,
             commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    """Run every cell and return the metrics, the per-seed rows and the task checks.

    ``seeds`` are the agent seeds; every ``(depth, practice, seed, agent)`` cell is reported and
    ``summary`` holds the per-seed medians. ``commit``, ``dirty`` and ``image`` are recorded in
    ``manifest`` with the Python version. ``test`` is refused: no experiment is registered.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; no S0/S1 experiment is registered")
    if worlds < 1 or count < 0 or not depths or min(depths) < 1:
        raise ValueError("worlds must be positive, tasks non-negative, depths positive")
    if not practices or min(practices) < 0:
        raise ValueError("practice must be non-negative integers")
    if not agents or any(name not in AGENTS for name in agents):
        raise ValueError(f"unknown agents; available: {', '.join(AGENTS)}")
    seeds = tuple(seeds)
    if not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of integers")
    names = list(dict.fromkeys([*agents, "random", "history"]))
    pairs = {size: {w: practice(split, w, size) for w in range(worlds)} for size in practices}
    rows = []
    for depth in depths:
        generated = {w: make_tasks(split, w, depth, count) for w in range(worlds)}
        for size in practices:
            for seed in seeds:
                for name in names:
                    solved = total = decisions = nodes = observes = 0
                    act_ns = observe_ns = experiences = 0
                    planner = False
                    for w in range(worlds):
                        env, agent = world(split, w), AGENTS[name](seed)
                        planner = planner or hasattr(agent, "nodes")
                        for item, op in pairs[size][w]:
                            started = time.process_time_ns()
                            agent.observe(item, op, env.apply(item, op))
                            observe_ns += time.process_time_ns() - started
                            observes += 1
                        for task in generated[w]:
                            total += 1
                            item = task.start
                            for _ in range(BUDGET * depth):
                                if item == task.goal:
                                    break
                                started = time.process_time_ns()
                                op = agent.act(item, task.goal)
                                act_ns += time.process_time_ns() - started
                                nodes += getattr(agent, "nodes", 0)
                                result = env.apply(item, op)
                                started = time.process_time_ns()
                                agent.observe(item, op, result)
                                observe_ns += time.process_time_ns() - started
                                observes += 1
                                decisions += 1
                                experiences += 1
                                item = result
                            solved += item == task.goal
                    rows.append({
                        "agent": name, "depth": depth, "practice": size, "seed": seed,
                        "tasks": total, "solved": solved / total if total else None,
                        "real_experiences": {"test": experiences,
                                             "practice": sum(len(v) for v in pairs[size].values())},
                        "nodes": nodes / decisions if planner and decisions else None,
                        "planner": planner,
                        "cpu_us_per_act": act_ns / decisions / 1000.0 if decisions else 0.0,
                        "cpu_us_per_observe": (observe_ns / observes / 1000.0
                                               if observes else 0.0)})
    rates = {(row["depth"], row["practice"], row["seed"], row["agent"]): row["solved"]
             for row in rows}
    for row in rows:
        key = row["depth"], row["practice"], row["seed"]
        row["normalized"] = normalized(row["solved"], rates[(*key, "random")],
                                       rates[(*key, "history")])
    summary, beaten = summarize(rows)
    checks = _task_checks(split, worlds, count, depths)
    peak_rss_kib = _peak_rss_kib()  # after the task checks, the most expensive stage
    return {"split": split, "worlds": worlds, "tasks": count, "depths": list(depths),
            "practice": list(practices), "agents": names, "seeds": list(seeds),
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "peak_rss_kib": peak_rss_kib,
            "results": rows, "summary": summary, "cells_beaten": beaten,
            "task_checks": checks}


def _ints(value, name):
    try:
        numbers = [int(part) for part in value.split(",") if part.strip()]
    except ValueError:
        raise ValueError(f"{name} must be a comma separated list of integers") from None
    if not numbers:
        raise ValueError(f"{name} must not be empty")
    return numbers


def _parser():
    parser = argparse.ArgumentParser(prog="python -m lab.skill_eval", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--tasks", type=int, default=1)
    parser.add_argument("--depths", default="2,4", help="comma separated, e.g. 2,4,8")
    parser.add_argument("--practice", default="0", help="comma separated, e.g. 0,32,128,512")
    parser.add_argument("--agents", default=",".join(AGENTS))
    parser.add_argument("--seeds", default="0", help="comma separated agent seeds, e.g. 0,1,2")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    return parser


def main(argv=None):
    """Run the CLI and return an exit code; refusals never write the output file."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        report = evaluate(args.split, args.worlds, args.tasks, _ints(args.depths, "depths"),
                          _ints(args.practice, "practice"),
                          [name.strip() for name in args.agents.split(",") if name.strip()],
                          _ints(args.seeds, "seeds"), commit=args.commit, dirty=args.dirty,
                          image=args.image)
    except ValueError as error:
        print(f"lab.skill_eval: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
