"""S0 evaluation: task checks and skill acquisition per agent, depth and practice."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from lab.env import SPLITS
from lab.skill import OPS, world
from lab.skill_agents import AGENTS, RandomAgent
from lab.skill_tasks import chain_length, practice, shortest_path, tasks as make_tasks

BUDGET = 2  # applications per depth
PRIOR = 0.2  # minimum usable (history - random) gap


def normalized(agent, random, history):
    """(agent - random) / (history - random), or None when the gap is below PRIOR."""
    if agent is None or random is None or history is None or history - random < PRIOR:
        return None
    return (agent - random) / (history - random)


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


def _task_checks(split, worlds, count, depths):
    checks = {}
    for depth in depths:
        no_tasks = total = random_hits = greedy_hits = fixed_hits = hamming = 0
        chains, index = {}, 0
        for w in range(worlds):
            env, generated = world(split, w), make_tasks(split, w, depth, count)
            if not generated:
                no_tasks += 1
                continue
            for task in generated:
                index += 1
                total += 1
                path = shortest_path(env, task.start, task.goal) or []
                length = chain_length(env, task.start, path)
                chains[length] = chains.get(length, 0) + 1
                hamming += _hamming(task.start, task.goal) == depth
                solver, limit = RandomAgent(index), BUDGET * depth
                random_hits += _play(env, task, lambda i, g, s: solver.act(i, g), limit)
                greedy_hits += _play(env, task, lambda i, g, s: _greedy_true(env, i, g), limit)
                fixed_hits += _play(env, task, lambda i, g, s: s % OPS, limit)
        share = (lambda hits: hits / total if total else None)
        checks[str(depth)] = {
            "tasks": total,
            "worlds_without_tasks": no_tasks,
            "chain_lengths": {str(k): chains[k] for k in sorted(chains)},
            "solved_by": {"random": share(random_hits), "greedy_true": share(greedy_hits),
                          "fixed_ops": share(fixed_hits)},
            "hamming_equals_depth": share(hamming),
        }
    return checks


def evaluate(split, worlds, count, depths, practices, agents):
    """Run every cell and return the metrics plus the practice-independent task checks."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; run val, then register an experiment")
    if worlds < 1 or count < 0 or not depths or min(depths) < 1:
        raise ValueError("worlds must be positive, tasks non-negative, depths positive")
    if not practices or min(practices) < 0:
        raise ValueError("practice must be non-negative integers")
    if not agents or any(name not in AGENTS for name in agents):
        raise ValueError(f"unknown agents; available: {', '.join(AGENTS)}")
    names = list(dict.fromkeys([*agents, "random", "history"]))
    pairs = {size: {w: practice(split, w, size) for w in range(worlds)} for size in practices}
    rows = []
    for depth in depths:
        generated = {w: make_tasks(split, w, depth, count) for w in range(worlds)}
        for size in practices:
            for name in names:
                solved = total = decisions = nodes = cpu_ns = experiences = 0
                for w in range(worlds):
                    env, agent = world(split, w), AGENTS[name](0)
                    for item, op in pairs[size][w]:
                        agent.observe(item, op, env.apply(item, op))
                    for task in generated[w]:
                        total += 1
                        item = task.start
                        for _ in range(BUDGET * depth):
                            if item == task.goal:
                                break
                            started = time.process_time_ns()
                            op = agent.act(item, task.goal)
                            cpu_ns += time.process_time_ns() - started
                            nodes += getattr(agent, "nodes", 0)
                            result = env.apply(item, op)
                            agent.observe(item, op, result)
                            decisions += 1
                            experiences += 1
                            item = result
                        solved += item == task.goal
                rows.append({
                    "agent": name, "depth": depth, "practice": size, "tasks": total,
                    "solved": solved / total if total else None,
                    "real_experiences": {"test": experiences,
                                         "practice": sum(len(v) for v in pairs[size].values())},
                    "nodes": nodes / decisions if decisions else 0.0,
                    "cpu_us_per_decision": cpu_ns / decisions / 1000.0 if decisions else 0.0})
    rates = {(row["depth"], row["practice"], row["agent"]): row["solved"] for row in rows}
    for row in rows:
        key = row["depth"], row["practice"]
        row["normalized"] = normalized(row["solved"], rates[(*key, "random")],
                                       rates[(*key, "history")])
    return {"split": split, "worlds": worlds, "tasks": count, "depths": list(depths),
            "practice": list(practices), "agents": names, "results": rows,
            "task_checks": _task_checks(split, worlds, count, depths)}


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
                          [name.strip() for name in args.agents.split(",") if name.strip()])
    except ValueError as error:
        print(f"lab.skill_eval: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
