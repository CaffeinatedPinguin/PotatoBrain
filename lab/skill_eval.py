"""S0 evaluation: task checks and skill acquisition per agent, seed, depth and practice.

``test`` is refused on purpose: no S0/S1 experiment is registered yet, so no ``EXP-NNN`` entry
and gate could legitimise it (``intelligence-lab.md``).
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
import time
from pathlib import Path

from lab.env import SPLITS
from lab.skill import OPS, composition_world, detour_world, world
from lab.skill_agent import MAX_NODES
from lab.skill_agents import AGENTS, ORACLE_AGENTS, REUSE_AGENTS, RandomAgent
from lab.skill_dependency import (consumer_first_depth, dependency_ops, dependency_practice,
                                  dependency_roles, dependency_tasks, dependency_world)
from lab.skill_tasks import (all_shortest_paths_detour, chain_bounds, composition_open_tasks,
                             composition_practice, composition_tasks, detour_tasks, practice,
                             tasks as make_tasks)

BUDGET = 2  # applications per depth
ALL_AGENTS = {**AGENTS, **REUSE_AGENTS}
PRIOR = 0.2  # minimum usable (history - random) gap
UNKNOWN = "unknown"
VARIANTS = ("s0", "detour", "composition", "open", "dependency", "dependency_free")
DEPENDENCY_VARIANTS = ("dependency", "dependency_free")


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


def _run_tasks(env, agent, tasks, limit, learn, order="forward"):
    """Play ``tasks`` from one knowledge state; ``learn=False`` copies the agent per task.

    Frozen tasks never call ``observe``. Frozen copies share ``plan_memory`` (and only that), so
    a plan cache crosses tasks; ``order`` reverses the list for the order control. Returns the
    solved count, decisions, nodes, act and observe time, observations and the solved/unsolved
    (count, nodes, act time).
    """
    tasks = list(reversed(tasks)) if order == "reverse" else tasks
    shared = getattr(agent, "plan_memory", None)
    solved = decisions = nodes = act_ns = tests = observe_ns = 0
    groups = {"solved": [0, 0, 0], "unsolved": [0, 0, 0]}
    for task in tasks:
        player = agent if learn else copy.deepcopy(agent)
        if not learn and shared is not None:
            player.plan_memory = shared
        if hasattr(player, "reset_plan"):
            player.reset_plan()
        item, task_nodes, task_ns = task.start, 0, 0
        for _ in range(limit):
            if item == task.goal:
                break
            started = time.process_time_ns()
            op = player.act(item, task.goal)
            task_ns += time.process_time_ns() - started
            task_nodes += getattr(player, "nodes", 0)
            result = env.apply(item, op)
            if learn:
                started = time.process_time_ns()
                player.observe(item, op, result)
                observe_ns += time.process_time_ns() - started
                tests += 1
            decisions += 1
            item = result
        hit = item == task.goal
        solved += hit
        nodes += task_nodes
        act_ns += task_ns
        group = groups["solved" if hit else "unsolved"]
        group[0] += 1
        group[1] += task_nodes
        group[2] += task_ns
    return solved, decisions, nodes, act_ns, tests, observe_ns, groups


def _task_checks(split, worlds, count, depths, variant="s0"):
    checks = {}
    for depth in depths:
        no_tasks = total = random_hits = greedy_hits = fixed_hits = hamming = pinned = detours = 0
        ordered = 0
        minimums, maximums, order_extra = {}, {}, {}
        for w in range(worlds):
            if variant == "s0":
                env, generated = world(split, w), make_tasks(split, w, depth, count)
            elif variant == "detour":
                env, generated = detour_world(split, w, depth), detour_tasks(split, w, depth, count)
            elif variant in DEPENDENCY_VARIANTS:
                control = variant == "dependency_free"
                env = dependency_world(split, w, control)
                generated = dependency_tasks(split, w, depth, count, control)
            else:
                env = composition_world(split, w)
                make = composition_tasks if variant == "composition" else composition_open_tasks
                generated = make(split, w, depth, count)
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
                detours += all_shortest_paths_detour(env, task.start, task.goal) is True
                if variant in DEPENDENCY_VARIANTS:
                    roles, ops = dependency_roles(split, w), dependency_ops(split, w)
                    order = consumer_first_depth(env, task.start, task.goal,
                                                 ops[roles.consumer], ops[2],
                                                 ops[1 - roles.consumer])
                    extra = "none" if order is None else str(order - task.depth)
                    order_extra[extra] = order_extra.get(extra, 0) + 1
                    ordered += order is not None and order > task.depth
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
            "every_path_detours": _share(detours, total),
            "consumer_first_extra": {key: order_extra[key] for key in sorted(order_extra)},
            "consumer_first_longer": _share(ordered, total),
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


def summarize(rows, reference=True):
    """Per (depth, practice, agent) medians, normalisation and reference-beaten flags.

    ``reference=False`` skips ``beats_reference``/``cells_beaten``: the detour variant has no valid
    reference family to beat.
    """
    cells: dict[tuple[int, int], dict[str, list[float]]] = {}
    learning: dict[tuple[int, int], dict[str, list[float]]] = {}
    for row in rows:
        key = row["depth"], row["practice"]
        cells.setdefault(key, {}).setdefault(row["agent"], []).append(row["solved"])
        learning.setdefault(key, {}).setdefault(row["agent"], []).append(row.get("solved_learning"))
    summary, beaten = [], []
    for depth, size in sorted(cells):
        by_agent = cells[(depth, size)]
        medians = {name: _median([value for value in values if value is not None])
                   for name, values in by_agent.items()}
        random_rate, history = medians.get("random"), medians.get("history")
        cell_beaten = False
        for name in sorted(by_agent):
            solved = medians[name]
            beats = (reference and name not in ("history", "random") and solved is not None
                     and history is not None and solved > history)
            cell_beaten = cell_beaten or beats
            learned = learning[(depth, size)][name]
            summary.append({
                "depth": depth, "practice": size, "agent": name,
                "seeds": len(by_agent[name]), "solved_median": solved,
                "solved_learning_median": _median([value for value in learned
                                                   if value is not None]),
                "normalized": normalized(solved, random_rate, history),
                "beats_reference": beats if reference else None,
                "ceiling": history is not None and history >= 1.0,
            })
        if cell_beaten:
            beaten.append({"depth": depth, "practice": size})
    return summary, beaten


def evaluate(split, worlds, count, depths, practices, agents, seeds=(0,), *,
             variant="s0", frozen=False, budget=MAX_NODES, order="forward",
             commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    """Run every cell and return the metrics, the per-seed rows and the task checks.

    ``seeds`` are the agent seeds; every ``(depth, practice, seed, agent)`` cell is reported and
    ``summary`` holds the per-seed medians. ``commit``, ``dirty`` and ``image`` are recorded in
    ``manifest`` with the Python version. ``variant`` selects the world and task family: ``s0``
    (the original world), ``detour`` (the S2 variant), ``composition`` (the S3 variant with two
    independent chains; depth 4 is one chain and depth 8 is both), ``open`` (the same chains
    with the detour step already taken; depth 3 is one chain and depth 6 is both), ``dependency``
    (the S5 shared-resource world; depth 3 for both goal steps and the spend) or
    ``dependency_free`` (the same starts and goals without the shared resource). With ``frozen``
    the agent is deep-copied after practice and sees one task per copy without ``observe``; the old
    in-test learning pass is reported as ``solved_learning``. ``budget`` bounds planning nodes per
    action for every planner, and ``order`` reverses the tasks of a world for the reuse control.
    ``test`` is refused: no experiment is registered.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; no S0/S1 experiment is registered")
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; available: {', '.join(VARIANTS)}")
    if worlds < 1 or count < 0 or not depths or min(depths) < 1:
        raise ValueError("worlds must be positive, tasks non-negative, depths positive")
    if not practices or min(practices) < 0:
        raise ValueError("practice must be non-negative integers")
    known = set(ALL_AGENTS) | set(ORACLE_AGENTS)
    if not agents or any(name not in known for name in agents):
        raise ValueError(f"unknown agents; available: {', '.join(sorted(known))}")
    if not isinstance(budget, int) or budget < 1:
        raise ValueError("budget must be a positive integer")
    if order not in ("forward", "reverse"):
        raise ValueError("order must be forward or reverse")
    seeds = tuple(seeds)
    if not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of integers")
    names = list(dict.fromkeys([*agents, "random", "history"]))
    if variant in ("composition", "open"):
        practice_pairs = composition_practice
    elif variant in DEPENDENCY_VARIANTS:
        practice_pairs = (lambda s, w, n: dependency_practice(s, w, n,
                                                              variant == "dependency_free"))
    else:
        practice_pairs = practice
    pairs = {size: {w: practice_pairs(split, w, size) for w in range(worlds)}
             for size in practices}
    rows = []
    for depth in depths:
        if variant == "s0":
            environments = {w: world(split, w) for w in range(worlds)}
            generated = {w: make_tasks(split, w, depth, count) for w in range(worlds)}
        elif variant == "detour":
            environments = {w: detour_world(split, w, depth) for w in range(worlds)}
            generated = {w: detour_tasks(split, w, depth, count) for w in range(worlds)}
        elif variant in DEPENDENCY_VARIANTS:
            control = variant == "dependency_free"
            environments = {w: dependency_world(split, w, control) for w in range(worlds)}
            generated = {w: dependency_tasks(split, w, depth, count, control)
                         for w in range(worlds)}
        else:
            environments = {w: composition_world(split, w) for w in range(worlds)}
            make = composition_tasks if variant == "composition" else composition_open_tasks
            generated = {w: make(split, w, depth, count) for w in range(worlds)}
        for size in practices:
            for seed in seeds:
                for name in names:
                    solved = total = decisions = nodes = observes = 0
                    act_ns = observe_ns = experiences = build_ns = 0
                    learned_solved = learned_total = learned_actions = 0
                    memory_entries = None
                    groups = {"solved": [0, 0, 0], "unsolved": [0, 0, 0]}
                    planner = False
                    for w in range(worlds):
                        env = environments[w]
                        oracle = ORACLE_AGENTS.get(name)
                        agent = oracle(env, seed) if oracle else ALL_AGENTS[name](seed)
                        planner = planner or hasattr(agent, "nodes")
                        if hasattr(agent, "budget"):
                            agent.budget = budget
                        for item, op in pairs[size][w]:
                            started = time.process_time_ns()
                            agent.observe(item, op, env.apply(item, op))
                            observe_ns += time.process_time_ns() - started
                            observes += 1
                        prepare = getattr(agent, "prepare", None)  # once, before copy and tasks
                        if prepare is not None:
                            started = time.process_time_ns()
                            prepare()
                            build_ns += time.process_time_ns() - started
                        tasks = generated[w]
                        total += len(tasks)
                        if frozen:
                            snapshot = copy.deepcopy(agent)
                            learned = _run_tasks(env, agent, tasks, BUDGET * depth,
                                                 learn=True, order=order)
                            learned_solved += learned[0]
                            learned_total += len(tasks)
                            learned_actions += learned[1]
                            primary = _run_tasks(env, snapshot, tasks, BUDGET * depth,
                                                 learn=False, order=order)
                        else:
                            primary = _run_tasks(env, agent, tasks, BUDGET * depth,
                                                 learn=True, order=order)
                        memory = getattr(snapshot if frozen else agent, "plan_memory", None)
                        if memory is not None:
                            memory_entries = (memory_entries or 0) + len(memory)
                        solved += primary[0]
                        decisions += primary[1]
                        nodes += primary[2]
                        act_ns += primary[3]
                        experiences += primary[4]
                        observes += primary[4]
                        observe_ns += primary[5]
                        for key, group in primary[6].items():
                            groups[key][0] += group[0]
                            groups[key][1] += group[1]
                            groups[key][2] += group[2]
                    count_solved, nodes_solved, ns_solved = groups["solved"]
                    count_unsolved, nodes_unsolved, ns_unsolved = groups["unsolved"]
                    practice_total = sum(len(v) for v in pairs[size].values())
                    rows.append({
                        "agent": name, "depth": depth, "practice": size, "seed": seed,
                        "tasks": total, "solved": solved / total if total else None,
                        "solved_learning": (learned_solved / learned_total
                                            if frozen and learned_total else None),
                        "learning_actions": learned_actions if frozen else None,
                        "learning_experiences": (practice_total + learned_actions
                                                 if frozen else None),
                        "real_experiences": {"test": experiences, "practice": practice_total},
                        "build_cpu_us": build_ns / 1000.0,
                        "observe_cpu_us": observe_ns / 1000.0,
                        "act_cpu_us": act_ns / 1000.0,
                        "decisions": decisions,
                        "nodes_total": nodes,
                        "nodes": nodes / decisions if planner and decisions else None,
                        "planner": planner,
                        "plan_nodes_solved": (nodes_solved / count_solved
                                              if planner and count_solved else None),
                        "plan_nodes_unsolved": (nodes_unsolved / count_unsolved
                                                if planner and count_unsolved else None),
                        "plan_cpu_us_solved": (ns_solved / count_solved / 1000.0
                                               if planner and count_solved else None),
                        "plan_cpu_us_unsolved": (ns_unsolved / count_unsolved / 1000.0
                                                 if planner and count_unsolved else None),
                        "plan_memory_entries": memory_entries,
                        "cpu_us_per_act": act_ns / decisions / 1000.0 if decisions else 0.0,
                        "cpu_us_per_observe": (observe_ns / observes / 1000.0
                                               if observes else 0.0)})
    rates = {(row["depth"], row["practice"], row["seed"], row["agent"]): row["solved"]
             for row in rows}
    for row in rows:
        key = row["depth"], row["practice"], row["seed"]
        row["normalized"] = normalized(row["solved"], rates[(*key, "random")],
                                       rates[(*key, "history")])
    summary, beaten = summarize(rows, reference=variant == "s0")
    checks = _task_checks(split, worlds, count, depths, variant)
    peak_rss_kib = _peak_rss_kib()  # after the task checks, the most expensive stage
    return {"split": split, "variant": variant, "frozen": frozen, "worlds": worlds,
            "tasks": count, "depths": list(depths), "practice": list(practices),
            "agents": names, "seeds": list(seeds),
            "planner_budget": budget, "task_order": order,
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
    parser.add_argument("--variant", choices=VARIANTS, default="s0",
                        help="s0 (original), detour (S2), composition (S3) or open (S3 control)")
    parser.add_argument("--frozen", choices=("yes", "no"), default="no",
                        help="freeze the agent after practice; report test learning separately")
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--tasks", type=int, default=1)
    parser.add_argument("--depths", default="2,4", help="comma separated, e.g. 2,4,8")
    parser.add_argument("--practice", default="0", help="comma separated, e.g. 0,32,128,512")
    parser.add_argument("--agents", default=",".join(AGENTS),
                        help="comma separated; reuse and reuse_memory add the plan variants")
    parser.add_argument("--seeds", default="0", help="comma separated agent seeds, e.g. 0,1,2")
    parser.add_argument("--budget", type=int, default=MAX_NODES)
    parser.add_argument("--order", choices=("forward", "reverse"), default="forward")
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
                          _ints(args.seeds, "seeds"), variant=args.variant,
                          frozen=args.frozen == "yes", budget=args.budget, order=args.order,
                          commit=args.commit, dirty=args.dirty, image=args.image)
    except ValueError as error:
        print(f"lab.skill_eval: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
