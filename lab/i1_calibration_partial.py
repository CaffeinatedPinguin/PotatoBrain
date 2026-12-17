"""CAL7: partial-credit task family with independent gadgets and detour6 diagnosis.

The calibrated ``detour6`` level (``lab/i1_calibration.py``) is all-or-nothing per world-seed:
all four tasks use the same six-rule forced chain, so the fresh resident either knows the whole
chain or none of it.  This new module adds one family, ``partial``, built from the existing
``composition_world``: both depth-4 gadgets start ready and each task asks for only one gadget's
depth-4 chain, so the two gadgets are independent critical points.  Balanced two-per-gadget task
sets allow a fresh resident to solve one gadget without the other (partial per world-seed).
The module also exposes a diagnostic that reproduces the shared-chain / all-or-nothing pattern
of ``detour6``.  Only ``train`` (calibration) and ``val`` (verification) are used; ``test`` is
refused by API and CLI.  Existing mechanisms, budgets and results are unchanged; the oracle is
a marked evaluation-only ``TrueRules`` ceiling.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import platform
import sys
import time
from pathlib import Path

from lab import i1_calibration, i1_life, skill_i0
from lab.env import SPLITS
from lab.i1_life import (DEFAULT_COMPONENTS, NEW_LEARN, NEW_TASKS, _counts, _delta,
                         _frozen_rate, _replays, _reverse, _self_acquire,
                         _transition_agent)
from lab.skill import composition_ops, composition_roles, composition_world
from lab.skill_tasks import (COMPOSITION_GOAL, Task, _spare_items, _with_config,
                             all_shortest_paths_detour, chain_bounds, shortest_path)

LOW, HIGH = 0.2, 0.8
MIN_INTERMEDIATE_FRACTION = 0.25
MIN_MEAN_WITHIN_STD = 0.10
DEPTH = 4
FAMILY = "partial_gadgets"
UNKNOWN = "unknown"
CRITERION = (
    "complete partial family (NEW_TASKS=4 tasks in every evaluated world) with all tasks "
    "reachable and marked oracle rate 1.0; at least 25% of world-seed rows have fresh rate "
    "strictly inside (0.2,0.8), and mean within-world-seed task standard deviation is >= 0.10. "
    "The fixed family (two independent depth-4 composition gadgets, two tasks per gadget, "
    "NEW_LEARN=64) is frozen on train and verified on val with the same criterion."
)
LEVELS = ("partial", "detour6")


def _check(split: str, index: int) -> None:
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def resolve_level(level: str) -> dict:
    if level == "partial":
        return {"name": "partial", "family": FAMILY, "depth": DEPTH, "blocks": 2}
    if level == "detour6":
        return {"name": "detour6", "family": "detour", "depth": 6, "blocks": 1}
    raise ValueError(f"unknown level {level!r}")


def task_world(split: str, index: int):
    """Existing two-gadget composition world for the new partial family."""
    _check(split, index)
    return composition_world(split, index)


def _all_partial_tasks(split: str, index: int) -> list[Task]:
    env, roles = task_world(split, index), composition_roles(split, index)
    ready, done = (0, 0, 0), COMPOSITION_GOAL
    found = []
    for spare in _spare_items(roles):
        start = _with_config(spare, roles, (ready, ready))
        for gadget in (0, 1):
            configs = [ready, ready]
            configs[gadget] = done
            goal = _with_config(spare, roles, tuple(configs))
            path = shortest_path(env, start, goal)
            if path is None or len(path) != DEPTH:
                continue
            if chain_bounds(env, start, goal) != (DEPTH, DEPTH):
                continue
            if all_shortest_paths_detour(env, start, goal) is not True:
                continue
            found.append(Task(start, goal, DEPTH))
    return found


def tasks_for_level(split: str, index: int, count: int = NEW_TASKS) -> list[Task]:
    """Balanced prefix of partial tasks: alternating gadget 0 / gadget 1 tasks.

    All starts are the existing ``_spare_items`` of the composition world (removed from
    ``composition_practice_items``), outside practice.  Each task requires exactly one gadget's
    four forced-chain operations; the other gadget is already ready and must stay untouched.
    """
    _check(split, index)
    if not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    if count == 0:
        return []
    return _all_partial_tasks(split, index)[:count]


def task_gadget(task: Task, split: str, index: int) -> int | None:
    """Evaluator diagnostic: which independent gadget (0 or 1) a partial task requires."""
    _check(split, index)
    ops = composition_ops(split, index)
    path = shortest_path(task_world(split, index), task.start, task.goal)
    if path is None:
        return None
    if set(path) == set(ops[:4]):
        return 0
    if set(path) == set(ops[4:]):
        return 1
    return None


def _level_world_tasks(level: str, split: str, index: int, count: int):
    resolve_level(level)
    if level == "partial":
        return task_world(split, index), tasks_for_level(split, index, count)
    return (i1_calibration.task_world("detour6", split, index),
            i1_calibration.tasks_for_level("detour6", split, index, count))


def _task_outcomes(agent, env, task_list, reverse) -> list[int]:
    """Frozen per-task solved flags (same sequential snapshot protocol as ``_frozen_rate``)."""
    if not task_list:
        return []
    snapshot = copy.deepcopy(agent)
    return [int(i1_life._play_task(snapshot, env, task, reverse, False, None)["solved"])
            for task in task_list]


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def _fresh_row(level: str, split: str, index: int, seed: int, count: int) -> dict:
    env, tasks = _level_world_tasks(level, split, index, count)
    reverse = _reverse(env)
    reachable = sum(int(shortest_path(env, task.start, task.goal) is not None)
                    for task in tasks)
    started = time.process_time_ns()
    resident = i1_life.Resident("resident", env, seed, DEFAULT_COMPONENTS)
    agent = resident.transition
    before, replay0, meter = _counts(agent), _replays(agent), []
    if tasks:
        _self_acquire(resident, env, NEW_LEARN, tasks[0].start, meter)
    outcomes = _task_outcomes(agent, env, tasks, reverse)
    fresh_rate = sum(outcomes) / len(tasks) if tasks else None
    fresh_us = (time.process_time_ns() - started) / 1000.0
    counts = _counts(agent)
    delta = _delta(before, counts)
    memory = dict(skill_i0._memory_stats(agent))
    memory["state_bytes"] = len(pickle.dumps(agent))
    oracle = skill_i0.I0Agent(skill_i0.TrueRules(env), seed)
    oracle_rate = _frozen_rate(oracle, env, tasks, reverse) if tasks else None
    scratch = _transition_agent("resident", env, seed, DEFAULT_COMPONENTS)
    scratch_rate = _frozen_rate(scratch, env, tasks, reverse) if tasks else None
    solved = sum(outcomes) if tasks else 0
    oracle_solved = int(round((oracle_rate or 0.0) * len(tasks))) if tasks else 0
    scratch_solved = int(round((scratch_rate or 0.0) * len(tasks))) if tasks else 0
    p = solved / len(tasks) if tasks else None
    meta = resolve_level(level)
    return {
        "level": level, "family": meta["family"], "depth": meta["depth"],
        "blocks": meta["blocks"], "split": split, "world": index, "seed": seed,
        "tasks": len(tasks), "solved": solved, "fresh_rate": fresh_rate,
        "outcomes": outcomes,
        "gadgets": ([task_gadget(task, split, index) for task in tasks]
                    if level == "partial" else None),
        "within_std": math.sqrt(p * (1.0 - p)) if p is not None else None,
        "within_spread": (max(outcomes) - min(outcomes)) if outcomes else None,
        "all_or_nothing": bool(outcomes and (all(outcomes) or not any(outcomes))),
        "reachable": reachable, "oracle_marked": True, "oracle_privileged": True,
        "oracle_solved": oracle_solved, "oracle_rate": oracle_rate,
        "scratch_solved": scratch_solved, "scratch_rate": scratch_rate,
        "experiences": delta["lived"], "own": delta["own"],
        "delivered": delta["delivered"], "updates": delta["updates"],
        "predictions": delta["predictions"], "replays": _replays(agent) - replay0,
        "acquire_cpu_us": sum(meter) / 1000.0, "cpu_us": fresh_us,
        "memory": memory,
    }


def _criterion_met(entry: dict) -> bool:
    return bool(
        entry.get("complete") and entry.get("all_reachable")
        and entry.get("oracle_rate") == 1.0
        and entry.get("intermediate_fraction") is not None
        and entry["intermediate_fraction"] >= MIN_INTERMEDIATE_FRACTION
        and entry.get("mean_within_std") is not None
        and entry["mean_within_std"] >= MIN_MEAN_WITHIN_STD)


def _summarize(rows, order, count) -> list[dict]:
    out = []
    for name in order:
        group = [row for row in rows if row["level"] == name]
        tasks = sum(row["tasks"] for row in group)
        solved = sum(row["solved"] for row in group)
        oracle_solved = sum(row["oracle_solved"] for row in group)
        scratch_solved = sum(row["scratch_solved"] for row in group)
        rates = [row["fresh_rate"] for row in group if row["fresh_rate"] is not None]
        intermediate = [row for row in group if row["fresh_rate"] is not None
                        and LOW < row["fresh_rate"] < HIGH]
        mixed = [row for row in group if 0 < row["solved"] < row["tasks"]]
        per_seed, per_world = {}, {}
        for seed in sorted({row["seed"] for row in group}):
            sub = [row for row in group if row["seed"] == seed]
            sub_tasks = sum(row["tasks"] for row in sub)
            sub_solved = sum(row["solved"] for row in sub)
            seed_rates = [row["fresh_rate"] for row in sub if row["fresh_rate"] is not None]
            per_seed[str(seed)] = {
                "runs": len(sub), "tasks": sub_tasks, "solved": sub_solved,
                "fresh_rate": sub_solved / sub_tasks if sub_tasks else None,
                "min": min(seed_rates) if seed_rates else None,
                "max": max(seed_rates) if seed_rates else None}
        for world in sorted({row["world"] for row in group}):
            sub = [row for row in group if row["world"] == world]
            sub_tasks = sum(row["tasks"] for row in sub)
            sub_solved = sum(row["solved"] for row in sub)
            per_world[str(world)] = {
                "runs": len(sub), "tasks": sub_tasks, "solved": sub_solved,
                "fresh_rate": sub_solved / sub_tasks if sub_tasks else None}
        meta = resolve_level(name)
        entry = {
            "level": name, "family": meta["family"], "depth": meta["depth"],
            "blocks": meta["blocks"], "runs": len(group), "tasks": tasks,
            "solved": solved, "fresh_rate": solved / tasks if tasks else None,
            "mean_rate": _mean(rates),
            "median_rate": i1_calibration._median(rates),
            "min": min(rates) if rates else None, "max": max(rates) if rates else None,
            "wilson95": i1_calibration._wilson(solved, tasks),
            "per_seed": per_seed, "per_world": per_world,
            "oracle_solved": oracle_solved,
            "oracle_rate": oracle_solved / tasks if tasks else None,
            "scratch_solved": scratch_solved,
            "scratch_rate": scratch_solved / tasks if tasks else None,
            "all_reachable": bool(group) and all(row["reachable"] == row["tasks"]
                                                 for row in group),
            "complete": bool(group) and all(row["tasks"] == count for row in group),
            "intermediate_fraction": len(intermediate) / len(group) if group else None,
            "mixed_fraction": len(mixed) / len(group) if group else None,
            "mean_within_std": _mean([row["within_std"] for row in group]),
            "mean_within_spread": _mean([row["within_spread"] for row in group]),
            "all_or_nothing_fraction": (sum(int(row["all_or_nothing"]) for row in group)
                                        / len(group) if group else None),
        }
        entry["criterion_met"] = _criterion_met(entry)
        out.append(entry)
    return out


def evaluate(levels=("partial",), split: str = "val", worlds: int = 5,
             seeds=(0, 1, 2), count: int = NEW_TASKS, commit: str = UNKNOWN,
             dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    """Evaluate fresh, marked oracle and scratch on train or val; test is refused."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds = tuple(seeds)
    if (not isinstance(worlds, int) or worlds < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)
            or not isinstance(count, int) or count < 1):
        raise ValueError("worlds and count must be positive, seeds integers")
    names = tuple(resolve_level(level)["name"] for level in levels)
    if not names or len(set(names)) != len(names):
        raise ValueError("levels must be a non-empty unique sequence")
    started = time.process_time()
    rows = []
    for name in names:
        for index in range(worlds):
            for seed in seeds:
                rows.append(_fresh_row(name, split, index, seed, count))
    summary = _summarize(rows, names, count)
    return {
        "experiment": "cal7", "split": split, "worlds": worlds,
        "seeds": list(seeds), "levels": list(names), "tasks_per_world": count,
        "privileged": ["oracle"], "agent": ["fresh"],
        "settings": {"new_learn": NEW_LEARN, "new_tasks": NEW_TASKS,
                     "fresh_components": list(DEFAULT_COMPONENTS),
                     "family": FAMILY, "depth": DEPTH, "gadgets": 2,
                     "criterion_range": [LOW, HIGH],
                     "min_intermediate_fraction": MIN_INTERMEDIATE_FRACTION,
                     "min_mean_within_std": MIN_MEAN_WITHIN_STD},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started,
        "rows": rows, "summary": summary,
    }


def calibrate(split: str = "train", worlds: int = 8, seeds=(0, 1, 2),
              count: int = NEW_TASKS, commit: str = UNKNOWN, dirty: str = UNKNOWN,
              image: str = UNKNOWN) -> dict:
    """Calibrate and freeze the fixed partial family on train only."""
    if split != "train":
        raise ValueError("calibration runs only on train; val and test are refused")
    report = evaluate(("partial",), split, worlds, seeds, count, commit, dirty, image)
    entry = report["summary"][0]
    report["criterion"] = CRITERION
    report["calibration"] = {
        "metric": "intermediate world-seed fraction and mean within-world task std",
        "range": [LOW, HIGH],
        "min_intermediate_fraction": MIN_INTERMEDIATE_FRACTION,
        "min_mean_within_std": MIN_MEAN_WITHIN_STD,
        "intermediate_fraction": entry["intermediate_fraction"],
        "mean_within_std": entry["mean_within_std"],
        "mean_within_spread": entry["mean_within_spread"],
        "calibrated": entry["criterion_met"],
        "frozen": {"family": FAMILY, "depth": DEPTH, "gadgets": 2,
                   "tasks_per_gadget": 2, "tasks": count,
                   "new_learn": NEW_LEARN, "components": list(DEFAULT_COMPONENTS)},
    }
    return report


def verify(split: str = "val", worlds: int = 5, seeds=(0, 1, 2), level: str = "partial",
           count: int = NEW_TASKS, commit: str = UNKNOWN, dirty: str = UNKNOWN,
           image: str = UNKNOWN) -> dict:
    """Verify one frozen level on val only; train and test are refused."""
    if split != "val":
        raise ValueError("verification runs only on val; train and test are refused")
    resolve_level(level)
    return evaluate((level,), split, worlds, seeds, count, commit, dirty, image)


def diagnose_detour6(split: str = "val", worlds: int = 5, seeds=(0, 1, 2),
                     count: int = NEW_TASKS, commit: str = UNKNOWN,
                     dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    """Structural and per-task diagnostic of the existing detour6 all-or-nothing result."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds = tuple(seeds)
    if (not isinstance(worlds, int) or worlds < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)
            or not isinstance(count, int) or count < 1):
        raise ValueError("worlds and count must be positive, seeds integers")
    started = time.process_time()
    rows = []
    for index in range(worlds):
        env = i1_calibration.task_world("detour6", split, index)
        tasks = i1_calibration.tasks_for_level("detour6", split, index, count)
        reverse = _reverse(env)
        paths = [shortest_path(env, task.start, task.goal) or [] for task in tasks]
        op_sets = [tuple(sorted(set(path))) for path in paths]
        rules = [tuple(sorted((op, env.rules[op].condition, env.rules[op].value,
                               env.rules[op].target) for op in path))
                 for path in paths]
        shared_path_ops = len(set(op_sets)) <= 1
        shared_rule_set = len(set(rules)) <= 1
        rule_ops = list(op_sets[0]) if op_sets else []
        rule_specs = [list(item) for item in rules[0]] if rules else []
        reachable = sum(int(shortest_path(env, task.start, task.goal) is not None)
                        for task in tasks)
        for seed in seeds:
            row_started = time.process_time_ns()
            resident = i1_life.Resident("resident", env, seed, DEFAULT_COMPONENTS)
            agent = resident.transition
            before, replay0, meter = _counts(agent), _replays(agent), []
            if tasks:
                _self_acquire(resident, env, NEW_LEARN, tasks[0].start, meter)
            snapshots = [i1_life._task_snapshot(copy.deepcopy(agent), env, task)
                         for task in tasks]
            outcomes = _task_outcomes(agent, env, tasks, reverse)
            k, n = sum(outcomes), len(outcomes)
            pairs = n * (n - 1) // 2 if n > 1 else 0
            agreement = ((k * (k - 1) // 2 + (n - k) * (n - k - 1) // 2) / pairs
                         if pairs else None)
            counts = _counts(agent)
            delta = _delta(before, counts)
            memory = dict(skill_i0._memory_stats(agent))
            memory["state_bytes"] = len(pickle.dumps(agent))
            rows.append({
                "split": split, "world": index, "seed": seed, "tasks": n,
                "solved": k, "fresh_rate": k / n if n else None,
                "outcomes": outcomes, "reachable": reachable,
                "all_or_nothing": bool(n and (k == 0 or k == n)),
                "pairwise_agreement": agreement,
                "shared_path_ops": shared_path_ops, "shared_rule_set": shared_rule_set,
                "rule_ops": rule_ops, "rule_specs": rule_specs,
                "path_known": [bool(item["active_ok"]) for item in snapshots],
                "path_missing": [int(item["missing"]) for item in snapshots],
                "path_wrong": [int(item["wrong"]) for item in snapshots],
                "experiences": delta["lived"], "own": delta["own"],
                "delivered": delta["delivered"], "updates": delta["updates"],
                "predictions": delta["predictions"],
                "replays": _replays(agent) - replay0,
                "acquire_cpu_us": sum(meter) / 1000.0,
                "cpu_us": (time.process_time_ns() - row_started) / 1000.0,
                "memory": memory,
            })
    tasks_total = sum(row["tasks"] for row in rows)
    solved_total = sum(row["solved"] for row in rows)
    agreements = [row["pairwise_agreement"] for row in rows
                  if row["pairwise_agreement"] is not None]
    summary = {
        "runs": len(rows), "tasks": tasks_total, "solved": solved_total,
        "fresh_rate": solved_total / tasks_total if tasks_total else None,
        "all_or_nothing_fraction": (sum(int(row["all_or_nothing"]) for row in rows)
                                    / len(rows) if rows else None),
        "mean_pairwise_agreement": _mean(agreements),
        "shared_path_ops_fraction": (sum(int(row["shared_path_ops"]) for row in rows)
                                     / len(rows) if rows else None),
        "shared_rule_set_fraction": (sum(int(row["shared_rule_set"]) for row in rows)
                                     / len(rows) if rows else None),
        "per_seed": {
            str(seed): {
                "runs": len([row for row in rows if row["seed"] == seed]),
                "solved": sum(row["solved"] for row in rows if row["seed"] == seed),
                "tasks": sum(row["tasks"] for row in rows if row["seed"] == seed)}
            for seed in sorted(seeds)},
    }
    return {
        "experiment": "cal7_detour6_diagnostic", "split": split, "worlds": worlds,
        "seeds": list(seeds), "tasks_per_world": count,
        "privileged": ["evaluator_truth_diagnostic"], "agent": ["fresh"],
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started,
        "summary": summary, "rows": rows,
    }


def screen(train_worlds: int = 8, val_worlds: int = 5, seeds=(0, 1, 2),
           commit: str = UNKNOWN, dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    """Train calibration, frozen family, val verification and detour6 diagnosis."""
    train = calibrate("train", train_worlds, seeds, commit=commit, dirty=dirty,
                      image=image)
    val = evaluate(("partial",), "val", val_worlds, seeds, commit=commit,
                   dirty=dirty, image=image)
    entry = val["summary"][0]
    decision = {
        "calibrated_on_train": train["calibration"]["calibrated"],
        "verified_on_val": entry["criterion_met"],
        "intermediate_fraction": entry["intermediate_fraction"],
        "mean_within_std": entry["mean_within_std"],
        "fresh_rate": entry["fresh_rate"], "oracle_rate": entry["oracle_rate"],
        "scratch_rate": entry["scratch_rate"],
    }
    return {
        "experiment": "cal7", "selected_level": "partial",
        "criterion": CRITERION, "calibration": train["calibration"],
        "val_decision": decision,
        "settings": {"new_learn": NEW_LEARN, "new_tasks": NEW_TASKS,
                     "fresh_components": list(DEFAULT_COMPONENTS),
                     "family": FAMILY, "depth": DEPTH, "gadgets": 2,
                     "tasks_per_gadget": 2},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "train": train, "val": val,
        "diagnostic": {
            "train": diagnose_detour6("train", train_worlds, seeds, commit=commit,
                                      dirty=dirty, image=image),
            "val": diagnose_detour6("val", val_worlds, seeds, commit=commit,
                                    dirty=dirty, image=image),
        },
    }


def _f(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _render_eval(lines, report):
    lines.append("| level | runs | tasks | solved | fresh | wilson95 | min..max | oracle | "
                 "scratch | reachable | complete | intermediate | mean_std | criterion |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for entry in report["summary"]:
        lo, hi = entry["wilson95"]
        ci = "n/a" if lo is None else f"{lo:.3f}..{hi:.3f}"
        lines.append(
            f"| {entry['level']} | {entry['runs']} | {entry['tasks']} | {entry['solved']} | "
            f"{_f(entry['fresh_rate'])} | {ci} | {_f(entry['min'])}..{_f(entry['max'])} | "
            f"{_f(entry['oracle_rate'])} | {_f(entry['scratch_rate'])} | "
            f"{'yes' if entry['all_reachable'] else 'no'} | "
            f"{'yes' if entry['complete'] else 'no'} | "
            f"{_f(entry['intermediate_fraction'])} | {_f(entry['mean_within_std'])} | "
            f"{'yes' if entry['criterion_met'] else 'no'} |")
    lines.append("")
    lines.append("| level | seed | world | tasks | solved | fresh | outcomes | gadgets | "
                 "oracle | scratch | exp | own | del | upd | pred | rep | cpu_us | "
                 "state_bytes | contexts | obs |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in sorted(report["rows"], key=lambda item: (
            item["level"], item["seed"], item["world"])):
        mem = row["memory"]
        lines.append(
            f"| {row['level']} | {row['seed']} | {row['world']} | {row['tasks']} | "
            f"{row['solved']} | {_f(row['fresh_rate'])} | {row['outcomes']} | "
            f"{row['gadgets']} | {_f(row['oracle_rate'])} | {_f(row['scratch_rate'])} | "
            f"{row['experiences']} | {row['own']} | {row['delivered']} | "
            f"{row['updates']} | {row['predictions']} | {row['replays']} | "
            f"{row['cpu_us']:.1f} | {mem['state_bytes']} | {mem['contexts']} | "
            f"{mem['observations']} |")


def _render_diag(lines, report):
    summary = report["summary"]
    lines.append(f"split={report['split']} runs={summary['runs']} "
                 f"tasks={summary['tasks']} solved={summary['solved']} "
                 f"fresh={_f(summary['fresh_rate'])} "
                 f"all_or_nothing={_f(summary['all_or_nothing_fraction'])} "
                 f"pairwise={_f(summary['mean_pairwise_agreement'])} "
                 f"shared_ops={_f(summary['shared_path_ops_fraction'])} "
                 f"shared_rules={_f(summary['shared_rule_set_fraction'])}")
    lines.append("| split | world | seed | tasks | solved | fresh | outcomes | "
                 "all_or_nothing | pairwise | shared_ops | shared_rules | rule_ops | "
                 "path_ok | missing | wrong | exp | upd | rep | cpu_us | bytes |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in sorted(report["rows"], key=lambda item: (item["seed"], item["world"])):
        lines.append(
            f"| {row['split']} | {row['world']} | {row['seed']} | {row['tasks']} | "
            f"{row['solved']} | {_f(row['fresh_rate'])} | {row['outcomes']} | "
            f"{'yes' if row['all_or_nothing'] else 'no'} | "
            f"{_f(row['pairwise_agreement'])} | "
            f"{'yes' if row['shared_path_ops'] else 'no'} | "
            f"{'yes' if row['shared_rule_set'] else 'no'} | {row['rule_ops']} | "
            f"{row['path_known']} | {row['path_missing']} | {row['path_wrong']} | "
            f"{row['experiences']} | {row['updates']} | {row['replays']} | "
            f"{row['cpu_us']:.1f} | {row['memory']['state_bytes']} |")


def render_report(report: dict) -> str:
    """Render compact markdown tables and summaries from a CAL7 JSON report."""
    lines = []
    if "train" in report and "val" in report:
        cal = report["calibration"]
        lines.append(f"Calibration: calibrated={cal['calibrated']} "
                     f"intermediate_fraction={_f(cal['intermediate_fraction'])} "
                     f"mean_within_std={_f(cal['mean_within_std'])} "
                     f"frozen={cal['frozen']}")
        lines.append("")
        lines.append("### Train partial calibration")
        _render_eval(lines, report["train"])
        lines.append("")
        lines.append("### Val partial verification")
        _render_eval(lines, report["val"])
        decision = report["val_decision"]
        lines.append("")
        lines.append(f"Val decision: {decision}")
        for key in ("train", "val"):
            lines.append("")
            lines.append(f"### Detour6 diagnostic ({key})")
            _render_diag(lines, report["diagnostic"][key])
    elif report.get("experiment") == "cal7_detour6_diagnostic":
        _render_diag(lines, report)
    else:
        lines.append(f"### {report.get('split', 'report')} evaluation")
        _render_eval(lines, report)
        if "calibration" in report:
            lines.append("")
            lines.append(f"Calibration: {report['calibration']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.i1_calibration_partial",
                                     description=__doc__)
    parser.add_argument("--mode", choices=("calibrate", "verify", "screen", "diagnose"),
                        default="screen")
    parser.add_argument("--split", choices=SPLITS, default=None)
    parser.add_argument("--level", default="partial")
    parser.add_argument("--worlds", type=int, default=None)
    parser.add_argument("--train-worlds", type=int, default=8)
    parser.add_argument("--val-worlds", type=int, default=5)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True)
    try:
        args = parser.parse_args(argv)
    except SystemExit as code:
        return int(code.code)
    if args.split == "test":
        print("lab.i1_calibration_partial: the test split is refused", file=sys.stderr)
        return 2
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        if args.mode == "calibrate":
            split = args.split or "train"
            if split != "train":
                raise ValueError("calibration runs only on train; val and test are refused")
            report = calibrate(split, args.worlds if args.worlds is not None else 8,
                               seeds, commit=args.commit, dirty=args.dirty,
                               image=args.image)
        elif args.mode == "verify":
            split = args.split or "val"
            if split != "val":
                raise ValueError("verification runs only on val; train and test are refused")
            report = verify(split, args.worlds if args.worlds is not None else 5, seeds,
                            args.level, commit=args.commit, dirty=args.dirty,
                            image=args.image)
        elif args.mode == "diagnose":
            split = args.split or "val"
            report = diagnose_detour6(
                split, args.worlds if args.worlds is not None else 5, seeds,
                commit=args.commit, dirty=args.dirty, image=args.image)
        else:
            if args.split not in (None, "val"):
                raise ValueError("screen mode verifies on val only")
            report = screen(args.train_worlds, args.val_worlds, seeds,
                            args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.i1_calibration_partial: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
