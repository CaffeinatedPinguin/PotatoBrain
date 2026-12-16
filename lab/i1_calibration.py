"""CAL6: independent difficulty calibration of stage-6 detour tasks for I1.

The existing stage-6 detour world is depth 4 (``lab/i1_env.py``).  This module
exposes several harder levels built from the existing detour and composition
generators (``lab/skill.py``, ``lab/skill_tasks.py``), without changing the old
variant: ``control4`` is byte-for-byte the existing stage-6 world and task
generator and is the regression control.  Calibration runs only on ``train``;
configuration is frozen after selection and verified on ``val``.  ``test`` is
always refused.  Fresh agents are ordinary ``Resident`` transitions using the
existing ``SelfAcquirer`` and equal new-experience budget ``NEW_LEARN``; the
oracle is a marked evaluation-only ``I0Agent(TrueRules(...))`` ceiling.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from lab import i1_life, skill_i0
from lab.env import SPLITS, derive_seed
from lab.i1_life import (DEFAULT_COMPONENTS, NEW_LEARN, NEW_TASKS, _counts, _delta,
                         _frozen_rate, _replays, _reverse, _self_acquire,
                         _transition_agent)
from lab.skill import composition_world, detour_ops, detour_roles, detour_world, items
from lab.skill_tasks import (Task, all_shortest_paths_detour, chain_bounds,
                             composition_tasks, detour_tasks, shortest_path)

LOW, HIGH = 0.3, 0.8
UNKNOWN = "unknown"
CRITERION = ("complete level (NEW_TASKS tasks in every evaluated world) whose pooled "
             "fresh solved rate over all train worlds, seeds and tasks is in "
             "[0.30, 0.80]; among passing levels choose the rate closest to 0.50 (tie "
             "by registered order); if none passes, the complete level closest to 0.50 "
             "is recorded as best with calibrated=false")


@dataclass(frozen=True)
class Level:
    name: str
    family: str
    depth: int
    blocks: int = 1
    control: bool = False


LEVELS = (
    Level("control4", "detour", 4, 1, True),
    Level("detour5", "detour", 5, 1),
    Level("detour6", "detour", 6, 1),
    Level("detour7", "detour", 7, 1),
    Level("detour8", "detour", 8, 1),
    Level("two_block8", "composition", 8, 2),
)
LEVEL_NAMES = tuple(level.name for level in LEVELS)


def _check(split: str, index: int) -> None:
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def resolve_level(level: str | Level) -> Level:
    if isinstance(level, Level):
        name = level.name
        found = next((item for item in LEVELS if item.name == name), None)
        if found is None or found != level:
            raise ValueError(f"unknown or altered level {level!r}")
        return found
    found = next((item for item in LEVELS if item.name == level), None)
    if found is None:
        raise ValueError(f"unknown level {level!r}")
    return found


def task_world(level: str | Level, split: str, index: int):
    """Environment of ``level`` for ``split``/``index`` (existing generators only)."""
    _check(split, index)
    spec = resolve_level(level)
    if spec.family == "detour" and spec.blocks == 1:
        return detour_world(split, index, spec.depth)
    if spec.family == "composition" and spec.blocks == 2 and spec.depth == 8:
        return composition_world(split, index)
    raise ValueError(f"unsupported level configuration {spec!r}")


def _pattern_tasks(split: str, index: int, depth: int):
    """All verified forced-chain tasks from the detour pattern states (fixed/free any)."""
    env = detour_world(split, index, depth)
    start_bit, chain, _, _ = detour_roles(split, index, depth)
    ops = detour_ops(split, index, depth)
    states = [item for item in items()
              if item[start_bit] == 0 and all(item[bit] == 0 for bit in chain)]
    random.Random(derive_seed("cal6-pattern-tasks", split, index, depth)).shuffle(states)
    found = []
    for start in states:
        goal = start
        for op in ops:
            goal = env.apply(goal, op)
        path = shortest_path(env, start, goal)
        if path is None or len(path) != depth:
            continue
        if chain_bounds(env, start, goal) != (depth, depth):
            continue
        if all_shortest_paths_detour(env, start, goal) is not True:
            continue
        found.append(Task(start, goal, depth))
    return found


def tasks_for_level(level: str | Level, split: str, index: int,
                    count: int = NEW_TASKS):
    """Simple integration interface: stage-6 tasks of ``level`` for split and world.

    ``control4`` returns the existing ``detour_tasks`` output exactly (regression).
    Harder detour levels keep existing outside-practice tasks first and, when a
    world has fewer than ``count``, fill from all verified pattern states of the
    new detour world (the old world's practice filter is deliberately unchanged
    for ``control4``).
    """
    _check(split, index)
    if not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    spec = resolve_level(level)
    if spec.family == "detour" and spec.blocks == 1:
        base = list(detour_tasks(split, index, spec.depth, count))
        if spec.control or len(base) >= count:
            return base[:count]
        seen = {(task.start, task.goal) for task in base}
        for task in _pattern_tasks(split, index, spec.depth):
            if len(base) >= count:
                break
            if (task.start, task.goal) not in seen:
                base.append(task)
                seen.add((task.start, task.goal))
        return base[:count]
    if spec.family == "composition" and spec.blocks == 2 and spec.depth == 8:
        return composition_tasks(split, index, spec.depth, count)
    raise ValueError(f"unsupported level configuration {spec!r}")


def _fresh_row(level: Level, split: str, index: int, seed: int, count: int) -> dict:
    env = task_world(level, split, index)
    tasks = tasks_for_level(level, split, index, count)
    reverse = _reverse(env)
    reachable = sum(int(shortest_path(env, task.start, task.goal) is not None)
                    for task in tasks)
    started = time.process_time_ns()
    resident = i1_life.Resident("resident", env, seed, DEFAULT_COMPONENTS)
    agent = resident.transition
    before, replay0, meter = _counts(agent), _replays(agent), []
    if tasks:
        _self_acquire(resident, env, NEW_LEARN, tasks[0].start, meter)
    fresh_rate = _frozen_rate(agent, env, tasks, reverse) if tasks else None
    fresh_us = (time.process_time_ns() - started) / 1000.0
    counts = _counts(agent)
    delta = _delta(before, counts)
    memory = dict(skill_i0._memory_stats(agent))
    memory["state_bytes"] = len(pickle.dumps(agent))
    oracle = skill_i0.I0Agent(skill_i0.TrueRules(env), seed)
    oracle_rate = _frozen_rate(oracle, env, tasks, reverse) if tasks else None
    scratch = _transition_agent("resident", env, seed, DEFAULT_COMPONENTS)
    scratch_rate = _frozen_rate(scratch, env, tasks, reverse) if tasks else None
    solved = int(round((fresh_rate or 0.0) * len(tasks))) if tasks else 0
    oracle_solved = int(round((oracle_rate or 0.0) * len(tasks))) if tasks else 0
    scratch_solved = int(round((scratch_rate or 0.0) * len(tasks))) if tasks else 0
    return {
        "level": level.name, "family": level.family, "depth": level.depth,
        "blocks": level.blocks, "split": split, "world": index, "seed": seed,
        "tasks": len(tasks), "solved": solved, "fresh_rate": fresh_rate,
        "reachable": reachable, "oracle_marked": True, "oracle_privileged": True,
        "oracle_solved": oracle_solved, "oracle_rate": oracle_rate,
        "scratch_solved": scratch_solved, "scratch_rate": scratch_rate,
        "experiences": delta["lived"], "own": delta["own"],
        "delivered": delta["delivered"], "updates": delta["updates"],
        "predictions": delta["predictions"], "replays": _replays(agent) - replay0,
        "acquire_cpu_us": sum(meter) / 1000.0, "cpu_us": fresh_us,
        "memory": memory,
    }


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def _median(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return None
    middle = len(values) // 2
    return (values[middle] if len(values) % 2
            else (values[middle - 1] + values[middle]) / 2.0)


def _wilson(solved, tasks):
    """Descriptive 95% Wilson interval over tasks (world-correlated; not a test)."""
    if not tasks:
        return [None, None]
    z = 1.959963984540054
    p = solved / tasks
    den = 1.0 + z * z / tasks
    centre = (p + z * z / (2.0 * tasks)) / den
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * tasks)) / tasks) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _summarize(rows, order, count):
    out = []
    for name in order:
        group = [row for row in rows if row["level"] == name]
        tasks = sum(row["tasks"] for row in group)
        solved = sum(row["solved"] for row in group)
        oracle_solved = sum(row["oracle_solved"] for row in group)
        scratch_solved = sum(row["scratch_solved"] for row in group)
        rates = [row["fresh_rate"] for row in group if row["fresh_rate"] is not None]
        meta = resolve_level(name)
        per_seed = {}
        for seed in sorted({row["seed"] for row in group}):
            sub = [row for row in group if row["seed"] == seed]
            sub_tasks = sum(row["tasks"] for row in sub)
            sub_solved = sum(row["solved"] for row in sub)
            sub_rates = [row["fresh_rate"] for row in sub if row["fresh_rate"] is not None]
            per_seed[str(seed)] = {
                "runs": len(sub), "tasks": sub_tasks, "solved": sub_solved,
                "fresh_rate": (sub_solved / sub_tasks if sub_tasks else None),
                "min": min(sub_rates) if sub_rates else None,
                "max": max(sub_rates) if sub_rates else None,
            }
        per_world = {}
        for world in sorted({row["world"] for row in group}):
            sub = [row for row in group if row["world"] == world]
            sub_tasks = sum(row["tasks"] for row in sub)
            sub_solved = sum(row["solved"] for row in sub)
            per_world[str(world)] = {
                "runs": len(sub), "tasks": sub_tasks, "solved": sub_solved,
                "fresh_rate": (sub_solved / sub_tasks if sub_tasks else None),
            }
        fresh_rate = solved / tasks if tasks else None
        in_range = bool(fresh_rate is not None and LOW <= fresh_rate <= HIGH)
        complete = bool(group) and all(row["tasks"] == count for row in group)
        out.append({
            "level": name, "family": meta.family, "depth": meta.depth,
            "blocks": meta.blocks, "control": meta.control, "runs": len(group),
            "tasks": tasks, "solved": solved, "fresh_rate": fresh_rate,
            "mean_rate": _mean(rates), "median_rate": _median(rates),
            "min": min(rates) if rates else None, "max": max(rates) if rates else None,
            "wilson95": _wilson(solved, tasks),
            "per_seed": per_seed, "per_world": per_world,
            "oracle_solved": oracle_solved,
            "oracle_rate": oracle_solved / tasks if tasks else None,
            "scratch_solved": scratch_solved,
            "scratch_rate": scratch_solved / tasks if tasks else None,
            "all_reachable": bool(group) and all(row["reachable"] == row["tasks"]
                                                 for row in group),
            "complete": complete, "in_range": in_range,
        })
    return out


def evaluate(levels=LEVEL_NAMES, split: str = "val", worlds: int = 5,
             seeds=(0, 1, 2), count: int = NEW_TASKS, commit: str = UNKNOWN,
             dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    """Evaluate fresh and marked-oracle rates for registered levels on train or val."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds = tuple(seeds)
    if (not isinstance(worlds, int) or worlds < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)
            or not isinstance(count, int) or count < 1):
        raise ValueError("worlds and count must be positive, seeds integers")
    names = tuple(resolve_level(level).name for level in levels)
    if not names or len(set(names)) != len(names):
        raise ValueError("levels must be a non-empty unique sequence")
    started = time.process_time()
    rows = []
    for name in names:
        spec = resolve_level(name)
        for index in range(worlds):
            for seed in seeds:
                rows.append(_fresh_row(spec, split, index, seed, count))
    summary = _summarize(rows, names, count)
    return {
        "experiment": "cal6", "split": split, "worlds": worlds,
        "seeds": list(seeds), "levels": list(names), "tasks_per_world": count,
        "privileged": ["oracle"], "agent": ["fresh"],
        "settings": {"new_learn": NEW_LEARN, "new_tasks": NEW_TASKS,
                     "fresh_components": list(DEFAULT_COMPONENTS),
                     "criterion_range": [LOW, HIGH]},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started,
        "rows": rows, "summary": summary,
    }


def _select_level(summary):
    order = [entry["level"] for entry in summary]
    candidates = [entry for entry in summary
                  if entry["complete"] and entry["fresh_rate"] is not None]
    passing = [entry for entry in candidates if entry["in_range"]]
    selected = None
    if passing:
        selected = min(passing, key=lambda entry: (
            abs(entry["fresh_rate"] - 0.5), order.index(entry["level"])))
        calibrated = True
    elif candidates:
        selected = min(candidates, key=lambda entry: (
            abs(entry["fresh_rate"] - 0.5), order.index(entry["level"])))
        calibrated = False
    else:
        calibrated = False
    return selected, calibrated, passing


def calibrate(split: str = "train", worlds: int = 8, seeds=(0, 1, 2),
              levels=LEVEL_NAMES, count: int = NEW_TASKS, commit: str = UNKNOWN,
              dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    """Calibrate on train only; val and test are refused."""
    if split != "train":
        raise ValueError("calibration runs only on train; val and test are refused")
    report = evaluate(levels, split, worlds, seeds, count, commit, dirty, image)
    selected, calibrated, passing = _select_level(report["summary"])
    report["criterion"] = CRITERION
    report["calibration"] = {
        "metric": "pooled fresh solved rate over all train worlds, seeds and tasks",
        "range": [LOW, HIGH], "calibrated": calibrated,
        "selected_level": selected["level"] if selected else None,
        "selected_rate": selected["fresh_rate"] if selected else None,
        "passing": [entry["level"] for entry in passing],
        "best": (selected["level"] if selected and not calibrated else None),
    }
    return report


def verify(level: str, split: str = "val", worlds: int = 5, seeds=(0, 1, 2),
           count: int = NEW_TASKS, commit: str = UNKNOWN, dirty: str = UNKNOWN,
           image: str = UNKNOWN) -> dict:
    """Verify one frozen level on val only; train and test are refused."""
    if split != "val":
        raise ValueError("verification runs only on val; train and test are refused")
    resolve_level(level)
    return evaluate((level,), split, worlds, seeds, count, commit, dirty, image)


def screen(train_worlds: int = 8, val_worlds: int = 5, seeds=(0, 1, 2),
           levels=LEVEL_NAMES, regression: str = "control4",
           commit: str = UNKNOWN, dirty: str = UNKNOWN,
           image: str = UNKNOWN) -> dict:
    """Train calibration, freeze the selected level, then verify it on val."""
    train = calibrate("train", train_worlds, seeds, levels,
                      commit=commit, dirty=dirty, image=image)
    selected = train["calibration"]["selected_level"]
    if selected is None:
        raise ValueError("no complete level available for verification")
    names = (regression,) if selected == regression else (regression, selected)
    val = evaluate(names, "val", val_worlds, seeds,
                   commit=commit, dirty=dirty, image=image)
    return {
        "experiment": "cal6", "selected_level": selected,
        "regression_level": regression, "calibration": train["calibration"],
        "criterion": CRITERION, "train": train, "val": val,
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
    }


def _f(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_report(report: dict) -> str:
    """Render markdown tables from a calibration/verification JSON report."""
    lines = []
    if "train" in report and "val" in report:
        train, val = report["train"], report["val"]
        lines.append("### Train calibration (all levels, fresh vs marked oracle)")
        lines.append("")
        lines.append("| level | family | depth | blocks | runs | tasks | fresh | min..max | "
                     "oracle | scratch | reachable | complete | in_range | selected |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for entry in train["summary"]:
            lo, hi = entry["wilson95"]
            ci = ("n/a" if lo is None else f"{lo:.3f}..{hi:.3f}")
            lines.append(
                f"| {entry['level']} | {entry['family']} | {entry['depth']} | "
                f"{entry['blocks']} | {entry['runs']} | {entry['tasks']} | "
                f"{_f(entry['fresh_rate'])} ({ci}) | "
                f"{_f(entry['min'])}..{_f(entry['max'])} | "
                f"{_f(entry['oracle_rate'])} | {_f(entry['scratch_rate'])} | "
                f"{'yes' if entry['all_reachable'] else 'no'} | "
                f"{'yes' if entry['complete'] else 'no'} | "
                f"{'yes' if entry['in_range'] else 'no'} | "
                f"{'yes' if entry['level'] == report['selected_level'] else 'no'} |")
        lines.append("")
        lines.append("| level | seed | runs | tasks | solved | fresh | min | max |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for entry in train["summary"]:
            for seed, sub in entry["per_seed"].items():
                lines.append(
                    f"| {entry['level']} | {seed} | {sub['runs']} | {sub['tasks']} | "
                    f"{sub['solved']} | {_f(sub['fresh_rate'])} | "
                    f"{_f(sub['min'])} | {_f(sub['max'])} |")
        lines.append("")
        lines.append(f"Calibration: calibrated={report['calibration']['calibrated']}, "
                     f"selected={report['selected_level']}, "
                     f"passing={report['calibration']['passing']}, "
                     f"best={report['calibration']['best']}")
        lines.append("")
        lines.append("### Val verification (frozen level and regression control)")
        lines.append("")
        lines.append("| level | seed | runs | tasks | solved | fresh | min | max | "
                     "oracle | scratch |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for entry in val["summary"]:
            for seed, sub in entry["per_seed"].items():
                lines.append(
                    f"| {entry['level']} | {seed} | {sub['runs']} | {sub['tasks']} | "
                    f"{sub['solved']} | {_f(sub['fresh_rate'])} | "
                    f"{_f(sub['min'])} | {_f(sub['max'])} | "
                    f"{_f(entry['oracle_rate'])} | {_f(entry['scratch_rate'])} |")
        lines.append("")
        lines.append("| level | seed | world | tasks | solved | fresh | oracle | "
                     "scratch | exp | own | del | upd | pred | rep | cpu_us | "
                     "state_bytes | contexts | obs |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for row in sorted(val["rows"], key=lambda item: (
                item["level"], item["seed"], item["world"])):
            mem = row["memory"]
            lines.append(
                f"| {row['level']} | {row['seed']} | {row['world']} | {row['tasks']} | "
                f"{row['solved']} | {_f(row['fresh_rate'])} | {_f(row['oracle_rate'])} | "
                f"{_f(row['scratch_rate'])} | "
                f"{row['experiences']} | {row['own']} | {row['delivered']} | "
                f"{row['updates']} | {row['predictions']} | {row['replays']} | "
                f"{row['cpu_us']:.1f} | {mem['state_bytes']} | "
                f"{mem['contexts']} | {mem['observations']} |")
    else:
        lines.append(f"### {report.get('split', 'report')} evaluation")
        lines.append("")
        lines.append("| level | seed | world | tasks | solved | fresh | oracle | "
                     "exp | upd | rep | cpu_us | state_bytes | contexts | obs |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for row in sorted(report["rows"], key=lambda item: (
                item["level"], item["seed"], item["world"])):
            mem = row["memory"]
            lines.append(
                f"| {row['level']} | {row['seed']} | {row['world']} | {row['tasks']} | "
                f"{row['solved']} | {_f(row['fresh_rate'])} | {_f(row['oracle_rate'])} | "
                f"{row['experiences']} | {row['updates']} | {row['replays']} | "
                f"{row['cpu_us']:.1f} | {mem['state_bytes']} | {mem['contexts']} | "
                f"{mem['observations']} |")
        if "calibration" in report:
            lines.append("")
            lines.append(f"Calibration: calibrated={report['calibration']['calibrated']}, "
                         f"selected={report['calibration']['selected_level']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.i1_calibration",
                                     description=__doc__)
    parser.add_argument("--mode", choices=("calibrate", "verify", "screen"),
                        default="calibrate")
    parser.add_argument("--split", choices=SPLITS, default=None)
    parser.add_argument("--level", default=None)
    parser.add_argument("--worlds", type=int, default=None)
    parser.add_argument("--train-worlds", type=int, default=8)
    parser.add_argument("--val-worlds", type=int, default=5)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--levels", default=",".join(LEVEL_NAMES))
    parser.add_argument("--regression", default="control4")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True)
    try:
        args = parser.parse_args(argv)
    except SystemExit as code:
        return int(code.code)
    if args.split == "test":
        print("lab.i1_calibration: the test split is refused", file=sys.stderr)
        return 2
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        levels = [part.strip() for part in args.levels.split(",") if part.strip()]
        if args.mode == "calibrate":
            split = args.split or "train"
            if split != "train":
                raise ValueError("calibration runs only on train; val and test are refused")
            report = calibrate(split, args.worlds if args.worlds is not None else 8,
                               seeds, levels, commit=args.commit, dirty=args.dirty,
                               image=args.image)
        elif args.mode == "verify":
            split = args.split or "val"
            if not args.level:
                raise ValueError("--level is required in verify mode")
            report = verify(args.level, split,
                            args.worlds if args.worlds is not None else 5,
                            seeds, commit=args.commit, dirty=args.dirty,
                            image=args.image)
        else:
            if args.split not in (None, "val"):
                raise ValueError("screen mode verifies on val only")
            report = screen(args.train_worlds, args.val_worlds, seeds, levels,
                            args.regression, args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.i1_calibration: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
