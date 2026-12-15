"""SF transfer to new goals on the N1 needs world (val only, not citable).

Training goals are non-negative weight vectors over three provided observable features
(both needs alive, need 0 alive, need 1 alive).  The agent learns a feature/consequence model
from practice observations, derives one stationary base policy per training goal on that
learned model, and solves successor features (SF) for those policies.  Held-out goals are
disjoint from training goals; some lie outside their convex hull (extrapolation) and one is
convex combination (easy contrast).  A held-out weight is valued by GPI over the SF library
without new experiences or a strategy retrain; controls are current needs strategies,
one-policy GPI, Q-learning from scratch per weight and a marked true-rule oracle ceiling.
``test`` is refused.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from itertools import combinations
from pathlib import Path
from statistics import median

from lab import skill_sf as sf
from lab.env import SPLITS
from lab.skill import world
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import MAX_LEVEL, PRACTICE, TICKS, needs_task
from lab.skill_tasks import practice

GAMMA = sf.GAMMA
FEATURES = sf.FEATURES
PILOT_MAX_LEVEL = 3
TD_EPISODES = sf.TD_EPISODES
TRAIN_GOALS = (
    ("train_a", (0.4, 0.4, 0.2)),
    ("train_b", (0.4, 0.2, 0.4)),
    ("train_c", (0.2, 0.4, 0.4)),
)
HELD_OUT_GOALS = (
    ("need1_extrap", (0.0, 0.0, 1.0), "outside"),
    ("alive_extrap", (1.0, 0.0, 0.0), "outside"),
    ("in_hull", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), "inside"),
)
NEEDS_STRATEGIES = ("fixed", "greedy", "plan", "random")
STRATEGIES = NEEDS_STRATEGIES + ("value_scratch", "one_policy", "sf_single", "sf_gpi", "oracle")
METRICS = ("score", "alive", "experiences", "consequence_experiences", "adapt_experiences",
           "total_interactions", "replays", "updates", "model_updates", "shared_updates",
           "adapt_updates", "memory_cells", "learn_cpu_us", "shared_cpu_us", "adapt_cpu_us",
           "act_cpu_us", "peak_rss_kib")


def _check(split: str, index: int = 0) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; only val is screened")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def _normalise(weights):
    if len(weights) != FEATURES or any(v < 0 for v in weights) or sum(weights) <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    total = float(sum(weights))
    return tuple(float(v) / total for v in weights)


def _solve3(vertices, point):
    """Barycentric coordinates of point in the triangle spanned by vertices (None if singular)."""
    matrix = [[float(vertex[row]) for vertex in vertices] for row in range(3)]
    rhs = [float(point[row]) for row in range(3)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda row: abs(matrix[row][col]))
        if abs(matrix[pivot][col]) < 1e-12:
            return None
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
        scale = matrix[col][col]
        matrix[col] = [value / scale for value in matrix[col]]
        rhs[col] /= scale
        for row in range(3):
            if row != col:
                factor = matrix[row][col]
                matrix[row] = [a - factor * b for a, b in zip(matrix[row], matrix[col])]
                rhs[row] -= factor * rhs[col]
    return rhs


def in_convex_hull(weights, vertices, tol: float = 1e-9) -> bool:
    """Whether normalised ``weights`` is a convex combination of normalised ``vertices``."""
    point, points = _normalise(weights), [_normalise(v) for v in vertices]
    for vertex in points:
        if max(abs(a - b) for a, b in zip(point, vertex)) <= tol:
            return True
    for left, right in combinations(range(len(points)), 2):
        delta = [b - a for a, b in zip(points[left], points[right])]
        norm = sum(value * value for value in delta)
        if norm <= tol:
            continue
        t = sum((p - a) * d for p, a, d in zip(point, points[left], delta)) / norm
        if -tol <= t <= 1 + tol and max(
                abs(points[left][i] + t * delta[i] - point[i]) for i in range(3)) <= tol:
            return True
    for triple in combinations(range(len(points)), 3):
        coords = _solve3([points[i] for i in triple], point)
        if coords is not None and min(coords) >= -tol and max(coords) <= 1 + tol:
            return True
    return False


def goal_family():
    """(name, weights, kind, inside_hull) for every train and held-out goal."""
    train = [_normalise(weights) for _, weights in TRAIN_GOALS]
    rows = [(name, weights, "train", True) for name, weights in
            ((name, _normalise(weights)) for name, weights in TRAIN_GOALS)]
    for name, weights, kind in HELD_OUT_GOALS:
        weights = _normalise(weights)
        hull = in_convex_hull(weights, train)
        if kind == "outside" and hull:
            raise ValueError(f"held-out goal {name} is inside the training convex hull")
        if kind == "inside" and not hull:
            raise ValueError(f"held-out goal {name} is not inside the training convex hull")
        rows.append((name, weights, f"held_out_{kind}", hull))
    return rows


def training_policy(nexts, features, weights, gamma=GAMMA, tolerance=1e-9, max_iter=1000,
                    stable_limit=5):
    """Discounted model-based value iteration on learned transitions; returns policy, updates."""
    total = float(sum(weights))
    reward = [sum(f[i] * weights[i] for i in range(FEATURES)) / total for f in features]
    values, policy, updates = [0.0] * len(nexts), bytearray(len(nexts)), 0
    previous, stable = None, 0
    for _ in range(max_iter):
        new, delta = [0.0] * len(nexts), 0.0
        for state, (left, right) in enumerate(nexts):
            if values[right] > values[left]:
                best, choice = values[right], 1
            else:
                best, choice = values[left], 0
            value = reward[state] + gamma * best
            new[state], policy[state] = value, choice
            delta = max(delta, abs(value - values[state]))
        values, updates = new, updates + len(nexts)
        current = bytes(policy)
        stable = stable + 1 if current == previous else 0
        previous = current
        if delta < tolerance or stable >= stable_limit:
            break
    return policy, updates


def library(nexts, features, goals):
    """Policies for training goals, SF tables and per-policy/total solve costs."""
    started = time.process_time()
    actions, policy_updates, policy_cpu = {}, {}, {}
    for name, weights, kind, _ in goals:
        if kind != "train":
            continue
        t0 = time.process_time()
        actions[name], count = training_policy(nexts, features, weights)
        policy_cpu[name] = time.process_time() - t0
        policy_updates[name] = count
    table, psi_times = sf.successors(nexts, actions, features, bases=tuple(actions))
    shared_cpu = time.process_time() - started
    return actions, table, policy_updates, policy_cpu, psi_times, shared_cpu


def nearest_base(weights, goals):
    """Training-goal policy closest in weight space, used for the one-policy control."""
    target = _normalise(weights)
    train = [(name, w) for name, w, kind, _ in goals if kind == "train"]
    return min(train, key=lambda item: sum((a - b) ** 2 for a, b in zip(target, item[1])))[0]


def _reset_peak_rss():
    """Reset this process's peak-RSS high-water mark to current RSS (Linux clear_refs)."""
    try:
        with open("/proc/self/clear_refs", "w", encoding="utf-8") as handle:
            handle.write("5\n")
    except OSError:
        pass


def _peak_rss_kib():
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (ImportError, OSError):
        return 0


def _metrics(strategy, states, ticks, practice_pairs, adapt_experiences, shared_updates,
             shared_cpu, adapt_cpu, learn_cpu, act_cpu, peak_rss, shared_cells=0):
    common = {"replays": 0, "learn_cpu_us": learn_cpu * 1e6,
              "adapt_cpu_us": adapt_cpu * 1e6, "act_cpu_us": act_cpu * 1e6,
              "peak_rss_kib": peak_rss}
    if strategy == "oracle":
        updates = ticks * states
        return {"experiences": 0, "consequence_experiences": 0, "adapt_experiences": 0,
                "total_interactions": 0, "updates": updates, "model_updates": 0,
                "shared_updates": 0, "adapt_updates": updates,
                "memory_cells": updates, "shared_cpu_us": 0.0, **common}
    if strategy.startswith("sf_"):
        return {"experiences": practice_pairs, "consequence_experiences": practice_pairs,
                "adapt_experiences": 0, "total_interactions": practice_pairs,
                "updates": states, "model_updates": practice_pairs,
                "shared_updates": shared_updates, "adapt_updates": states,
                "memory_cells": shared_cells + states,
                "shared_cpu_us": shared_cpu * 1e6, **common}
    if strategy == "value_scratch":
        steps = TD_EPISODES * ticks
        return {"experiences": practice_pairs + steps, "consequence_experiences": practice_pairs,
                "adapt_experiences": steps, "total_interactions": practice_pairs + steps,
                "updates": steps, "model_updates": practice_pairs, "shared_updates": 0,
                "adapt_updates": steps, "memory_cells": 2 * states,
                "shared_cpu_us": 0.0, **common}
    if strategy == "one_policy":
        return {"experiences": practice_pairs, "consequence_experiences": practice_pairs,
                "adapt_experiences": 0, "total_interactions": practice_pairs,
                "updates": 0, "model_updates": practice_pairs,
                "shared_updates": shared_updates, "adapt_updates": 0,
                "memory_cells": states, "shared_cpu_us": shared_cpu * 1e6, **common}
    return {"experiences": practice_pairs, "consequence_experiences": practice_pairs,
            "adapt_experiences": 0, "total_interactions": practice_pairs,
            "updates": 0, "model_updates": practice_pairs, "shared_updates": 0,
            "adapt_updates": 0, "memory_cells": 0, "shared_cpu_us": 0.0, **common}


def _strategy_rows(split, worlds, rollout_seeds, practice_pairs, ticks, max_level, strategy):
    """All rows of one arm in this process; peak RSS is this arm's own process high-water."""
    started, goals, rows = time.process_time(), goal_family(), []
    for index in range(worlds):
        env, task = world(split, index), needs_task(split, index)
        stream = practice(split, index, practice_pairs)
        t0 = time.process_time()
        if strategy == "oracle":
            learn_cpu = 0.0
            true_next, true_cache = sf.model_transitions(env.apply, task)
            true_nexts, features = sf.state_tables(true_next, task, max_level)
            states, nexts, cache, actions, table = len(true_nexts), None, None, {}, {}
            policy_updates, policy_cpu = {}, {}
            shared_updates = shared_cpu = shared_cells = 0.0
        else:
            model = FeatureModelAgent(0)
            for item, op in stream:
                model.observe(item, op, env.apply(item, op))
            model.prepare()
            learn_cpu = time.process_time() - t0
            item_next, cache = sf.model_transitions(model.predict, task)
            nexts, features = sf.state_tables(item_next, task, max_level)
            states = len(nexts)
            actions, table, policy_updates, policy_cpu = {}, {}, {}, {}
            shared_updates = shared_cpu = shared_cells = 0.0
            if strategy in ("sf_single", "sf_gpi"):
                actions, table, policy_updates, policy_cpu, _, shared_cpu = library(
                    nexts, features, goals)
                shared_cells = len(actions) * states * FEATURES
                shared_updates = sum(policy_updates.values()) + shared_cells
            elif strategy == "one_policy":
                train_weights = {name: weights for name, weights, kind, _ in goals
                                 if kind == "train"}
                needed = sorted({nearest_base(weights, goals)
                                 for _, weights, _, _ in goals})
                for name in needed:
                    p0 = time.process_time()
                    actions[name], count = training_policy(nexts, features,
                                                           train_weights[name])
                    policy_cpu[name] = time.process_time() - p0
                    policy_updates[name] = count
        for goal_index, (goal, weights, kind, inside) in enumerate(goals):
            if strategy == "oracle":
                t0 = time.process_time()
                oracle_layers = sf.value_layers(true_nexts, features, weights, ticks)
                plans = {"layers": oracle_layers, "cache": true_cache, "privileged": True}
                solve_cpu = time.process_time() - t0
                arm_shared_updates, arm_shared_cpu, arm_cells = 0.0, 0.0, 0
            elif strategy in NEEDS_STRATEGIES:
                plans = {"strategy": strategy, "cache": cache}
                solve_cpu = 0.0
                arm_shared_updates, arm_shared_cpu, arm_cells = 0.0, 0.0, 0
            elif strategy == "value_scratch":
                t0 = time.process_time()
                q_policy, _ = sf.q_learning(env, task, cache, weights,
                                            index * 1009 + goal_index * 17, ticks, max_level)
                plans = {"action_map": q_policy, "cache": cache}
                solve_cpu = time.process_time() - t0
                arm_shared_updates, arm_shared_cpu, arm_cells = 0.0, 0.0, 0
            elif strategy == "one_policy":
                single = nearest_base(weights, goals)
                plans = {"action_map": actions[single], "cache": cache, "base": single}
                solve_cpu = 0.0
                arm_shared_updates = policy_updates[single]
                arm_shared_cpu = policy_cpu[single]
                arm_cells = 0
            else:
                single = nearest_base(weights, goals)
                bases = (single,) if strategy == "sf_single" else tuple(actions)
                t0 = time.process_time()
                amap = sf.gpi_policy(nexts, table, bases, weights)
                plans = {"action_map": amap, "cache": cache, "base": single}
                solve_cpu = time.process_time() - t0
                arm_shared_updates, arm_shared_cpu, arm_cells = (
                    shared_updates, shared_cpu, shared_cells)
            for seed in rollout_seeds:
                t0 = time.process_time()
                out = sf.rollout(env, task, plans["cache"], weights,
                                 strategy=plans.get("strategy"),
                                 action_map=plans.get("action_map"),
                                 layers=plans.get("layers"), seed=seed,
                                 ticks=ticks, max_level=max_level)
                act_cpu = time.process_time() - t0
                row = {"world": index, "seed": seed, "goal": goal, "goal_kind": kind,
                       "weights": list(weights), "in_training_hull": bool(inside),
                       "strategy": strategy, "privileged": bool(plans.get("privileged")),
                       **out}
                if "base" in plans:
                    row["single_base"] = plans["base"]
                row.update(_metrics(
                    strategy, states, ticks, practice_pairs,
                    TD_EPISODES * ticks if strategy == "value_scratch" else 0,
                    arm_shared_updates, arm_shared_cpu, solve_cpu,
                    learn_cpu if strategy != "oracle" else 0.0, act_cpu, 0,
                    arm_cells))
                rows.append(row)
    peak = _peak_rss_kib()
    for row in rows:
        row["peak_rss_kib"] = peak
    return rows, peak, time.process_time() - started


def evaluate(split, worlds, rollout_seeds=(0, 1, 2), practice_pairs=PRACTICE, ticks=TICKS,
             max_level=PILOT_MAX_LEVEL):
    """Learn consequences on training goals; evaluate held-out goals and controls."""
    _check(split)
    if worlds < 1 or ticks < 1 or practice_pairs < 0 or max_level < 1:
        raise ValueError("need positive worlds/ticks/level and non-negative practice")
    rollout_seeds = tuple(rollout_seeds)
    if not rollout_seeds or any(not isinstance(seed, int) for seed in rollout_seeds):
        raise ValueError("rollout_seeds must be a non-empty list of integers")
    goals, started, rows, arm_peaks, child_cpu = goal_family(), time.process_time(), [], {}, 0.0
    seeds = ",".join(str(seed) for seed in rollout_seeds)
    for strategy in STRATEGIES:
        command = [sys.executable, "-m", "lab.skill_sf_transfer", "--split", split,
                   "--worlds", str(worlds), "--rollout-seeds", seeds,
                   "--practice", str(practice_pairs), "--ticks", str(ticks),
                   "--max-level", str(max_level), "--worker", strategy]
        proc = subprocess.run(command, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"worker {strategy} failed: {proc.stderr.strip()}")
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        rows.extend(payload["rows"])
        arm_peaks[strategy] = payload["peak_rss_kib"]
        child_cpu += payload.get("cpu_s", 0.0)
    summary = summarize(rows, rollout_seeds, goals)
    return {"split": split, "worlds": worlds, "rollout_seeds": list(rollout_seeds),
            "practice": practice_pairs, "ticks": ticks, "max_level": max_level,
            "gamma": GAMMA, "features": ["both_alive", "need0_alive", "need1_alive"],
            "train_goals": {name: list(_normalise(w)) for name, w in TRAIN_GOALS},
            "held_out_goals": {name: {"weights": list(_normalise(w)), "kind": kind}
                               for name, w, kind in HELD_OUT_GOALS},
            "goals": [{"name": n, "weights": list(w), "kind": k, "in_training_hull": h}
                      for n, w, k, h in goals],
            "strategies": list(STRATEGIES), "rss_mode": "per-arm-process",
            "arm_peak_rss_kib": arm_peaks, "peak_rss_kib": max(arm_peaks.values()),
            "cpu_s": child_cpu + time.process_time() - started,
            "results": rows, "summary": summary}


def summarize(rows, rollout_seeds, goals):
    """Per-goal/strategy medians over rollout seeds of world means; per-seed rows stay in JSON."""
    groups = {}
    for row in rows:
        groups.setdefault((row["goal"], row["strategy"]), []).append(row)
    summary = []
    for goal, weights, kind, inside in goals:
        for name in STRATEGIES:
            data = groups.get((goal, name), [])
            if not data:
                continue
            per_seed = [{key: sum(r[key] for r in runs) / len(runs) for key in METRICS}
                        for seed in rollout_seeds
                        if (runs := [r for r in data if r["seed"] == seed])]
            entry = {"goal": goal, "goal_kind": kind, "in_training_hull": bool(inside),
                     "strategy": name, "runs": len(data),
                     "privileged": name == "oracle", "weights": list(weights),
                     "per_seed": {str(seed): per_seed[i]
                                  for i, seed in enumerate(s for s in rollout_seeds
                                                           if any(r["seed"] == s for r in data))}}
            entry.update({key: median([p[key] for p in per_seed]) for key in METRICS})
            summary.append(entry)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.skill_sf_transfer", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--rollout-seeds", "--seeds", dest="rollout_seeds", default="0,1,2")
    parser.add_argument("--practice", type=int, default=PRACTICE)
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--max-level", type=int, default=PILOT_MAX_LEVEL)
    parser.add_argument("--out")
    parser.add_argument("--worker", choices=STRATEGIES)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        seeds = [int(part) for part in args.rollout_seeds.split(",") if part.strip()]
        if args.worker:
            _check(args.split)
            if (args.worlds < 1 or args.ticks < 1 or args.practice < 0
                    or args.max_level < 1 or not seeds):
                raise ValueError("need positive worlds/ticks/level, seeds and non-negative practice")
            _reset_peak_rss()
            rows, peak, cpu_s = _strategy_rows(args.split, args.worlds, seeds, args.practice,
                                               args.ticks, args.max_level, args.worker)
            print(json.dumps({"rows": rows, "peak_rss_kib": peak, "cpu_s": cpu_s},
                             sort_keys=True))
            return 0
        report = evaluate(args.split, args.worlds, seeds, args.practice, args.ticks,
                          args.max_level)
    except ValueError as error:
        print(f"lab.skill_sf_transfer: {error}", file=sys.stderr)
        return 2
    if not args.out:
        print("lab.skill_sf_transfer: --out is required", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
