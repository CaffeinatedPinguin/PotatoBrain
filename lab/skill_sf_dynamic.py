"""Dynamic need priorities on N1: does SF revalue a mid-task change without retraining?

Extends the SF pilot (`lab/skill_sf.py`, read-only) with one hidden mid-episode change of
the need-priority weights `(0,1,0) -> (0,0,1)` at a seeded random tick near the middle.
The evaluator uses the true phase weights for the per-tick scalar reward; the agent sees
only the observable need features and reward, never the change tick or a change flag.
`sf_dynamic` revalues its successor tables by GPI; controls are `replan` (scalar DP from
scratch on change), `ignore` (constant old GPI policy), `plan` (N1 plan strategy),
`value_scratch` (Q-learning from scratch per weight) and marked true-rule `oracle`.
`test` is refused.
"""
from __future__ import annotations
import argparse, json, os, random, sys, time
from pathlib import Path
from statistics import median

from lab import skill_sf
from lab.env import SPLITS, derive_seed
from lab.skill import OPS, world
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import PRACTICE, TICKS, needs_task, select_need
from lab.skill_tasks import practice

CHANGE_JITTER = 20
W_BEFORE, W_AFTER = (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
STRATEGIES = ("sf_dynamic", "replan", "ignore", "plan", "value_scratch", "oracle")
TRACKER_ARMS = ("sf_dynamic", "replan", "value_scratch")
METRICS = ("score", "success_before", "success_after", "reaction_steps", "reacted",
           "preferred_share_after", "detected_changes", "experiences", "practice_experiences",
           "initial_experiences", "new_experiences", "replays", "learning_updates",
           "post_change_learning_updates", "successor_cells", "revalue_cells", "replan_cells",
           "memory_cells", "solve_cpu_us", "shared_cpu_us", "revalue_cpu_us", "act_cpu_us",
           "peak_rss_kib")


def _check(split, index=0):
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; only val is screened")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def _code(item):
    return sum(bit << position for position, bit in enumerate(item))


def _peak_rss_kib():
    try:
        import resource
    except ImportError:
        return 0
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        value //= 1024
    return int(value)


def _weighted(features, weights):
    total = sum(weights)
    return sum(f * w for f, w in zip(features, weights)) / total


class PriorityTracker:
    """Infer the two-need priority from scalar reward; no change flag or tick is given.

    With only need 0 alive the reward is the weight on need 0; with only need 1 alive it
    is the weight on need 1. Both-alive and both-dead ticks carry no split information.
    The initial weight is known (as the task's initial objective, like the SF pilot).
    """
    def __init__(self):
        self.u0, self.changes = 1.0, 0

    def observe(self, features, reward):
        a0, a1 = int(features[1]), int(features[2])
        if a0 == a1:
            return False
        candidate = reward if a0 else 1.0 - reward
        candidate = max(0.0, min(1.0, candidate))
        changed = abs(candidate - self.u0) > 1e-6
        if changed:
            self.u0, self.changes = candidate, self.changes + 1
        return changed

    def weights(self):
        return (0.0, self.u0, 1.0 - self.u0)


def _change_tick(split, index, seed, ticks, jitter):
    center = ticks // 2
    effective = min(max(0, jitter), max(0, center - 1))
    if effective == 0:
        return max(1, min(ticks - 1, center))
    rng = random.Random(derive_seed("skill-sf-dynamic-change", split, index, seed))
    return max(1, min(ticks - 1, center + rng.randint(-effective, effective)))


def _phase(change_tick, ticks, jitter):
    center = ticks // 2
    effective = min(max(0, jitter), max(0, center - 1))
    if effective == 0:
        return "middle"
    delta = change_tick - center
    if delta < -effective / 3:
        return "early"
    if delta > effective / 3:
        return "late"
    return "middle"


def _scheduled_layers(nexts, features, before, after, change_tick, ticks):
    """Exact finite-horizon constrained DP with the privileged weight schedule."""
    def reward_table(weights):
        total = sum(weights)
        w0, w1, w2 = (value / total for value in weights)
        return [f[0] * w0 + f[1] * w1 + f[2] * w2 for f in features]
    r_before, r_after = reward_table(before), reward_table(after)
    old, layers = [0.0] * len(nexts), []
    for k in range(1, ticks + 1):
        reward = r_before if ticks - k < change_tick else r_after
        new, act = [0.0] * len(nexts), bytearray(len(nexts))
        for state, (a, b) in enumerate(nexts):
            v0, v1 = old[a], old[b]
            if v1 > v0:
                best, choice = v1, 1
            else:
                best, choice = v0, 0
            new[state], act[state] = reward[state] + best, choice
        old = new
        layers.append(act)
    return layers


def _play(arm, env, task, cache, nexts, features, table, true_nexts, shared_solve_s,
          world_index, seed, ticks, max_level, change_tick, practice_pairs):
    count, level2 = max_level + 1, (max_level + 1) ** 2
    item, code = task.start, _code(task.start)
    levels, turn, rng = [max_level, max_level], 0, random.Random(seed)
    tracker = PriorityTracker() if arm in TRACKER_ARMS else None
    weights, action_map, layers = W_BEFORE, None, None
    initial_exp = initial_updates = new_exp = post_updates = 0
    revalue_cells = replan_cells = 0
    revalue_cpu = solve_cpu = 0.0
    shared_cpu = shared_solve_s * 1e6
    successor_cells = (len(skill_sf.BASES) * len(nexts) * skill_sf.FEATURES
                       if table is not None else 0)
    memory = len(nexts) * ticks if arm in ("replan", "oracle") else 0
    started = time.process_time()
    if arm in ("sf_dynamic", "ignore"):
        t0 = time.process_time()
        action_map = skill_sf.gpi_policy(nexts, table, skill_sf.BASES, W_BEFORE)
        solve_cpu += (time.process_time() - t0) * 1e6
        memory = successor_cells + len(nexts)
    elif arm == "replan":
        t0 = time.process_time()
        layers = skill_sf.value_layers(nexts, features, W_BEFORE, ticks)
        solve_cpu += (time.process_time() - t0) * 1e6
    elif arm == "value_scratch":
        training_seed = world_index * 1009 + seed * 17 + 3
        t0 = time.process_time()
        action_map, updates = skill_sf.q_learning(env, task, cache, W_BEFORE,
                                                  training_seed, ticks, max_level)
        solve_cpu += (time.process_time() - t0) * 1e6
        initial_updates, initial_exp = updates, updates
        memory = 2 * len(nexts)
    elif arm == "oracle":
        t0 = time.process_time()
        layers = _scheduled_layers(true_nexts, features, W_BEFORE, W_AFTER,
                                   change_tick, ticks)
        solve_cpu += (time.process_time() - t0) * 1e6
    rollout_started, targets, rewards = time.process_time(), [], []
    for tick in range(ticks):
        remaining = ticks - tick
        state = code * level2 + levels[0] * count + levels[1]
        levels[0], levels[1] = max(levels[0] - 1, 0), max(levels[1] - 1, 0)
        d0, d1 = levels
        phi = (int(d0 > 0 and d1 > 0), int(d0 > 0), int(d1 > 0))
        true_weight = W_BEFORE if tick < change_tick else W_AFTER
        reward = _weighted(phi, true_weight)
        rewards.append(reward)
        if tracker is not None and tracker.observe(phi, reward):
            weights = tracker.weights()
            if arm == "sf_dynamic":
                t0 = time.process_time()
                action_map = skill_sf.gpi_policy(nexts, table, skill_sf.BASES, weights)
                revalue_cpu += (time.process_time() - t0) * 1e6
                revalue_cells += len(nexts)
            elif arm == "replan":
                t0 = time.process_time()
                layers = skill_sf.value_layers(nexts, features, weights, ticks=remaining)
                revalue_cpu += (time.process_time() - t0) * 1e6
                replan_cells += len(nexts) * remaining
            elif arm == "value_scratch":
                t0 = time.process_time()
                action_map, updates = skill_sf.q_learning(env, task, cache, weights,
                                                          world_index * 1009 + seed * 17 + 5003,
                                                          ticks, max_level)
                revalue_cpu += (time.process_time() - t0) * 1e6
                new_exp += updates
                post_updates += updates
        if arm in ("sf_dynamic", "ignore", "value_scratch"):
            target = action_map[state]
        elif arm in ("replan", "oracle"):
            target = layers[remaining - 1][state]
        else:
            lengths = [None if (p := cache.path(item, i)) is None else len(p)
                       for i in range(2)]
            target = select_need("plan", [d0, d1], lengths, rng, 0)
        targets.append(int(target))
        path = cache.path(item, int(target))
        if path:
            op = path[0]
        elif arm == "plan":
            op = rng.randrange(OPS)
        else:
            op = 0
        new_item = env.apply(item, op)
        ncode = _code(new_item)
        refilled = [False, False]
        for i, bit in enumerate(task.bits):
            if ((code >> bit) & 1) == 0 and ((ncode >> bit) & 1) == 1:
                levels[i], refilled[i] = max_level, True
        if refilled[target]:
            turn = 1 - turn
        item, code = new_item, ncode
    act_cpu = (time.process_time() - rollout_started) * 1e6
    pre = targets[change_tick - 1]
    changed = next((t for t in range(change_tick, ticks) if targets[t] != pre), None)
    reacted = changed is not None
    reaction = (changed - change_tick + 1) if reacted else (ticks - change_tick)
    favored = 1 if W_AFTER[2] >= W_AFTER[1] else 0
    after = rewards[change_tick:] or [0.0]
    before = rewards[:change_tick] or [0.0]
    practice_exp = 0 if arm == "oracle" else practice_pairs
    row = {
        "world": world_index, "rollout_seed": seed, "strategy": arm,
        "change_tick": change_tick, "privileged": arm == "oracle",
        "score": sum(rewards) / ticks, "success_before": sum(before) / len(before),
        "success_after": sum(after) / len(after), "reaction_steps": reaction,
        "reacted": reacted,
        "preferred_share_after": sum(targets[t] == favored
                                     for t in range(change_tick, ticks))
        / max(1, ticks - change_tick),
        "detected_changes": tracker.changes if tracker is not None else 0,
        "practice_experiences": practice_exp, "initial_experiences": initial_exp,
        "new_experiences": new_exp, "experiences": practice_exp + initial_exp + new_exp,
        "replays": 0, "learning_updates": initial_updates + post_updates,
        "post_change_learning_updates": post_updates,
        "successor_cells": successor_cells, "revalue_cells": revalue_cells,
        "replan_cells": replan_cells, "memory_cells": memory,
        "solve_cpu_us": solve_cpu, "shared_cpu_us": shared_cpu,
        "revalue_cpu_us": revalue_cpu, "act_cpu_us": act_cpu,
    }
    return row


def _world_data(split, index, practice_pairs, max_level):
    env, task = world(split, index), needs_task(split, index)
    model = FeatureModelAgent(0)
    for item, op in practice(split, index, practice_pairs):
        model.observe(item, op, env.apply(item, op))
    model.prepare()
    item_next, cache = skill_sf.model_transitions(model.predict, task)
    nexts, features = skill_sf.state_tables(item_next, task, max_level)
    actions = skill_sf.base_actions(nexts, cache, max_level)
    table, psi_times = skill_sf.successors(nexts, actions, features)
    true_next, true_cache = skill_sf.model_transitions(env.apply, task)
    true_nexts, _ = skill_sf.state_tables(true_next, task, max_level)
    return {"index": index, "env": env, "task": task, "cache": cache,
            "nexts": nexts, "features": features, "table": table,
            "shared_s": sum(psi_times.values()), "true_cache": true_cache,
            "true_nexts": true_nexts}


def _run_arm(arm, split, worlds_data, rollout_seeds, practice_pairs, ticks, max_level,
             change_jitter):
    rows = []
    uses_sf = arm in ("sf_dynamic", "ignore")
    for bundle in worlds_data:
        index = bundle["index"]
        for seed in rollout_seeds:
            change_tick = _change_tick(split, index, seed, ticks, change_jitter)
            row = _play(arm, bundle["env"], bundle["task"],
                        bundle["true_cache"] if arm == "oracle" else bundle["cache"],
                        bundle["nexts"], bundle["features"],
                        bundle["table"] if uses_sf else None,
                        bundle["true_nexts"],
                        bundle["shared_s"] if uses_sf else 0.0, index, seed,
                        ticks, max_level, change_tick, practice_pairs)
            row["change_phase"] = _phase(change_tick, ticks, change_jitter)
            rows.append(row)
    return rows


def _arm_worker(arm, config, conn):
    try:
        rows = _run_arm(arm, **config)
        rss = _peak_rss_kib()
        for row in rows:
            row["peak_rss_kib"] = rss
        conn.send(("ok", rows))
    except BaseException as error:
        try:
            conn.send(("err", repr(error)))
        except Exception:
            pass
    finally:
        conn.close()


def summarize(rows, rollout_seeds):
    summary = []
    for arm in STRATEGIES:
        data = [row for row in rows if row["strategy"] == arm]
        per_seed = []
        for seed in rollout_seeds:
            runs = [row for row in data if row["rollout_seed"] == seed]
            if runs:
                per_seed.append({key: sum(float(row[key]) for row in runs) / len(runs)
                                 for key in METRICS})
        entry = {"strategy": arm, "runs": len(data), "privileged": arm == "oracle"}
        if per_seed:
            entry.update({key: median([seed_row[key] for seed_row in per_seed])
                          for key in METRICS})
        summary.append(entry)
    return summary


def sensitivity_table(rows):
    out = []
    for arm in STRATEGIES:
        for phase in ("early", "middle", "late"):
            data = [row for row in rows if row["strategy"] == arm
                    and row["change_phase"] == phase]
            if not data:
                continue
            entry = {"strategy": arm, "phase": phase, "runs": len(data),
                     "change_tick_mean": sum(row["change_tick"] for row in data) / len(data)}
            for key in ("success_after", "reaction_steps", "reacted",
                        "preferred_share_after", "new_experiences"):
                entry[key] = sum(float(row[key]) for row in data) / len(data)
            out.append(entry)
    return out


def _calibration(summary):
    by = {entry["strategy"]: entry for entry in summary}
    cal = {"sf_dynamic_success_after": by["sf_dynamic"]["success_after"],
           "oracle_success_after": by["oracle"]["success_after"],
           "oracle_below_one": by["oracle"]["success_after"] < 1.0}
    for other in ("replan", "plan", "ignore", "value_scratch"):
        gap = by["sf_dynamic"]["success_after"] - by[other]["success_after"]
        cal[f"sf_minus_{other}"] = gap
        cal[f"inconclusive_sf_vs_{other}"] = abs(gap) < 0.2
    gap = by["sf_dynamic"]["success_after"] - by["oracle"]["success_after"]
    cal["sf_minus_oracle"] = gap
    cal["inconclusive_sf_vs_oracle"] = abs(gap) < 0.2
    return cal


def evaluate(split, worlds, rollout_seeds=(0, 1, 2), practice_pairs=PRACTICE, ticks=TICKS,
             max_level=None, change_jitter=CHANGE_JITTER, isolate_rss=False):
    _check(split, 0)
    max_level = skill_sf.PILOT_MAX_LEVEL if max_level is None else max_level
    rollout_seeds = tuple(rollout_seeds)
    if worlds < 1 or ticks < 2 or practice_pairs < 0 or max_level < 1 or change_jitter < 0:
        raise ValueError("need worlds>=1, ticks>=2, max_level>=1, non-negative practice/jitter")
    if not rollout_seeds or any(not isinstance(seed, int) for seed in rollout_seeds):
        raise ValueError("rollout_seeds must be a non-empty list of integers")
    started, rows = time.process_time(), []
    worlds_data = [_world_data(split, index, practice_pairs, max_level)
                   for index in range(worlds)]
    config = {"split": split, "worlds_data": worlds_data, "rollout_seeds": rollout_seeds,
              "practice_pairs": practice_pairs, "ticks": ticks, "max_level": max_level,
              "change_jitter": change_jitter}
    if isolate_rss:
        import multiprocessing as mp
        context = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
        for arm in STRATEGIES:
            reader, writer = context.Pipe(duplex=False)
            process = context.Process(target=_arm_worker, args=(arm, config, writer))
            process.start()
            writer.close()
            try:
                status, payload = reader.recv()
            except EOFError:
                process.join()
                raise RuntimeError(f"{arm} worker failed with exit code {process.exitcode}")
            reader.close()
            process.join()
            if status != "ok":
                raise RuntimeError(f"{arm}: {payload}")
            rows.extend(payload)
    else:
        for arm in STRATEGIES:
            arm_rows = _run_arm(arm, **config)
            rss = _peak_rss_kib()
            for row in arm_rows:
                row["peak_rss_kib"] = rss
            rows.extend(arm_rows)
    summary = summarize(rows, rollout_seeds)
    return {
        "split": split, "worlds": worlds, "rollout_seeds": list(rollout_seeds),
        "practice": practice_pairs, "ticks": ticks, "max_level": max_level,
        "change_jitter": change_jitter, "gamma": skill_sf.GAMMA,
        "features": ["both_alive", "need0_alive", "need1_alive"],
        "priorities": {"before": list(W_BEFORE), "after": list(W_AFTER)},
        "strategies": list(STRATEGIES), "privileged": ["oracle"],
        "isolated_rss": isolate_rss, "cpu_s": time.process_time() - started,
        "results": rows, "summary": summary,
        "sensitivity": sensitivity_table(rows), "calibration": _calibration(summary),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.skill_sf_dynamic",
                                     description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--rollout-seeds", "--seeds", dest="rollout_seeds", default="0,1,2")
    parser.add_argument("--practice", type=int, default=PRACTICE)
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--max-level", type=int, default=skill_sf.PILOT_MAX_LEVEL)
    parser.add_argument("--change-jitter", type=int, default=CHANGE_JITTER)
    parser.add_argument("--no-isolate-rss", action="store_true")
    parser.add_argument("--out", required=True)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        seeds = [int(part) for part in args.rollout_seeds.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, seeds, args.practice, args.ticks,
                          args.max_level, args.change_jitter, not args.no_isolate_rss)
    except ValueError as error:
        print(f"lab.skill_sf_dynamic: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
