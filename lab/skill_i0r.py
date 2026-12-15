"""I0-R: what exactly is lost after B and after life? Composes the I0 schedule.

Verifies the pair-replay and practice-prefix confounds, crosses dynamics (same/detour) with
later pairs (overlap/disjoint), tracks fresh/after-life learning curves, measures B copies with
an A->A->A control, and cleans only stale exact entries on an isolated copy.
"""
from __future__ import annotations
import argparse, copy, json, platform, sys
from pathlib import Path
from lab.skill import OPS, detour_world, items, world
from lab.skill_context import _streams
from lab.skill_eval import _median
from lab.skill_i0 import (BUDGET, CHANGED, CHECK, DEPTH, I0Agent, LEARN, NEW_LEARN, NEW_TASKS,
                          TASKS, TASK_ACTIONS, TASK_TICKS, UNKNOWN, _checkpoint, _memory_stats,
                          _needs_phase, _new_model, _observe_stream, _play_task, _play_tasks,
                          _reverse, _set_env)
from lab.skill_tasks import detour_tasks, practice, tasks
from lab.skill_transfer import target_world

VARIANTS = ("i0_context", "i0_overwrite")
CURVES = (0, 8, 32, 48, 64, 80, 96)
CROSS_TASKS = 4
CELLS = (("same", "overlap"), ("same", "disjoint"),
         ("detour", "overlap"), ("detour", "disjoint"))

def confounds(split, index):
    streams = _streams(split, index, LEARN, 3)
    early = practice(split, index, LEARN)
    later = practice(split, index, NEW_LEARN)
    disjoint = practice(split, index, NEW_LEARN + LEARN)[LEARN:]
    def inter(left, right, key):
        return len({key(p) for p in left} & {key(p) for p in right})
    return {
        "stream_pairs_intersection": [inter(streams[0], streams[i], lambda p: p)
                                      for i in (1, 2)],
        "streams_same_order": streams[0] == streams[1],
        "later_pairs_intersection": inter(early, later, lambda p: p),
        "later_inputs_intersection": inter(early, later, lambda p: p[0]),
        "disjoint_pairs_intersection": inter(early, disjoint, lambda p: p),
        "disjoint_inputs_intersection": inter(early, disjoint, lambda p: p[0]),
        "sizes": [len(early), len(later), len(disjoint)]}

def _life(split, index, seed, name, changed):
    env_a = world(split, index)
    env_b = target_world(split, index, CHANGED) if changed else env_a
    pool_a = tasks(split, index, DEPTH, 2 * TASKS + CHECK, env=env_a)
    pool_b = tasks(split, index, DEPTH, TASKS + CHECK, env=env_b)
    a_tasks, a2_tasks = pool_a[:TASKS], pool_a[TASKS:2 * TASKS]
    held_a = pool_a[2 * TASKS:2 * TASKS + CHECK]
    b_tasks, held_b = pool_b[:TASKS], pool_b[TASKS:TASKS + CHECK]
    rev_a, rev_b = _reverse(env_a), _reverse(env_b)
    streams = _streams(split, index, LEARN, 3)
    agent, meter = _new_model(name, env_a, seed), []
    _set_env(agent, env_a)
    _observe_stream(agent, env_a, streams[0], meter)
    checks = {"A_after_learn": _checkpoint(agent, env_a, held_a, rev_a)}
    phases = {"A1": _play_tasks(agent, env_a, a_tasks, rev_a, True, meter)}
    checks["before_B"] = _checkpoint(agent, env_a, held_a, rev_a)
    before_context = getattr(getattr(agent, "model", None), "current", None)
    before_copy = copy.deepcopy(agent)
    _set_env(agent, env_b)
    _observe_stream(agent, env_b, streams[1], meter)
    phases["B"] = _play_tasks(agent, env_b, b_tasks, rev_b, True, meter)
    after_copy = copy.deepcopy(agent)
    checks["after_B"] = _checkpoint(agent, env_b, held_b, rev_b)
    checks["A_after_B"] = _checkpoint(agent, env_a, held_a, rev_a)
    _set_env(agent, env_a)
    _observe_stream(agent, env_a, streams[2], meter)
    phases["A2"] = _play_tasks(agent, env_a, a2_tasks, rev_a, True, meter)
    checks["A_after_return"] = _checkpoint(agent, env_a, held_a, rev_a)
    needs = _needs_phase(agent, env_a, split, index, seed, meter)
    checks["A_after_needs"] = _checkpoint(agent, env_a, held_a, rev_a)
    return {"agent": agent, "env_a": env_a, "env_b": env_b, "held_a": held_a, "rev_a": rev_a,
            "streams": streams, "checks": checks, "phases": phases, "needs": needs,
            "before_copy": before_copy, "after_copy": after_copy,
            "before_context": before_context}

def _pred_acc(agent, pairs, env):
    if not pairs:
        return None
    snap = copy.deepcopy(agent)
    model = getattr(snap, "model", None)
    prepare = getattr(model, "prepare", None)
    if prepare is not None:
        prepare()
    return sum(int(snap.predict(item, op) == env.apply(item, op))
               for item, op in pairs) / len(pairs)

def _b_metrics(life):
    env_a, env_b, streams = life["env_a"], life["env_b"], life["streams"]
    true_pairs = [(item, op) for item in items() for op in range(OPS)
                  if env_a.apply(item, op) == env_b.apply(item, op)]
    before, after = life["before_copy"], life["after_copy"]
    disc = next(((item, op) for item, op in streams[0]
                 if env_a.apply(item, op) != env_b.apply(item, op)), None)
    rec = copy.deepcopy(after)
    if disc is not None:
        rec.observe(disc[0], disc[1], env_a.apply(disc[0], disc[1]))
    old = life["before_context"]
    model = getattr(after, "model", None)
    old_info = None
    if old is not None and hasattr(model, "models") and old < len(model.models):
        snap = copy.deepcopy(after)
        snap.model.current = old
        old_info = {
            "context": old,
            "held_a": _checkpoint(snap, env_a, life["held_a"], life["rev_a"]),
            "still_true_pred": _pred_acc(snap, true_pairs, env_a)}
    return {
        "still_true_pairs": len(true_pairs),
        "still_true_pred_before": _pred_acc(before, true_pairs, env_a),
        "still_true_pred_after": _pred_acc(after, true_pairs, env_a),
        "access_no_hint": life["checks"]["A_after_B"],
        "recovery_one_event": _checkpoint(rec, env_a, life["held_a"], life["rev_a"]),
        "discriminating_event": disc is not None, "recovery_privileged": True,
        "old_context_privileged": old_info,
        "memory_before": _memory_stats(before), "memory_after": _memory_stats(after)}

def _rates(agent, env, task_list, reverse):
    if not task_list:
        return None
    snap = copy.deepcopy(agent)
    return sum(int(_play_task(snap, env, task, reverse, False, None)["solved"])
               for task in task_list) / len(task_list)

def _clean_stale(agent, env):
    """Privileged diagnostic: drop exact results contradicting env in all contexts, rebuild."""
    snap = copy.deepcopy(agent)
    model = getattr(snap, "model", None)
    targets = list(model.models) if hasattr(model, "models") else [model]
    removed = 0
    for target in targets:
        results, flips = getattr(target, "_results", {}), getattr(target, "_flips", {})
        for op, table in results.items():
            for item in list(table):
                if table[item] != env.apply(item, op):
                    del table[item]
                    removed += 1
        for op, table in flips.items():
            for item in list(table):
                if item not in results.get(op, {}):
                    del table[item]
        for attr in ("_trees", "_dirty"):
            if hasattr(target, attr):
                getattr(target, attr).clear()
        prepare = getattr(target, "prepare", None)
        if prepare is not None:
            prepare()
    return snap, removed

def evaluate(split, worlds, seeds=(0, 1, 2), variants=VARIANTS,
             commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    if split != "val":
        raise ValueError("only val is allowed; train and test are refused")
    seeds, variants = tuple(seeds), tuple(variants)
    if (worlds < 1 or not seeds or any(not isinstance(s, int) for s in seeds)
            or not variants or any(name not in VARIANTS for name in variants)):
        raise ValueError("worlds must be positive, seeds integers and variants known")
    rows = []
    for index in range(worlds):
        env_a, env_b = world(split, index), target_world(split, index, CHANGED)
        sets = {"overlap": practice(split, index, NEW_LEARN),
                "disjoint": practice(split, index, NEW_LEARN + LEARN)[LEARN:]}
        detour = detour_world(split, index, DEPTH)
        envs = {"same": env_a, "detour": detour}
        task_sets = {
            "same": tasks(split, index, DEPTH, 2 * TASKS + CHECK + CROSS_TASKS,
                          env=env_a)[2 * TASKS + CHECK:],
            "detour": detour_tasks(split, index, DEPTH, CROSS_TASKS)}
        revs = {"same": _reverse(env_a), "detour": _reverse(detour)}
        for seed in seeds:
            for name in variants:
                life, control = _life(split, index, seed, name, True), _life(
                    split, index, seed, name, False)
                curves = {}
                for dyn, kind in CELLS:
                    cell = f"{dyn}_{kind}"
                    env, ps = envs[dyn], sets[kind]
                    fresh = _new_model(name, env, seed)
                    after = I0Agent(copy.deepcopy(life["agent"].model), seed)
                    out = {"fresh": {}, "after": {}}
                    for base, holder in ((fresh, out["fresh"]), (after, out["after"])):
                        done = 0
                        for k in CURVES:
                            for item, op in ps[done:k]:
                                base.observe(item, op, env.apply(item, op))
                            done = k
                            holder[str(k)] = _rates(base, env, task_sets[dyn], revs[dyn])
                    if dyn == "detour":
                        cleaned, removed = _clean_stale(after, env)
                        out["cleaned"] = _rates(cleaned, env, task_sets[dyn], revs[dyn])
                        out["removed_stale"] = removed
                        out["cleanup_privileged"] = True
                    curves[cell] = out
                rows.append({"world": index, "seed": seed, "variant": name, "life": {
                    "checkpoints": life["checks"], "phases": life["phases"],
                    "needs": life["needs"], "memory": _memory_stats(life["agent"]),
                    "B": _b_metrics(life)}, "control": {
                    "checkpoints": control["checks"], "phases": control["phases"],
                    "needs": control["needs"], "memory": _memory_stats(control["agent"]),
                    "B": _b_metrics(control)}, "curves": curves})
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds), "variants": list(variants),
        "depth": DEPTH, "budget": BUDGET, "learn": LEARN, "tasks": TASKS, "check_tasks": CHECK,
        "task_actions": TASK_ACTIONS, "task_ticks": TASK_TICKS, "new_learn": NEW_LEARN,
        "new_tasks": NEW_TASKS, "life_changed": CHANGED, "cross_dynamics": "detour",
        "cross_tasks": CROSS_TASKS, "curves": list(CURVES),
        "privileged": ["old_context_read", "stale_cleanup_oracle", "recovery_intervention"],
        "cells": [f"{dyn}_{kind}" for dyn, kind in CELLS],
        "confounds": [confounds(split, index) for index in range(worlds)],
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()}, "rows": rows,
        "summary": _summary(rows, variants)}

def _summary(rows, variants):
    summary = []
    for name in variants:
        data = [row for row in rows if row["variant"] == name]
        def med(path):
            return _median([v for v in (path(row) for row in data) if v is not None])
        def bmed(group, key):
            return med(lambda r: r[group]["B"][key])
        def pair_stats(left, right):
            d = [b - a for a, b in zip(left, right) if a is not None and b is not None]
            return {"median": _median(d), "mean": sum(d) / len(d) if d else None,
                    "below": sum(v < 0 for v in d), "equal": sum(v == 0 for v in d),
                    "above": sum(v > 0 for v in d)}
        def col(group, key):
            return [r[group]["B"][key] for r in data]
        curves = {}
        for dyn, kind in CELLS:
            cell = f"{dyn}_{kind}"
            cell_out = {}
            for k in CURVES:
                key = str(k)
                fresh = [r["curves"][cell]["fresh"][key] for r in data]
                after = [r["curves"][cell]["after"][key] for r in data]
                delta = [b - a for a, b in zip(fresh, after)
                         if a is not None and b is not None]
                cell_out[key] = {
                    "fresh": _median(fresh), "after": _median(after),
                    "fresh_mean": sum(fresh) / len(fresh) if fresh else None,
                    "after_mean": sum(after) / len(after) if after else None,
                    "paired_delta_median": _median(delta),
                    "paired_delta_mean": sum(delta) / len(delta) if delta else None,
                    "after_below": sum(v < 0 for v in delta),
                    "equal": sum(v == 0 for v in delta),
                    "after_above": sum(v > 0 for v in delta)}
            if dyn == "detour":
                cleaned = [r["curves"][cell]["cleaned"] for r in data]
                cell_out["cleaned"] = {
                    "fresh": _median(fresh), "after": _median(after),
                    "cleaned": _median(cleaned),
                    "cleaned_ge_fresh": sum(c >= f for c, f in zip(cleaned, fresh)),
                    "fresh_mean": sum(fresh) / len(fresh), "after_mean": sum(after) / len(after),
                    "cleaned_mean": sum(cleaned) / len(cleaned),
                    "removed_stale_median": _median(
                        [r["curves"][cell]["removed_stale"] for r in data]),
                    "privileged": True}
            curves[cell] = cell_out
        old = lambda key: med(lambda r: (
            r["life"]["B"]["old_context_privileged"] or {}).get(key))
        def old_col(key):
            return [(r["life"]["B"]["old_context_privileged"] or {}).get(key) for r in data]
        b = {
            "still_true_pred_before": bmed("life", "still_true_pred_before"),
            "still_true_pred_after": bmed("life", "still_true_pred_after"),
            "still_true_delta": pair_stats(col("life", "still_true_pred_before"),
                                           col("life", "still_true_pred_after")),
            "access_no_hint": bmed("life", "access_no_hint"),
            "recovery_one_event": bmed("life", "recovery_one_event"),
            "recovery_minus_access": pair_stats(col("life", "access_no_hint"),
                                                col("life", "recovery_one_event")),
            "old_context_held_a": old("held_a"), "old_context_pred": old("still_true_pred"),
            "old_context_minus_access": pair_stats(col("life", "access_no_hint"),
                                                   old_col("held_a")),
            "contexts_before_B": med(lambda r: r["life"]["B"]["memory_before"]["contexts"]),
            "contexts_after_B": med(lambda r: r["life"]["B"]["memory_after"]["contexts"]),
            "control_still_true_pred_after": bmed("control", "still_true_pred_after"),
            "control_still_true_delta": pair_stats(col("control", "still_true_pred_before"),
                                                   col("control", "still_true_pred_after")),
            "control_access_no_hint": bmed("control", "access_no_hint"),
            "control_recovery_one_event": bmed("control", "recovery_one_event"),
            "control_recovery_minus_access": pair_stats(
                col("control", "access_no_hint"), col("control", "recovery_one_event")),
            "control_contexts_after_B": med(lambda r: r["control"]["B"]["memory_after"]["contexts"])}
        summary.append({"variant": name, "runs": len(data), "B": b, "curves": curves})
    return summary

def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.skill_i0r")
    parser.add_argument("--split", default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    for flag in ("--commit", "--dirty", "--image"):
        parser.add_argument(flag, default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    args = parser.parse_args(argv)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        variants = [part.strip() for part in args.variants.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, seeds, variants,
                          args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.skill_i0r: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
