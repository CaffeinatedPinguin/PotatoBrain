"""Successor-feature extensibility screening on the N1 needs world (val only, not citable).

Old knowledge is a frozen FeatureModelAgent fitted on the initial practice stream and
three successor-feature columns (both alive, need0 alive, need1 alive) for four base need
policies. During life, three new provided feature columns (the same indicators at a
higher level threshold) and two new weight vectors are added. The ``extend`` arm appends
only the new columns for the same base policies, keeps the old columns and plans intact,
and values new weights by GPI without new interactions. Controls: ``reset`` (forgets the
initial stream and relearns the extended SF from the extension stream only),
``reset_full`` (replays all stored observations from scratch), ``separate`` (old tables
kept, a separate extended SF module trained without transfer on the extension stream),
current ``fixed``/``greedy``/``plan``/``random`` strategies, tabular Q-learning
``value_scratch`` per weight and the marked true-rule ``oracle`` ceiling. ``test`` is
refused. State after extension saves/loads through ``lab.skill_save``.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

from lab import skill_save, skill_sf
from lab.env import SPLITS
from lab.skill import BITS, OPS, World, world
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import MAX_LEVEL as NEEDS_MAX_LEVEL, PRACTICE as NEEDS_PRACTICE
from lab.skill_needs import TICKS as NEEDS_TICKS, PlanCache, needs_task, select_need
from lab.skill_tasks import practice

GAMMA = skill_sf.GAMMA
BASES = skill_sf.BASES
PRACTICE = NEEDS_PRACTICE
EXTENSION_PAIRS = 24
TICKS = NEEDS_TICKS
PILOT_MAX_LEVEL = skill_sf.PILOT_MAX_LEVEL
TD_EPISODES, TD_ALPHA, TD_EPS, TD_GAMMA = (
    skill_sf.TD_EPISODES, skill_sf.TD_ALPHA, skill_sf.TD_EPS, skill_sf.TD_GAMMA)
FEATURES = ("both_alive", "need0_alive", "need1_alive",
            "both_healthy", "need0_healthy", "need1_healthy")
NEW_WEIGHTS = (("healthy", (0.0, 0.0, 0.0, 1.0, 0.0, 0.0)),
               ("buffer", (0.5, 1.0, 2.0, 1.0, 2.0, 1.0)))
OLD_NAMES = tuple(name for name, _ in skill_sf.WEIGHTS)
NEW_NAMES = tuple(name for name, _ in NEW_WEIGHTS)
WEIGHTS = tuple((name, tuple(w) + (0.0, 0.0, 0.0)) for name, w in skill_sf.WEIGHTS) + NEW_WEIGHTS
WEIGHT_MAP = dict(WEIGHTS)
OLD_W3 = dict(skill_sf.WEIGHTS)
ARMS = ("extend_before", "extend", "reset", "reset_full", "separate", "fixed", "greedy",
        "plan", "random", "value_scratch", "oracle")
CURRENT = ("fixed", "greedy", "plan", "random")
METRICS = ("score", "alive", "experiences", "extension_experiences", "replays", "updates",
           "shared_updates", "extension_updates", "memory_cells", "state_bytes",
           "solve_cpu_us", "extension_cpu_us", "shared_cpu_us", "model_fit_cpu_us",
           "fit_cpu_us", "act_cpu_us", "peak_rss_kib")


def _check(split: str, index: int = 0) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; only val is screened")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def _peak_rss_kib() -> int:
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _health(max_level: int) -> int:
    return max(1, max_level - 1)


def _features_at(d0: int, d1: int, max_level: int) -> tuple:
    h = _health(max_level)
    return (int(d0 > 0 and d1 > 0), int(d0 > 0), int(d1 > 0),
            int(d0 >= h and d1 >= h), int(d0 >= h), int(d1 >= h))


def feature_vectors(max_level: int) -> list:
    """Six observable feature values per state index (post-decay levels, like skill_sf)."""
    if max_level < 1:
        raise ValueError("max_level must be positive")
    count = max_level + 1
    level2 = count * count
    out = [None] * ((1 << BITS) * level2)
    for code in range(1 << BITS):
        for l0 in range(count):
            d0 = max(l0 - 1, 0)
            for l1 in range(count):
                d1 = max(l1 - 1, 0)
                out[code * level2 + l0 * count + l1] = _features_at(d0, d1, max_level)
    return out


def split_features(features: list) -> tuple:
    return ([f[:3] for f in features], [f[3:] for f in features])


def _code(item) -> int:
    return sum(bit << position for position, bit in enumerate(item))


def _item(code: int):
    return tuple((code >> bit) & 1 for bit in range(BITS))


def _combine(old_tables, new_tables, bases, states):
    return {name: [list(old_tables[name][s]) + list(new_tables[name][s])
                   for s in range(states)] for name in bases}


def extend_tables(nexts, actions, old_tables, features, bases=BASES):
    """Append the new feature columns to existing SF tables; old columns are untouched."""
    _, extra = split_features(features)
    new_tables, times = skill_sf.successors(nexts, actions, extra, bases)
    combined = _combine(old_tables, new_tables, bases, len(nexts))
    return combined, times


def full_tables(nexts, actions, features, bases=BASES):
    old, extra = split_features(features)
    first, t_old = skill_sf.successors(nexts, actions, old, bases)
    second, t_new = skill_sf.successors(nexts, actions, extra, bases)
    combined = _combine(first, second, bases, len(nexts))
    return combined, {name: t_old[name] + t_new[name] for name in bases}


def gpi_policy(nexts, table, bases, weights):
    """GPI need choice per state for a weight of any feature length."""
    tables, action = [table[name] for name in bases], bytearray(len(nexts))
    for state, (n0, n1) in enumerate(nexts):
        best, choice = None, 0
        for psi in tables:
            for need, nxt in ((0, n0), (1, n1)):
                value = psi[nxt]
                score = sum(value[d] * weights[d] for d in range(len(weights)))
                if best is None or score > best:
                    best, choice = score, need
        action[state] = choice
    return action


def value_layers(nexts, features, weights, ticks=TICKS):
    """Finite-horizon scalar DP for a weight over the provided feature vector."""
    total = sum(weights)
    if total <= 0:
        raise ValueError("weights must have a positive sum")
    reward = [sum(f[d] * weights[d] for d in range(len(weights))) / total for f in features]
    old, layers = [0.0] * len(nexts), []
    for _ in range(ticks):
        new, act = [0.0] * len(nexts), bytearray(len(nexts))
        for state, (a, b) in enumerate(nexts):
            v0, v1 = old[a], old[b]
            best, choice = (v1, 1) if v1 > v0 else (v0, 0)
            new[state], act[state] = reward[state] + best, choice
        old = new
        layers.append(act)
    return layers


def q_learning(env, task, cache, features, weights, training_seed, ticks=TICKS,
               max_level=NEEDS_MAX_LEVEL, episodes=TD_EPISODES):
    count, level2 = max_level + 1, (max_level + 1) ** 2
    states, total = len(features), sum(weights)
    q, rng, updates = [[0.0] * states, [0.0] * states], random.Random(training_seed), 0
    for _ in range(episodes):
        item, code, levels = task.start, _code(task.start), [max_level, max_level]
        for step in range(ticks):
            state = code * level2 + levels[0] * count + levels[1]
            reward = sum(features[state][d] * weights[d]
                         for d in range(len(weights))) / total
            levels[0], levels[1] = max(levels[0] - 1, 0), max(levels[1] - 1, 0)
            if rng.random() < TD_EPS:
                target = rng.randrange(2)
            else:
                target = 1 if q[1][state] > q[0][state] else 0
            path = cache.path(item, target)
            new_item = env.apply(item, path[0] if path else 0)
            ncode = _code(new_item)
            for i, bit in enumerate(task.bits):
                if ((code >> bit) & 1) == 0 and ((ncode >> bit) & 1) == 1:
                    levels[i] = max_level
            next_state = ncode * level2 + levels[0] * count + levels[1]
            future = 0.0 if step == ticks - 1 else max(q[0][next_state], q[1][next_state])
            q[target][state] += TD_ALPHA * (reward + TD_GAMMA * future - q[target][state])
            updates, item, code = updates + 1, new_item, ncode
    policy = bytearray(1 if q[1][s] > q[0][s] else 0 for s in range(states))
    return policy, updates


def rollout(env, task, cache, weights, strategy=None, action_map=None, layers=None,
            seed=0, ticks=TICKS, max_level=NEEDS_MAX_LEVEL):
    count, level2 = max_level + 1, (max_level + 1) ** 2
    item, code = task.start, _code(task.start)
    levels, rng, turn = [max_level, max_level], random.Random(seed), 0
    sums = [0] * len(weights)
    for remaining in range(ticks, 0, -1):
        state = code * level2 + levels[0] * count + levels[1]
        levels[0], levels[1] = max(levels[0] - 1, 0), max(levels[1] - 1, 0)
        d0, d1 = levels
        values = _features_at(d0, d1, max_level)
        for d in range(len(sums)):
            sums[d] += values[d]
        if action_map is not None:
            target = action_map[state]
        elif layers is not None:
            target = layers[remaining - 1][state]
        else:
            lengths = [None if (p := cache.path(item, i)) is None else len(p) for i in range(2)]
            target = select_need(strategy, [d0, d1], lengths, rng, turn)
        path = cache.path(item, target)
        if path:
            op = path[0]
        else:
            op = rng.randrange(OPS) if strategy is not None else 0
        new_item = env.apply(item, op)
        ncode, refilled = _code(new_item), [False, False]
        for i, bit in enumerate(task.bits):
            if ((code >> bit) & 1) == 0 and ((ncode >> bit) & 1) == 1:
                levels[i], refilled[i] = max_level, True
        if refilled[target]:
            turn = 1 - turn
        item, code = new_item, ncode
    total = sum(weights[d] * sums[d] for d in range(len(weights)))
    return {"score": total / (ticks * sum(weights)), "alive": sums[0] / ticks}


def _fit(env, task, stream, features, max_level):
    started = time.process_time()
    model = FeatureModelAgent(0)
    for item, op in stream:
        model.observe(item, op, env.apply(item, op))
    model.prepare()
    fit = time.process_time() - started
    item_next, cache = skill_sf.model_transitions(model.predict, task)
    nexts, _ = skill_sf.state_tables(item_next, task, max_level)
    actions = skill_sf.base_actions(nexts, cache, max_level)
    started = time.process_time()
    tables, _ = full_tables(nexts, actions, features)
    solve = time.process_time() - started
    return {"model": model, "cache": cache, "nexts": nexts, "tables": tables,
            "fit": fit, "solve": solve}


def _table_bytes(tables):
    return len(json.dumps(tables, separators=(",", ":")))


def save_extended(path, env, model, task, tables, cache=None, weights=None):
    """Save an extended resident state with lab.skill_save (plain dict on Resident)."""
    state = {"version": 1, "features": list(FEATURES), "start": tuple(task.start),
             "bits": tuple(task.bits), "tables": tables}
    if cache is not None:
        state["cache"] = cache
    if weights is not None:
        state["weights"] = {name: list(w) for name, w in weights.items()}
    resident = skill_save.Resident(model, env)
    resident.sf_extend = state
    skill_save.save(path, resident)
    return resident


def load_extended(path):
    resident = skill_save.load(path)
    state = getattr(resident, "sf_extend", None)
    if not isinstance(state, dict):
        raise skill_save.SaveError("missing sf_extend state")
    return resident.agent, resident.env, state


def evaluate(split, worlds, rollout_seeds=(0, 1, 2), practice_pairs=PRACTICE,
             extension_pairs=EXTENSION_PAIRS, ticks=TICKS, max_level=PILOT_MAX_LEVEL,
             arms=None):
    """Evaluate SF extension, retention, new features/needs and controls; ``test`` refused."""
    _check(split)
    if worlds < 1 or ticks < 1 or practice_pairs < 0 or extension_pairs < 0 or max_level < 1:
        raise ValueError("need positive worlds/ticks/level and non-negative practice/extension")
    rollout_seeds = tuple(rollout_seeds)
    if not rollout_seeds or any(not isinstance(seed, int) for seed in rollout_seeds):
        raise ValueError("rollout_seeds must be a non-empty list of integers")
    selected = tuple(ARMS if arms is None else arms)
    if any(arm not in ARMS for arm in selected) or not selected:
        raise ValueError("unknown or empty arm selection")
    started, rows, model_cpu = time.process_time(), [], 0.0
    states_count = (1 << BITS) * (max_level + 1) ** 2
    bases_n = len(BASES)
    for index in range(worlds):
        env, task = world(split, index), needs_task(split, index)
        stream0 = practice(split, index, practice_pairs)
        stream_ext = practice(split, index, practice_pairs + extension_pairs)[practice_pairs:]
        features = feature_vectors(max_level)
        old_feat, _ = split_features(features)
        need_model0 = bool(set(selected) & {"extend_before", "extend", "separate",
                                            *CURRENT, "value_scratch"})
        model0 = cache0 = nexts0 = old_tables0 = tables_ext = None
        old_cpu0 = ext_cpu0 = model_fit0 = 0.0
        old_bytes = ext_bytes = reset_bytes = sep_bytes = full_bytes = 0
        if need_model0:
            started_fit = time.process_time()
            model0 = FeatureModelAgent(0)
            for item, op in stream0:
                model0.observe(item, op, env.apply(item, op))
            model0.prepare()
            model_fit0 = time.process_time() - started_fit
            model_cpu += model_fit0
            item_next0, cache0 = skill_sf.model_transitions(model0.predict, task)
            nexts0, _ = skill_sf.state_tables(item_next0, task, max_level)
            actions0 = skill_sf.base_actions(nexts0, cache0, max_level)
            if set(selected) & {"extend_before", "extend", "separate"}:
                t0 = time.process_time()
                old_tables0, _ = skill_sf.successors(nexts0, actions0, old_feat, BASES)
                old_cpu0 = time.process_time() - t0
                old_bytes = _table_bytes(old_tables0)
            if "extend" in selected:
                t0 = time.process_time()
                tables_ext, _ = extend_tables(nexts0, actions0, old_tables0, features)
                ext_cpu0 = time.process_time() - t0
                ext_bytes = _table_bytes(tables_ext)
        reset_mod = sep_mod = full_mod = None
        if set(selected) & {"reset", "separate"}:
            reset_mod = _fit(env, task, stream_ext, features, max_level)
            reset_bytes = _table_bytes(reset_mod["tables"])
        if "separate" in selected:
            sep_mod = reset_mod
            sep_bytes = reset_bytes
        if "reset_full" in selected:
            full_mod = _fit(env, task, stream0 + stream_ext, features, max_level)
            full_bytes = _table_bytes(full_mod["tables"])
        true_nexts = true_cache = None
        if "oracle" in selected:
            true_next, true_cache = skill_sf.model_transitions(env.apply, task)
            true_nexts, _ = skill_sf.state_tables(true_next, task, max_level)
        entries = []

        def add(arm, wname, weights, cache, cost, solve, **rollout_spec):
            cost = dict({"model_fit_cpu_us": 0.0}, **cost)
            cost.update(solve_cpu_us=solve * 1e6)
            entries.append({"arm": arm, "weight": wname, "weights": weights, "cache": cache,
                            "cost": cost, "rollout": rollout_spec,
                            "privileged": arm == "oracle",
                            "extra": {"old_policy_identical": None}})

        for arm in selected:
            if arm in CURRENT:
                for wname, w in WEIGHTS:
                    add(arm, wname, w, cache0,
                        {"experiences": practice_pairs, "extension_experiences": 0,
                         "replays": 0, "updates": 0, "shared_updates": 0,
                         "extension_updates": 0, "memory_cells": 0, "state_bytes": 0,
                         "extension_cpu_us": 0.0, "shared_cpu_us": 0.0,
                         "model_fit_cpu_us": model_fit0 * 1e6, "fit_cpu_us": 0.0},
                        0.0, strategy=arm)
            elif arm == "extend_before":
                for wname in OLD_NAMES:
                    t0 = time.process_time()
                    action = gpi_policy(nexts0, old_tables0, BASES, OLD_W3[wname])
                    solve = time.process_time() - t0
                    add(arm, wname, WEIGHT_MAP[wname], cache0,
                        {"experiences": practice_pairs, "extension_experiences": 0,
                         "replays": 0, "updates": states_count,
                         "shared_updates": bases_n * states_count * 3,
                         "extension_updates": 0,
                         "memory_cells": bases_n * states_count * 3 + states_count,
                         "state_bytes": old_bytes, "extension_cpu_us": 0.0,
                         "shared_cpu_us": old_cpu0 * 1e6,
                         "model_fit_cpu_us": model_fit0 * 1e6, "fit_cpu_us": 0.0},
                        solve, action_map=action)
            elif arm == "extend":
                for wname, w in WEIGHTS:
                    t0 = time.process_time()
                    action = gpi_policy(nexts0, tables_ext, BASES, w)
                    solve = time.process_time() - t0
                    similar = None
                    if wname in OLD_NAMES:
                        old_action = gpi_policy(nexts0, old_tables0, BASES, OLD_W3[wname])
                        similar = bytes(action) == bytes(old_action)
                    add(arm, wname, w, cache0,
                        {"experiences": practice_pairs, "extension_experiences": 0,
                         "replays": 0, "updates": states_count,
                         "shared_updates": bases_n * states_count * 6,
                         "extension_updates": bases_n * states_count * 3,
                         "memory_cells": bases_n * states_count * 6 + states_count,
                         "state_bytes": ext_bytes,
                         "extension_cpu_us": ext_cpu0 * 1e6,
                         "shared_cpu_us": (old_cpu0 + ext_cpu0) * 1e6,
                         "model_fit_cpu_us": model_fit0 * 1e6, "fit_cpu_us": 0.0},
                        solve, action_map=action)
                    entries[-1]["extra"]["old_policy_identical"] = similar
            elif arm in ("reset", "reset_full"):
                mod = reset_mod if arm == "reset" else full_mod
                for wname, w in WEIGHTS:
                    t0 = time.process_time()
                    action = gpi_policy(mod["nexts"], mod["tables"], BASES, w)
                    solve = time.process_time() - t0
                    exp = extension_pairs if arm == "reset" else practice_pairs + extension_pairs
                    replays = 0 if arm == "reset" else practice_pairs
                    add(arm, wname, w, mod["cache"],
                        {"experiences": exp, "extension_experiences": extension_pairs,
                         "replays": replays, "updates": states_count,
                         "shared_updates": bases_n * states_count * 6,
                         "extension_updates": bases_n * states_count * 6,
                         "memory_cells": bases_n * states_count * 6 + states_count,
                         "state_bytes": reset_bytes if arm == "reset" else full_bytes,
                         "extension_cpu_us": mod["solve"] * 1e6,
                         "shared_cpu_us": mod["solve"] * 1e6,
                         "fit_cpu_us": mod["fit"] * 1e6}, solve, action_map=action)
            elif arm == "separate":
                for wname, w in WEIGHTS:
                    t0 = time.process_time()
                    if wname in OLD_NAMES:
                        action = gpi_policy(nexts0, old_tables0, BASES, OLD_W3[wname])
                        cache = cache0
                    else:
                        action = gpi_policy(sep_mod["nexts"], sep_mod["tables"], BASES, w)
                        cache = sep_mod["cache"]
                    solve = time.process_time() - t0
                    add(arm, wname, w, cache,
                        {"experiences": practice_pairs + extension_pairs,
                         "extension_experiences": extension_pairs, "replays": 0,
                         "updates": states_count,
                         "shared_updates": bases_n * states_count * 9,
                         "extension_updates": bases_n * states_count * 6,
                         "memory_cells": bases_n * states_count * 9 + states_count,
                         "state_bytes": old_bytes + sep_bytes,
                         "extension_cpu_us": sep_mod["solve"] * 1e6,
                         "shared_cpu_us": (old_cpu0 + sep_mod["solve"]) * 1e6,
                         "model_fit_cpu_us": model_fit0 * 1e6,
                         "fit_cpu_us": sep_mod["fit"] * 1e6}, solve, action_map=action)
            elif arm == "value_scratch":
                for wi, (wname, w) in enumerate(WEIGHTS):
                    t0 = time.process_time()
                    policy, updates = q_learning(
                        env, task, cache0, features, w,
                        index * 1009 + wi * 17, ticks, max_level)
                    solve = time.process_time() - t0
                    add(arm, wname, w, cache0,
                        {"experiences": practice_pairs + TD_EPISODES * ticks,
                         "extension_experiences": TD_EPISODES * ticks, "replays": 0,
                         "updates": updates, "shared_updates": 0, "extension_updates": 0,
                         "memory_cells": 2 * states_count, "state_bytes": 0,
                         "extension_cpu_us": 0.0, "shared_cpu_us": 0.0,
                         "model_fit_cpu_us": model_fit0 * 1e6, "fit_cpu_us": 0.0},
                        solve, action_map=policy)
            elif arm == "oracle":
                for wname, w in WEIGHTS:
                    t0 = time.process_time()
                    layers = value_layers(true_nexts, features, w, ticks)
                    solve = time.process_time() - t0
                    add(arm, wname, w, true_cache,
                        {"experiences": 0, "extension_experiences": 0, "replays": 0,
                         "updates": ticks * states_count, "shared_updates": 0,
                         "extension_updates": 0, "memory_cells": ticks * states_count,
                         "state_bytes": 0, "extension_cpu_us": 0.0, "shared_cpu_us": 0.0,
                         "fit_cpu_us": 0.0}, solve, layers=layers)

        for seed in rollout_seeds:
            for entry in entries:
                t0 = time.process_time()
                out = rollout(env, task, entry["cache"], entry["weights"], seed=seed,
                              ticks=ticks, max_level=max_level, **entry["rollout"])
                act = (time.process_time() - t0) * 1e6
                row = {"world": index, "rollout_seed": seed, "weight": entry["weight"],
                       "strategy": entry["arm"], "score": out["score"], "alive": out["alive"],
                       "privileged": entry["privileged"], "act_cpu_us": act,
                       "peak_rss_kib": 0, **entry["cost"], **entry["extra"]}
                rows.append(row)
    summary = summarize(rows, rollout_seeds)
    return {"split": split, "worlds": worlds, "rollout_seeds": list(rollout_seeds),
            "practice": practice_pairs, "extension_pairs": extension_pairs, "ticks": ticks,
            "max_level": max_level, "gamma": GAMMA, "healthy_threshold": _health(max_level),
            "features": list(FEATURES), "old_features": list(FEATURES[:3]),
            "new_features": list(FEATURES[3:]),
            "weights": {name: list(w) for name, w in WEIGHTS},
            "old_weights": list(OLD_NAMES), "new_weights": list(NEW_NAMES),
            "bases": list(BASES), "arms": list(ARMS), "selected_arms": list(selected),
            "model_experiences": practice_pairs, "model_cpu_us": model_cpu * 1e6,
            "peak_rss_kib": _peak_rss_kib(), "cpu_s": time.process_time() - started,
            "results": rows, "summary": summary, "retention": retention_summary(rows),
            "calibration": calibration(summary)}


def retention_summary(rows):
    checks = {}
    for row in rows:
        if row["strategy"] == "extend" and row.get("old_policy_identical") is not None:
            key = (row["world"], row["weight"])
            checks[key] = checks.get(key, True) and bool(row["old_policy_identical"])
    before, after = {}, {}
    for row in rows:
        key = (row["world"], row["rollout_seed"], row["weight"])
        if row["strategy"] == "extend_before":
            before[key] = row["score"]
        elif row["strategy"] == "extend" and row["weight"] in OLD_NAMES:
            after[key] = row["score"]
    diffs = [abs(after[k] - before[k]) for k in before if k in after]
    return {"old_weights": list(OLD_NAMES), "policy_checks": len(checks),
            "policies_identical": sum(1 for value in checks.values() if value),
            "score_checks": len(diffs),
            "max_score_diff": max(diffs) if diffs else None}


def summarize(rows, rollout_seeds):
    groups = {}
    for row in rows:
        groups.setdefault((row["weight"], row["strategy"]), []).append(row)
    summary = []
    for wname, _ in WEIGHTS:
        for arm in ARMS:
            if (wname, arm) not in groups:
                continue
            data = groups[(wname, arm)]
            per_seed = []
            for seed in rollout_seeds:
                runs = [r for r in data if r["rollout_seed"] == seed]
                if runs:
                    per_seed.append({key: sum(r[key] for r in runs) / len(runs)
                                     for key in METRICS})
            entry = {"weight": wname, "strategy": arm, "runs": len(data),
                     "privileged": arm == "oracle"}
            entry.update({key: median([p[key] for p in per_seed]) for key in METRICS})
            summary.append(entry)
    return summary


def calibration(summary):
    out = {}
    for wname, _ in WEIGHTS:
        cell = {e["strategy"]: e["score"] for e in summary if e["weight"] == wname}
        if "oracle" not in cell:
            continue
        entry = {"oracle": cell["oracle"], "oracle_below_one": cell["oracle"] < 1.0}
        for name in ("extend", "plan", "value_scratch", "reset", "separate"):
            entry[name] = cell.get(name)
        for left, right in (("extend", "plan"), ("extend", "value_scratch"),
                            ("extend", "separate"), ("extend", "reset")):
            if cell.get(left) is not None and cell.get(right) is not None:
                gap = cell[left] - cell[right]
                entry[f"{left}_minus_{right}"] = gap
                entry[f"inconclusive_{left}_vs_{right}"] = abs(gap) < 0.2
        out[wname] = entry
    return out


def _per_arm(args):
    reports = []
    with tempfile.TemporaryDirectory() as directory:
        for arm in ARMS:
            output = Path(directory) / f"{arm}.json"
            command = [sys.executable, "-m", "lab.skill_sf_extend",
                       "--split", args.split, "--worlds", str(args.worlds),
                       "--rollout-seeds", args.rollout_seeds,
                       "--practice", str(args.practice), "--extension", str(args.extension),
                       "--ticks", str(args.ticks), "--max-level", str(args.max_level),
                       "--arm", arm, "--out", str(output)]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                raise ValueError(
                    f"arm {arm} failed with exit code {result.returncode}: "
                    f"{result.stderr.strip()}")
            reports.append((arm, json.loads(output.read_text(encoding="utf-8"))))
    rows = []
    for arm, report in reports:
        peak = report.get("peak_rss_kib", 0)
        for row in report["results"]:
            row["peak_rss_kib"] = peak
            rows.append(row)
    base = reports[0][1]
    seeds = base["rollout_seeds"]
    summary = summarize(rows, seeds)
    return {"split": base["split"], "worlds": base["worlds"], "rollout_seeds": seeds,
            "practice": base["practice"], "extension_pairs": base["extension_pairs"],
            "ticks": base["ticks"], "max_level": base["max_level"],
            "gamma": base["gamma"], "healthy_threshold": base["healthy_threshold"],
            "features": base["features"], "old_features": base["old_features"],
            "new_features": base["new_features"], "weights": base["weights"],
            "old_weights": base["old_weights"], "new_weights": base["new_weights"],
            "bases": base["bases"], "arms": base["arms"], "selected_arms": list(ARMS),
            "model_experiences": base["model_experiences"],
            "model_cpu_us": next((r.get("model_cpu_us", 0.0) for arm, r in reports
                                  if arm == "extend"), 0.0),
            "peak_rss_kib": _peak_rss_kib(),
            "peak_rss_kib_by_arm": {arm: r.get("peak_rss_kib", 0) for arm, r in reports},
            "cpu_s": sum(r.get("cpu_s", 0.0) for _, r in reports),
            "results": rows, "summary": summary, "retention": retention_summary(rows),
            "calibration": calibration(summary)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.skill_sf_extend",
                                     description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--rollout-seeds", "--seeds", dest="rollout_seeds", default="0,1,2")
    parser.add_argument("--practice", type=int, default=PRACTICE)
    parser.add_argument("--extension", type=int, default=EXTENSION_PAIRS)
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--max-level", type=int, default=PILOT_MAX_LEVEL)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--per-arm-rss", action="store_true")
    parser.add_argument("--out", required=True)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        _check(args.split)
        if args.per_arm_rss and args.arm:
            raise ValueError("--per-arm-rss cannot be combined with --arm")
        if args.per_arm_rss:
            report = _per_arm(args)
        else:
            seeds = [int(part) for part in args.rollout_seeds.split(",") if part.strip()]
            report = evaluate(args.split, args.worlds, seeds, args.practice, args.extension,
                              args.ticks, args.max_level,
                              (args.arm,) if args.arm else None)
    except ValueError as error:
        print(f"lab.skill_sf_extend: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
