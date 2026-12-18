"""RET1 reusable retention benchmark for the existing I1 memory mechanisms (``val`` only).

Measures one uninterrupted resident through the registered scenarios A->A, A->B->A,
A->B->C->A and repeated A<->B on identical delivered observation streams (the same
32 practice pairs repeated to each checkpoint, no noise, no labels).  Arms reuse the
existing builders: default ``minimal`` (``LatentModel``), strong control ``current``
(``TrackedContext``), simple ``overwrite`` (``ModelAgent``) and the marked evaluation-only
``ceiling`` (``TrueRules``, oracle).  Checkpoints 0/16/32/64/128 report prediction
accuracy on held-out pairs, frozen task success, context-choice accuracy, forgetting,
recovery, interference and relearning against same-stream fresh twins.  No learner or
memory mechanism is added; ``test`` is refused by the API and the CLI.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import platform
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from lab import i1_life
from lab.env import SPLITS, derive_seed
from lab.skill import world as skill_world
from lab.skill_eval import _median
from lab.skill_i0 import _checkpoint, _reverse, _set_env
from lab.skill_latent import _memory
from lab.skill_tasks import practice, tasks
from lab.skill_transfer import target_world

BASE_PAIRS, PROBE_PAIRS, PHASE_LENGTH, TASKS, DEPTH = 32, 32, 128, 4, 4
CHECKPOINTS = (0, 16, 32, 64, 128)
SCENARIOS = {
    "A_A": ("A", "A"),
    "A_B_A": ("A", "B", "A"),
    "A_B_C_A": ("A", "B", "C", "A"),
    "A_B_repeat": ("A", "B", "A", "B", "A", "B"),
}
SCENARIO_NAMES = tuple(SCENARIOS)
AGENT_ARMS = ("minimal", "current", "overwrite")
ARMS = AGENT_ARMS + ("ceiling",)
ORACLE_ARMS = ("ceiling",)
TARGET, INCONCLUSIVE = 0.8, 0.2
STRATA = ("floor", "ceiling", "other")
PAIRS = (("minimal", "current"), ("minimal", "overwrite"), ("minimal", "ceiling"))
SUMMARY_METRICS = (
    "baseline_accuracy_a", "baseline_task_a", "final_accuracy", "final_task_success",
    "forgetting_accuracy", "forgetting_task", "a_forgetting_during_b",
    "return_end_accuracy", "return_end_task", "recovery_experiences",
    "recovery_task_experiences", "recovery_to_baseline_experiences",
    "fresh_recovery_experiences", "relearning_gain_accuracy", "relearning_gain_task",
    "relearning_saving_experiences", "b_interference_accuracy", "b_interference_task",
    "b_end_accuracy", "b_fresh_end_accuracy", "c_interference_accuracy",
    "c_interference_task", "context_correct_share", "context_end_correct_share",
)
PAIRED_METRICS = (
    "baseline_accuracy_a", "forgetting_accuracy", "forgetting_task",
    "recovery_experiences", "recovery_to_baseline_experiences", "return_end_accuracy",
    "return_end_task", "b_interference_accuracy", "b_interference_task",
    "c_interference_accuracy", "c_interference_task", "relearning_gain_accuracy",
    "final_accuracy", "final_task_success",
)
COUNTER_KEYS = ("experiences", "delivered", "updates", "predictions", "own",
                "replays", "cpu_us", "learn_cpu_us", "eval_cpu_us", "state_bytes")
MEMORY_KEYS = ("contexts", "causes", "pairs", "log", "state_bytes")
UNKNOWN = "unknown"


def _meta(arm):
    oracle = arm in ORACLE_ARMS
    return {"agent": not oracle, "diagnostic": oracle, "privileged": oracle,
            "oracle": oracle}


def _contextual(arm):
    return arm in ("minimal", "current")


def _validate_checkpoints(checkpoints):
    values = tuple(int(value) for value in checkpoints)
    if (not values or values[0] != 0 or values[-1] < 1
            or any(value < 0 for value in values)
            or list(values) != sorted(set(values))):
        raise ValueError("checkpoints must be sorted unique integers starting at 0")
    return values


def environments(split, index):
    """A = skill world; B = 2-rule partial change; C = 4-rule partial change."""
    return {"A": skill_world(split, index),
            "B": target_world(split, index, 2),
            "C": target_world(split, index, 4)}


def _new_agent(arm, env, seed):
    if arm == "minimal":
        return i1_life._i1e_resident("minimal", env, seed).transition
    if arm == "current":
        return i1_life._i1e_resident("current", env, seed).transition
    if arm == "overwrite":
        return i1_life._transition_agent("overwrite", env, seed)
    if arm == "ceiling":
        return i1_life._transition_agent("ceiling", env, seed)
    raise ValueError(f"unknown arm {arm!r}")


def _stream_pairs(split, index):
    return practice(split, index, BASE_PAIRS)


def probe_pairs(split, index):
    """32 practice pairs disjoint from the 32-pair base stream."""
    return practice(split, index, BASE_PAIRS + PROBE_PAIRS)[BASE_PAIRS:]


def observations(split, index, env, tag, occurrence, count=PHASE_LENGTH):
    """Identical deterministic observation stream for one phase tag and occurrence."""
    base = _stream_pairs(split, index)
    order = [base[step % len(base)] for step in range(count)]
    random.Random(derive_seed("i1-retention-order", split, index, tag,
                              occurrence)).shuffle(order)
    return [(item, op, env.apply(item, op)) for item, op in order]


def _context_stats(agent):
    model = agent.model
    if hasattr(model, "causes"):
        return {"contexts": len(model.causes), "active": model.active,
                "switches": int(getattr(model, "switches", 0)),
                "creates": int(getattr(model, "creates", 0)),
                "evictions": int(getattr(model, "evictions", 0)),
                "rejected": int(getattr(model, "rejected", 0)),
                "replays": int(getattr(model, "replays", 0))}
    if hasattr(model, "models"):
        return {"contexts": len(model.models), "active": model.current,
                "switches": int(getattr(model, "switches", 0)),
                "creates": max(0, len(model.models) - 1),
                "evictions": 0, "rejected": 0,
                "replays": int(getattr(model, "replays", 0))}
    return {"contexts": 1, "active": 0, "switches": 0, "creates": 0,
            "evictions": 0, "rejected": 0, "replays": 0}


def _measure_checkpoint(agent, env, tag, envs, probes, context_pairs, task_map,
                        reverses, arm, experiences, observed_ops=()):
    snapshot = copy.deepcopy(agent)
    _set_env(snapshot, envs[tag])

    def accuracy(truth_env, pairs):
        if not pairs:
            return 0.0
        hits = sum(1 for item, op in pairs
                   if snapshot.predict(item, op) == truth_env.apply(item, op))
        return hits / len(pairs)

    def accuracy_by_op(truth_env, pairs):
        hits, totals = {}, {}
        for item, op in pairs:
            totals[op] = totals.get(op, 0) + 1
            if snapshot.predict(item, op) == truth_env.apply(item, op):
                hits[op] = hits.get(op, 0) + 1
        return {op: hits.get(op, 0) / totals[op] for op in sorted(totals)}

    probe = {label: accuracy(truth_env, probes)
             for label, truth_env in envs.items()}
    probe_by_op = {label: accuracy_by_op(truth_env, probes)
                   for label, truth_env in envs.items()}
    context_probe = {label: accuracy(truth_env, context_pairs)
                     for label, truth_env in envs.items()}
    task_success = _checkpoint(agent, envs[tag], task_map[tag], reverses[tag])
    stats = _context_stats(agent)
    choice = best_env = None
    best_accuracy = None
    if _contextual(arm):
        best_accuracy = max(context_probe.values())
        leaders = [label for label, value in context_probe.items()
                   if abs(value - best_accuracy) < 1e-12]
        if best_accuracy <= 0.0:
            choice = "unselected"
        elif len(leaders) != 1:
            choice = "ambiguous"
        else:
            best_env = leaders[0]
            choice = "correct" if best_env == tag else "wrong"
    return {"experiences": experiences, "probe": probe,
            "probe_by_op": probe_by_op, "observed_ops": sorted(observed_ops),
            "context_probe": context_probe, "task_success": task_success,
            "context_choice": choice, "best_env": best_env,
            "active_accuracy": best_accuracy,
            "contexts": stats["contexts"], "switches": stats["switches"],
            "creates": stats["creates"], "evictions": stats["evictions"],
            "rejected": stats["rejected"], "replays": stats["replays"]}


def _run_phase(agent, env, tag, envs, probes, task_map, reverses, obs, checkpoints,
               arm):
    _set_env(agent, env)
    chosen = set(checkpoints)
    entries, learn_ns, eval_ns = [], 0, 0
    context_pairs = list(dict.fromkeys((item, op) for item, op, _ in obs))
    seen_ops = set()

    def measure(step):
        nonlocal eval_ns
        started = time.process_time_ns()
        entry = _measure_checkpoint(agent, env, tag, envs, probes,
                                    context_pairs, task_map, reverses, arm, step,
                                    seen_ops)
        eval_ns += time.process_time_ns() - started
        entries.append(entry)

    if 0 in chosen:
        measure(0)
    for step, (item, op, result) in enumerate(obs, 1):
        started = time.process_time_ns()
        if hasattr(agent, "stats"):
            agent.stats["lived"] += 1
        seen_ops.add(op)
        i1_life._observe_source(agent, item, op, result, "delivered")
        learn_ns += time.process_time_ns() - started
        if step in chosen:
            measure(step)
    return entries, learn_ns, eval_ns


def _fresh_curve(arm, env, tag, envs, probes, task_map, reverses, seed, obs,
                 checkpoints, cache, key):
    if cache is not None and key in cache:
        return cache[key]
    fresh = _new_agent(arm, env, seed)
    entries, learn_ns, eval_ns = _run_phase(
        fresh, env, tag, envs, probes, task_map, reverses, obs, checkpoints, arm)
    result = {
        "checkpoints": entries, "experiences": len(obs),
        "counters": i1_life._counts(fresh),
        "memory": _memory(fresh.model),
        "state_bytes": len(pickle.dumps(fresh)),
        "cpu_us": (learn_ns + eval_ns) / 1000.0,
        "learn_cpu_us": learn_ns / 1000.0, "eval_cpu_us": eval_ns / 1000.0,
        "stream_hash": i1_life._observation_hash(obs),
    }
    if cache is not None:
        cache[key] = result
    return result


def _setup(split, world):
    envs = environments(split, world)
    probes = probe_pairs(split, world)
    return {
        "envs": envs, "probes": probes,
        "tasks": {tag: tasks(split, world, DEPTH, TASKS, env=env)
                  for tag, env in envs.items()},
        "reverses": {tag: _reverse(env) for tag, env in envs.items()},
    }


def _run_row(split, world, seed, scenario, arm, checkpoints, setup, fresh_cache):
    envs_all = setup["envs"]
    tags = SCENARIOS[scenario]
    active = tuple(dict.fromkeys(tags))
    envs = {tag: envs_all[tag] for tag in active}
    probes, task_map = setup["probes"], setup["tasks"]
    reverses = setup["reverses"]
    count = checkpoints[-1]
    agent = _new_agent(arm, envs_all["A"], seed)
    occurrence, phases = {}, []
    start_counts = i1_life._counts(agent)
    learn_ns = eval_ns = 0
    for position, tag in enumerate(tags):
        occ = occurrence.get(tag, 0)
        occurrence[tag] = occ + 1
        obs = observations(split, world, envs[tag], tag, occ, count)
        digest = i1_life._observation_hash(obs)
        before = i1_life._counts(agent)
        entries, phase_learn, phase_eval = _run_phase(
            agent, envs[tag], tag, envs, probes, task_map, reverses, obs,
            checkpoints, arm)
        learn_ns += phase_learn
        eval_ns += phase_eval
        delta = i1_life._delta(before, i1_life._counts(agent))
        fresh_key = (split, world, seed, arm, tag, occ, digest, checkpoints)
        fresh = _fresh_curve(arm, envs[tag], tag, envs, probes, task_map,
                             reverses, seed, obs, checkpoints, fresh_cache,
                             fresh_key)
        phases.append({
            "position": position, "tag": tag, "occurrence": occ,
            "stream_hash": digest, "checkpoints": entries, "fresh": fresh,
            "counters": delta,
            "learn_cpu_us": phase_learn / 1000.0,
            "eval_cpu_us": phase_eval / 1000.0,
            "memory": _memory(agent.model),
        })
    total = i1_life._delta(start_counts, i1_life._counts(agent))
    row = {
        "world": world, "seed": seed, "scenario": scenario, "arm": arm,
        "meta": _meta(arm), "phases": phases,
        "counters": {
            "experiences": total["lived"], "delivered": total["delivered"],
            "updates": total["updates"], "predictions": total["predictions"],
            "own": total["own"], "replays": i1_life._replays(agent),
            "cpu_us": (learn_ns + eval_ns) / 1000.0,
            "learn_cpu_us": learn_ns / 1000.0, "eval_cpu_us": eval_ns / 1000.0,
            "state_bytes": len(pickle.dumps(agent)),
        },
        "memory": _memory(agent.model),
        "stratum": None, "fresh_stratum_task_success": None,
        "streams_match": True,
    }
    row["metrics"] = _metrics(row)
    return row


def _first_checkpoint(entries, field, target, key=None):
    for entry in entries:
        value = entry[field] if key is None else entry[field][key]
        if value is not None and value >= target:
            return entry["experiences"]
    return None


def _metrics(row):
    phases = row["phases"]
    tags = [phase["tag"] for phase in phases]
    first, last = phases[0], phases[-1]
    base_end = first["checkpoints"][-1]
    out = {
        "baseline_accuracy_a": base_end["probe"]["A"],
        "baseline_task_a": base_end["task_success"],
        "final_tag": last["tag"],
        "final_accuracy": last["checkpoints"][-1]["probe"][last["tag"]],
        "final_task_success": last["checkpoints"][-1]["task_success"],
        "final_fresh_accuracy": last["fresh"]["checkpoints"][-1]["probe"][last["tag"]],
        "final_fresh_task_success": last["fresh"]["checkpoints"][-1]["task_success"],
    }
    returns = []
    for index in range(1, len(phases)):
        if tags[index] != "A" or tags[index - 1] == "A":
            continue
        prev, phase = phases[index - 1], phases[index]
        start, end = phase["checkpoints"][0], phase["checkpoints"][-1]
        fresh = phase["fresh"]["checkpoints"]
        recovery = _first_checkpoint(phase["checkpoints"], "probe", TARGET, "A")
        fresh_recovery = _first_checkpoint(fresh, "probe", TARGET, "A")
        entry = {
            "after_phase": prev["tag"], "position": index,
            "forgetting_accuracy": base_end["probe"]["A"] - start["probe"]["A"],
            "forgetting_task": base_end["task_success"] - start["task_success"],
            "a_accuracy_after_intervening": prev["checkpoints"][-1]["probe"]["A"],
            "return_start_accuracy": start["probe"]["A"],
            "return_end_accuracy": end["probe"]["A"],
            "return_end_task": end["task_success"],
            "recovery_experiences": recovery,
            "recovery_task_experiences": _first_checkpoint(
                phase["checkpoints"], "task_success", TARGET),
            "recovery_to_baseline_experiences": _first_checkpoint(
                phase["checkpoints"], "probe",
                base_end["probe"]["A"] - INCONCLUSIVE, "A"),
            "fresh_recovery_experiences": fresh_recovery,
            "fresh_return_end_accuracy": fresh[-1]["probe"]["A"],
            "fresh_return_end_task": fresh[-1]["task_success"],
            "relearning_gain_accuracy": end["probe"]["A"] - fresh[-1]["probe"]["A"],
            "relearning_gain_task": end["task_success"] - fresh[-1]["task_success"],
            "relearning_saving_experiences": (
                fresh_recovery - recovery
                if fresh_recovery is not None and recovery is not None else None),
        }
        returns.append(entry)
    if returns:
        out.update({key: value for key, value in returns[0].items()
                    if key not in ("after_phase", "position")})
    out["returns"] = returns
    b_index = next((i for i, tag in enumerate(tags) if tag == "B"), None)
    if b_index is not None:
        b = phases[b_index]
        bc, bf = b["checkpoints"], b["fresh"]["checkpoints"]
        start, end = bc[0], bc[-1]
        out.update({
            "b_end_accuracy": end["probe"]["B"],
            "b_fresh_end_accuracy": bf[-1]["probe"]["B"],
            "b_interference_accuracy": end["probe"]["B"] - bf[-1]["probe"]["B"],
            "b_interference_task": end["task_success"] - bf[-1]["task_success"],
            "b_recovery_experiences": _first_checkpoint(bc, "probe", TARGET, "B"),
            "a_after_b_accuracy": end["probe"]["A"],
            "a_forgetting_during_b": base_end["probe"]["A"] - end["probe"]["A"],
            "b_contexts_before": start["contexts"], "b_contexts_after": end["contexts"],
            "b_switches_delta": end["switches"] - start["switches"],
        })
    c_index = next((i for i, tag in enumerate(tags) if tag == "C"), None)
    if c_index is not None:
        c = phases[c_index]
        cc, cf = c["checkpoints"], c["fresh"]["checkpoints"]
        out.update({
            "c_end_accuracy": cc[-1]["probe"]["C"],
            "c_fresh_end_accuracy": cf[-1]["probe"]["C"],
            "c_interference_accuracy": cc[-1]["probe"]["C"] - cf[-1]["probe"]["C"],
            "c_interference_task": cc[-1]["task_success"] - cf[-1]["task_success"],
            "c_recovery_experiences": _first_checkpoint(cc, "probe", TARGET, "C"),
        })
    choices = [entry["context_choice"] for phase in phases
               for entry in phase["checkpoints"]
               if entry["context_choice"] is not None]
    end_choices = [phase["checkpoints"][-1]["context_choice"] for phase in phases
                   if phase["checkpoints"][-1]["context_choice"] is not None]
    for prefix, values in (("", choices), ("end_", end_choices)):
        if values:
            counts = {name: values.count(name) for name in
                      ("correct", "wrong", "ambiguous", "unselected")}
            out[f"context_{prefix}counts"] = counts
            out[f"context_{prefix}correct_share"] = counts["correct"] / len(values)
        else:
            out[f"context_{prefix}counts"] = None
            out[f"context_{prefix}correct_share"] = None
    return out


def _stratum(fresh_task):
    if fresh_task is None:
        return "other"
    if fresh_task <= 0.0:
        return "floor"
    if fresh_task >= 1.0:
        return "ceiling"
    return "other"


def _stratum_info(split, world, seed, checkpoints, setup, fresh_cache):
    envs = {"A": setup["envs"]["A"]}
    obs = observations(split, world, envs["A"], "A", 0, checkpoints[-1])
    digest = i1_life._observation_hash(obs)
    key = (split, world, seed, "minimal", "A", 0, digest, checkpoints)
    fresh = _fresh_curve(
        "minimal", envs["A"], "A", envs, setup["probes"],
        {"A": setup["tasks"]["A"]}, {"A": setup["reverses"]["A"]},
        seed, obs, checkpoints, fresh_cache, key)
    value = fresh["checkpoints"][-1]["task_success"]
    return {"fresh_task_success": value, "stratum": _stratum(value)}


def run(scenario, arm, world=0, seed=0, split="val", checkpoints=CHECKPOINTS):
    """Reusable benchmark interface: scenario, arm, checkpoints -> one world-seed result."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario; available: {', '.join(SCENARIO_NAMES)}")
    if arm not in ARMS:
        raise ValueError(f"unknown arm; available: {', '.join(ARMS)}")
    checkpoints = _validate_checkpoints(checkpoints)
    if (not isinstance(world, int) or world < 0
            or not isinstance(seed, int)):
        raise ValueError("world must be a non-negative integer and seed an integer")
    setup, cache = _setup(split, world), {}
    info = _stratum_info(split, world, seed, checkpoints, setup, cache)
    row = _run_row(split, world, seed, scenario, arm, checkpoints, setup, cache)
    row["stratum"] = info["stratum"]
    row["fresh_stratum_task_success"] = info["fresh_task_success"]
    return row


def _world_rows(args):
    split, world, seeds, scenarios, arms, checkpoints = args
    setup = _setup(split, world)
    cache, rows, strata = {}, [], []
    for seed in seeds:
        info = _stratum_info(split, world, seed, checkpoints, setup, cache)
        strata.append({"world": world, "seed": seed, **info})
        for scenario in scenarios:
            group = []
            for arm in arms:
                row = _run_row(split, world, seed, scenario, arm, checkpoints,
                               setup, cache)
                row["stratum"] = info["stratum"]
                row["fresh_stratum_task_success"] = info["fresh_task_success"]
                group.append(row)
            for position in range(len(SCENARIOS[scenario])):
                hashes = {row["phases"][position]["stream_hash"] for row in group}
                if len(hashes) != 1:
                    raise RuntimeError("arms observed different observation streams")
            rows.extend(group)
    return rows, strata


def _stat(values):
    present = [value for value in values if value is not None]
    if not present:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": _median(present), "min": min(present),
            "max": max(present), "n": len(present)}


def _summarize(rows, strata, seeds, scenarios, arms):
    summary = []
    for seed in seeds:
        for scenario in scenarios:
            for arm in arms:
                group = [row for row in rows if row["seed"] == seed
                         and row["scenario"] == scenario and row["arm"] == arm]
                if not group:
                    continue
                counts = {"correct": 0, "wrong": 0, "ambiguous": 0, "unselected": 0}
                for row in group:
                    item = row["metrics"].get("context_end_counts")
                    if item:
                        for key, value in item.items():
                            counts[key] += value
                total = sum(counts.values())
                summary.append({
                    "seed": seed, "scenario": scenario, "arm": arm,
                    "meta": _meta(arm), "runs": len(group),
                    "metrics": {key: _stat([row["metrics"].get(key)
                                            for row in group])
                                for key in SUMMARY_METRICS},
                    "counters": {key: _stat([row["counters"].get(key)
                                             for row in group])
                                 for key in COUNTER_KEYS},
                    "memory": {key: _stat([row["memory"].get(key)
                                           for row in group])
                               for key in MEMORY_KEYS},
                    "context_end_choices": counts,
                    "context_end_total": total,
                })
    paired_rows = []
    by_key = {(row["world"], row["seed"], row["scenario"], row["arm"]): row
              for row in rows}
    for world in sorted({row["world"] for row in rows}):
        for seed in seeds:
            for scenario in scenarios:
                for left, right in PAIRS:
                    a = by_key.get((world, seed, scenario, left))
                    b = by_key.get((world, seed, scenario, right))
                    if a is None or b is None:
                        continue
                    diffs = {}
                    for key in PAIRED_METRICS:
                        x, y = a["metrics"].get(key), b["metrics"].get(key)
                        diffs[key] = None if x is None or y is None else x - y
                    paired_rows.append({
                        "world": world, "seed": seed, "scenario": scenario,
                        "pair": f"{left}_minus_{right}",
                        "stratum": a["stratum"], "metrics": diffs,
                    })
    paired_summary = []
    for seed in seeds:
        for scenario in scenarios:
            for left, right in PAIRS:
                name = f"{left}_minus_{right}"
                group = [row for row in paired_rows if row["seed"] == seed
                         and row["scenario"] == scenario and row["pair"] == name]
                if not group:
                    continue
                def block(subset):
                    return {"n": len(subset),
                            "metrics": {key: _stat([row["metrics"].get(key)
                                                    for row in subset])
                                        for key in PAIRED_METRICS}}
                paired_summary.append({
                    "seed": seed, "scenario": scenario, "pair": name,
                    "all": block(group),
                    "by_stratum": {
                        stratum: block([row for row in group
                                        if row["stratum"] == stratum])
                        for stratum in STRATA},
                })
    return summary, paired_rows, paired_summary


def evaluate(split="val", worlds=10, seeds=(0, 1, 2), scenarios=SCENARIO_NAMES,
             arms=ARMS, checkpoints=CHECKPOINTS, workers=1, commit=UNKNOWN,
             dirty=UNKNOWN, image=UNKNOWN):
    """Run the RET1 benchmark on train/val only; ``test`` is refused."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds = tuple(seeds)
    scenarios = tuple(scenarios)
    arms = tuple(arms)
    checkpoints = _validate_checkpoints(checkpoints)
    if (not isinstance(worlds, int) or worlds < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)
            or not scenarios or any(name not in SCENARIOS for name in scenarios)
            or not arms or any(name not in ARMS for name in arms)
            or not isinstance(workers, int) or workers < 1):
        raise ValueError("invalid worlds, seeds, scenarios, arms, checkpoints or workers")
    started = time.process_time()
    tasks_args = [(split, world, seeds, scenarios, arms, checkpoints)
                  for world in range(worlds)]
    rows, strata = [], []
    if workers > 1 and worlds > 1:
        with ProcessPoolExecutor(max_workers=min(workers, worlds)) as pool:
            results = list(pool.map(_world_rows, tasks_args))
        for world_rows, world_strata in results:
            rows.extend(world_rows)
            strata.extend(world_strata)
    else:
        for args in tasks_args:
            world_rows, world_strata = _world_rows(args)
            rows.extend(world_rows)
            strata.extend(world_strata)
    summary, paired_rows, paired_summary = _summarize(
        rows, strata, seeds, scenarios, arms)
    return {
        "experiment": "ret1", "split": split, "worlds": worlds,
        "seeds": list(seeds), "scenarios": list(scenarios), "arms": list(arms),
        "agents": [arm for arm in arms if _meta(arm)["agent"]],
        "oracle": [arm for arm in arms if _meta(arm)["oracle"]],
        "checkpoints": list(checkpoints), "phase_length": checkpoints[-1],
        "base_pairs": BASE_PAIRS, "probe_pairs": PROBE_PAIRS,
        "tasks_per_world": TASKS, "depth": DEPTH, "target": TARGET,
        "inconclusive": INCONCLUSIVE, "strata": list(STRATA),
        "settings": {
            "stream": "same 32 practice pairs repeated to phase length; no noise",
            "delivered": True, "contextual_arms": ["minimal", "current"],
            "arms": {arm: _meta(arm) for arm in arms},
            "recovery_target": TARGET, "inconclusive_margin": INCONCLUSIVE,
        },
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started,
        "rows": rows, "summary": summary, "strata_rows": strata,
        "paired_rows": paired_rows, "paired_summary": paired_summary,
    }


def render_report(report):
    """Deterministic markdown tables rendered from the RET1 JSON report."""
    def f(value, digits=3):
        return "-" if value is None else f"{value:.{digits}f}"

    def span(stat, digits=3):
        if stat["median"] is None:
            return "-"
        if stat["min"] == stat["max"]:
            return f"{stat['min']:.{digits}f}"
        return f"{stat['min']:.{digits}f}..{stat['max']:.{digits}f}"

    def md(cells):
        return "| " + " | ".join(str(cell) for cell in cells) + " |"

    lines = [
        f"split={report['split']} worlds={report['worlds']} seeds={report['seeds']} "
        f"scenarios={report['scenarios']} arms={report['arms']} "
        f"checkpoints={report['checkpoints']} oracle={report['oracle']} "
        f"commit={report['manifest']['commit']} dirty={report['manifest']['dirty']}",
        "",
        "Arms: " + ", ".join(
            f"{arm} agent={'yes' if report['settings']['arms'][arm]['agent'] else 'no'} "
            f"oracle={'yes' if report['settings']['arms'][arm]['oracle'] else 'no'}"
            for arm in report["arms"]) + ".",
        "",
    ]
    strata = report.get("strata_rows", [])
    if strata:
        counts = {name: sum(1 for row in strata if row["stratum"] == name)
                  for name in STRATA}
        lines += [f"Fresh stratum counts by minimal fresh A task success: {counts}.",
                  md(["world", "seed", "fresh_task", "stratum"]),
                  md(["---"] * 4)]
        for row in strata:
            lines.append(md([row["world"], row["seed"],
                             f(row["fresh_task_success"]), row["stratum"]]))
        lines.append("")
    lines += [
        "Per-seed summary (median and min..max over worlds; shared-host CPU is not citable).",
        md(["seed", "scenario", "arm", "forget_a", "forget_task", "rec_exp",
            "rec_base", "ret_end", "ret_task", "b_interf", "c_interf",
            "relearn_gain", "ctx_correct", "ctx_end", "experiences", "updates",
            "predictions", "replays", "state_bytes", "oracle"]),
        md(["---"] * 20),
    ]
    for entry in report["summary"]:
        m, c = entry["metrics"], entry["counters"]
        total = entry["context_end_total"]
        choices = entry["context_end_choices"]
        ctx_share = (choices["correct"] / total) if total else None
        lines.append(md([
            entry["seed"], entry["scenario"], entry["arm"],
            f"{f(m['forgetting_accuracy']['median'])} ({span(m['forgetting_accuracy'])})",
            f"{f(m['forgetting_task']['median'])} ({span(m['forgetting_task'])})",
            f"{span(m['recovery_experiences'], 0)}",
            f"{span(m['recovery_to_baseline_experiences'], 0)}",
            f"{f(m['return_end_accuracy']['median'])} "
            f"({span(m['return_end_accuracy'])})",
            f"{f(m['return_end_task']['median'])} ({span(m['return_end_task'])})",
            f"{f(m['b_interference_accuracy']['median'])} "
            f"({span(m['b_interference_accuracy'])})",
            f"{f(m['c_interference_accuracy']['median'])} "
            f"({span(m['c_interference_accuracy'])})",
            f"{f(m['relearning_gain_accuracy']['median'])} "
            f"({span(m['relearning_gain_accuracy'])})",
            f(ctx_share), f(m['context_end_correct_share']['median']),
            span(c["experiences"], 0), span(c["updates"], 0),
            span(c["predictions"], 0), span(c["replays"], 0),
            span(c["state_bytes"], 0),
            "yes" if entry["meta"]["oracle"] else "no",
        ]))
    lines += ["", "Context end-choice counts and counters per seed/scenario/arm.",
              md(["seed", "scenario", "arm", "correct", "wrong", "ambiguous",
                  "unselected", "contexts", "causes", "pairs", "log", "updates"]),
              md(["---"] * 12)]
    for entry in report["summary"]:
        mem = entry["memory"]
        choices = entry["context_end_choices"]
        lines.append(md([
            entry["seed"], entry["scenario"], entry["arm"],
            choices["correct"], choices["wrong"], choices["ambiguous"],
            choices["unselected"], span(mem["contexts"], 1), span(mem["causes"], 1),
            span(mem["pairs"], 1), span(mem["log"], 1),
            span(entry["counters"]["updates"], 0)]))
    lines += ["", "Per-seed paired differences by fresh stratum (arm minus baseline; "
              "median (min..max), n worlds; differences < 0.2 inconclusive).",
              md(["seed", "scenario", "pair", "stratum", "n", "forget_a",
                  "rec_exp", "ret_end", "b_interf", "c_interf",
                  "relearn_gain", "final_task"]),
              md(["---"] * 12)]
    for entry in report["paired_summary"]:
        for stratum in ("all",) + STRATA:
            block = entry["all"] if stratum == "all" else entry["by_stratum"][stratum]
            if not block["n"]:
                continue
            m = block["metrics"]
            lines.append(md([
                entry["seed"], entry["scenario"], entry["pair"], stratum,
                block["n"],
                f"{f(m['forgetting_accuracy']['median'])} "
                f"({span(m['forgetting_accuracy'])})",
                span(m["recovery_experiences"], 0),
                f"{f(m['return_end_accuracy']['median'])} "
                f"({span(m['return_end_accuracy'])})",
                f"{f(m['b_interference_accuracy']['median'])} "
                f"({span(m['b_interference_accuracy'])})",
                f"{f(m['c_interference_accuracy']['median'])} "
                f"({span(m['c_interference_accuracy'])})",
                f"{f(m['relearning_gain_accuracy']['median'])} "
                f"({span(m['relearning_gain_accuracy'])})",
                f"{f(m['final_task_success']['median'])} "
                f"({span(m['final_task_success'])})",
            ]))
    lines += ["", "Per world-seed phase checkpoints (experiences: current accuracy/task; "
              "fresh accuracy/task; context choice).",
              md(["world", "seed", "scenario", "arm", "pos", "tag", "curves",
                  "fresh_curves", "choices"]),
              md(["---"] * 9)]
    for row in report["rows"]:
        for phase in row["phases"]:
            curves = ";".join(
                f"{c['experiences']}:{f(c['probe'][phase['tag']], 2)}/"
                f"{f(c['task_success'], 2)}" for c in phase["checkpoints"])
            fresh = ";".join(
                f"{c['experiences']}:{f(c['probe'][phase['tag']], 2)}/"
                f"{f(c['task_success'], 2)}"
                for c in phase["fresh"]["checkpoints"])
            choices = ",".join(str(c["context_choice"])
                               for c in phase["checkpoints"])
            lines.append(md([
                row["world"], row["seed"], row["scenario"], row["arm"],
                phase["position"], phase["tag"], curves, fresh, choices]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.i1_retention",
                                     description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--scenarios", default=",".join(SCENARIO_NAMES))
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--checkpoints", default=",".join(map(str, CHECKPOINTS)))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    parser.add_argument("--markdown", help="optional rendered markdown output")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        scenarios = [part.strip() for part in args.scenarios.split(",") if part.strip()]
        arms = [part.strip() for part in args.arms.split(",") if part.strip()]
        checkpoints = [int(part) for part in args.checkpoints.split(",")
                       if part.strip()]
        report = evaluate(args.split, args.worlds, seeds, scenarios, arms,
                          checkpoints, args.jobs, args.commit, args.dirty,
                          args.image)
    except ValueError as error:
        print(f"lab.i1_retention: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    if args.markdown:
        target = Path(args.markdown)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_report(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
