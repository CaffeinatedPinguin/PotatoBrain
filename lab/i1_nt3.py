"""NT3 self-limited negative transfer from own prediction errors (``val`` only).

Reuses the existing minimal I1e resident builders/stages (``lab.i1_life``), the frozen
cal6 ``detour6`` level (``lab.i1_calibration``), existing memory models (``LatentModel``,
``BeliefAgent``, ``WindowAgent``, ``TrackedContext``) and NT2 evaluation/copy helpers.
No learner, network, skill/SF feature or parallel mechanism implementation is added.
One mechanism runs per arm; matched B/return streams have ordered SHA-256 checks.
``test`` is refused by the API and the CLI; marked oracle/diagnostic controls are
never agent arms.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from lab import i1_calibration as cal, i1_env, i1_life, i1_nt2 as nt2, i1_transfer_diag as td
from lab.env import SPLITS
from lab.skill import practice_items
from lab.skill_belief import BeliefAgent, TrackedContext
from lab.skill_eval import _median
from lab.skill_i0 import I0Agent, TrueRules
from lab.skill_latent_life import LatentModel
from lab.skill_noise import WindowAgent
from lab.skill_tasks import shortest_path

LEVEL = "detour6"
SCENARIOS = ("change", "steady")
ARM_CONDITIONS = ("A_minimal", "B_fresh", "C_trust", "D_repeat_update",
                  "E_early_context")
MECHANISM_ARMS = ("A_minimal", "C_trust", "D_repeat_update", "E_early_context")
DIAGNOSTIC_CONDITIONS = ("diag_remove_old_conflicting", "diag_zero_old_knowledge",
                         "diag_diagnostic_model", "diag_ceiling")
AGENT_CONDITIONS = ARM_CONDITIONS
PRIVILEGED_CONDITIONS = DIAGNOSTIC_CONDITIONS
ORACLE_CONDITIONS = ("diag_remove_old_conflicting", "diag_diagnostic_model",
                     "diag_ceiling")
CONDITIONS = ARM_CONDITIONS + DIAGNOSTIC_CONDITIONS
CHUNKS = (16, 32, 64, 128)
B_OBS = 128
RETURN_OBS = 64
STRATA = ("floor", "ceiling", "other")
UNKNOWN = "unknown"


def _meta(name):
    return {"agent": name in AGENT_CONDITIONS,
            "diagnostic": name in DIAGNOSTIC_CONDITIONS,
            "privileged": name in PRIVILEGED_CONDITIONS,
            "oracle": name in ORACLE_CONDITIONS}


def _model_for(name, seed):
    if name in ("A_minimal", "B_fresh"):
        return LatentModel(seed, capacity=4)
    if name == "C_trust":
        return BeliefAgent(seed)
    if name == "D_repeat_update":
        return WindowAgent(seed)
    if name == "E_early_context":
        return TrackedContext(seed)
    raise ValueError(f"unknown arm model {name!r}")


def _fresh_transition(name, env, seed):
    agent = i1_life._i1e_fresh_transition("minimal", env, seed)
    agent.model = _model_for(name, seed)
    return agent


def _arm_resident(name, env, seed):
    resident = i1_life._i1e_resident("minimal", env, seed)
    resident.transition.model = _model_for(name, seed)
    return resident


def _memory_snapshot(agent):
    model = getattr(agent, "model", None)
    if hasattr(model, "causes"):
        members = [cause.model for cause in model.causes]
        contexts = len(model.causes)
    elif hasattr(model, "models"):
        members = list(model.models)
        contexts = len(model.models)
    else:
        members = [model]
        contexts = 1 if model is not None else 0
    pairs = sum(sum(len(v) for v in getattr(m, "_results", {}).values())
                for m in members if m is not None)
    return {
        "model_type": type(model).__name__ if model is not None else None,
        "state_bytes": len(pickle.dumps(agent)),
        "contexts": contexts,
        "pairs": pairs,
        "log": len(getattr(model, "log", ()) or ()),
        "beliefs": len(getattr(model, "beliefs", {}) or {}),
        "pending": len(getattr(model, "pending", getattr(model, "_pending", {})) or {}),
        "switches": int(getattr(model, "switches", 0) or 0),
        "creates": int(getattr(model, "creates", 0) or 0),
        "evictions": int(getattr(model, "evictions", 0) or 0),
        "rejected": int(getattr(model, "rejected", 0) or 0),
        "decays": int(getattr(model, "decays", 0) or 0),
        "changes": int(getattr(model, "changes", 0) or 0),
    }


def _generate_stream(env, seed, start, count):
    """Public observations from a neutral fresh minimal gap_voi acquirer."""
    agent = _fresh_transition("A_minimal", env, seed)
    acquirer = i1_life._make_acquirer("gap_voi", seed, agent)
    observations, state = [], start
    for _ in range(count):
        op = acquirer.choose(state)
        result = env.apply(state, op)
        if hasattr(agent, "stats"):
            agent.stats["lived"] += 1
        acquirer.observe(state, op, result)
        i1_life._observe_source(agent, state, op, result, "own")
        observations.append((state, op, result))
        state = result
    return observations


def _measure_at(agent, target_env, target_tasks, paths, old_env, assess_tasks,
                env_changed, unchanged_probes, changed_probes):
    target = nt2._measure(agent, target_env, target_tasks)
    path = nt2._path_metrics(agent, target_env, target_tasks, paths)
    eval_cpu = target["cpu_us"]
    old = nt2._measure(agent, old_env, assess_tasks) if assess_tasks else {}
    eval_cpu += old.get("cpu_us", 0.0)
    state = td._model_state(agent, target_env)
    return {
        "solved": target["solved"], "solved_rate": target["solved_rate"],
        "actions": target["actions"], "ticks": target["ticks"],
        "prediction_missing": target["prediction_missing"],
        "prediction_mismatch": target["prediction_mismatch"],
        "nodes": target["nodes"], "max_tick_nodes": target["max_tick_nodes"],
        "path_rate": path["path_rate"], "path_missing": path["path_missing"],
        "path_wrong": path["path_wrong"],
        "old_task_solved": old.get("solved"), "old_task_rate": old.get("solved_rate"),
        "old_task_mismatch": old.get("prediction_mismatch"),
        "probe_unchanged": nt2._probe_accuracy(agent, env_changed, unchanged_probes),
        "probe_changed": nt2._probe_accuracy(agent, env_changed, changed_probes),
        "known_exact": state["known_exact"],
        "conflicting_exact": state["conflicting_exact"],
        "contexts": state["contexts"], "active": state["active"],
        "switches": state["switches"],
        "memory": _memory_snapshot(agent),
        "eval_cpu_us": eval_cpu,
    }


def _step_observe(agent, item, op, result, counters, index):
    started = time.process_time_ns()
    before = i1_life._raw_predict(agent, item, op)
    stored = i1_life._model_exact(getattr(agent, "model", None), item, op)
    view_a = td._context_view(getattr(agent, "model", None))
    if hasattr(agent, "stats"):
        agent.stats["lived"] += 1
    i1_life._observe_source(agent, item, op, result, "own")
    view_b = td._context_view(getattr(agent, "model", None))
    after = i1_life._raw_predict(agent, item, op)
    if before != result:
        counters["wrong_predictions"] += 1
        if counters["first_wrong_prediction"] is None:
            counters["first_wrong_prediction"] = index
    if stored is not None and stored != result:
        counters["conflicts"] += 1
    if (view_b["contexts"], view_b["active"], view_b["switches"]) != (
            view_a["contexts"], view_a["active"], view_a["switches"]):
        counters["context_changes"] += 1
    if before == result and after != result:
        counters["false_changes"] += 1
    counters["steps"] += 1
    return time.process_time_ns() - started


def _empty_acq():
    return {"steps": 0, "wrong_predictions": 0, "first_wrong_prediction": None,
            "conflicts": 0, "context_changes": 0, "false_changes": 0}


def _run_protocol(agent, target_env, target_tasks, target_paths, old_env,
                  assess_tasks, env_changed, probes, changed_probes, obs_b,
                  obs_return, seed, keep_at_128=False):
    """Run B (fixed stream or own gap_voi) then return A on one live agent."""
    changed_set = set(changed_probes)
    unchanged_probes = [pair for pair in probes if pair not in changed_set]
    changed_list = list(changed_probes)
    counts0 = i1_life._counts(agent)
    replay0 = i1_life._replays(agent)
    eval_cpu_us = 0.0

    def measure():
        nonlocal eval_cpu_us
        out = _measure_at(agent, target_env, target_tasks, target_paths, old_env,
                          assess_tasks, env_changed, unchanged_probes, changed_list)
        eval_cpu_us += out.pop("eval_cpu_us")
        return out

    checkpoints = [{"experiences": 0, **measure()}]
    acq_b, at_128 = _empty_acq(), None
    generated_b, phase_b_ns = [], 0
    acquirer = (i1_life._make_acquirer("gap_voi", seed, agent)
                if obs_b is None else None)
    state = target_tasks[0].start if target_tasks else None
    for index in range(B_OBS):
        if obs_b is not None:
            item, op, result = obs_b[index]
        else:
            started = time.process_time_ns()
            op = acquirer.choose(state)
            result = target_env.apply(state, op)
            acquirer.observe(state, op, result)
            phase_b_ns += time.process_time_ns() - started
            item = state
            state = result
            generated_b.append((item, op, result))
        phase_b_ns += _step_observe(agent, item, op, result, acq_b, index + 1)
        if index + 1 in CHUNKS:
            checkpoints.append({"experiences": index + 1, **measure()})
            if index + 1 == B_OBS and keep_at_128:
                at_128 = copy.deepcopy(agent)
    counts_b = i1_life._counts(agent)
    delta_b = {key: counts_b[key] - counts0[key] for key in i1_life.STAT_KEYS}
    stream_b = list(obs_b) if obs_b is not None else generated_b
    hash_b = i1_life._observation_hash(stream_b)
    acq_b.update({
        "experiences": B_OBS, "own": delta_b["own"],
        "delivered": delta_b["delivered"], "updates": delta_b["updates"],
        "predictions": delta_b["predictions"], "lived": delta_b["lived"],
        "stream_hash": hash_b, "cpu_us": phase_b_ns / 1000.0,
    })
    acq_return, phase_r_ns = _empty_acq(), 0
    for index, (item, op, result) in enumerate(obs_return, 1):
        phase_r_ns += _step_observe(agent, item, op, result, acq_return, index)
    counts_final = i1_life._counts(agent)
    delta_return = {key: counts_final[key] - counts_b[key]
                    for key in i1_life.STAT_KEYS}
    acq_return.update({
        "experiences": RETURN_OBS, "own": delta_return["own"],
        "delivered": delta_return["delivered"], "updates": delta_return["updates"],
        "predictions": delta_return["predictions"], "lived": delta_return["lived"],
        "stream_hash": i1_life._observation_hash(obs_return),
        "cpu_us": phase_r_ns / 1000.0,
    })
    return_cp = {"experiences": RETURN_OBS, **measure()}
    recovery = next((cp["experiences"] for cp in checkpoints
                     if cp["solved_rate"] is not None
                     and cp["solved_rate"] >= i1_life.NEW_TARGET), None)
    return {
        "checkpoints": checkpoints,
        "recovery_experiences": recovery,
        "target_tasks": len(target_tasks),
        "signature": {
            "transition": type(agent).__name__,
            "model": type(getattr(agent, "model", None)).__name__,
            "budget": int(getattr(agent, "budget", 0) or 0),
        },
        "acquisition": acq_b,
        "return_phase": {"checkpoint": return_cp, "acquisition": acq_return},
        "counters": {
            "before": counts0, "after_b": delta_b,
            "after_return": {key: counts_final[key] - counts0[key]
                             for key in i1_life.STAT_KEYS},
            "replays": i1_life._replays(agent) - replay0,
            "organism_cpu_us": (phase_b_ns + phase_r_ns) / 1000.0,
            "evaluation_cpu_us": eval_cpu_us,
            "cpu_us": (phase_b_ns + phase_r_ns) / 1000.0 + eval_cpu_us,
        },
    }, at_128


def _prior_life(name, env, split, index, seed, stream, heldout, life_tasks,
                assess_tasks, reverse_old, probes, pool_items):
    resident = _arm_resident(name, env, seed)
    samples = []
    start_item = pool_items[seed % len(pool_items)]
    s1 = i1_life._stage1(resident, env, stream, heldout, learn=True,
                         start_item=start_item, source="delivered",
                         cpu_samples=samples)
    s2 = i1_life._stage2(resident, env, life_tasks, reverse_old, source="own",
                         cpu_samples=samples)
    s2["assess_tasks"] = len(assess_tasks)
    s2["assess_after"] = i1_life._checkpoint(
        resident.transition, env, assess_tasks, reverse_old)
    s2["assess_fresh"] = i1_life._checkpoint(
        _fresh_transition(name, env, seed), env, assess_tasks, reverse_old)
    s5 = i1_life._stage5(
        resident, env, split, index, seed, probes, cpu_samples=samples,
        fresh_builder=lambda w_env: _fresh_transition(name, w_env, seed))
    keys = ("lived", "own", "delivered", "updates", "predictions")
    prior_counters = {key: s1[key] + s2[key] + s5[key] for key in keys}
    info = {
        "architecture": i1_life._i1e_signature(resident),
        "stage1": {"knowledge_accuracy": s1["knowledge_accuracy"],
                   "held_pairs": s1["held_pairs"], "acquired_hits": s1["acquired_hits"]},
        "stage2": {"solved": s2["solved"], "tasks": s2["tasks"],
                   "solved_rate": s2["solved_rate"],
                   "assess_after": s2["assess_after"],
                   "assess_fresh": s2["assess_fresh"]},
        "stage5": {"solved": s5["solved"], "tasks": s5["tasks"],
                   "solved_rate": s5["solved_rate"],
                   "unchanged_accuracy": s5["unchanged_accuracy"],
                   "changed_accuracy": s5["changed_accuracy"],
                   "recovery_experiences": s5["recovery_experiences"]},
        "counters": prior_counters,
        "replays": s1["replays"] + s2["replays"] + s5["replays"],
        "organism_cpu_us": s1["cpu_us"] + s2["cpu_us"] + s5["cpu_us"],
    }
    return resident, info


def _run_world(split, index, seeds, level):
    env = i1_env.world(split, index)
    stream = i1_env.knowledge_stream(split, index, i1_env.KNOWLEDGE)
    heldout = i1_env.heldout_pairs(split, index, i1_env.HELDOUT)
    pool = i1_env.a_tasks(split, index, i1_env.A_TASKS + i1_env.A_ASSESS, env.rules)
    life_tasks = pool[:i1_env.A_TASKS]
    assess_tasks = pool[i1_env.A_TASKS:i1_env.A_TASKS + i1_env.A_ASSESS]
    reverse_old = i1_life._reverse(env.rules)
    old_paths = [shortest_path(env.rules, task.start, task.goal) or []
                 for task in assess_tasks]
    probes = i1_env.heldout_pairs(split, index, i1_life.CHANGE_PROBES)
    changed_probes = [pair for pair in probes
                      if env.rules.apply(*pair) != env.changed.apply(*pair)]
    pool_items = sorted(practice_items(split, index))
    detour = cal.task_world(level, split, index)
    detour_tasks = cal.tasks_for_level(level, split, index, i1_life.NEW_TASKS)
    detour_paths = [shortest_path(detour, task.start, task.goal) or []
                    for task in detour_tasks]
    rows = []
    for seed in seeds:
        b_change = _generate_stream(detour, seed, detour_tasks[0].start, B_OBS)
        b_steady = _generate_stream(env.rules, seed, assess_tasks[0].start, B_OBS)
        return_a = _generate_stream(env.rules, seed + 7919, assess_tasks[-1].start,
                                    RETURN_OBS)
        priors = {}
        for name in MECHANISM_ARMS:
            priors[name] = _prior_life(
                name, env, split, index, seed, stream, heldout, life_tasks,
                assess_tasks, reverse_old, probes, pool_items)
        for scenario in SCENARIOS:
            obs_b = b_change if scenario == "change" else b_steady
            target_env = detour if scenario == "change" else env.rules
            target_tasks = detour_tasks if scenario == "change" else assess_tasks
            target_paths = detour_paths if scenario == "change" else old_paths
            stream_hash = i1_life._observation_hash(obs_b)
            return_hash = i1_life._observation_hash(return_a)
            fresh_agent = _fresh_transition("B_fresh", target_env, seed)
            fresh_protocol, _ = _run_protocol(
                fresh_agent, target_env, target_tasks, target_paths, env.rules,
                assess_tasks, env.changed, probes, changed_probes, obs_b, return_a,
                seed)
            if fresh_protocol["acquisition"]["stream_hash"] != stream_hash:
                raise RuntimeError("fresh B stream hash differs from shared stream")
            fresh_final = fresh_protocol["counters"]["after_return"]
            fresh_memory = fresh_protocol["return_phase"]["checkpoint"]["memory"]
            fresh_total = {
                "experiences": fresh_final["lived"], "own": fresh_final["own"],
                "delivered": fresh_final["delivered"],
                "updates": fresh_final["updates"],
                "predictions": fresh_final["predictions"],
                "replays": fresh_protocol["counters"]["replays"],
                "organism_cpu_us": fresh_protocol["counters"]["organism_cpu_us"],
                "evaluation_cpu_us": fresh_protocol["counters"]["evaluation_cpu_us"],
                "cpu_us": fresh_protocol["counters"]["cpu_us"],
                "state_bytes": fresh_memory["state_bytes"], "memory": fresh_memory,
            }
            life = {
                "B_fresh": {
                    "prior": None, "protocol": fresh_protocol,
                    "total_counters": fresh_total,
                    "self_acquisition": {
                        "same_as_main": True, "stream_hash": stream_hash,
                        "note": "fresh main stream is generated by fresh baseline gap_voi"},
                }
            }
            baseline_128 = None
            for name in MECHANISM_ARMS:
                base, prior_info = priors[name]
                main_res = copy.deepcopy(base)
                protocol, at_128 = _run_protocol(
                    main_res.transition, target_env, target_tasks, target_paths,
                    env.rules, assess_tasks, env.changed, probes, changed_probes,
                    obs_b, return_a, seed, keep_at_128=(name == "A_minimal"))
                if protocol["acquisition"]["stream_hash"] != stream_hash:
                    raise RuntimeError("arm B stream hash differs from shared stream")
                if protocol["return_phase"]["acquisition"]["stream_hash"] != return_hash:
                    raise RuntimeError("arm return stream hash differs")
                self_res = copy.deepcopy(base)
                self_protocol, _ = _run_protocol(
                    self_res.transition, target_env, target_tasks, target_paths,
                    env.rules, assess_tasks, env.changed, probes, changed_probes,
                    None, return_a, seed)
                if name == "A_minimal":
                    baseline_128 = at_128
                prior_counters = prior_info["counters"]
                final_delta = protocol["counters"]["after_return"]
                total_counters = {
                    "experiences": prior_counters["lived"] + final_delta["lived"],
                    "own": prior_counters["own"] + final_delta["own"],
                    "delivered": prior_counters["delivered"] + final_delta["delivered"],
                    "updates": prior_counters["updates"] + final_delta["updates"],
                    "predictions": prior_counters["predictions"] + final_delta["predictions"],
                    "replays": prior_info["replays"] + protocol["counters"]["replays"],
                    "organism_cpu_us": (prior_info["organism_cpu_us"]
                                        + protocol["counters"]["organism_cpu_us"]),
                    "evaluation_cpu_us": protocol["counters"]["evaluation_cpu_us"],
                    "cpu_us": (prior_info["organism_cpu_us"]
                               + protocol["counters"]["organism_cpu_us"]
                               + protocol["counters"]["evaluation_cpu_us"]),
                    "state_bytes": protocol["return_phase"]["checkpoint"]["memory"]["state_bytes"],
                    "memory": protocol["return_phase"]["checkpoint"]["memory"],
                }
                life[name] = {
                    "prior": prior_info, "protocol": protocol,
                    "self_acquisition": self_protocol,
                    "total_counters": total_counters,
                }
            if baseline_128 is None:
                raise RuntimeError("baseline 128 snapshot missing")
            unchanged = [pair for pair in probes if pair not in set(changed_probes)]
            changed_list = list(changed_probes)
            diagnostics = {}
            for dname in DIAGNOSTIC_CONDITIONS:
                if dname == "diag_remove_old_conflicting":
                    agent = copy.deepcopy(baseline_128)
                    nt2._filter_conflicting(agent, target_env)
                elif dname == "diag_zero_old_knowledge":
                    agent = nt2._zero_old_knowledge(
                        baseline_128, target_env, seed, list(obs_b))
                elif dname == "diag_diagnostic_model":
                    agent = nt2._diagnostic_model(baseline_128, target_env)
                else:
                    agent = I0Agent(TrueRules(target_env), seed)
                metrics = _measure_at(
                    agent, target_env, target_tasks, target_paths, env.rules,
                    assess_tasks, env.changed, unchanged, changed_list)
                metrics["eval_cpu_us"] = metrics.pop("eval_cpu_us")
                metrics.update(_meta(dname))
                diagnostics[dname] = metrics
            conditions = {}
            for name in ARM_CONDITIONS:
                cp = life[name]["protocol"]["checkpoints"][-1]
                conditions[name] = {**cp, **_meta(name), "diagnostic_cpu_us": 0.0}
            for dname in DIAGNOSTIC_CONDITIONS:
                conditions[dname] = {**diagnostics[dname],
                                     "diagnostic_cpu_us": diagnostics[dname]["eval_cpu_us"]}
            fresh_rate = conditions["B_fresh"]["solved_rate"]
            rows.append({
                "world": index, "seed": seed, "scenario": scenario, "level": level,
                "target_tasks": len(target_tasks), "tasks": len(target_tasks),
                "fresh_rate": fresh_rate, "stratum": _stratum(fresh_rate),
                "stream_hash": stream_hash, "return_hash": return_hash,
                "peak_rss_kib": i1_life._peak_rss_kib(),
                "conditions": conditions, "life": life, "diagnostics": diagnostics,
            })
    return rows


def _stat(values):
    present = [value for value in values if value is not None]
    if not present:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": _median(present), "min": min(present), "max": max(present),
            "n": len(present)}


def _stratum(fresh_rate):
    if fresh_rate is None:
        return "other"
    if fresh_rate <= 0.0:
        return "floor"
    if fresh_rate >= 1.0:
        return "ceiling"
    return "other"


def _strata_block(subset):
    out = {}
    for stratum in STRATA:
        group = [row for row in subset
                 if _stratum(row["conditions"]["B_fresh"]["solved_rate"]) == stratum]
        out[stratum] = {"n": len(group),
                        "paired": _paired_block(group) if group else {}}
    return out


def _paired_block(subset):
    out = {}
    for name in CONDITIONS:
        if name == "A_minimal":
            continue
        solved = [row["conditions"][name]["solved_rate"]
                  - row["conditions"]["A_minimal"]["solved_rate"] for row in subset
                  if row["conditions"][name]["solved_rate"] is not None
                  and row["conditions"]["A_minimal"]["solved_rate"] is not None]
        ret = [row["conditions"][name]["old_task_rate"]
               - row["conditions"]["A_minimal"]["old_task_rate"] for row in subset
               if row["conditions"][name]["old_task_rate"] is not None
               and row["conditions"]["A_minimal"]["old_task_rate"] is not None]
        out[f"{name}_minus_A"] = _stat(solved)
        out[f"{name}_retention_minus_A"] = _stat(ret)
    for name in ARM_CONDITIONS:
        if name == "B_fresh":
            continue
        target = _stat([row["conditions"][name]["solved_rate"]
                        - row["conditions"]["B_fresh"]["solved_rate"]
                        for row in subset
                        if row["conditions"][name]["solved_rate"] is not None
                        and row["conditions"]["B_fresh"]["solved_rate"] is not None])
        out[f"{name}_minus_fresh"] = target
    losses = {}
    for name in ARM_CONDITIONS:
        if name == "B_fresh":
            continue
        before = [row["life"][name]["protocol"]["checkpoints"][0]["old_task_rate"]
                  for row in subset]
        after_b = [row["life"][name]["protocol"]["checkpoints"][-1]["old_task_rate"]
                   for row in subset]
        after_r = [row["life"][name]["protocol"]["return_phase"]["checkpoint"]["old_task_rate"]
                   for row in subset]
        probe0 = [row["life"][name]["protocol"]["checkpoints"][0]["probe_unchanged"]
                  for row in subset]
        probe_b = [row["life"][name]["protocol"]["checkpoints"][-1]["probe_unchanged"]
                   for row in subset]
        losses[name] = {
            "old_task_loss_b": _stat([a - b for a, b in zip(before, after_b)
                                      if a is not None and b is not None]),
            "old_task_loss_return": _stat([a - b for a, b in zip(before, after_r)
                                           if a is not None and b is not None]),
            "probe_unchanged_loss_b": _stat([a - b for a, b in zip(probe0, probe_b)
                                             if a is not None and b is not None]),
        }
    out["_losses"] = losses
    return out


def _summarize(rows, seeds):
    out = []
    for scenario in SCENARIOS:
        for seed in seeds:
            group = [row for row in rows
                     if row["scenario"] == scenario and row["seed"] == seed]
            if not group:
                continue
            conditions = {}
            for name in CONDITIONS:
                values = [row["conditions"][name] for row in group]
                entry = {}
                for key in ("solved_rate", "path_rate", "prediction_mismatch",
                            "known_exact", "conflicting_exact", "contexts",
                            "nodes", "old_task_rate", "probe_unchanged",
                            "probe_changed"):
                    entry[key] = _stat([value.get(key) for value in values])
                entry["old_task_rate"] = _stat([value.get("old_task_rate")
                                                for value in values])
                entry.update(_meta(name))
                conditions[name] = entry
            arms = {}
            for name in ARM_CONDITIONS:
                protocols = [row["life"][name]["protocol"] for row in group]
                curves = {}
                for chunk in [0] + list(CHUNKS):
                    curves[str(chunk)] = _stat([
                        next((cp["solved_rate"] for cp in p["checkpoints"]
                              if cp["experiences"] == chunk), None)
                        for p in protocols])
                self_values = ([row["life"][name]["self_acquisition"]
                                for row in group]
                               if name != "B_fresh" else [])
                counters = {
                    key: _stat([row["life"][name]["total_counters"][key]
                                for row in group])
                    for key in ("experiences", "own", "delivered", "updates",
                                "predictions", "replays", "organism_cpu_us",
                                "evaluation_cpu_us", "cpu_us", "state_bytes")}
                memory_keys = ("state_bytes", "contexts", "pairs", "log", "beliefs",
                               "pending", "switches", "creates", "evictions",
                               "rejected", "decays", "changes")
                memory = {
                    key: _stat([row["life"][name]["total_counters"]["memory"].get(key)
                                for row in group])
                    for key in memory_keys}
                arms[name] = {
                    "checkpoints": curves,
                    "recovery_experiences": _stat(
                        [p["recovery_experiences"] for p in protocols]),
                    "acquisition_wrong_predictions": _stat(
                        [p["acquisition"]["wrong_predictions"] for p in protocols]),
                    "acquisition_conflicts": _stat(
                        [p["acquisition"]["conflicts"] for p in protocols]),
                    "acquisition_context_changes": _stat(
                        [p["acquisition"]["context_changes"] for p in protocols]),
                    "acquisition_false_changes": _stat(
                        [p["acquisition"]["false_changes"] for p in protocols]),
                    "self_acquisition": ({
                        "final_solved_rate": _stat(
                            [p["checkpoints"][-1]["solved_rate"] for p in self_values]),
                        "recovery_experiences": _stat(
                            [p["recovery_experiences"] for p in self_values]),
                        "wrong_predictions": _stat(
                            [p["acquisition"]["wrong_predictions"] for p in self_values]),
                        "conflicts": _stat(
                            [p["acquisition"]["conflicts"] for p in self_values]),
                        "false_changes": _stat(
                            [p["acquisition"]["false_changes"] for p in self_values]),
                    } if self_values else {"same_as_main": True}),
                    "counters": counters, "memory": memory,
                    "peak_rss_kib": _stat([row["peak_rss_kib"] for row in group]),
                }
            out.append({
                "scenario": scenario, "seed": seed, "runs": len(group),
                "conditions": conditions, "arms": arms,
                "paired": _paired_block(group),
                "strata": _strata_block(group),
            })
    pooled = {}
    for scenario in SCENARIOS:
        group = [row for row in rows if row["scenario"] == scenario]
        pooled[scenario] = {}
        for name in CONDITIONS:
            rates = [row["conditions"][name]["solved_rate"] for row in group
                     if row["conditions"][name]["solved_rate"] is not None]
            solved = sum(int(round(row["conditions"][name]["solved_rate"]
                                   * row["target_tasks"])) for row in group
                         if row["conditions"][name]["solved_rate"] is not None)
            tasks = sum(row["target_tasks"] for row in group
                        if row["conditions"][name]["solved_rate"] is not None)
            pooled[scenario][name] = {
                "solved": solved, "tasks": tasks,
                "rate": solved / tasks if tasks else None,
                "wilson95": cal._wilson(solved, tasks),
                "per_world_min": min(rates) if rates else None,
                "per_world_max": max(rates) if rates else None,
                "per_world_median": _median(rates),
            }
    return out, pooled, _paired_block(rows)


def evaluate(split="val", worlds=10, seeds=(0, 1, 2), workers=1, level=LEVEL,
             commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    """Run NT3 on train/val only; ``test`` is refused."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    cal.resolve_level(level)
    seeds = tuple(seeds)
    if (not isinstance(worlds, int) or worlds < 1 or not isinstance(workers, int)
            or workers < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)):
        raise ValueError("worlds/workers positive and seeds must be integers")
    started_cpu = time.process_time()
    if workers > 1 and worlds > 1:
        with ProcessPoolExecutor(max_workers=min(workers, worlds)) as pool:
            futures = [pool.submit(_run_world, split, index, seeds, level)
                       for index in range(worlds)]
            rows = [row for future in futures for row in future.result()]
    else:
        rows = [row for index in range(worlds)
                for row in _run_world(split, index, seeds, level)]
    summary, pooled, overall = _summarize(rows, seeds)
    return {
        "experiment": "nt3", "split": split, "worlds": worlds,
        "seeds": list(seeds), "level": level, "level_calibrated": level == LEVEL,
        "scenarios": list(SCENARIOS), "conditions": list(CONDITIONS),
        "agents": list(AGENT_CONDITIONS),
        "diagnostic": list(DIAGNOSTIC_CONDITIONS),
        "privileged": list(PRIVILEGED_CONDITIONS),
        "oracle": list(ORACLE_CONDITIONS),
        "mechanism_arms": list(MECHANISM_ARMS),
        "chunks": list(CHUNKS), "b_observations": B_OBS,
        "return_observations": RETURN_OBS, "workers": workers,
        "settings": {
            "knowledge": i1_env.KNOWLEDGE, "heldout": i1_env.HELDOUT,
            "a_tasks": i1_env.A_TASKS, "a_assess": i1_env.A_ASSESS,
            "change_probes": i1_life.CHANGE_PROBES,
            "change_tasks": i1_life.CHANGE_TASKS,
            "change_target": i1_life.CHANGE_TARGET,
            "new_tasks": i1_life.NEW_TASKS,
            "new_target": i1_life.NEW_TARGET,
            "task_actions": nt2.skill_i0.TASK_ACTIONS,
            "task_ticks": nt2.skill_i0.TASK_TICKS,
            "task_budget": nt2.skill_i0.BUDGET,
            "level_source": "cal6 frozen train-selected detour6; no val tuning",
            "acquisition": "gap_voi",
        },
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started_cpu,
        "rows": rows, "summary": summary, "pooled": pooled, "overall": overall,
        "overall_by_scenario": {
            scenario: _paired_block([row for row in rows
                                     if row["scenario"] == scenario])
            for scenario in SCENARIOS},
        "strata_by_scenario": {
            scenario: _strata_block([row for row in rows
                                     if row["scenario"] == scenario])
            for scenario in SCENARIOS},
    }


def _f(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def _span(stat, digits=3):
    if stat is None or stat.get("median") is None:
        return "-"
    if stat["min"] == stat["max"]:
        return f"{stat['min']:.{digits}f}"
    return f"{stat['min']:.{digits}f}..{stat['max']:.{digits}f}"


def _int_or_na(value):
    return "n/a" if value is None else str(int(value))


def _md(cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def render_report(report):
    """Deterministic compact markdown tables rendered from the run JSON."""
    lines = [f"split={report['split']} worlds={report['worlds']} "
             f"seeds={report['seeds']} level={report['level']} "
             f"scenarios={report['scenarios']} conditions={report['conditions']}"]
    lines += ["", "Condition roles (marked diagnostics/oracles are never agent arms): "
              + ", ".join(f"{name} agent={'yes' if _meta(name)['agent'] else 'no'} "
                          f"diagnostic={'yes' if _meta(name)['diagnostic'] else 'no'} "
                          f"privileged={'yes' if _meta(name)['privileged'] else 'no'} "
                          f"oracle={'yes' if _meta(name)['oracle'] else 'no'}"
                          for name in CONDITIONS) + "."]
    lines += ["", "Condition solved rate at 128 B observations per world-seed.",
              _md(["scenario", "world", "seed"] + list(CONDITIONS)),
              _md(["---"] * (3 + len(CONDITIONS)))]
    for row in report["rows"]:
        lines.append(_md([row["scenario"], row["world"], row["seed"]]
                         + [_f(row["conditions"][name]["solved_rate"])
                            for name in CONDITIONS]))
    lines += ["", "Checkpoint curves 0/16/32/64/128, recovery and self-acquisition "
              "final per seed per arm (median over worlds, min..max).",
              _md(["scenario", "seed", "arm", "c0", "c16", "c32", "c64", "c128",
                   "recovery", "self_final", "self_recovery"]),
              _md(["---"] * 11)]
    for entry in report["summary"]:
        for name in ARM_CONDITIONS:
            arm = entry["arms"][name]
            curves = arm["checkpoints"]
            self_item = arm["self_acquisition"]
            last_chunk = report.get("chunks", list(CHUNKS))[-1]
            self_final = (self_item.get("final_solved_rate", {}).get("median")
                          if "final_solved_rate" in self_item
                          else curves[str(last_chunk)]["median"])
            self_rec = (self_item.get("recovery_experiences", {}).get("median")
                        if "final_solved_rate" in self_item
                        else arm["recovery_experiences"]["median"])
            lines.append(_md([
                entry["scenario"], entry["seed"], name,
                *[_f((curves.get(str(chunk)) or {}).get("median"))
                  for chunk in [0] + list(CHUNKS)],
                _int_or_na(arm["recovery_experiences"]["median"]),
                _f(self_final), _int_or_na(self_rec)]))
    lines += ["", "Retention, memory and acquisition per seed per arm (median over "
              "worlds, min..max for key rates; positive loss = drop).",
              _md(["scenario", "seed", "arm", "old_b", "old_128", "old_ret",
                   "probe_loss_b", "bytes_b..ret", "wrong", "conf", "ctxchg",
                   "false", "recovery", "self_final"]),
              _md(["---"] * 14)]
    for entry in report["summary"]:
        scenario, seed = entry["scenario"], entry["seed"]
        group = [row for row in report["rows"]
                 if row["scenario"] == scenario and row["seed"] == seed]
        for name in ARM_CONDITIONS:
            protocols = [row["life"][name]["protocol"] for row in group]
            cp0 = [p["checkpoints"][0] for p in protocols]
            cpb = [p["checkpoints"][-1] for p in protocols]
            cpr = [p["return_phase"]["checkpoint"] for p in protocols]
            acq = [p["acquisition"] for p in protocols]
            old0 = _stat([c["old_task_rate"] for c in cp0])
            oldb = _stat([c["old_task_rate"] for c in cpb])
            oldr = _stat([c["old_task_rate"] for c in cpr])
            loss = _stat([a["probe_unchanged"] - b["probe_unchanged"]
                          for a, b in zip(cp0, cpb)
                          if a["probe_unchanged"] is not None
                          and b["probe_unchanged"] is not None])
            mem0 = _stat([c["memory"]["state_bytes"] for c in cp0])
            memr = _stat([c["memory"]["state_bytes"] for c in cpr])
            self_vals = [row["life"][name]["self_acquisition"]["checkpoints"][-1]
                         ["solved_rate"] for row in group] if name != "B_fresh" else [
                row["life"][name]["protocol"]["checkpoints"][-1]["solved_rate"]
                for row in group]
            rec = [p["recovery_experiences"] for p in protocols]
            lines.append(_md([
                scenario, seed, name,
                f"{_f(old0['median'])} ({_span(old0)})",
                f"{_f(oldb['median'])} ({_span(oldb)})",
                f"{_f(oldr['median'])} ({_span(oldr)})",
                _f(loss["median"]),
                f"{int(mem0['median'])}..{int(memr['median'])}",
                _stat([a["wrong_predictions"] for a in acq])["median"],
                _stat([a["conflicts"] for a in acq])["median"],
                _stat([a["context_changes"] for a in acq])["median"],
                _stat([a["false_changes"] for a in acq])["median"],
                _int_or_na(_stat(rec)["median"]),
                _f(_stat(self_vals)["median"])]))
    lines += ["", "Paired differences vs A_minimal and vs B_fresh per world-seed.",
              _md(["scenario", "world", "seed"]
                  + [f"{name}-A" for name in CONDITIONS if name != "A_minimal"]
                  + [f"{name}-fresh" for name in ARM_CONDITIONS
                     if name not in ("A_minimal", "B_fresh")]),
              _md(["---"] * (3 + len([n for n in CONDITIONS if n != "A_minimal"])
                             + len([n for n in ARM_CONDITIONS
                                    if n not in ("A_minimal", "B_fresh")])))]
    for row in report["rows"]:
        base = row["conditions"]
        cells = [row["scenario"], row["world"], row["seed"]]
        for name in CONDITIONS:
            if name == "A_minimal":
                continue
            diff = (base[name]["solved_rate"] - base["A_minimal"]["solved_rate"]
                    if base[name]["solved_rate"] is not None
                    and base["A_minimal"]["solved_rate"] is not None else None)
            cells.append(_f(diff))
        for name in ARM_CONDITIONS:
            if name in ("A_minimal", "B_fresh"):
                continue
            diff = (base[name]["solved_rate"] - base["B_fresh"]["solved_rate"]
                    if base[name]["solved_rate"] is not None
                    and base["B_fresh"]["solved_rate"] is not None else None)
            cells.append(_f(diff))
        lines.append(_md(cells))
    lines += ["", "Paired differences are also summarized per scenario and per "
              "fresh-rate stratum below."]
    lines += ["", "Pooled condition rates with descriptive Wilson 95% intervals "
              "(world-correlated, not a significance test).",
              _md(["scenario", "condition", "solved", "tasks", "rate", "wilson95",
                   "world_median", "world_min..max", "agent", "diagnostic",
                   "privileged", "oracle"]),
              _md(["---"] * 12)]
    for scenario in SCENARIOS:
        for name in CONDITIONS:
            item = report["pooled"][scenario][name]
            lo, hi = item["wilson95"]
            ci = "n/a" if lo is None else f"{lo:.3f}..{hi:.3f}"
            lines.append(_md([
                scenario, name, item["solved"], item["tasks"], _f(item["rate"]), ci,
                _f(item["per_world_median"]),
                f"{_f(item['per_world_min'])}..{_f(item['per_world_max'])}",
                "yes" if _meta(name)["agent"] else "no",
                "yes" if _meta(name)["diagnostic"] else "no",
                "yes" if _meta(name)["privileged"] else "no",
                "yes" if _meta(name)["oracle"] else "no"]))
    lines += ["", "Per-seed condition medians/ranges and arm checkpoint medians "
              "(no CI claimed; differences < 0.2 inconclusive).",
              _md(["scenario", "seed", "condition", "solved_median", "solved_range",
                   "old_task_median", "probe_unch_median", "c0", "c16", "c32",
                   "c64", "c128", "recovery_median"]),
              _md(["---"] * 13)]
    for entry in report["summary"]:
        for name in CONDITIONS:
            item = entry["conditions"][name]
            arm = entry["arms"].get(name)
            curves = arm["checkpoints"] if arm else {}
            lines.append(_md([
                entry["scenario"], entry["seed"], name,
                _f(item["solved_rate"]["median"]),
                _span(item["solved_rate"]),
                _f(item["old_task_rate"]["median"]),
                _f(item["probe_unchanged"]["median"]),
                *[_f((curves.get(str(chunk)) or {}).get("median"))
                  for chunk in [0] + list(CHUNKS)],
                _f(arm["recovery_experiences"]["median"]) if arm else "-"]))
    lines += ["", "Per-seed experienced/updates/prediction/replay/CPU and memory "
              "counters per arm (median over worlds; CPU not citable under shared load).",
              _md(["scenario", "seed", "arm", "experiences", "own", "delivered",
                   "updates", "predictions", "replays", "organism_cpu_us",
                   "diagnostic_cpu_us", "cpu_us", "state_bytes", "contexts",
                   "pairs", "log", "beliefs", "pend", "switches", "creates",
                   "evictions", "rejected", "decays", "changes", "peak_rss_kib"]),
              _md(["---"] * 25)]
    for entry in report["summary"]:
        for name in ARM_CONDITIONS:
            arm = entry["arms"][name]
            counters, mem = arm["counters"], arm["memory"]
            lines.append(_md([
                entry["scenario"], entry["seed"], name,
                _int_or_na(counters["experiences"]["median"]),
                _int_or_na(counters["own"]["median"]),
                _int_or_na(counters["delivered"]["median"]),
                _int_or_na(counters["updates"]["median"]),
                _int_or_na(counters["predictions"]["median"]),
                _int_or_na(counters["replays"]["median"]),
                f"{counters['organism_cpu_us']['median']:.1f}",
                f"{counters['evaluation_cpu_us']['median']:.1f}",
                f"{counters['cpu_us']['median']:.1f}",
                _int_or_na(mem["state_bytes"]["median"]),
                _int_or_na(mem["contexts"]["median"]),
                _int_or_na(mem["pairs"]["median"]),
                _int_or_na(mem["log"]["median"]),
                _int_or_na(mem["beliefs"]["median"]),
                _int_or_na(mem["pending"]["median"]),
                _int_or_na(mem["switches"]["median"]),
                _int_or_na(mem["creates"]["median"]),
                _int_or_na(mem["evictions"]["median"]),
                _int_or_na(mem["rejected"]["median"]),
                _int_or_na(mem["decays"]["median"]),
                _int_or_na(mem["changes"]["median"]),
                _int_or_na(arm["peak_rss_kib"]["median"])]))
    model_keys = ("switches", "creates", "evictions", "rejected", "decays",
                  "changes")
    lines += ["", "Model counter changes during B and return A per seed per arm "
              "(median over worlds; from checkpoint memory snapshots).",
              _md(["scenario", "seed", "arm"]
                  + [f"{key}_b" for key in model_keys]
                  + [f"{key}_ret" for key in model_keys]),
              _md(["---"] * (3 + 2 * len(model_keys)))]
    for entry in report["summary"]:
        scenario, seed = entry["scenario"], entry["seed"]
        group = [row for row in report["rows"]
                 if row["scenario"] == scenario and row["seed"] == seed]
        for name in ARM_CONDITIONS:
            protocols = [row["life"][name]["protocol"] for row in group]
            cp0 = [p["checkpoints"][0]["memory"] for p in protocols]
            cpb = [p["checkpoints"][-1]["memory"] for p in protocols]
            cpr = [p["return_phase"]["checkpoint"]["memory"] for p in protocols]
            deltas = []
            for target in (cpb, cpr):
                for key in model_keys:
                    deltas.append(_int_or_na(_stat([
                        after[key] - before[key]
                        for before, after in zip(cp0, target)])["median"]))
            lines.append(_md([scenario, seed, name] + deltas))
    lines += ["", "Overall paired summaries per scenario over all world-seeds "
              "(median and min..max; differences < 0.2 inconclusive).",
              _md(["scenario", "pair", "solved_median", "solved_range",
                   "retention_median", "retention_range"]),
              _md(["---"] * 6)]
    for scenario in SCENARIOS:
        overall = (report.get("overall_by_scenario") or {}).get(scenario, {})
        for name in CONDITIONS:
            if name == "A_minimal":
                continue
            key = f"{name}_minus_A"
            solved = overall.get(key, {})
            ret = overall.get(f"{name}_retention_minus_A", {})
            lines.append(_md([scenario, f"{name}-A", _f(solved.get("median")),
                              _span(solved), _f(ret.get("median")), _span(ret)]))
        for name in ARM_CONDITIONS:
            if name in ("A_minimal", "B_fresh"):
                continue
            key = f"{name}_minus_fresh"
            solved = overall.get(key, {})
            lines.append(_md([scenario, f"{name}-fresh", _f(solved.get("median")),
                              _span(solved), "-", "-"]))
    lines += ["", "Paired differences by fresh-rate stratum (fresh=0 floor, fresh=1 "
              "ceiling, 0<fresh<1 other) per scenario (median and min..max; empty "
              "strata omitted).",
              _md(["scenario", "stratum", "n", "pair", "solved_median",
                   "solved_range"]),
              _md(["---"] * 6)]
    for scenario in SCENARIOS:
        strata = (report.get("strata_by_scenario") or {}).get(scenario, {})
        for stratum in STRATA:
            block = strata.get(stratum, {})
            if not block.get("n"):
                continue
            paired = block.get("paired", {})
            for name in CONDITIONS:
                if name == "A_minimal":
                    continue
                key = f"{name}_minus_A"
                solved = paired.get(key, {})
                lines.append(_md([scenario, stratum, block["n"], f"{name}-A",
                                  _f(solved.get("median")), _span(solved)]))
            for name in ARM_CONDITIONS:
                if name in ("A_minimal", "B_fresh"):
                    continue
                key = f"{name}_minus_fresh"
                solved = paired.get(key, {})
                lines.append(_md([scenario, stratum, block["n"], f"{name}-fresh",
                                  _f(solved.get("median")), _span(solved)]))
    lines += ["", "Retention-loss and acquisition summary per mechanism arm per "
              "scenario (positive loss = drop from pre-B).",
              _md(["scenario", "arm", "old_loss_b", "old_loss_return",
                   "probe_loss_b", "wrong_median", "conflict_median",
                   "false_median", "recovery_median"]),
              _md(["---"] * 9)]
    for scenario in SCENARIOS:
        overall = (report.get("overall_by_scenario") or {}).get(scenario, {})
        losses = overall.get("_losses", {})
        for name in ARM_CONDITIONS:
            if name == "B_fresh":
                continue
            item = losses.get(name, {})
            arms = [entry["arms"][name] for entry in report["summary"]
                    if entry["scenario"] == scenario]
            lines.append(_md([
                scenario, name, _span(item.get("old_task_loss_b", {})),
                _span(item.get("old_task_loss_return", {})),
                _span(item.get("probe_unchanged_loss_b", {})),
                _f(_stat([a["acquisition_wrong_predictions"]["median"]
                          for a in arms])["median"]),
                _f(_stat([a["acquisition_conflicts"]["median"]
                          for a in arms])["median"]),
                _f(_stat([a["acquisition_false_changes"]["median"]
                          for a in arms])["median"]),
                _f(_stat([a["recovery_experiences"]["median"]
                          for a in arms])["median"])]))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.i1_nt3",
                                     description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--jobs", type=int, default=1,
                        help="parallel world workers (default 1)")
    parser.add_argument("--level", default=LEVEL)
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    parser.add_argument("--markdown", default=None,
                        help="optional path to write render_report(report)")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, seeds, args.jobs, args.level,
                          args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.i1_nt3: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    if args.markdown:
        rendered = Path(args.markdown)
        rendered.parent.mkdir(parents=True, exist_ok=True)
        rendered.write_text(render_report(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
