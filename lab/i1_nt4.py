"""NT4 replication of NT3 on the frozen CAL7 ``partial`` family (``val`` only).

Reuses NT3's life/protocol/evaluation helpers, NT2b's CAL7 adapter, CAL7's frozen
partial world/tasks and existing memory models: ``LatentModel`` (minimal),
``ModelAgent`` (overwrite) and ``TrackedContext`` (E_early_context).  No new
learner, mechanism or runner is added; ``test`` is refused by API and CLI, and
oracle/diagnostic controls stay marked and are never agent arms.  The main
evaluation budget (checkpoint/observation count) is selected on ``train`` by a
pre-registered rule before the ``val`` run; checkpoints 0/16/32/64/128 and
A -> B -> A are always reported.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from lab import i1_env, i1_life, i1_nt2 as nt2, i1_nt2b as nt2b, i1_nt3 as nt3
from lab.env import SPLITS
from lab.skill_agents import ModelAgent
from lab.skill_belief import TrackedContext
from lab.skill_i0 import I0Agent, TrueRules
from lab.skill_latent_life import LatentModel
from lab.skill_tasks import shortest_path

LEVEL = "partial"
SCENARIOS = ("change", "steady")
ARM_CONDITIONS = ("A_minimal", "B_fresh", "C_overwrite", "E_early_context")
MECHANISM_ARMS = ("A_minimal", "C_overwrite", "E_early_context")
DIAGNOSTIC_CONDITIONS = nt3.DIAGNOSTIC_CONDITIONS
CONDITIONS = ARM_CONDITIONS + DIAGNOSTIC_CONDITIONS
AGENT_CONDITIONS = ARM_CONDITIONS
PRIVILEGED_CONDITIONS = nt3.PRIVILEGED_CONDITIONS
ORACLE_CONDITIONS = nt3.ORACLE_CONDITIONS
CHUNKS = (16, 32, 64, 128)
B_OBS = 128
RETURN_OBS = 64
STRATA = nt3.STRATA
TRAIN_WORLDS = 8
MAIN_CHECKPOINT = 64
RULE = (
    "On train (8 worlds x seeds 0,1,2, change scenario) compute fresh B_fresh solved "
    "rates at checkpoints 16/32/64/128. A checkpoint is non-saturated when strictly "
    "more than half of world-seed rows have 0 < fresh < 1 and the pooled fresh rate is "
    "strictly inside (0.2, 0.8). Choose the non-saturated checkpoint minimizing "
    "|pooled fresh - 0.5| (tie-break: smaller checkpoint). If none qualifies, choose "
    "the checkpoint maximizing the other-row count, then |pooled fresh - 0.5|, then "
    "smaller checkpoint, and record floor/ceiling dominance explicitly."
)
UNKNOWN = "unknown"


def _meta(name):
    return {"agent": name in AGENT_CONDITIONS,
            "diagnostic": name in DIAGNOSTIC_CONDITIONS,
            "privileged": name in PRIVILEGED_CONDITIONS,
            "oracle": name in ORACLE_CONDITIONS}


def _model_for(name, seed):
    if name in ("A_minimal", "B_fresh"):
        return LatentModel(seed, capacity=4)
    if name == "C_overwrite":
        return ModelAgent(seed)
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


def _patch():
    names = ("ARM_CONDITIONS", "MECHANISM_ARMS", "CONDITIONS", "AGENT_CONDITIONS",
             "PRIVILEGED_CONDITIONS", "ORACLE_CONDITIONS", "DIAGNOSTIC_CONDITIONS",
             "CHUNKS", "B_OBS", "RETURN_OBS", "_model_for", "cal")
    saved = {name: getattr(nt3, name) for name in names}
    nt3.ARM_CONDITIONS = ARM_CONDITIONS
    nt3.MECHANISM_ARMS = MECHANISM_ARMS
    nt3.CONDITIONS = CONDITIONS
    nt3.AGENT_CONDITIONS = AGENT_CONDITIONS
    nt3.PRIVILEGED_CONDITIONS = PRIVILEGED_CONDITIONS
    nt3.ORACLE_CONDITIONS = ORACLE_CONDITIONS
    nt3.DIAGNOSTIC_CONDITIONS = DIAGNOSTIC_CONDITIONS
    nt3.CHUNKS = CHUNKS
    nt3.B_OBS = B_OBS
    nt3.RETURN_OBS = RETURN_OBS
    nt3._model_for = _model_for
    nt3.cal = nt2b.ADAPTER
    return saved


def _restore(saved):
    for name, value in saved.items():
        setattr(nt3, name, value)


def _checkpoint_at(protocol, experiences):
    return next(cp for cp in protocol["checkpoints"]
                if cp["experiences"] == experiences)


def _snapshot_at_main(base, target_env, target_tasks, target_paths, old_env,
                      assess_tasks, env_changed, probes, changed_probes, obs_b,
                      seed, main):
    old_b, old_chunks = nt3.B_OBS, nt3.CHUNKS
    nt3.B_OBS = main
    nt3.CHUNKS = tuple(chunk for chunk in CHUNKS if chunk <= main)
    try:
        _, snapshot = nt3._run_protocol(
            copy.deepcopy(base.transition), target_env, target_tasks, target_paths,
            old_env, assess_tasks, env_changed, probes, changed_probes,
            list(obs_b[:main]), [], seed, keep_at_128=True)
    finally:
        nt3.B_OBS, nt3.CHUNKS = old_b, old_chunks
    if snapshot is None:
        raise RuntimeError("main-checkpoint snapshot missing")
    return snapshot


def _run_world(split, index, seeds, level, main):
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
    pool_items = sorted(nt3.practice_items(split, index))
    detour = nt2b.ADAPTER.task_world(level, split, index)
    detour_tasks = nt2b.ADAPTER.tasks_for_level(level, split, index, i1_life.NEW_TASKS)
    detour_paths = [shortest_path(detour, task.start, task.goal) or []
                    for task in detour_tasks]
    rows = []
    for seed in seeds:
        b_change = nt3._generate_stream(detour, seed, detour_tasks[0].start, B_OBS)
        b_steady = nt3._generate_stream(env.rules, seed, assess_tasks[0].start, B_OBS)
        return_a = nt3._generate_stream(env.rules, seed + 7919, assess_tasks[-1].start,
                                        RETURN_OBS)
        priors = {name: nt3._prior_life(
            name, env, split, index, seed, stream, heldout, life_tasks,
            assess_tasks, reverse_old, probes, pool_items)
            for name in MECHANISM_ARMS}
        for scenario in SCENARIOS:
            obs_b = b_change if scenario == "change" else b_steady
            target_env = detour if scenario == "change" else env.rules
            target_tasks = detour_tasks if scenario == "change" else assess_tasks
            target_paths = detour_paths if scenario == "change" else old_paths
            stream_hash = i1_life._observation_hash(obs_b)
            return_hash = i1_life._observation_hash(return_a)
            fresh_agent = _fresh_transition("B_fresh", target_env, seed)
            fresh_protocol, _ = nt3._run_protocol(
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
            life = {"B_fresh": {
                "prior": None, "protocol": fresh_protocol,
                "total_counters": fresh_total,
                "self_acquisition": {
                    "same_as_main": True, "stream_hash": stream_hash,
                    "note": "fresh main stream is generated by fresh baseline gap_voi"},
            }}
            baseline = None
            for name in MECHANISM_ARMS:
                base, prior_info = priors[name]
                main_res = copy.deepcopy(base)
                keep = main == B_OBS
                protocol, snapshot = nt3._run_protocol(
                    main_res.transition, target_env, target_tasks, target_paths,
                    env.rules, assess_tasks, env.changed, probes, changed_probes,
                    obs_b, return_a, seed, keep_at_128=keep)
                if protocol["acquisition"]["stream_hash"] != stream_hash:
                    raise RuntimeError("arm B stream hash differs from shared stream")
                if protocol["return_phase"]["acquisition"]["stream_hash"] != return_hash:
                    raise RuntimeError("arm return stream hash differs")
                if name == "A_minimal":
                    baseline = snapshot if snapshot is not None else _snapshot_at_main(
                        base, target_env, target_tasks, target_paths, env.rules,
                        assess_tasks, env.changed, probes, changed_probes, obs_b,
                        seed, main)
                self_res = copy.deepcopy(base)
                self_protocol, _ = nt3._run_protocol(
                    self_res.transition, target_env, target_tasks, target_paths,
                    env.rules, assess_tasks, env.changed, probes, changed_probes,
                    None, return_a, seed)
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
                life[name] = {"prior": prior_info, "protocol": protocol,
                              "self_acquisition": self_protocol,
                              "total_counters": total_counters}
            if baseline is None:
                raise RuntimeError("main baseline snapshot missing")
            unchanged = [pair for pair in probes if pair not in set(changed_probes)]
            changed_list = list(changed_probes)
            diagnostics = {}
            for dname in DIAGNOSTIC_CONDITIONS:
                if dname == "diag_remove_old_conflicting":
                    agent = copy.deepcopy(baseline)
                    nt2._filter_conflicting(agent, target_env)
                elif dname == "diag_zero_old_knowledge":
                    agent = nt2._zero_old_knowledge(
                        baseline, target_env, seed, list(obs_b[:main]))
                elif dname == "diag_diagnostic_model":
                    agent = nt2._diagnostic_model(baseline, target_env)
                else:
                    agent = I0Agent(TrueRules(target_env), seed)
                metrics = nt3._measure_at(
                    agent, target_env, target_tasks, target_paths, env.rules,
                    assess_tasks, env.changed, unchanged, changed_list)
                metrics.update(_meta(dname))
                diagnostics[dname] = metrics
            conditions = {}
            for name in ARM_CONDITIONS:
                cp = _checkpoint_at(life[name]["protocol"], main)
                conditions[name] = {**cp, **_meta(name), "diagnostic_cpu_us": 0.0}
            for dname in DIAGNOSTIC_CONDITIONS:
                conditions[dname] = {**diagnostics[dname],
                                     "diagnostic_cpu_us": diagnostics[dname]["eval_cpu_us"]}
            fresh_rate = conditions["B_fresh"]["solved_rate"]
            rows.append({
                "world": index, "seed": seed, "scenario": scenario, "level": level,
                "main_checkpoint": main,
                "target_tasks": len(target_tasks), "tasks": len(target_tasks),
                "fresh_rate": fresh_rate, "stratum": nt3._stratum(fresh_rate),
                "stream_hash": stream_hash, "return_hash": return_hash,
                "peak_rss_kib": i1_life._peak_rss_kib(),
                "conditions": conditions, "life": life, "diagnostics": diagnostics,
            })
    return rows


def _stat(values):
    return nt3._stat(values)


def _paired_block(subset, main):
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
        out[f"{name}_minus_fresh"] = _stat([
            row["conditions"][name]["solved_rate"]
            - row["conditions"]["B_fresh"]["solved_rate"] for row in subset
            if row["conditions"][name]["solved_rate"] is not None
            and row["conditions"]["B_fresh"]["solved_rate"] is not None])
    losses = {}
    for name in ARM_CONDITIONS:
        if name == "B_fresh":
            continue
        old_main, old_ret, probe_main, probe_ret = [], [], [], []
        for row in subset:
            protocol = row["life"][name]["protocol"]
            pre = protocol["checkpoints"][0]
            at_main = _checkpoint_at(protocol, main)
            at_ret = protocol["return_phase"]["checkpoint"]
            if pre["old_task_rate"] is not None and at_main["old_task_rate"] is not None:
                old_main.append(pre["old_task_rate"] - at_main["old_task_rate"])
            if pre["old_task_rate"] is not None and at_ret["old_task_rate"] is not None:
                old_ret.append(pre["old_task_rate"] - at_ret["old_task_rate"])
            if pre["probe_unchanged"] is not None and at_main["probe_unchanged"] is not None:
                probe_main.append(pre["probe_unchanged"] - at_main["probe_unchanged"])
            if pre["probe_unchanged"] is not None and at_ret["probe_unchanged"] is not None:
                probe_ret.append(pre["probe_unchanged"] - at_ret["probe_unchanged"])
        losses[name] = {
            "old_task_loss_main": _stat(old_main),
            "old_task_loss_return": _stat(old_ret),
            "probe_unchanged_loss_main": _stat(probe_main),
            "probe_unchanged_loss_return": _stat(probe_ret),
        }
    out["_losses"] = losses
    return out


def _strata_block(subset, main):
    out = {}
    for stratum in STRATA:
        group = [row for row in subset if nt3._stratum(
            row["conditions"]["B_fresh"]["solved_rate"]) == stratum]
        out[stratum] = {"n": len(group),
                        "paired": _paired_block(group, main) if group else {}}
    return out


def _memory_checks(subset, main):
    out = {}
    keys = ("contexts", "pairs", "log", "beliefs", "pending")
    base_main, base_ret = [], []
    for row in subset:
        base = row["life"]["A_minimal"]["total_counters"]["memory"]
        base_main.append(_checkpoint_at(row["life"]["A_minimal"]["protocol"],
                                        main)["memory"]["state_bytes"])
        base_ret.append(base["state_bytes"])
    if subset:
        out["A_minimal"] = {
            "n": len(subset), "main_state_bytes": _stat(base_main),
            "return_state_bytes": _stat(base_ret),
            "baseline_return_state_bytes": _stat(base_ret),
            "ratio_median": 1.0, "state_bytes_2x_rows": 0,
            "component_growth_rows": 0,
        }
    for name in ARM_CONDITIONS:
        if name in ("A_minimal", "B_fresh"):
            continue
        ratios, state_exceed, comp_exceed, main_bytes, ret_bytes, base_bytes = [], 0, 0, [], [], []
        for row in subset:
            base = row["life"]["A_minimal"]["total_counters"]["memory"]
            arm = row["life"][name]["total_counters"]["memory"]
            base_bytes.append(base["state_bytes"])
            ret_bytes.append(arm["state_bytes"])
            main_bytes.append(_checkpoint_at(row["life"][name]["protocol"], main)["memory"]["state_bytes"])
            if base["state_bytes"]:
                ratios.append(arm["state_bytes"] / base["state_bytes"])
            if arm["state_bytes"] > 2 * base["state_bytes"]:
                state_exceed += 1
            bad = False
            for key in keys:
                value = arm.get(key) or 0
                base_value = base.get(key) or 0
                if key == "contexts":
                    bad = bad or value > max(4, 2 * base_value)
                else:
                    bad = bad or (value > 2 * base_value and value - base_value > 64)
            comp_exceed += int(bad)
        out[name] = {
            "n": len(subset),
            "main_state_bytes": _stat(main_bytes),
            "return_state_bytes": _stat(ret_bytes),
            "baseline_return_state_bytes": _stat(base_bytes),
            "ratio_median": _stat(ratios)["median"],
            "state_bytes_2x_rows": state_exceed,
            "component_growth_rows": comp_exceed,
        }
    return out


def _summarize(rows, seeds, main):
    summary = []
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
                            "probe_changed", "switches"):
                    entry[key] = _stat([value.get(key) for value in values])
                entry.update(_meta(name))
                conditions[name] = entry
            arms = {}
            for name in ARM_CONDITIONS:
                protocols = [row["life"][name]["protocol"] for row in group]
                curves = {}
                for chunk in [0] + list(CHUNKS):
                    curves[str(chunk)] = _stat([
                        next((cp["solved_rate"] for cp in protocol["checkpoints"]
                              if cp["experiences"] == chunk), None)
                        for protocol in protocols])
                main_metrics = {}
                for key in ("solved_rate", "old_task_rate", "probe_unchanged",
                            "probe_changed", "path_rate", "prediction_mismatch",
                            "nodes"):
                    main_metrics[key] = _stat([
                        _checkpoint_at(protocol, main).get(key)
                        for protocol in protocols])
                acquisition = {}
                for key in ("steps", "wrong_predictions", "conflicts",
                            "context_changes", "false_changes"):
                    acquisition[key] = _stat(
                        [protocol["acquisition"].get(key) for protocol in protocols])
                self_entry = {"same_as_main": True}
                if name != "B_fresh":
                    self_values = [row["life"][name]["self_acquisition"]
                                   for row in group]
                    self_entry = {
                        "main_solved_rate": _stat([
                            _checkpoint_at(protocol, main)["solved_rate"]
                            for protocol in self_values]),
                        "recovery_experiences": _stat(
                            [protocol["recovery_experiences"]
                             for protocol in self_values]),
                        "wrong_predictions": _stat(
                            [protocol["acquisition"]["wrong_predictions"]
                             for protocol in self_values]),
                        "conflicts": _stat(
                            [protocol["acquisition"]["conflicts"]
                             for protocol in self_values]),
                        "false_changes": _stat(
                            [protocol["acquisition"]["false_changes"]
                             for protocol in self_values]),
                    }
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
                memory_main = {
                    key: _stat([_checkpoint_at(row["life"][name]["protocol"], main)
                                ["memory"].get(key) for row in group])
                    for key in memory_keys}
                deltas = {}
                for key in ("switches", "creates", "evictions", "rejected", "decays",
                            "changes"):
                    for label, getter in (
                            ("main", lambda row: _checkpoint_at(
                                row["life"][name]["protocol"], main)["memory"]),
                            ("return", lambda row: row["life"][name]["protocol"]
                             ["return_phase"]["checkpoint"]["memory"])):
                        values = []
                        for row in group:
                            pre = row["life"][name]["protocol"]["checkpoints"][0]["memory"]
                            after = getter(row)
                            values.append((after.get(key) or 0) - (pre.get(key) or 0))
                        deltas[f"{key}_{label}"] = _stat(values)
                arms[name] = {
                    "checkpoints": curves, "main": main_metrics,
                    "recovery_experiences": _stat(
                        [protocol["recovery_experiences"] for protocol in protocols]),
                    "acquisition": acquisition,
                    "self_acquisition": self_entry,
                    "counters": counters, "memory": memory,
                    "memory_main": memory_main, "model_deltas": deltas,
                    "peak_rss_kib": _stat([row["peak_rss_kib"] for row in group]),
                }
            summary.append({
                "scenario": scenario, "seed": seed, "runs": len(group),
                "conditions": conditions, "arms": arms,
                "paired": _paired_block(group, main),
                "strata": _strata_block(group, main),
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
                "wilson95": nt3.cal._wilson(solved, tasks),
                "per_world_min": min(rates) if rates else None,
                "per_world_max": max(rates) if rates else None,
                "per_world_median": nt3._stat(rates)["median"],
            }
    return (summary, pooled, _paired_block(rows, main),
            {scenario: _paired_block([row for row in rows
                                      if row["scenario"] == scenario], main)
             for scenario in SCENARIOS},
            {scenario: _strata_block([row for row in rows
                                      if row["scenario"] == scenario], main)
             for scenario in SCENARIOS},
            {scenario: _memory_checks([row for row in rows
                                       if row["scenario"] == scenario], main)
             for scenario in SCENARIOS})


def evaluate(split="val", worlds=10, seeds=(0, 1, 2), workers=1, level=LEVEL,
             main_checkpoint=MAIN_CHECKPOINT, commit=UNKNOWN, dirty=UNKNOWN,
             image=UNKNOWN):
    """Run NT4 on train/val only; ``test`` is refused."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    if level != LEVEL:
        raise ValueError(f"nt4 runs only the frozen {LEVEL!r} family")
    seeds = tuple(seeds)
    if (not isinstance(worlds, int) or worlds < 1 or not isinstance(workers, int)
            or workers < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)):
        raise ValueError("worlds/workers positive and seeds must be integers")
    if main_checkpoint not in CHUNKS:
        raise ValueError(f"main_checkpoint must be one of {CHUNKS}")
    started_cpu = time.process_time()
    saved = _patch()
    try:
        if workers > 1 and worlds > 1:
            with ProcessPoolExecutor(max_workers=min(workers, worlds)) as pool:
                futures = [pool.submit(_run_world, split, index, seeds, level,
                                       main_checkpoint)
                           for index in range(worlds)]
                rows = [row for future in futures for row in future.result()]
        else:
            rows = [row for index in range(worlds)
                    for row in _run_world(split, index, seeds, level,
                                          main_checkpoint)]
    finally:
        _restore(saved)
    (summary, pooled, overall, overall_by_scenario, strata_by_scenario,
     memory_by_scenario) = _summarize(rows, seeds, main_checkpoint)
    return {
        "experiment": "nt4", "split": split, "worlds": worlds,
        "seeds": list(seeds), "level": level, "level_calibrated": True,
        "family": nt2b.CALIBRATION["family"],
        "calibration": copy.deepcopy(nt2b.CALIBRATION),
        "parents": {"runner": "lab.i1_nt3", "adapter": "lab.i1_nt2b",
                    "family": "lab.i1_calibration_partial"},
        "scenarios": list(SCENARIOS), "conditions": list(CONDITIONS),
        "agents": list(AGENT_CONDITIONS),
        "diagnostic": list(DIAGNOSTIC_CONDITIONS),
        "privileged": list(PRIVILEGED_CONDITIONS),
        "oracle": list(ORACLE_CONDITIONS),
        "mechanism_arms": list(MECHANISM_ARMS),
        "chunks": list(CHUNKS), "main_checkpoint": main_checkpoint,
        "b_observations": B_OBS, "return_observations": RETURN_OBS,
        "workers": workers,
        "settings": {
            "knowledge": i1_env.KNOWLEDGE, "heldout": i1_env.HELDOUT,
            "a_tasks": i1_env.A_TASKS, "a_assess": i1_env.A_ASSESS,
            "change_probes": i1_life.CHANGE_PROBES,
            "change_tasks": i1_life.CHANGE_TASKS,
            "change_target": i1_life.CHANGE_TARGET,
            "new_tasks": i1_life.NEW_TASKS, "new_target": i1_life.NEW_TARGET,
            "task_actions": nt2.skill_i0.TASK_ACTIONS,
            "task_ticks": nt2.skill_i0.TASK_TICKS,
            "task_budget": nt2.skill_i0.BUDGET,
            "level_source": "cal7 frozen partial; main checkpoint selected on train",
            "acquisition": "gap_voi",
        },
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started_cpu,
        "rows": rows, "summary": summary, "pooled": pooled, "overall": overall,
        "overall_by_scenario": overall_by_scenario,
        "strata_by_scenario": strata_by_scenario,
        "memory_by_scenario": memory_by_scenario,
    }


def _train_world(split, index, seeds):
    env = i1_env.world(split, index)
    pool = i1_env.a_tasks(split, index, i1_env.A_TASKS + i1_env.A_ASSESS, env.rules)
    assess_tasks = pool[i1_env.A_TASKS:i1_env.A_TASKS + i1_env.A_ASSESS]
    detour = nt2b.ADAPTER.task_world(LEVEL, split, index)
    tasks = nt2b.ADAPTER.tasks_for_level(LEVEL, split, index, i1_life.NEW_TASKS)
    rows = []
    for seed in seeds:
        obs_b = nt3._generate_stream(detour, seed, tasks[0].start, B_OBS)
        agent = _fresh_transition("B_fresh", detour, seed)
        acq = nt3._empty_acq()
        rates, previous = {}, 0
        for index_step, (item, op, result) in enumerate(obs_b, 1):
            nt3._step_observe(agent, item, op, result, acq, index_step)
            if index_step in CHUNKS:
                rates[str(index_step)] = nt2._measure(agent, detour, tasks)["solved_rate"]
                previous = index_step
        rows.append({"world": index, "seed": seed, "rates": rates,
                     "stream_hash": i1_life._observation_hash(obs_b),
                     "steps": previous})
    return rows


def select_main_checkpoint(rows, chunks=CHUNKS):
    """Pre-registered train-only rule for the main evaluation budget."""
    summary = {}
    for chunk in chunks:
        values = [row["rates"].get(str(chunk)) for row in rows]
        present = [value for value in values if value is not None]
        if not present:
            summary[str(chunk)] = {"n": 0, "other": 0, "floor": 0, "ceiling": 0,
                                   "pooled": None, "min": None, "max": None}
            continue
        solved = sum(int(round(value * i1_life.NEW_TASKS)) for value in present)
        tasks = len(present) * i1_life.NEW_TASKS
        pooled = solved / tasks if tasks else None
        summary[str(chunk)] = {
            "n": len(present),
            "other": sum(1 for value in present if 0.0 < value < 1.0),
            "floor": sum(1 for value in present if value <= 0.0),
            "ceiling": sum(1 for value in present if value >= 1.0),
            "pooled": pooled,
            "min": min(present), "max": max(present),
        }
    qualifying = [chunk for chunk in chunks
                  if summary[str(chunk)]["n"]
                  and summary[str(chunk)]["other"] > summary[str(chunk)]["n"] / 2
                  and summary[str(chunk)]["pooled"] is not None
                  and nt2b.ADAPTER.LOW < summary[str(chunk)]["pooled"] < nt2b.ADAPTER.HIGH]
    if qualifying:
        selected = min(qualifying, key=lambda chunk: (
            abs(summary[str(chunk)]["pooled"] - 0.5), chunk))
        non_saturated = True
    else:
        selected = min(chunks, key=lambda chunk: (
            -summary[str(chunk)]["other"],
            abs((summary[str(chunk)]["pooled"] or 0.5) - 0.5), chunk))
        non_saturated = (summary[str(selected)]["other"]
                         > summary[str(selected)]["n"] / 2)
    return {"selected_main_checkpoint": selected, "non_saturated": non_saturated,
            "chunks": summary, "rule": RULE}


def train_budget(split="train", worlds=TRAIN_WORLDS, seeds=(0, 1, 2), workers=1,
                 commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    """Select the main evaluation checkpoint on train only; val/test refused."""
    if split != "train":
        raise ValueError("train-budget runs only on train; val and test are refused")
    seeds = tuple(seeds)
    if (not isinstance(worlds, int) or worlds < 1 or not isinstance(workers, int)
            or workers < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)):
        raise ValueError("worlds/workers positive and seeds must be integers")
    started_cpu = time.process_time()
    saved = _patch()
    try:
        if workers > 1 and worlds > 1:
            with ProcessPoolExecutor(max_workers=min(workers, worlds)) as pool:
                futures = [pool.submit(_train_world, split, index, seeds)
                           for index in range(worlds)]
                rows = [row for future in futures for row in future.result()]
        else:
            rows = [row for index in range(worlds)
                    for row in _train_world(split, index, seeds)]
    finally:
        _restore(saved)
    selection = select_main_checkpoint(rows, CHUNKS)
    return {
        "experiment": "nt4_train_budget", "split": split, "worlds": worlds,
        "seeds": list(seeds), "chunks": list(CHUNKS), "b_observations": B_OBS,
        "rule": RULE, "selection": selection,
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started_cpu, "rows": rows,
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
    main = report["main_checkpoint"]
    chunks = list(report.get("chunks", CHUNKS))
    lines = [
        f"split={report['split']} worlds={report['worlds']} "
        f"seeds={report['seeds']} level={report['level']} "
        f"main_checkpoint={main} chunks={report['chunks']} "
        f"scenarios={report['scenarios']} conditions={report['conditions']}",
        "",
        "Condition roles (marked diagnostics/oracles are never agent arms): "
        + ", ".join(f"{name} agent={'yes' if _meta(name)['agent'] else 'no'} "
                    f"diagnostic={'yes' if _meta(name)['diagnostic'] else 'no'} "
                    f"privileged={'yes' if _meta(name)['privileged'] else 'no'} "
                    f"oracle={'yes' if _meta(name)['oracle'] else 'no'}"
                    for name in CONDITIONS) + ".",
        "",
        f"Main evaluation budget: {main} B observations (fixed on train before val).",
        "Condition solved rate at main checkpoint per world-seed.",
        _md(["scenario", "world", "seed", "stratum"] + list(CONDITIONS)),
        _md(["---"] * (4 + len(CONDITIONS)))]
    for row in report["rows"]:
        lines.append(_md([row["scenario"], row["world"], row["seed"],
                          row["stratum"]]
                         + [_f(row["conditions"][name]["solved_rate"])
                            for name in CONDITIONS]))
    lines += ["", "Paired differences at main checkpoint per world-seed "
              "(condition - A_minimal; arm - B_fresh).",
              _md(["scenario", "world", "seed"]
                  + [f"{name}-A" for name in CONDITIONS if name != "A_minimal"]
                  + [f"{name}-fresh" for name in ARM_CONDITIONS
                     if name not in ("A_minimal", "B_fresh")]),
              _md(["---"] * (3 + len([name for name in CONDITIONS
                                      if name != "A_minimal"])
                             + len([name for name in ARM_CONDITIONS
                                    if name not in ("A_minimal", "B_fresh")])))]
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
    lines += ["", "Checkpoint curves 0/16/32/64/128, main checkpoint, recovery and "
              "separate self-acquisition main value per seed per arm (median over "
              "worlds).",
              _md(["scenario", "seed", "arm", "c0", "c16", "c32", "c64", "c128",
                   "main", "recovery", "self_main", "self_recovery"]),
              _md(["---"] * 12)]
    for entry in report["summary"]:
        for name in ARM_CONDITIONS:
            arm = entry["arms"][name]
            curves = arm["checkpoints"]
            self_item = arm["self_acquisition"]
            self_main = (self_item.get("main_solved_rate", {}).get("median")
                         if "main_solved_rate" in self_item
                         else arm["main"]["solved_rate"]["median"])
            self_rec = (self_item.get("recovery_experiences", {}).get("median")
                        if "main_solved_rate" in self_item
                        else arm["recovery_experiences"]["median"])
            lines.append(_md([
                entry["scenario"], entry["seed"], name,
                *[_f((curves.get(str(chunk)) or {}).get("median"))
                  for chunk in [0] + chunks],
                _f(arm["main"]["solved_rate"]["median"]),
                _int_or_na(arm["recovery_experiences"]["median"]),
                _f(self_main), _int_or_na(self_rec)]))
    lines += ["", "Retention, acquisition and model changes per seed per arm (median "
              "over worlds; old/probe values are medians; positive loss = drop from "
              "pre-B).",
              _md(["scenario", "seed", "arm", "old_pre", "old_main", "old_ret",
                   "probe_loss_main", "probe_loss_return", "wrong", "conf",
                   "ctxchg", "false", "sw_b", "sw_ret", "creates", "rejected",
                   "decays"]),
              _md(["---"] * 17)]
    for entry in report["summary"]:
        scenario, seed = entry["scenario"], entry["seed"]
        group = [row for row in report["rows"]
                 if row["scenario"] == scenario and row["seed"] == seed]
        for name in ARM_CONDITIONS:
            if name == "B_fresh":
                continue
            arms = entry["arms"][name]
            protocols = [row["life"][name]["protocol"] for row in group]
            cp0 = [p["checkpoints"][0] for p in protocols]
            cpr = [p["return_phase"]["checkpoint"] for p in protocols]
            old0 = _stat([c["old_task_rate"] for c in cp0])
            oldm = _stat([_checkpoint_at(p, main)["old_task_rate"]
                          for p in protocols])
            oldr = _stat([c["old_task_rate"] for c in cpr])
            loss = entry["paired"]["_losses"][name]
            deltas = arms["model_deltas"]
            lines.append(_md([
                scenario, seed, name,
                _f(old0["median"]), _f(oldm["median"]), _f(oldr["median"]),
                _f(loss["probe_unchanged_loss_main"]["median"]),
                _f(loss["probe_unchanged_loss_return"]["median"]),
                _f(arms["acquisition"]["wrong_predictions"]["median"]),
                _f(arms["acquisition"]["conflicts"]["median"]),
                _f(arms["acquisition"]["context_changes"]["median"]),
                _f(arms["acquisition"]["false_changes"]["median"]),
                _int_or_na(deltas["switches_main"]["median"]),
                _int_or_na(deltas["switches_return"]["median"]),
                _int_or_na(deltas["creates_return"]["median"]),
                _int_or_na(deltas["rejected_return"]["median"]),
                _int_or_na(deltas["decays_return"]["median"])]))
    lines += ["", "Pooled condition rates at main checkpoint with descriptive Wilson "
              "95% intervals (world-correlated, not a significance test).",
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
    lines += ["", "Overall paired effects per scenario over all world-seeds at main "
              "checkpoint (median and min..max; differences < 0.2 inconclusive).",
              _md(["scenario", "pair", "solved_median", "solved_range",
                   "retention_median", "retention_range"]),
              _md(["---"] * 6)]
    for scenario in SCENARIOS:
        paired = report["overall_by_scenario"][scenario]
        for name in CONDITIONS:
            if name == "A_minimal":
                continue
            key = f"{name}_minus_A"
            solved, ret = paired[key], paired[f"{name}_retention_minus_A"]
            lines.append(_md([scenario, key, _f(solved["median"]),
                              _span(solved), _f(ret["median"]), _span(ret)]))
        for name in ARM_CONDITIONS:
            if name in ("A_minimal", "B_fresh"):
                continue
            key = f"{name}_minus_fresh"
            solved = paired[key]
            lines.append(_md([scenario, key, _f(solved["median"]),
                              _span(solved), "-", "-"]))
    lines += ["", "Paired effects by fresh-rate stratum per scenario (fresh=0 floor, "
              "fresh=1 ceiling, 0<fresh<1 other; medians and min..max).",
              _md(["scenario", "stratum", "n", "pair", "solved_median",
                   "solved_range"]),
              _md(["---"] * 6)]
    for scenario in SCENARIOS:
        strata = report["strata_by_scenario"][scenario]
        for stratum in STRATA:
            block = strata[stratum]
            if not block["n"]:
                continue
            paired = block["paired"]
            for name in CONDITIONS:
                if name == "A_minimal":
                    continue
                key = f"{name}_minus_A"
                solved = paired[key]
                lines.append(_md([scenario, stratum, block["n"], key,
                                  _f(solved["median"]), _span(solved)]))
            for name in ARM_CONDITIONS:
                if name in ("A_minimal", "B_fresh"):
                    continue
                key = f"{name}_minus_fresh"
                solved = paired[key]
                lines.append(_md([scenario, stratum, block["n"], key,
                                  _f(solved["median"]), _span(solved)]))
    lines += ["", "Retention-loss and memory-growth checks per scenario and arm "
              "(median and range; D4 limits: state bytes > 2x baseline A, component "
              "> 2x baseline with >64 absolute excess, contexts > max(4,2x)).",
              _md(["scenario", "arm", "old_loss_main", "old_loss_return",
                   "probe_loss_main", "probe_loss_return", "main_bytes",
                   "return_bytes", "base_return_bytes", "ratio_med",
                   "state_2x_rows", "component_growth_rows"]),
              _md(["---"] * 12)]
    for scenario in SCENARIOS:
        overall = report["overall_by_scenario"][scenario]
        losses = overall["_losses"]
        memory = report["memory_by_scenario"][scenario]
        for name in ARM_CONDITIONS:
            if name == "B_fresh":
                continue
            item = losses[name]
            mem = memory[name]
            lines.append(_md([
                scenario, name,
                _span(item["old_task_loss_main"]),
                _span(item["old_task_loss_return"]),
                _span(item["probe_unchanged_loss_main"]),
                _span(item["probe_unchanged_loss_return"]),
                _span(mem["main_state_bytes"], 0),
                _span(mem["return_state_bytes"], 0),
                _span(mem["baseline_return_state_bytes"], 0),
                _f(mem["ratio_median"]),
                f"{mem['state_bytes_2x_rows']}/{mem['n']}",
                f"{mem['component_growth_rows']}/{mem['n']}"]))
    lines += ["", "Per-seed experienced/updates/prediction/replay/CPU and memory "
              "counters per arm (median over worlds; CPU and process RSS are "
              "shared-host/parallel and not citable).",
              _md(["scenario", "seed", "arm", "experiences", "own", "delivered",
                   "updates", "predictions", "replays", "organism_cpu_us",
                   "evaluation_cpu_us", "cpu_us", "state_bytes", "contexts",
                   "pairs", "log", "beliefs", "pend", "switches", "creates",
                   "evictions", "rejected", "decays", "changes", "peak_rss_kib"]),
              _md(["---"] * 25)]
    for entry in report["summary"]:
        for name in ARM_CONDITIONS:
            arms = entry["arms"][name]
            counters, mem = arms["counters"], arms["memory"]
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
                _int_or_na(arms["peak_rss_kib"]["median"])]))
    return "\n".join(lines)


def render_train_budget(report):
    lines = [
        f"split={report['split']} worlds={report['worlds']} seeds={report['seeds']} "
        f"chunks={report['chunks']} selected_main_checkpoint="
        f"{report['selection']['selected_main_checkpoint']} "
        f"non_saturated={report['selection']['non_saturated']}",
        "rule: " + report["rule"],
        "",
        "Fresh B_fresh rates on train change per world-seed.",
        _md(["world", "seed"] + [str(chunk) for chunk in report["chunks"]]),
        _md(["---"] * (2 + len(report["chunks"])))]
    for row in report["rows"]:
        lines.append(_md([row["world"], row["seed"]]
                         + [_f(row["rates"].get(str(chunk)))
                            for chunk in report["chunks"]]))
    lines += ["", "Train checkpoint summary.",
              _md(["chunk", "n", "other", "floor", "ceiling", "pooled"]),
              _md(["---"] * 6)]
    for chunk in report["chunks"]:
        item = report["selection"]["chunks"][str(chunk)]
        lines.append(_md([chunk, item["n"], item["other"], item["floor"],
                          item["ceiling"], _f(item["pooled"])]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.i1_nt4", description=__doc__)
    parser.add_argument("--mode", choices=("val", "train-budget"), default="val")
    parser.add_argument("--split", choices=SPLITS, default=None)
    parser.add_argument("--worlds", type=int, default=None)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--jobs", type=int, default=1,
                        help="parallel world workers (default 1)")
    parser.add_argument("--level", default=LEVEL)
    parser.add_argument("--main-checkpoint", type=int, default=MAIN_CHECKPOINT)
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    parser.add_argument("--markdown", default=None,
                        help="optional path to write the rendered report")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        if args.split == "test":
            raise ValueError("the test split is refused")
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        if args.mode == "train-budget":
            split = args.split or "train"
            report = train_budget(split, args.worlds if args.worlds is not None
                                  else TRAIN_WORLDS, seeds, args.jobs, args.commit,
                                  args.dirty, args.image)
            rendered = render_train_budget(report)
        else:
            split = args.split or "val"
            report = evaluate(split, args.worlds if args.worlds is not None else 10,
                              seeds, args.jobs, args.level, args.main_checkpoint,
                              args.commit, args.dirty, args.image)
            rendered = render_report(report)
    except ValueError as error:
        print(f"lab.i1_nt4: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    if args.markdown:
        target = Path(args.markdown)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
