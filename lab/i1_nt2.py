"""NT2 negative-transfer diagnosis on calibrated stage-6 tasks (``val`` only).

Reuses the existing minimal I1e resident (``_i1e_resident`` builders in
``lab.i1_life``), the frozen cal6 level (``lab.i1_calibration``) and the NT1
diagnostic copy helpers (``lab.i1_transfer_diag``).  It adds no learner,
forgetting or reset policy: variants are the existing builders and all
diagnostic ablations run on deep copies of the experienced minimal resident.
Identical observation order and budgets are verified by ordered SHA-256 hashes.
``test`` is refused by the API and the CLI; marked oracle/diagnostic controls
are never agent conditions.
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

from lab import i1_calibration as cal
from lab import i1_env, i1_life, i1_transfer_diag as td, skill_i0
from lab.env import SPLITS
from lab.skill import practice_items
from lab.skill_eval import _median
from lab.skill_i0 import I0Agent, TrueRules
from lab.skill_tasks import shortest_path

LEVEL = "detour6"
LIFE_VARIANTS = ("minimal", "with_skills", "minimal_extra")
CONDITIONS = ("fresh", "experienced_minimal", "minimal_extra", "with_skills",
              "remove_old_conflicting", "zero_old_knowledge",
              "diagnostic_model", "ceiling")
AGENT_CONDITIONS = ("fresh", "experienced_minimal", "minimal_extra", "with_skills")
DIAGNOSTIC_CONDITIONS = ("remove_old_conflicting", "zero_old_knowledge",
                         "diagnostic_model", "ceiling")
PRIVILEGED_CONDITIONS = ("remove_old_conflicting", "diagnostic_model", "ceiling")
ORACLE_CONDITIONS = ("remove_old_conflicting", "diagnostic_model", "ceiling")
DIFFERENCES = (
    "negative_transfer_minimal_minus_fresh",
    "extra_experiences_minimal_extra_minus_minimal",
    "skills_with_skills_minus_minimal_extra",
    "with_skills_minus_minimal",
    "remove_old_conflicting_minus_minimal",
    "zero_old_knowledge_minus_minimal",
    "diagnostic_model_minus_minimal",
)
VS_FRESH = tuple(name for name in CONDITIONS if name != "fresh")
VS_MINIMAL = tuple(name for name in CONDITIONS if name != "experienced_minimal")
STRATA = ("floor", "ceiling", "other")
KEY_PAIRED = ("experienced_minimal", "minimal_extra", "with_skills",
              "remove_old_conflicting", "zero_old_knowledge",
              "diagnostic_model")
KEY_VS_MINIMAL = ("fresh", "minimal_extra", "with_skills",
                  "remove_old_conflicting", "zero_old_knowledge",
                  "diagnostic_model")
ABLATION_DESCRIPTIONS = {
    "remove_old_conflicting": (
        "privileged diagnostic/oracle copy: replaces only agent.model with a "
        "deep-copied model whose stored exact entries contradicting the detour "
        "world (results/flips) are removed and affected ops marked dirty"),
    "zero_old_knowledge": (
        "diagnostic copy: replaces only agent.model with a fresh same-type model "
        "replaying the same 64 new observations"),
    "diagnostic_model": (
        "privileged diagnostic/oracle copy: replaces only agent.model with "
        "TrueRules(detour) and keeps the same limited planner"),
}
CALIBRATION = {"source": "cal6", "selected_level": "detour6",
               "train_fresh_rate": 0.6666666666666666,
               "val_fresh_rate": 0.4666666666666667,
               "range": [cal.LOW, cal.HIGH], "calibrated": True}
UNKNOWN = "unknown"


def _meta(name):
    return {"agent": name in AGENT_CONDITIONS,
            "diagnostic": name in DIAGNOSTIC_CONDITIONS,
            "privileged": name in PRIVILEGED_CONDITIONS,
            "oracle": name in ORACLE_CONDITIONS}


def _diff(left, right):
    if left is None or right is None:
        return None
    return left - right


def _stratum(fresh_rate):
    if fresh_rate is None:
        return "other"
    if fresh_rate <= 0.0:
        return "floor"
    if fresh_rate >= 1.0:
        return "ceiling"
    return "other"


def _paired_block(rates):
    return {
        "stratum": _stratum(rates["fresh"]),
        "fresh_rate": rates["fresh"],
        "vs_fresh": {name: _diff(rates[name], rates["fresh"])
                     for name in VS_FRESH},
        "vs_minimal": {name: _diff(rates[name], rates["experienced_minimal"])
                       for name in VS_MINIMAL},
    }


def _cpu_totals(s1, s2, s5, stage6):
    organism = (s1["cpu_us"] + s2["cpu_us"] + s5["cpu_us"]
                + stage6["counters"]["organism_cpu_us"])
    diagnostic = stage6["counters"]["diagnostic_cpu_us"]
    return {"organism_cpu_us": organism, "diagnostic_cpu_us": diagnostic,
            "cpu_us": organism + diagnostic}


def _stream_checks(life):
    base, skills, extra = life["minimal"], life["with_skills"], life["minimal_extra"]
    keys = ("actions_before_verification", "ticks_before_verification",
            "experiences_before_verification")
    checks = {
        "task_match": len({life[name]["stage5"]["task_stream_hash"]
                           for name in LIFE_VARIANTS}) <= 1,
        "pre_budget_match": all(
            life[name]["stage5"][key] == base["stage5"][key]
            for name in LIFE_VARIANTS for key in keys),
        "verification_match": (
            skills["stage5"]["verification_stream_hash"]
            == extra["stage5"]["verification_stream_hash"]
            and skills["stage5"]["full_stream_hash"]
            == extra["stage5"]["full_stream_hash"]
            and all(skills["stage5"][key] == extra["stage5"][key]
                    for key in ("verification_observations", "verification_updates",
                                "verification_actions", "verification_ticks",
                                "verification_experiences", "experiences",
                                "actions", "ticks"))),
        "verification_budget_match": all(
            skills["stage5"][key] == extra["stage5"][key]
            for key in ("verification_observations", "verification_actions",
                        "verification_ticks", "verification_experiences")),
        "stage6_skills_extra_match": (
            skills["stage6"]["observation_hash_experienced"]
            == extra["stage6"]["observation_hash_experienced"]),
        "stage6_minimal_skills_match": (
            base["stage6"]["observation_hash_experienced"]
            == skills["stage6"]["observation_hash_experienced"]),
        "stage6_minimal_extra_match": (
            base["stage6"]["observation_hash_experienced"]
            == extra["stage6"]["observation_hash_experienced"]),
        "stage6_budget_match": all(
            life[name]["stage6"]["counters"]["experiences"] == i1_life.NEW_LEARN
            and life[name]["stage6"]["counters"]["own"] == i1_life.NEW_LEARN
            for name in LIFE_VARIANTS),
        "fresh_hash_match": all(
            life[name]["stage6"]["observation_hash_match"]
            for name in LIFE_VARIANTS),
        "fresh_budget_match": all(
            life[name]["stage6"]["fresh"]["experiences"] == i1_life.NEW_LEARN
            and life[name]["stage6"]["fresh"]["own"] == i1_life.NEW_LEARN
            for name in LIFE_VARIANTS),
    }
    checks["required_ok"] = all(checks[key] for key in (
        "task_match", "pre_budget_match", "verification_match",
        "verification_budget_match", "stage6_skills_extra_match",
        "stage6_budget_match", "fresh_hash_match", "fresh_budget_match"))
    return checks


def _play_usage(agent, env, task):
    """Frozen task play with prediction mismatches and planner/skill usage."""
    agent.start_task()
    item, solved = task.start, task.start == task.goal
    actions = ticks = missing = wrong = nodes = max_tick = 0
    paths = {}
    while (not solved and actions < skill_i0.TASK_ACTIONS
           and ticks < skill_i0.TASK_TICKS):
        op = agent.decide(item, task.goal)
        used = int(getattr(agent, "last_nodes", 0) or 0)
        nodes += used
        max_tick = max(max_tick, used)
        path = getattr(agent, "last_path", None)
        if path is not None:
            paths[path] = paths.get(path, 0) + 1
        if op is not None:
            predicted = i1_life._raw_predict(agent, item, op)
            result = env.apply(item, op)
            if predicted is None:
                missing += 1
            elif predicted != result:
                wrong += 1
            item, actions = result, actions + 1
        ticks += 1
        solved = item == task.goal
    end = getattr(agent, "end_task", None)
    if end is not None:
        end()
    return {"solved": solved, "actions": actions, "ticks": ticks,
            "missing": missing, "wrong": wrong, "nodes": nodes,
            "max_tick_nodes": max_tick, "paths": paths}


def _measure(agent, env, tasks):
    """Frozen evaluation on a deep copy (never mutates the evaluated resident)."""
    started = time.process_time_ns()
    snapshot = copy.deepcopy(agent)
    before = {key: int(getattr(snapshot, key, 0) or 0)
              for key in ("skill_uses", "skill_plan_decisions", "fallback_decisions")}
    solved = actions = ticks = missing = wrong = nodes = max_tick = 0
    paths = {}
    for task in tasks:
        one = _play_usage(snapshot, env, task)
        solved += int(one["solved"])
        actions += one["actions"]
        ticks += one["ticks"]
        missing += one["missing"]
        wrong += one["wrong"]
        nodes += one["nodes"]
        max_tick = max(max_tick, one["max_tick_nodes"])
        for key, value in one["paths"].items():
            paths[key] = paths.get(key, 0) + value
    return {
        "solved": solved, "tasks": len(tasks),
        "solved_rate": solved / len(tasks) if tasks else None,
        "actions": actions, "ticks": ticks,
        "prediction_missing": missing, "prediction_mismatch": wrong,
        "nodes": nodes, "max_tick_nodes": max_tick, "plan_paths": paths,
        "skill_uses": int(getattr(snapshot, "skill_uses", 0) or 0) - before["skill_uses"],
        "skill_plan_decisions": (int(getattr(snapshot, "skill_plan_decisions", 0) or 0)
                                 - before["skill_plan_decisions"]),
        "fallback_decisions": (int(getattr(snapshot, "fallback_decisions", 0) or 0)
                               - before["fallback_decisions"]),
        "cpu_us": (time.process_time_ns() - started) / 1000.0,
    }


def _path_metrics(agent, env, tasks, paths):
    path = td._path_stats(agent, env, tasks, paths)
    return {"path_rate": path["path_rate"], "path_missing": path["missing"],
            "path_wrong": path["wrong"]}


def _probe_accuracy(agent, env, pairs):
    if not pairs:
        return None
    hits = sum(1 for item, op in pairs
               if i1_life._raw_predict(agent, item, op) == env.apply(item, op))
    return hits / len(pairs)


def _condition_metrics(name, agent, env, tasks, paths, precomputed=None):
    if precomputed is not None:
        metrics = dict(precomputed)
    else:
        metrics = _measure(agent, env, tasks)
        metrics.update(_path_metrics(agent, env, tasks, paths))
        state = td._model_state(agent, env)
        metrics.update({
            "known_exact": state["known_exact"],
            "conflicting_exact": state["conflicting_exact"],
            "contexts": state["contexts"], "active": state["active"],
            "switches": state["switches"],
            "skills_library": len(getattr(agent, "skills", ())),
        })
    metrics["diagnostic_cpu_us"] = metrics.get("cpu_us", 0.0)
    metrics.update(_meta(name))
    return metrics


def _filter_conflicting(agent, env):
    """Privileged diagnostic/oracle copy: drop contradicting stored exact entries.

    Changes only ``agent.model`` (to a filtered deep copy); every other attribute
    of the copy, including thinker/plan/cache/RNG/stats/budget/skills, is kept.
    """
    model = getattr(agent, "model", None)
    if model is None:
        return
    filtered = copy.deepcopy(model)
    if hasattr(filtered, "causes"):
        members = [cause.model for cause in filtered.causes]
    elif hasattr(filtered, "models"):
        members = list(filtered.models)
    else:
        members = [filtered]
    for member in members:
        results = getattr(member, "_results", None)
        if not isinstance(results, dict):
            continue
        for op, table in list(results.items()):
            for item in list(table):
                if env.apply(item, op) != table[item]:
                    del table[item]
            flips = getattr(member, "_flips", None)
            if isinstance(flips, dict) and isinstance(flips.get(op), dict):
                for item in list(flips[op]):
                    if item not in table:
                        del flips[op][item]
            dirty = getattr(member, "_dirty", None)
            if isinstance(dirty, set):
                dirty.add(op)
    agent.model = filtered


def _zero_old_knowledge(agent, env, seed, observations):
    """Diagnostic copy: replace only agent.model with a fresh replayed model."""
    copy_agent = copy.deepcopy(agent)
    fresh = i1_life._i1e_fresh_transition("minimal", env, seed)
    for item, op, result in observations:
        fresh.model.observe(item, op, result)
    copy_agent.model = fresh.model
    return copy_agent


def _diagnostic_model(agent, env):
    """Privileged diagnostic/oracle copy: replace only agent.model with TrueRules."""
    copy_agent = copy.deepcopy(agent)
    copy_agent.model = TrueRules(env)
    return copy_agent


def _build_conditions(resident, name, env, split, index, seed, probes, changed_probes,
                      assess_tasks, reverse_old, detour, tasks, paths):
    """Run the calibrated stage-6 adaptation and frozen measurements on one life."""
    agent = resident.transition
    old_unchanged = [pair for pair in probes if pair not in set(changed_probes)]
    old_changed = list(changed_probes)
    model_before = td._model_state(agent, detour)
    view_before = td._context_view(getattr(agent, "model", None))
    path_before = td._path_stats(agent, detour, tasks, paths)
    task_before = i1_life._frozen_rate(agent, env, assess_tasks, reverse_old)
    probe_u_before = _probe_accuracy(agent, env.changed, old_unchanged)
    probe_c_before = _probe_accuracy(agent, env.changed, old_changed)
    skills_before = len(getattr(agent, "skills", ()))
    skill_uses0 = int(getattr(agent, "skill_uses", 0) or 0)
    before = _measure(agent, detour, tasks)
    before.update({"path_rate": path_before["path_rate"],
                   "path_missing": path_before["missing"],
                   "path_wrong": path_before["wrong"],
                   "known_exact": model_before["known_exact"],
                   "conflicting_exact": model_before["conflicting_exact"],
                   "contexts": model_before["contexts"],
                   "skills_library": skills_before})
    fresh_zero = i1_life._i1e_fresh_transition(name, detour, seed)
    fresh_before = _measure(fresh_zero, detour, tasks)
    eval_cpu_us = before["cpu_us"] + fresh_before["cpu_us"]
    curve = [{"experiences": 0, "solved_rate": before["solved_rate"],
              "solved": before["solved"],
              "fresh_solved_rate": fresh_before["solved_rate"],
              "fresh_solved": fresh_before["solved"]}]
    acquirer = i1_life._make_acquirer("gap_voi", seed, agent)
    state = tasks[0].start if tasks else sorted(practice_items(split, index))[0]
    observations, meter = [], []
    counts_before = i1_life._counts(agent)
    replay0 = i1_life._replays(agent)
    wrong_pred = conflicts = context_changes = 0
    first_wrong = first_conflict = None
    fresh = fresh_measure = fresh_counts = fresh_stream = None
    after = None
    while len(observations) < i1_life.NEW_CHUNKS[-1]:
        started = time.process_time_ns()
        choice = acquirer.choose(state)
        result = detour.apply(state, choice)
        predicted = i1_life._raw_predict(agent, state, choice)
        if predicted != result:
            wrong_pred += 1
            if first_wrong is None:
                first_wrong = len(observations) + 1
        stored = i1_life._model_exact(getattr(agent, "model", None), state, choice)
        if stored is not None and stored != result:
            conflicts += 1
            if first_conflict is None:
                first_conflict = len(observations) + 1
        view_a = td._context_view(getattr(agent, "model", None))
        if hasattr(agent, "stats"):
            agent.stats["lived"] += 1
        acquirer.observe(state, choice, result)
        i1_life._observe_source(agent, state, choice, result, "own")
        view_b = td._context_view(getattr(agent, "model", None))
        if (view_b["contexts"], view_b["active"], view_b["switches"]) != (
                view_a["contexts"], view_a["active"], view_a["switches"]):
            context_changes += 1
        observations.append((state, choice, result))
        state = result
        meter.append(time.process_time_ns() - started)
        if len(observations) in i1_life.NEW_CHUNKS:
            chunk_measure = _measure(agent, detour, tasks)
            fresh = i1_life._i1e_fresh_transition(name, detour, seed)
            fresh_stream = []
            for item, op, outcome in observations:
                if hasattr(fresh, "stats"):
                    fresh.stats["lived"] += 1
                i1_life._observe_source(fresh, item, op, outcome, "own")
                fresh_stream.append((item, op, outcome))
            fresh_measure = _measure(fresh, detour, tasks)
            eval_cpu_us += chunk_measure["cpu_us"] + fresh_measure["cpu_us"]
            if i1_life._observation_hash(observations) != i1_life._observation_hash(
                    fresh_stream):
                raise RuntimeError("fresh stage6 observation stream differs from experienced")
            curve.append({"experiences": len(observations),
                          "solved_rate": chunk_measure["solved_rate"],
                          "solved": chunk_measure["solved"],
                          "fresh_solved_rate": fresh_measure["solved_rate"],
                          "fresh_solved": fresh_measure["solved"]})
            if len(observations) == i1_life.NEW_CHUNKS[-1]:
                after = chunk_measure
                fresh_counts = i1_life._counts(fresh)
    observed_hash = i1_life._observation_hash(observations)
    fresh_hash = i1_life._observation_hash(fresh_stream)
    if observed_hash != fresh_hash:
        raise RuntimeError("fresh stage6 observation stream hash differs")
    model_after = td._model_state(agent, detour)
    view_after = td._context_view(getattr(agent, "model", None))
    path_after = td._path_stats(agent, detour, tasks, paths)
    task_after = i1_life._frozen_rate(agent, env, assess_tasks, reverse_old)
    probe_u_after = _probe_accuracy(agent, env.changed, old_unchanged)
    probe_c_after = _probe_accuracy(agent, env.changed, old_changed)
    skills_after = len(getattr(agent, "skills", ()))
    counts_after = i1_life._counts(agent)
    delta = {key: counts_after[key] - counts_before[key] for key in i1_life.STAT_KEYS}
    raw_fresh_rate = fresh_measure["solved_rate"]
    recovery = next((entry["experiences"] for entry in curve
                     if entry["solved_rate"] is not None
                     and entry["solved_rate"] >= i1_life.NEW_TARGET), None)
    fresh_recovery = next((entry["experiences"] for entry in curve
                           if entry["fresh_solved_rate"] is not None
                           and entry["fresh_solved_rate"] >= i1_life.NEW_TARGET), None)
    match_fresh = next((entry["experiences"] for entry in curve
                        if raw_fresh_rate is not None
                        and entry["solved_rate"] is not None
                        and entry["solved_rate"] >= raw_fresh_rate), None)
    after.update({"path_rate": path_after["path_rate"],
                  "path_missing": path_after["missing"],
                  "path_wrong": path_after["wrong"],
                  "known_exact": model_after["known_exact"],
                  "conflicting_exact": model_after["conflicting_exact"],
                  "contexts": model_after["contexts"],
                  "active": model_after["active"],
                  "switches": model_after["switches"],
                  "skills_library": skills_after})
    fresh_measure = dict(fresh_measure)
    fresh_measure.update({
        "experiences": len(observations),
        "own": int((fresh_counts or {}).get("own", 0)),
        "delivered": int((fresh_counts or {}).get("delivered", 0)),
        "updates": int((fresh_counts or {}).get("updates", 0)),
        "predictions": int((fresh_counts or {}).get("predictions", 0)),
        "lived": int((fresh_counts or {}).get("lived", 0)),
        "replays": i1_life._replays(fresh) if fresh is not None else 0,
        "observation_hash_experienced": observed_hash,
        "observation_hash_fresh": fresh_hash,
        "observation_hash_match": observed_hash == fresh_hash,
    })
    fresh_path = td._path_stats(fresh, detour, tasks, paths)
    fresh_state = td._model_state(fresh, detour)
    fresh_measure.update({"path_rate": fresh_path["path_rate"],
                          "path_missing": fresh_path["missing"],
                          "path_wrong": fresh_path["wrong"],
                          "known_exact": fresh_state["known_exact"],
                          "conflicting_exact": fresh_state["conflicting_exact"],
                          "contexts": fresh_state["contexts"],
                          "active": fresh_state["active"],
                          "switches": fresh_state["switches"],
                          "skills_library": len(getattr(fresh, "skills", ()))})
    acquisition_cpu_us = sum(meter) / 1000.0
    stage6 = {
        "level": "detour6", "tasks": len(tasks),
        "before": before, "after": after, "curve": curve,
        "recovery_experiences": recovery,
        "fresh_recovery_experiences": fresh_recovery,
        "match_fresh_experiences": match_fresh,
        "target": i1_life.NEW_TARGET,
        "fresh": fresh_measure,
        "observation_hash_experienced": observed_hash,
        "observation_hash_fresh": fresh_hash,
        "observation_hash_match": observed_hash == fresh_hash,
        "acquisition": {
            "experiences": len(observations),
            "own": delta["own"], "delivered": delta["delivered"],
            "updates": delta["updates"], "predictions": delta["predictions"],
            "wrong_predictions": wrong_pred, "first_wrong_prediction": first_wrong,
            "conflicts": conflicts, "first_conflict": first_conflict,
            "context_changes": context_changes,
            "model_before": model_before, "model_after": model_after,
            "view_before": view_before, "view_after": view_after,
            "path_before": path_before, "path_after": path_after,
            "skill_uses": int(getattr(agent, "skill_uses", 0) or 0) - skill_uses0,
            "cpu_us": acquisition_cpu_us,
        },
        "retention": {
            "old_task_before": task_before, "old_task_after": task_after,
            "old_unchanged_before": probe_u_before,
            "old_unchanged_after": probe_u_after,
            "old_changed_before": probe_c_before,
            "old_changed_after": probe_c_after,
            "skills_library_before": skills_before,
            "skills_library_after": skills_after,
        },
        "counters": {
            "experiences": delta["lived"], "own": delta["own"],
            "delivered": delta["delivered"], "updates": delta["updates"],
            "predictions": delta["predictions"],
            "replays": i1_life._replays(agent) - replay0,
            "acquisition_cpu_us": acquisition_cpu_us,
            "eval_cpu_us": eval_cpu_us,
            "organism_cpu_us": acquisition_cpu_us,
            "diagnostic_cpu_us": eval_cpu_us,
            "cpu_us": acquisition_cpu_us + eval_cpu_us,
        },
    }
    return stage6, observations, fresh, after


def _run_world(split, index, seeds, level):
    env = i1_env.world(split, index)
    stream = i1_env.knowledge_stream(split, index, i1_env.KNOWLEDGE)
    heldout = i1_env.heldout_pairs(split, index, i1_env.HELDOUT)
    pool = i1_env.a_tasks(split, index, i1_env.A_TASKS + i1_env.A_ASSESS, env.rules)
    life_tasks, assess_tasks = pool[:i1_env.A_TASKS], pool[i1_env.A_TASKS:
                                                         i1_env.A_TASKS + i1_env.A_ASSESS]
    reverse_old = i1_life._reverse(env.rules)
    probes = i1_env.heldout_pairs(split, index, i1_life.CHANGE_PROBES)
    changed_probes = [pair for pair in probes
                      if env.rules.apply(*pair) != env.changed.apply(*pair)]
    pool_items = sorted(practice_items(split, index))
    detour = cal.task_world(level, split, index)
    tasks = cal.tasks_for_level(level, split, index, i1_life.NEW_TASKS)
    paths = [shortest_path(detour, task.start, task.goal) or [] for task in tasks]
    rows = []
    for seed in seeds:
        life, agents, fresh_agents, observations_by_name = {}, {}, {}, {}
        cached = {}
        for name in LIFE_VARIANTS:
            resident = i1_life._i1e_resident(name, env, seed)
            samples = []
            start_item = pool_items[seed % len(pool_items)]
            start_counts = i1_life._counts(resident.transition)
            replay0 = i1_life._replays(resident.transition)
            s1 = i1_life._stage1(resident, env, stream, heldout, learn=True,
                                 start_item=start_item, source="delivered",
                                 cpu_samples=samples)
            trajectories = resident.skill_trajectories if resident.use_skills else None
            s2 = i1_life._stage2(resident, env, life_tasks, reverse_old, source="own",
                                 cpu_samples=samples, trajectories=trajectories)
            s2["assess_tasks"] = len(assess_tasks)
            s2["assess_after"] = i1_life._checkpoint(
                resident.transition, env, assess_tasks, reverse_old)
            s2["assess_fresh"] = i1_life._checkpoint(
                i1_life._i1e_fresh_transition(name, env, seed), env, assess_tasks,
                reverse_old)
            if resident.use_skills:
                s2["skills_initial"] = i1_life._learn_skills_stage(resident, samples)
            saved_skills = None
            disabled = False
            extra_control, skills_log = {}, []
            if resident.use_skills:
                saved_skills = tuple(getattr(resident.transition, "skills", ()))
                resident.transition.skills = ()
                disabled = True
            post = None
            if name == "with_skills":
                def post(agent, changed, tasks, _saved=saved_skills,
                         _control=extra_control, _log=skills_log, _res=resident,
                         _samples=samples):
                    if _saved is not None:
                        _res.transition.skills = _saved
                    matched = copy.deepcopy(_res)
                    if hasattr(matched.transition, "skills"):
                        matched.transition.skills = ()
                    matched.use_skills = False
                    extra = []
                    stats = i1_life._learn_skills_stage(
                        _res, _samples, env=changed,
                        start=(tasks[0].start if tasks else None),
                        observations=extra)
                    _log.append(stats)
                    _control["verification_stream"] = list(extra)
                    matched_before = i1_life._counts(matched.transition)
                    started = time.process_time_ns()
                    matched_received = []
                    for item, op, result in extra:
                        if hasattr(matched.transition, "stats"):
                            matched.transition.stats["lived"] += 1
                        i1_life._observe_source(matched.transition, item, op,
                                                result, "own")
                        matched_received.append((item, op, result))
                    matched_cpu_us = (time.process_time_ns() - started) / 1000.0
                    matched_after = i1_life._counts(matched.transition)
                    _control["matched"] = matched
                    return {
                        "observations": extra, "matched": matched,
                        "matched_received": matched_received,
                        "matched_delta": {key: matched_after[key] - matched_before[key]
                                          for key in i1_life.STAT_KEYS},
                        "verification_cpu_us": float(stats.get("cpu_us", 0.0)),
                        "matched_cpu_us": matched_cpu_us,
                        "stream_hash_match": (
                            i1_life._observation_hash(extra)
                            == i1_life._observation_hash(matched_received))}
            elif name == "minimal_extra":
                def post(agent, changed, tasks, _cache=cached, _samples=samples):
                    got = _cache.get("with_skills")
                    if got is None:
                        raise RuntimeError("minimal_extra requires with_skills")
                    stream = list(got["verification_stream"])
                    received = []
                    started = time.process_time_ns()
                    for item, op, result in stream:
                        if hasattr(agent, "stats"):
                            agent.stats["lived"] += 1
                        i1_life._observe_source(agent, item, op, result, "own")
                        received.append((item, op, result))
                    cpu_us = (time.process_time_ns() - started) / 1000.0
                    if cpu_us:
                        _samples.append(cpu_us)
                    if i1_life._observation_hash(stream) != i1_life._observation_hash(
                            received):
                        raise RuntimeError("minimal_extra verification stream mismatch")
                    return {"observations": stream, "received": received,
                            "verification_cpu_us": cpu_us, "stream_hash_match": True}
            try:
                s5 = i1_life._stage5(
                    resident, env, split, index, seed, probes, cpu_samples=samples,
                    trajectories=trajectories,
                    fresh_builder=(lambda w_env, n=name, s=seed:
                                   i1_life._i1e_fresh_transition(n, w_env, s)),
                    post_tasks=post)
            finally:
                if disabled:
                    resident.transition.skills = saved_skills
            if name == "with_skills":
                cached["with_skills"] = {
                    "verification_stream": list(extra_control.get(
                        "verification_stream", [])),
                    "task_stream_hash": s5["task_stream_hash"],
                    "verification_stream_hash": s5["verification_stream_hash"],
                    "full_stream_hash": s5["full_stream_hash"]}
            stage6, observations, fresh_agent, _ = _build_conditions(
                resident, name, env, split, index, seed, probes, changed_probes,
                assess_tasks, reverse_old, detour, tasks, paths)
            stage6["level"] = level
            end_counts = i1_life._counts(resident.transition)
            total_delta = {key: end_counts[key] - start_counts[key]
                           for key in i1_life.STAT_KEYS}
            life[name] = {
                "architecture": i1_life._i1e_signature(resident),
                "fresh_architecture": i1_life._i1e_signature(
                    i1_life._i1e_resident(name, env, seed, fresh=True)),
                "use_skills": bool(getattr(resident, "use_skills", False)),
                "stage1": s1, "stage2": s2, "stage5": s5, "stage6": stage6,
                "skills": ({"library": len(getattr(resident.transition, "skills", ())),
                            "uses": int(getattr(resident.transition, "skill_uses", 0)),
                            "skill_plan_decisions": int(getattr(
                                resident.transition, "skill_plan_decisions", 0)),
                            "fallback_decisions": int(getattr(
                                resident.transition, "fallback_decisions", 0)),
                            "log": skills_log} if resident.use_skills else None),
                "counter_totals": {
                    "experiences": total_delta["lived"], "own": total_delta["own"],
                    "delivered": total_delta["delivered"],
                    "updates": total_delta["updates"],
                    "predictions": total_delta["predictions"],
                    "replays": i1_life._replays(resident.transition) - replay0,
                    **_cpu_totals(s1, s2, s5, stage6),
                    "state_bytes": len(pickle.dumps(resident)),
                    "memory": i1_life._memory_i1c(resident),
                },
            }
            agents[name] = resident.transition
            fresh_agents[name] = fresh_agent
            observations_by_name[name] = observations
        base, skills = life["minimal"], life["with_skills"]
        checks = _stream_checks(life)
        if not checks["required_ok"]:
            raise RuntimeError("compared variants differ in observation streams/budgets")
        hashes = {
            "task_stream_hash": base["stage5"]["task_stream_hash"],
            "verification_stream_hash": skills["stage5"]["verification_stream_hash"],
            "full_stream_hash": skills["stage5"]["full_stream_hash"],
            "stage6_hash_minimal": base["stage6"]["observation_hash_experienced"],
            "stage6_hash_with_skills": skills["stage6"]["observation_hash_experienced"],
            "task_match": checks["task_match"],
            "budget_match": checks["pre_budget_match"],
            "pre_budget_match": checks["pre_budget_match"],
            "verification_match": checks["verification_match"],
            "verification_budget_match": checks["verification_budget_match"],
            "stage6_match": checks["stage6_skills_extra_match"],
            "stage6_skills_extra_match": checks["stage6_skills_extra_match"],
            "stage6_minimal_skills_match": checks["stage6_minimal_skills_match"],
            "stage6_minimal_extra_match": checks["stage6_minimal_extra_match"],
            "stage6_budget_match": checks["stage6_budget_match"],
            "fresh_hash_match": checks["fresh_hash_match"],
            "fresh_budget_match": checks["fresh_budget_match"],
            "required_ok": checks["required_ok"],
        }
        minimal_agent = agents["minimal"]
        remove_agent = copy.deepcopy(minimal_agent)
        _filter_conflicting(remove_agent, detour)
        zero_agent = _zero_old_knowledge(minimal_agent, detour, seed,
                                         observations_by_name["minimal"])
        diag_agent = _diagnostic_model(minimal_agent, detour)
        ceiling_agent = I0Agent(TrueRules(detour), seed)
        cond_agents = {
            "fresh": fresh_agents["minimal"],
            "experienced_minimal": minimal_agent,
            "minimal_extra": agents["minimal_extra"],
            "with_skills": agents["with_skills"],
            "remove_old_conflicting": remove_agent,
            "zero_old_knowledge": zero_agent,
            "diagnostic_model": diag_agent,
            "ceiling": ceiling_agent,
        }
        precomputed = {
            "fresh": life["minimal"]["stage6"]["fresh"],
            "experienced_minimal": life["minimal"]["stage6"]["after"],
            "minimal_extra": life["minimal_extra"]["stage6"]["after"],
            "with_skills": life["with_skills"]["stage6"]["after"],
        }
        conditions = {name: _condition_metrics(
            name, cond_agents[name], detour, tasks, paths, precomputed.get(name))
                      for name in CONDITIONS}
        rates = {name: conditions[name]["solved_rate"] for name in CONDITIONS}
        differences = {
            "negative_transfer_minimal_minus_fresh": _diff(
                rates["experienced_minimal"], rates["fresh"]),
            "extra_experiences_minimal_extra_minus_minimal": _diff(
                rates["minimal_extra"], rates["experienced_minimal"]),
            "skills_with_skills_minus_minimal_extra": _diff(
                rates["with_skills"], rates["minimal_extra"]),
            "with_skills_minus_minimal": _diff(
                rates["with_skills"], rates["experienced_minimal"]),
            "remove_old_conflicting_minus_minimal": _diff(
                rates["remove_old_conflicting"], rates["experienced_minimal"]),
            "zero_old_knowledge_minus_minimal": _diff(
                rates["zero_old_knowledge"], rates["experienced_minimal"]),
            "diagnostic_model_minus_minimal": _diff(
                rates["diagnostic_model"], rates["experienced_minimal"]),
        }
        paired = _paired_block(rates)
        rows.append({"world": index, "seed": seed, "level": level,
                     "tasks": len(tasks), "life": life, "conditions": conditions,
                     "differences": differences, "paired": paired,
                     "hashes": hashes})
    return rows


def _stat(values):
    present = [value for value in values if value is not None]
    if not present:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": _median(present), "min": min(present), "max": max(present),
            "n": len(present)}


def _summarize(rows, seeds):
    out = []
    for seed in seeds:
        group = [row for row in rows if row["seed"] == seed]
        conditions = {}
        for name in CONDITIONS:
            values = [row["conditions"][name] for row in group]
            entry = {}
            for key in ("solved_rate", "path_rate", "prediction_mismatch",
                        "known_exact", "conflicting_exact", "contexts",
                        "nodes", "skill_uses", "skill_plan_decisions",
                        "fallback_decisions", "skills_library",
                        "diagnostic_cpu_us"):
                entry[key] = _stat([value.get(key) for value in values])
            entry.update(_meta(name))
            conditions[name] = entry
        variants = {}
        for name in LIFE_VARIANTS:
            values = [row["life"][name] for row in group]
            stage6 = [value["stage6"] for value in values]
            variants[name] = {
                "before_rate": _stat([v["before"]["solved_rate"] for v in stage6]),
                "after_rate": _stat([v["after"]["solved_rate"] for v in stage6]),
                "fresh_rate": _stat([v["fresh"]["solved_rate"] for v in stage6]),
                "recovery_experiences": _stat(
                    [v["recovery_experiences"] for v in stage6]),
                "match_fresh_experiences": _stat(
                    [v["match_fresh_experiences"] for v in stage6]),
                "old_task_before": _stat(
                    [v["retention"]["old_task_before"] for v in stage6]),
                "old_task_after": _stat(
                    [v["retention"]["old_task_after"] for v in stage6]),
                "old_unchanged_after": _stat(
                    [v["retention"]["old_unchanged_after"] for v in stage6]),
                "old_changed_after": _stat(
                    [v["retention"]["old_changed_after"] for v in stage6]),
                "skills_library": _stat([v["skills"]["library"] if v["skills"] else 0
                                         for v in values]),
                "experiences": _stat([v["counter_totals"]["experiences"]
                                      for v in values]),
                "updates": _stat([v["counter_totals"]["updates"] for v in values]),
                "predictions": _stat([v["counter_totals"]["predictions"]
                                      for v in values]),
                "replays": _stat([v["counter_totals"]["replays"] for v in values]),
                "organism_cpu_us": _stat([v["counter_totals"]["organism_cpu_us"]
                                          for v in values]),
                "diagnostic_cpu_us": _stat([v["counter_totals"]["diagnostic_cpu_us"]
                                            for v in values]),
                "cpu_us": _stat([v["counter_totals"]["cpu_us"] for v in values]),
                "state_bytes": _stat([v["counter_totals"]["state_bytes"]
                                      for v in values]),
                "curve": {str(entry["experiences"]): _stat(
                    [next((point["solved_rate"] for point in v["curve"]
                           if point["experiences"] == entry["experiences"]), None)
                     for v in stage6])
                    for entry in stage6[0]["curve"]} if stage6 else {},
            }
        differences = {name: _stat([row["differences"][name] for row in group])
                       for name in DIFFERENCES}

        def paired_stats(subset):
            return {
                "n": len(subset),
                "vs_fresh": {name: _stat([row["paired"]["vs_fresh"][name]
                                          for row in subset])
                             for name in VS_FRESH},
                "vs_minimal": {name: _stat([row["paired"]["vs_minimal"][name]
                                            for row in subset])
                               for name in VS_MINIMAL},
            }

        paired = {"all": paired_stats(group),
                  "by_stratum": {
                      stratum: paired_stats(
                          [row for row in group
                           if row["paired"]["stratum"] == stratum])
                      for stratum in STRATA}}
        out.append({"seed": seed, "runs": len(group), "conditions": conditions,
                    "variants": variants, "differences": differences,
                    "paired": paired,
                    "hashes_ok": all(row["hashes"]["required_ok"]
                                     for row in group)})
    return out


def evaluate(split="val", worlds=5, seeds=(0, 1, 2), workers=1, level=LEVEL,
             commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    """Run NT2 on train/val only; ``test`` is refused."""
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
    return {
        "experiment": "nt2", "split": split, "worlds": worlds,
        "seeds": list(seeds), "level": level, "level_calibrated": level == LEVEL,
        "calibration": CALIBRATION, "life_variants": list(LIFE_VARIANTS),
        "conditions": list(CONDITIONS), "agents": list(AGENT_CONDITIONS),
        "diagnostic": list(DIAGNOSTIC_CONDITIONS),
        "privileged": list(PRIVILEGED_CONDITIONS),
        "oracle": list(ORACLE_CONDITIONS), "strata": list(STRATA),
        "vs_fresh": list(VS_FRESH), "vs_minimal": list(VS_MINIMAL),
        "ablation_descriptions": dict(ABLATION_DESCRIPTIONS), "workers": workers,
        "differences": list(DIFFERENCES),
        "settings": {
            "knowledge": i1_env.KNOWLEDGE, "heldout": i1_env.HELDOUT,
            "a_tasks": i1_env.A_TASKS, "a_assess": i1_env.A_ASSESS,
            "change_probes": i1_life.CHANGE_PROBES,
            "change_tasks": i1_life.CHANGE_TASKS,
            "change_target": i1_life.CHANGE_TARGET,
            "new_learn": i1_life.NEW_LEARN, "new_tasks": i1_life.NEW_TASKS,
            "new_chunks": list(i1_life.NEW_CHUNKS),
            "new_target": i1_life.NEW_TARGET,
            "task_actions": skill_i0.TASK_ACTIONS,
            "task_ticks": skill_i0.TASK_TICKS,
            "task_budget": skill_i0.BUDGET,
            "acquisition": "gap_voi",
            "life_variants": list(LIFE_VARIANTS),
            "calibration_range": [cal.LOW, cal.HIGH]},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started_cpu,
        "rows": rows, "summary": _summarize(rows, seeds),
    }


def _f(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def _span(stat, digits=3):
    if stat["median"] is None:
        return "-"
    if stat["min"] == stat["max"]:
        return f"{stat['min']:.{digits}f}"
    return f"{stat['min']:.{digits}f}..{stat['max']:.{digits}f}"


def _int_or_na(value):
    return "n/a" if value is None else str(int(value))


def _md(cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def render_report(report):
    """Deterministic markdown tables rendered from the run JSON."""
    lines = [f"split={report['split']} worlds={report['worlds']} "
             f"seeds={report['seeds']} level={report['level']} "
             f"calibrated={report['level_calibrated']} "
             f"variants={report['life_variants']} conditions={report['conditions']}"]
    lines += ["", "Condition roles (marked diagnostics/oracles are never agent arms): "
              + ", ".join(f"{name} agent={'yes' if _meta(name)['agent'] else 'no'} "
                          f"diagnostic={'yes' if _meta(name)['diagnostic'] else 'no'} "
                          f"privileged={'yes' if _meta(name)['privileged'] else 'no'} "
                          f"oracle={'yes' if _meta(name)['oracle'] else 'no'}"
                          for name in CONDITIONS) + "."]
    lines += ["", "Condition solved rate per world-seed.",
              _md(["world", "seed"] + list(CONDITIONS)),
              _md(["---"] * (2 + len(CONDITIONS)))]
    for row in report["rows"]:
        lines.append(_md([row["world"], row["seed"]]
                         + [_f(row["conditions"][name]["solved_rate"])
                            for name in CONDITIONS]))
    lines += ["", "Paired differences vs fresh per world-seed (condition minus fresh; "
              "stratum fresh=0 floor / fresh=1 ceiling / other).",
              _md(["world", "seed", "stratum", "fresh"] + list(VS_FRESH)),
              _md(["---"] * (4 + len(VS_FRESH)))]
    for row in report["rows"]:
        paired = row["paired"]
        lines.append(_md([row["world"], row["seed"], paired["stratum"],
                          _f(paired["fresh_rate"])]
                         + [_f(paired["vs_fresh"][name]) for name in VS_FRESH]))
    lines += ["", "Paired differences vs experienced minimal per world-seed "
              "(condition minus experienced_minimal).",
              _md(["world", "seed", "stratum"] + list(VS_MINIMAL)),
              _md(["---"] * (3 + len(VS_MINIMAL)))]
    for row in report["rows"]:
        paired = row["paired"]
        lines.append(_md([row["world"], row["seed"], paired["stratum"]]
                         + [_f(paired["vs_minimal"][name]) for name in VS_MINIMAL]))
    lines += ["", "Before/after adaptation, recovery and retention per world-seed.",
              _md(["world", "seed", "variant", "before", "after", "fresh_after",
                   "curve", "recovery", "match_fresh", "old_task_b",
                   "old_task_a", "old_unch_b", "old_unch_a", "old_chg_b",
                   "old_chg_a", "skill_lib_b", "skill_lib_a", "conflicts_b",
                   "conflicts_a", "mismatch_a", "path_a", "nodes_a", "sk_uses_a"]),
              _md(["---"] * 23)]
    for row in report["rows"]:
        for name in LIFE_VARIANTS:
            stage = row["life"][name]["stage6"]
            after = stage["after"]
            retention = stage["retention"]
            curve = ",".join(f"{point['experiences']}:"
                             f"{_f(point['solved_rate'], 2)}"
                             for point in stage["curve"])
            lines.append(_md([
                row["world"], row["seed"], name,
                _f(stage["before"]["solved_rate"]),
                _f(after["solved_rate"]),
                _f(stage["fresh"]["solved_rate"]), curve,
                _int_or_na(stage["recovery_experiences"]),
                _int_or_na(stage["match_fresh_experiences"]),
                _f(retention["old_task_before"]),
                _f(retention["old_task_after"]),
                _f(retention["old_unchanged_before"]),
                _f(retention["old_unchanged_after"]),
                _f(retention["old_changed_before"]),
                _f(retention["old_changed_after"]),
                retention["skills_library_before"],
                retention["skills_library_after"],
                stage["acquisition"]["model_before"]["conflicting_exact"],
                stage["acquisition"]["model_after"]["conflicting_exact"],
                after["prediction_mismatch"], _f(after["path_rate"]),
                after["nodes"], after["skill_uses"]]))
    lines += ["", "Condition diagnostics per world-seed (CPU is diagnostic-copy CPU).",
              _md(["world", "seed", "condition", "solved", "path", "missing",
                   "wrong", "known", "conflict", "contexts", "nodes",
                   "skill_uses", "skill_lib", "diag_cpu_us", "agent",
                   "diagnostic", "privileged", "oracle"]),
              _md(["---"] * 18)]
    for row in report["rows"]:
        for name in CONDITIONS:
            item = row["conditions"][name]
            lines.append(_md([
                row["world"], row["seed"], name, _f(item["solved_rate"]),
                _f(item["path_rate"]), item["path_missing"], item["path_wrong"],
                item["known_exact"], item["conflicting_exact"], item["contexts"],
                item["nodes"], item["skill_uses"], item["skills_library"],
                f"{item.get('diagnostic_cpu_us', 0.0):.1f}",
                "yes" if item["agent"] else "no",
                "yes" if item["diagnostic"] else "no",
                "yes" if item["privileged"] else "no",
                "yes" if item["oracle"] else "no"]))
    lines += ["", "Per-seed medians and per-world ranges (no CI claimed; "
              "differences < 0.2 are inconclusive).",
              _md(["seed", "condition", "median", "range", "path_median",
                   "path_range", "nodes_median", "skill_uses_median",
                   "skill_lib_median", "diag_cpu_us_median", "oracle"]),
              _md(["---"] * 11)]
    for entry in report["summary"]:
        for name in CONDITIONS:
            item = entry["conditions"][name]
            lines.append(_md([
                entry["seed"], name, _f(item["solved_rate"]["median"]),
                _span(item["solved_rate"]), _f(item["path_rate"]["median"]),
                _span(item["path_rate"]), _f(item["nodes"]["median"], 1),
                _f(item["skill_uses"]["median"], 1),
                _f(item["skills_library"]["median"], 1),
                _f(item["diagnostic_cpu_us"]["median"], 1),
                "yes" if item["oracle"] else "no"]))
    lines += ["", "Per-seed life counters and differences (medians over worlds, "
              "ranges; organism CPU and diagnostic-copy CPU reported separately; "
              "shared-host CPU not citable).",
              _md(["seed", "variant", "before", "after", "fresh", "experiences",
                   "own", "updates", "predictions", "replays",
                   "organism_cpu_us", "diagnostic_cpu_us", "cpu_us",
                   "state_bytes", "recovery", "old_task_after", "skills_lib"]),
              _md(["---"] * 17)]
    for entry in report["summary"]:
        for name in LIFE_VARIANTS:
            item = entry["variants"][name]
            lines.append(_md([
                entry["seed"], name, _span(item["before_rate"]),
                _span(item["after_rate"]), _span(item["fresh_rate"]),
                _span(item["experiences"], 0), _span(item["experiences"], 0),
                _span(item["updates"], 0), _span(item["predictions"], 0),
                _span(item["replays"], 0),
                _f(item["organism_cpu_us"]["median"], 1),
                _f(item["diagnostic_cpu_us"]["median"], 1),
                _f(item["cpu_us"]["median"], 1),
                _f(item["state_bytes"]["median"], 0),
                _span(item["recovery_experiences"], 0),
                _span(item["old_task_after"]),
                _span(item["skills_library"], 0)]))
    lines += ["", "Per-seed paired effects (condition minus baseline, median "
              "and range over worlds).",
              _md(["seed"] + list(DIFFERENCES)),
              _md(["---"] * (1 + len(DIFFERENCES)))]
    for entry in report["summary"]:
        lines.append(_md([entry["seed"]] + [
            f"{_f(entry['differences'][name]['median'])} "
            f"({_span(entry['differences'][name])})"
            for name in DIFFERENCES]))
    for title, key, names in (
            ("Per-seed paired vs fresh by stratum (floor fresh=0 / ceiling "
             "fresh=1 / other).", "vs_fresh", KEY_PAIRED),
            ("Per-seed paired vs experienced minimal by stratum.",
             "vs_minimal", KEY_VS_MINIMAL)):
        lines += ["", title,
                  _md(["seed", "stratum", "n"] + [f"{name}-base" for name in names]),
                  _md(["---"] * (3 + len(names)))]
        for entry in report["summary"]:
            for stratum in STRATA:
                group = entry["paired"]["by_stratum"][stratum]
                lines.append(_md([
                    entry["seed"], stratum, group["n"]]
                    + [f"{_f(group[key][name]['median'])} "
                       f"({_span(group[key][name])})" for name in names]))
    lines += ["", "Hash-checked streams and budgets per world-seed.",
              _md(["world", "seed", "task_match", "pre_budget_match",
                   "verification_match", "verification_budget_match",
                   "stage6_skills_extra_match", "stage6_minimal_skills_match",
                   "stage6_minimal_extra_match", "stage6_budget_match",
                   "fresh_hash_match", "fresh_budget_match", "required_ok",
                   "task_hash", "verification_hash", "full_hash",
                   "stage6_min", "stage6_skills"]),
              _md(["---"] * 18)]
    for row in report["rows"]:
        hashes = row["hashes"]
        lines.append(_md([
            row["world"], row["seed"]]
            + ["yes" if hashes[key] else "NO" for key in (
                "task_match", "pre_budget_match", "verification_match",
                "verification_budget_match", "stage6_skills_extra_match",
                "stage6_minimal_skills_match", "stage6_minimal_extra_match",
                "stage6_budget_match", "fresh_hash_match",
                "fresh_budget_match", "required_ok")]
            + [hashes["task_stream_hash"][:12],
               hashes["verification_stream_hash"][:12],
               hashes["full_stream_hash"][:12],
               hashes["stage6_hash_minimal"][:12],
               hashes["stage6_hash_with_skills"][:12]]))
    lines += ["", "Per-world-seed counters and memory per life variant "
              "(experiences, updates, replays, organism CPU and diagnostic-copy "
              "CPU separate, state bytes and memory apart).",
              _md(["world", "seed", "variant", "experiences", "own", "delivered",
                   "updates", "predictions", "replays", "organism_cpu_us",
                   "diagnostic_cpu_us", "cpu_us", "state_bytes",
                   "contexts", "causes", "skills", "skill_uses"]),
              _md(["---"] * 17)]
    for row in report["rows"]:
        for name in LIFE_VARIANTS:
            item = row["life"][name]
            totals = item["counter_totals"]
            memory = totals["memory"]
            lines.append(_md([
                row["world"], row["seed"], name, totals["experiences"],
                totals["own"], totals["delivered"], totals["updates"],
                totals["predictions"], totals["replays"],
                f"{totals['organism_cpu_us']:.1f}",
                f"{totals['diagnostic_cpu_us']:.1f}",
                f"{totals['cpu_us']:.1f}", totals["state_bytes"],
                memory["transition"].get("contexts", 0),
                memory.get("latent", {}).get("causes", 0),
                item["skills"]["library"] if item["skills"] else 0,
                item["skills"]["uses"] if item["skills"] else 0]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.i1_nt2",
                                     description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=5)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--jobs", type=int, default=1,
                        help="parallel world workers (default 1)")
    parser.add_argument("--level", default=LEVEL)
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, seeds, args.jobs, args.level,
                          args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.i1_nt2: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
