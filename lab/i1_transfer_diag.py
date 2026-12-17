"""NT1 negative-transfer diagnosis for the minimal I1 resident (``val`` only).

Runs one existing minimal ``Resident`` (``TrackedContext`` + ``I0Agent`` + ``LearnedVoiAgent``)
through stages 1, 2 and 5, then reproduces stage 6 self-acquisition (64 new detour observations)
and compares diagnostic ablations on deep copies of that organism.  It adds no mechanism to the
resident, no forgetting or reset policy, and never uses ``test``.  The only oracle is the marked
``diagnostic_model`` control (true detour rules with the same limited planner).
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

from lab import i1_life, skill_i0
from lab.env import SPLITS
from lab.i1_env import (A_TASKS, DEPTH, HELDOUT, KNOWLEDGE, a_tasks,
                        heldout_pairs, knowledge_stream, new_problem_tasks,
                        new_problem_world, world)
from lab.skill import practice_items
from lab.skill_agent import MAX_NODES
from lab.skill_eval import _median
from lab.skill_i0 import TrueRules
from lab.skill_tasks import shortest_path

CONDITIONS = ("experienced", "fresh", "fresh_zero", "remove_old_conflicting",
              "zero_context", "full_budget", "diagnostic_model")
CAUSE_CONDITIONS = {
    "old_conflicting_rules": "remove_old_conflicting",
    "context_selection": "zero_context",
    "world_model": "diagnostic_model",
    "planner_budget": "full_budget",
}
CAUSES = tuple(CAUSE_CONDITIONS)
FAILURE_CAUSES = ("success", "model", "no_plan", "planning", "budget")
AGENT_CONDITIONS = ("experienced", "fresh", "remove_old_conflicting", "zero_context",
                    "full_budget")
DIAGNOSTIC_CONDITIONS = ("diagnostic_model",)
PRIVILEGED_CONDITIONS = ("diagnostic_model",)
UNKNOWN = "unknown"


def _active_member(model):
    if model is None:
        return None
    if hasattr(model, "causes"):
        if not model.causes:
            return None
        model = model.causes[model.active].model
    if hasattr(model, "models"):
        index = getattr(model, "current", 0)
        if not isinstance(index, int) or not 0 <= index < len(model.models):
            return None
        return model.models[index]
    return model


def _context_view(model):
    if model is not None and hasattr(model, "models"):
        return {"contexts": len(model.models), "active": getattr(model, "current", None),
                "switches": int(getattr(model, "switches", 0))}
    return {"contexts": 1 if model is not None else 0,
            "active": 0 if model is not None else None, "switches": 0}


def _model_state(agent, env):
    """Active-context memory facts; conflicts are diagnostic comparison with ``env`` truth."""
    model = getattr(agent, "model", None)
    out = {"contexts": 0, "active": None, "switches": 0, "log": 0,
           "known_exact": 0, "conflicting_exact": 0,
           "model_type": type(model).__name__ if model is not None else None}
    if model is None:
        return out
    out.update(_context_view(model))
    out["log"] = len(getattr(model, "log", []))
    member = _active_member(model)
    results = getattr(member, "_results", None)
    if isinstance(results, dict):
        for op, table in results.items():
            for item, result in table.items():
                out["known_exact"] += 1
                if result != env.apply(item, op):
                    out["conflicting_exact"] += 1
    return out


def _context_history(agent, prior_count):
    model = getattr(agent, "model", None)
    if model is None or not hasattr(model, "histories") or not hasattr(model, "log"):
        return 0, 0
    index = getattr(model, "current", 0)
    if not isinstance(index, int) or not 0 <= index < len(model.histories):
        return 0, 0
    history = model.histories[index]
    old = sum(1 for j in history if j < prior_count)
    new = sum(1 for j in history if j >= prior_count)
    return old, new


def _path_stats(agent, env, tasks, paths):
    per_task = []
    missing = wrong = 0
    for task, path in zip(tasks, paths):
        item, task_ok, local_missing, local_wrong = task.start, True, 0, 0
        for op in path:
            truth = env.apply(item, op)
            predicted = i1_life._raw_predict(agent, item, op)
            if predicted is None:
                local_missing += 1
                task_ok = False
            elif predicted != truth:
                local_wrong += 1
                task_ok = False
            item = truth
        per_task.append({"ok": task_ok, "missing": local_missing, "wrong": local_wrong})
        missing += local_missing
        wrong += local_wrong
    solved = sum(1 for row in per_task if row["ok"])
    return {"paths_ok": solved, "tasks": len(tasks),
            "path_rate": solved / len(tasks) if tasks else None,
            "missing": missing, "wrong": wrong, "per_task": per_task}


def _play_logged(agent, env, task):
    """Same frozen play as ``_play_task(..., learn=False)`` plus per-tick prediction trace."""
    agent.start_task()
    item = task.start
    actions = ticks = mismatch = 0
    solved = item == task.goal
    trace = []
    while (not solved and actions < skill_i0.TASK_ACTIONS
           and ticks < skill_i0.TASK_TICKS):
        before = item
        op = agent.decide(item, task.goal)
        predicted = result = None
        if op is not None:
            predicted = i1_life._raw_predict(agent, item, op)
            result = env.apply(item, op)
            mismatch += int(predicted != result)
            item, actions = result, actions + 1
        trace.append({"tick": ticks, "item": before, "op": op,
                      "pred": predicted, "result": result})
        ticks += 1
        solved = item == task.goal
    end = getattr(agent, "end_task", None)
    if end is not None:
        end()
    return {"solved": solved, "ticks": ticks, "actions": actions,
            "prediction_mismatch": mismatch, "trace": trace}


def _remove_conflicting(agent, env, prior_count):
    """Ablation on a copy: drop prior-life samples that contradict ``env``; keep new ones."""
    model = getattr(agent, "model", None)
    if model is None:
        return
    seed = getattr(agent, "seed", 0)
    if hasattr(model, "log") and hasattr(model, "histories") and hasattr(model, "models"):
        for index, member in enumerate(model.models):
            history = list(model.histories[index])
            kept = [j for j in history
                    if j >= prior_count
                    or env.apply(model.log[j][0], model.log[j][1]) == model.log[j][2]]
            rebuilt = type(member)(seed + index)
            for j in kept:
                rebuilt.observe(*model.log[j])
            model.models[index] = rebuilt
            model.histories[index] = kept
    elif hasattr(model, "_results"):
        entries = [(item, op, result)
                   for op, table in model._results.items()
                   for item, result in table.items()]
        rebuilt = type(model)(seed)
        for item, op, result in entries:
            if env.apply(item, op) == result:
                rebuilt.observe(item, op, result)
        agent.model = rebuilt


def _zero_context(agent, observations):
    """Ablation on a copy: fresh empty context model plus the same 64 detour observations."""
    model = getattr(agent, "model", None)
    if model is None:
        return
    rebuilt = type(model)(getattr(agent, "seed", 0))
    for item, op, result in observations:
        rebuilt.observe(item, op, result)
    agent.model = rebuilt
    agent.thinker = None


def _condition_agent(name, experienced, fresh, fresh_zero, detour, observations,
                     prior_count):
    if name == "fresh":
        return copy.deepcopy(fresh)
    if name == "fresh_zero":
        return copy.deepcopy(fresh_zero)
    agent = copy.deepcopy(experienced)
    if name == "remove_old_conflicting":
        _remove_conflicting(agent, detour, prior_count)
    elif name == "zero_context":
        _zero_context(agent, observations)
    elif name == "full_budget":
        agent.budget = MAX_NODES
        if hasattr(agent, "_budget_limit"):
            agent._budget_limit = MAX_NODES
    elif name == "diagnostic_model":
        agent.model = TrueRules(detour)
        agent.thinker = None
    elif name != "experienced":
        raise ValueError(f"unknown condition {name!r}")
    return agent


def _condition_meta(name):
    return {"agent": name in AGENT_CONDITIONS,
            "diagnostic": name in DIAGNOSTIC_CONDITIONS,
            "privileged": name in PRIVILEGED_CONDITIONS}


def _evaluate_conditions(experienced, fresh, fresh_zero, detour, tasks, paths,
                         observations, prior_count):
    results, agents, traces = {}, {}, {}
    for name in CONDITIONS:
        started = time.process_time_ns()
        agent = _condition_agent(name, experienced, fresh, fresh_zero, detour,
                                 observations, prior_count)
        path_info = _path_stats(agent, detour, tasks, paths)
        per_path = path_info.pop("per_task")
        outcomes = []
        task_traces = []
        cause_counts = {cause: 0 for cause in FAILURE_CAUSES}
        total_actions = total_ticks = total_mismatch = 0
        for task_index, task in enumerate(tasks):
            trace = _play_logged(agent, detour, task)
            task_traces.append(trace)
            total_actions += trace["actions"]
            total_ticks += trace["ticks"]
            total_mismatch += trace["prediction_mismatch"]
            known = per_path[task_index]["ok"]
            if trace["solved"]:
                cause = "success"
            elif not known or trace["prediction_mismatch"] > 0:
                cause = "model"
            elif trace["actions"] == 0:
                cause = "no_plan"
            elif (trace["actions"] >= skill_i0.TASK_ACTIONS
                  or trace["ticks"] >= skill_i0.TASK_TICKS):
                cause = "budget"
            else:
                cause = "planning"
            cause_counts[cause] += 1
            outcomes.append({
                "task": task_index, "solved": int(trace["solved"]), "cause": cause,
                "actions": trace["actions"], "ticks": trace["ticks"],
                "prediction_mismatch": trace["prediction_mismatch"],
                "path_missing": per_path[task_index]["missing"],
                "path_wrong": per_path[task_index]["wrong"]})
        solved = sum(row["solved"] for row in outcomes)
        result = {
            "solved": solved, "tasks": len(tasks),
            "solved_rate": solved / len(tasks) if tasks else None,
            "actions": total_actions, "ticks": total_ticks,
            "prediction_mismatch": total_mismatch,
            "cause_counts": cause_counts, "outcomes": outcomes,
            "budget": int(getattr(agent, "budget", 0)),
            "cpu_us": (time.process_time_ns() - started) / 1000.0,
        }
        result.update(path_info)
        result.update(_condition_meta(name))
        results[name] = result
        agents[name] = agent
        traces[name] = task_traces
    return results, agents, traces


def _trace_divergence(experienced_steps, fresh_steps, experienced_predict):
    decision = prediction = None
    for index in range(max(len(experienced_steps), len(fresh_steps))):
        exp = experienced_steps[index] if index < len(experienced_steps) else None
        fresh = fresh_steps[index] if index < len(fresh_steps) else None
        if decision is None and (exp is None or fresh is None
                                 or exp["op"] != fresh["op"]
                                 or exp["item"] != fresh["item"]):
            decision = {"tick": index,
                        "experienced": None if exp is None else exp["op"],
                        "fresh": None if fresh is None else fresh["op"]}
        if prediction is None and fresh is not None and fresh.get("op") is not None:
            predicted = experienced_predict(fresh["item"], fresh["op"])
            if predicted != fresh.get("pred"):
                prediction = {"tick": index, "item": fresh["item"], "op": fresh["op"],
                              "experienced": predicted, "fresh": fresh.get("pred")}
    return {"decision": decision, "prediction": prediction}


def _first_divergence(experienced_agent, traces, tasks):
    first = {"acquisition_step": None, "task": None, "decision": None,
             "prediction": None}
    for task_index in range(len(tasks)):
        split = _trace_divergence(traces["experienced"][task_index]["trace"],
                                  traces["fresh"][task_index]["trace"],
                                  lambda item, op, agent=experienced_agent:
                                  i1_life._raw_predict(agent, item, op))
        if first["prediction"] is None and split["prediction"] is not None:
            first["prediction"] = dict(split["prediction"], task=task_index)
            if first["task"] is None:
                first["task"] = task_index
        if first["decision"] is None and split["decision"] is not None:
            first["decision"] = dict(split["decision"], task=task_index)
            if first["task"] is None:
                first["task"] = task_index
        if first["decision"] is not None and first["prediction"] is not None:
            break
    return first


def _run_life(split, index, seed):
    """Stages 1, 2, 5 on one minimal Resident; stages 3-4 only touch VOI/copies."""
    env = world(split, index)
    stream = knowledge_stream(split, index, KNOWLEDGE)
    heldout = heldout_pairs(split, index, HELDOUT)
    life_tasks = a_tasks(split, index, A_TASKS, env.rules)
    reverse = i1_life._reverse(env.rules)
    pool_items = sorted(practice_items(split, index))
    probes = heldout_pairs(split, index, i1_life.CHANGE_PROBES)
    resident = i1_life.Resident("current", env, seed, i1_life.I1C_COMPONENTS["current"])
    samples = []
    start_item = pool_items[seed % len(pool_items)]
    s1 = i1_life._stage1(resident, env, stream, heldout, learn=True,
                         start_item=start_item, source="delivered", cpu_samples=samples)
    s2 = i1_life._stage2(resident, env, life_tasks, reverse, source="own",
                         cpu_samples=samples)
    s5 = i1_life._stage5(resident, env, split, index, seed, probes, cpu_samples=samples)
    return resident, env, s1, s2, s5


def _diag_world(split, index, seeds):
    rows = []
    for seed in seeds:
        resident, env, s1, s2, s5 = _run_life(split, index, seed)
        detour = new_problem_world(split, index)
        tasks = new_problem_tasks(split, index, i1_life.NEW_TASKS)
        paths = [shortest_path(detour, task.start, task.goal) or [] for task in tasks]
        agent = resident.transition
        before_state = _model_state(agent, detour)
        before_path = _path_stats(agent, detour, tasks, paths)
        before_path.pop("per_task")
        before_view = _context_view(agent.model)
        prior_count = len(getattr(agent.model, "log", []))
        fresh_zero = i1_life._transition_agent("resident", detour, seed,
                                               resident.components)
        fresh = copy.deepcopy(fresh_zero)
        acquirer = i1_life._make_acquirer("self", seed, agent)
        state = tasks[0].start if tasks else sorted(practice_items(split, index))[0]
        observations = []
        first_acq = first_acq_wrong = first_context_change = None
        exp_wrong = fresh_wrong = diff_count = conflicts = context_changes = 0
        started_acq = time.process_time_ns()
        while len(observations) < i1_life.NEW_LEARN:
            step = len(observations) + 1
            choice = acquirer.choose(state)
            result = detour.apply(state, choice)
            exp_pred = i1_life._raw_predict(agent, state, choice)
            fresh_pred = i1_life._raw_predict(fresh, state, choice)
            if first_acq is None and exp_pred != fresh_pred:
                first_acq = {"step": step, "item": state, "op": choice,
                             "experienced": exp_pred, "fresh": fresh_pred,
                             "result": result}
            if first_acq_wrong is None and exp_pred != result and fresh_pred == result:
                first_acq_wrong = {"step": step, "item": state, "op": choice,
                                   "experienced": exp_pred, "fresh": fresh_pred,
                                   "result": result}
            exp_wrong += int(exp_pred != result)
            fresh_wrong += int(fresh_pred != result)
            diff_count += int(exp_pred != fresh_pred)
            stored = i1_life._model_exact(getattr(agent, "model", None), state, choice)
            conflicts += int(stored is not None and stored != result)
            view_before = _context_view(agent.model)
            if hasattr(agent, "stats"):
                agent.stats["lived"] += 1
            acquirer.observe(state, choice, result)
            i1_life._observe_source(agent, state, choice, result, "own")
            i1_life._observe_source(fresh, state, choice, result, "own")
            view_after = _context_view(agent.model)
            if (view_after["contexts"], view_after["active"], view_after["switches"]) != (
                    view_before["contexts"], view_before["active"], view_before["switches"]):
                context_changes += 1
                if first_context_change is None:
                    first_context_change = step
            observations.append((state, choice, result))
            state = result
        acq_cpu_us = (time.process_time_ns() - started_acq) / 1000.0
        after_state = _model_state(agent, detour)
        after_view = _context_view(agent.model)
        active_old, active_new = _context_history(agent, prior_count)
        diag_started = time.process_time_ns()
        conditions, agents, traces = _evaluate_conditions(
            agent, fresh, fresh_zero, detour, tasks, paths, observations, prior_count)
        first = _first_divergence(agents["experienced"], traces, tasks)
        if first_acq is not None:
            first["acquisition_step"] = first_acq["step"]
            first["acquisition"] = first_acq
        if first_acq_wrong is not None:
            first["acquisition_fresh_right_experienced_wrong"] = first_acq_wrong
        diag_cpu_us = (time.process_time_ns() - diag_started) / 1000.0
        causes = {}
        for cause, condition in CAUSE_CONDITIONS.items():
            base = conditions["experienced"]["solved_rate"]
            gain = conditions[condition]["solved_rate"]
            causes[cause] = None if base is None or gain is None else gain - base
        ranking = sorted(CAUSES, key=lambda name: (
            -(causes[name] if causes[name] is not None else -9), name))
        counts = i1_life._counts(agent)
        memory = i1_life._memory_i1c(resident)
        curve = s5.get("curve") or []
        stage5_before = curve[0] if curve else {}
        row = {
            "world": index, "seed": seed, "variant": "current",
            "stages_run": ["stage1", "stage2", "stage5", "stage6_acquisition"],
            "conditions": conditions,
            "causes": causes, "ranking": ranking,
            "first_divergence": first,
            "change": {
                "stage5_before": {
                    "unchanged": stage5_before.get("unchanged_accuracy"),
                    "changed": stage5_before.get("changed_accuracy")},
                "stage5_after": {"unchanged": s5.get("unchanged_accuracy"),
                                 "changed": s5.get("changed_accuracy")},
                "detour_before": {"contexts": before_view["contexts"],
                                  "active": before_view["active"],
                                  "known_exact": before_state["known_exact"],
                                  "conflicting_exact": before_state["conflicting_exact"],
                                  "path_rate": before_path["path_rate"],
                                  "path_missing": before_path["missing"],
                                  "path_wrong": before_path["wrong"]},
                "detour_after": {"contexts": after_view["contexts"],
                                 "active": after_view["active"],
                                 "switches": after_view["switches"],
                                 "known_exact": after_state["known_exact"],
                                 "conflicting_exact": after_state["conflicting_exact"],
                                 "active_old_observations": active_old,
                                 "active_detour_observations": active_new,
                                 "prior_count": prior_count},
            },
            "acquisition": {
                "experiences": len(observations),
                "updates": counts["updates"], "own": counts["own"],
                "lived": counts["lived"], "delivered": counts["delivered"],
                "contexts_before": before_view["contexts"],
                "contexts_after": after_view["contexts"],
                "active_before": before_view["active"],
                "active_after": after_view["active"],
                "context_changes": context_changes,
                "first_context_change": first_context_change,
                "conflicts": conflicts,
                "prediction_differences": diff_count,
                "experienced_wrong_predictions": exp_wrong,
                "fresh_wrong_predictions": fresh_wrong,
            },
            "counters": {
                "experiences": counts["lived"], "own": counts["own"],
                "delivered": counts["delivered"], "updates": counts["updates"],
                "predictions": counts["predictions"],
                "replays": i1_life._replays(agent),
                "life_cpu_us": s1["cpu_us"] + s2["cpu_us"] + s5["cpu_us"] + acq_cpu_us,
                "diag_cpu_us": diag_cpu_us,
                "cpu_us": s1["cpu_us"] + s2["cpu_us"] + s5["cpu_us"]
                          + acq_cpu_us + diag_cpu_us,
                "state_bytes": len(pickle.dumps(resident)),
                "memory": memory,
            },
        }
        rows.append(row)
    return rows


def _summarize(rows, seeds):
    summary = []
    for seed in seeds:
        group = [row for row in rows if row["seed"] == seed]
        condition_summary = {}
        for name in CONDITIONS:
            rates = [row["conditions"][name]["solved_rate"] for row in group]
            path_rates = [row["conditions"][name]["path_rate"] for row in group]
            condition_summary[name] = {
                "solved_rate_median": _median(rates),
                "solved_rate_min": min(rates) if rates else None,
                "solved_rate_max": max(rates) if rates else None,
                "path_rate_median": _median(path_rates),
                "path_rate_min": min(path_rates) if path_rates else None,
                "path_rate_max": max(path_rates) if path_rates else None,
                "prediction_mismatch_median": _median(
                    row["conditions"][name]["prediction_mismatch"] for row in group),
                "cause_counts": {
                    cause: sum(row["conditions"][name]["cause_counts"][cause]
                               for row in group)
                    for cause in FAILURE_CAUSES},
                "agent": name in AGENT_CONDITIONS,
                "diagnostic": name in DIAGNOSTIC_CONDITIONS,
                "privileged": name in PRIVILEGED_CONDITIONS,
            }
        causes = {}
        for cause in CAUSES:
            gains = [row["causes"][cause] for row in group
                     if row["causes"][cause] is not None]
            causes[cause] = {
                "condition": CAUSE_CONDITIONS[cause],
                "gain_median": _median(gains),
                "gain_min": min(gains) if gains else None,
                "gain_max": max(gains) if gains else None}
        ranking = sorted(CAUSES, key=lambda name: (
            -(causes[name]["gain_median"] if causes[name]["gain_median"] is not None else -9),
            name))
        counters = {}
        for key in ("experiences", "own", "delivered", "updates", "predictions",
                    "replays", "life_cpu_us", "diag_cpu_us", "cpu_us", "state_bytes"):
            values = [row["counters"][key] for row in group]
            counters[key] = {"median": _median(values),
                             "min": min(values) if values else None,
                             "max": max(values) if values else None}
        summary.append({
            "seed": seed, "runs": len(group),
            "conditions": condition_summary, "causes": causes, "ranking": ranking,
            "counters": counters,
            "first_divergence_worlds": {
                "acquisition": sum(row["first_divergence"]["acquisition_step"] is not None
                                   for row in group),
                "prediction": sum(row["first_divergence"]["prediction"] is not None
                                  for row in group),
                "decision": sum(row["first_divergence"]["decision"] is not None
                                for row in group)},
        })
    return summary


def evaluate(split: str, worlds: int = 5, seeds=(0, 1, 2), workers: int = 1,
             commit: str = UNKNOWN, dirty: str = UNKNOWN,
             image: str = UNKNOWN) -> dict:
    """Run the NT1 negative-transfer diagnosis on ``val`` or ``train`` only."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds = tuple(seeds)
    if (worlds < 1 or workers < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)):
        raise ValueError("worlds/workers positive and seeds must be integers")
    started_cpu = time.process_time()
    if workers > 1 and worlds > 1:
        with ProcessPoolExecutor(max_workers=min(workers, worlds)) as pool:
            futures = [pool.submit(_diag_world, split, index, seeds)
                       for index in range(worlds)]
            rows = [row for future in futures for row in future.result()]
    else:
        rows = [row for index in range(worlds)
                for row in _diag_world(split, index, seeds)]
    summary = _summarize(rows, seeds)
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "conditions": list(CONDITIONS), "causes": list(CAUSES),
        "agents": list(AGENT_CONDITIONS), "diagnostic": list(DIAGNOSTIC_CONDITIONS),
        "privileged": list(PRIVILEGED_CONDITIONS),
        "settings": {
            "knowledge": KNOWLEDGE, "heldout": HELDOUT, "a_tasks": A_TASKS,
            "depth": DEPTH, "change_probes": i1_life.CHANGE_PROBES,
            "new_learn": i1_life.NEW_LEARN, "new_tasks": i1_life.NEW_TASKS,
            "task_actions": skill_i0.TASK_ACTIONS, "task_ticks": skill_i0.TASK_TICKS,
            "task_budget": skill_i0.BUDGET, "full_budget": MAX_NODES,
            "components": list(i1_life.I1C_COMPONENTS["current"])},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started_cpu,
        "rows": rows, "summary": summary,
    }


def _f(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def _span(values, digits=3):
    present = [value for value in values if value is not None]
    if not present:
        return "-"
    if all(isinstance(value, int) for value in present):
        return f"{min(present)}..{max(present)}"
    return f"{min(present):.{digits}f}..{max(present):.{digits}f}"


def _md(cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def render_report_diag(report: dict) -> str:
    """Render per-world evidence, seed summary and counters from the run JSON."""
    lines = [f"split={report['split']} worlds={report['worlds']} "
             f"seeds={report['seeds']} conditions={report['conditions']}"]
    cols = ["world", "seed"] + list(CONDITIONS)
    lines += ["", "Condition solved rate per world-seed (4 detour tasks).",
              _md(cols), _md(["---"] * len(cols))]
    for row in report["rows"]:
        lines.append(_md([row["world"], row["seed"]] + [
            _f(row["conditions"][name]["solved_rate"]) for name in CONDITIONS]))
    lines += ["", "Per-world cause gains (condition - experienced) and first divergence.",
              _md(["world", "seed"] + list(CAUSES)
                  + ["ranking", "first_acq", "first_pred", "first_dec"]),
              _md(["---"] * (len(CAUSES) + 6))]
    for row in report["rows"]:
        first = row["first_divergence"]
        pred = first.get("prediction")
        dec = first.get("decision")
        pred_text = "-" if pred is None else f"t{pred['task']}@{pred['tick']}"
        dec_text = "-" if dec is None else f"t{dec['task']}@{dec['tick']}"
        acq_text = "-" if first.get("acquisition_step") is None else str(
            first["acquisition_step"])
        lines.append(_md(
            [row["world"], row["seed"]]
            + [_f(row["causes"][cause]) for cause in CAUSES]
            + [",".join(row["ranking"]), acq_text, pred_text, dec_text]))
    lines += ["", "State before and after the detour change (per world-seed).",
              _md(["world", "seed", "ctx_b", "ctx_a", "active_old", "active_new",
                   "prior_known", "prior_conf", "after_known", "after_conf",
                   "path_before", "path_exp", "path_fresh", "exp_mismatch",
                   "conflicts_obs", "ctx_changes"]),
              _md(["---"] * 16)]
    for row in report["rows"]:
        change = row["change"]
        before = change["detour_before"]
        after = change["detour_after"]
        acq = row["acquisition"]
        lines.append(_md([
            row["world"], row["seed"],
            acq["contexts_before"], acq["contexts_after"],
            after["active_old_observations"], after["active_detour_observations"],
            before["known_exact"], before["conflicting_exact"],
            after["known_exact"], after["conflicting_exact"],
            _f(before["path_rate"]),
            _f(row["conditions"]["experienced"]["path_rate"]),
            _f(row["conditions"]["fresh"]["path_rate"]),
            row["conditions"]["experienced"]["prediction_mismatch"],
            acq["conflicts"], acq["context_changes"]]))
    lines += ["", "Stage-5 change checkpoints before/after rule change (per world-seed).",
              _md(["world", "seed", "before_unchanged", "before_changed",
                   "after_unchanged", "after_changed"]),
              _md(["---"] * 6)]
    for row in report["rows"]:
        change = row["change"]
        before = change["stage5_before"]
        after = change["stage5_after"]
        lines.append(_md([row["world"], row["seed"],
                          _f(before["unchanged"]), _f(before["changed"]),
                          _f(after["unchanged"]), _f(after["changed"])]))
    lines += ["", "Per-seed medians and per-world ranges (min..max; no CI claimed).",
              _md(["seed", "condition", "median", "range", "path_median",
                   "path_range", "failure_causes"]),
              _md(["---"] * 7)]
    for entry in report["summary"]:
        for name in CONDITIONS:
            item = entry["conditions"][name]
            causes_text = ",".join(f"{cause}:{item['cause_counts'][cause]}"
                                   for cause in FAILURE_CAUSES
                                   if item["cause_counts"][cause]) or "-"
            lines.append(_md([
                entry["seed"], name, _f(item["solved_rate_median"]),
                f"{_f(item['solved_rate_min'])}..{_f(item['solved_rate_max'])}",
                _f(item["path_rate_median"]),
                f"{_f(item['path_rate_min'])}..{_f(item['path_rate_max'])}",
                causes_text]))
    lines += ["", "Per-seed cause gains and ranking (median over worlds, min..max).",
              _md(["seed"] + [f"{cause} ({CAUSE_CONDITIONS[cause]})" for cause in CAUSES]
                  + ["ranking"]),
              _md(["---"] * (len(CAUSES) + 2))]
    for entry in report["summary"]:
        lines.append(_md(
            [entry["seed"]]
            + [f"{_f(entry['causes'][cause]['gain_median'])} "
               f"({_f(entry['causes'][cause]['gain_min'])}.."
               f"{_f(entry['causes'][cause]['gain_max'])})" for cause in CAUSES]
            + [",".join(entry["ranking"])]))
    lines += ["", "Counters per world-seed (transition experiences and costs apart; "
              "shared-host timings not citable).",
              _md(["world", "seed", "experiences", "own", "delivered", "updates",
                   "predictions", "replays", "cpu_us", "life_cpu_us", "diag_cpu_us",
                   "state_bytes", "contexts", "observations", "rules"]),
              _md(["---"] * 15)]
    for row in report["rows"]:
        counters = row["counters"]
        memory = counters["memory"]["transition"]
        lines.append(_md([
            row["world"], row["seed"], counters["experiences"], counters["own"],
            counters["delivered"], counters["updates"], counters["predictions"],
            counters["replays"], f"{counters['cpu_us']:.1f}",
            f"{counters['life_cpu_us']:.1f}", f"{counters['diag_cpu_us']:.1f}",
            counters["state_bytes"], memory.get("contexts", 0),
            memory.get("observations", 0), memory.get("rules", 0)]))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.i1_transfer_diag",
                                     description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=5)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--jobs", type=int, default=1,
                        help="parallel world workers (default 1)")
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
        report = evaluate(args.split, args.worlds, seeds, args.jobs,
                          args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.i1_transfer_diag: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
