"""W10 minimal skills-vs-matched-experiences study on the frozen CAL7 partial family.

One resident (existing I1e minimal / SkillI0Agent architecture) lives on the
``composition_world`` used by CAL7 ``partial``: it receives practice pairs,
solves six training partial tasks while sharing its transition model and
collecting own trajectories, learns options with the existing
``SkillI0Agent``/``skill_options.learn_options`` code, verifies them through the
public reachable ``selective_update`` path, and is evaluated on two held-out
partial tasks (one per gadget at spare combination 0).  The ``minimal_extra``
control receives the exact verification stream without options; ``minimal``
receives neither skills nor extra verification observations; ``fresh`` is the
same-architecture fresh resident replayed the same 64 stage-6 observations;
``scratch`` has no observations; ``given`` (true rules plus true options) and
``ceiling`` (true rules, primitive planner) are marked privileged ceilings.
No skill mechanism is added and ``test`` is refused by API and CLI.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import platform
import sys
import time
from pathlib import Path

from lab import i1_calibration_partial as partial
from lab import i1_life, i1_nt2, skill_i0, skill_options
from lab.env import SPLITS
from lab.skill import composition_ops, composition_roles
from lab.skill_i0 import I0Agent, TrueRules
from lab.skill_tasks import composition_practice, shortest_path

LOW, HIGH = 0.2, 0.8
MIN_INTERMEDIATE_FRACTION = 0.25
MIN_MEAN_WITHIN_STD = 0.10
PRACTICE, HELDOUT = 32, 16
TRAIN_TASKS, EVAL_TASKS = 6, 2
UNKNOWN = "unknown"
CONDITIONS = ("fresh", "minimal", "minimal_extra", "with_skills", "scratch",
              "given", "ceiling")
AGENTS = ("fresh", "minimal", "minimal_extra", "with_skills", "scratch")
PRIVILEGED = ("given", "ceiling")
ORACLE = ("given", "ceiling")
STRATA = ("floor", "ceiling", "other")
DIFFERENCES = ("skills_minus_extra", "extra_minus_minimal", "minimal_minus_fresh",
               "skills_minus_minimal", "skills_minus_fresh")
CRITERION = (
    "Complete W10 eval slice: 2 held-out partial tasks (spare combination 0, one per "
    "gadget) reachable in every row, marked given/ceiling rate 1.0, scratch rate 0.0; "
    "train calibration requires pooled fresh rate strictly inside (0.2,0.8), at least "
    "25% of world-seed rows with fresh strictly inside (0.2,0.8), and mean within-row "
    "task std >= 0.10. Fixed parameters are not changed after seeing val."
)
DECISION = (
    "D1 primary: with_skills - minimal_extra (identical verification and stage-6 "
    "observation stream/budget) >= +0.20 pooled and per-seed median >= +0.20 on at "
    "least 2/3 seeds, with actual skill uses and skill-planner decisions > 0, is a "
    "positive skill advantage; otherwise no gain is demonstrated (negative/inconclusive). "
    "D2: minimal_extra - minimal >= +0.20 means extra verification observations explain "
    "part of the change. D3: zero skill uses or zero skill_plan_decisions is a floor "
    "for real use and makes the primary skill claim inconclusive. D4 maintenance cost "
    "(state bytes, skills/ops/literals, eval CPU) is reported and CPU under shared "
    "load is not citable. Positive -> keep selective skills as a candidate for a later "
    "written integration question; negative/inconclusive -> do not add skills to the "
    "default and record the result; no runtime is modified in W10."
)


def _meta(name):
    return {"agent": name in AGENTS, "diagnostic": name in PRIVILEGED,
            "privileged": name in PRIVILEGED, "oracle": name in ORACLE,
            "harness_reset": False}


def _check_split(split, calibration=False):
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    if calibration and split != "train":
        raise ValueError("calibration runs only on train; val and test are refused")


def tasks_for_w10(split, index):
    """Held-out eval tasks (spare 0, two gadgets) and six training partial tasks."""
    _check_split(split)
    all_tasks = partial.tasks_for_level(split, index, EVAL_TASKS + TRAIN_TASKS)
    if len(all_tasks) != EVAL_TASKS + TRAIN_TASKS:
        raise ValueError("partial family incomplete for W10")
    env = partial.task_world(split, index)
    eval_tasks, training = all_tasks[:EVAL_TASKS], all_tasks[EVAL_TASKS:]
    if any(shortest_path(env, t.start, t.goal) is None for t in all_tasks):
        raise ValueError("unreachable W10 task")
    return env, tuple(eval_tasks), tuple(training)


def true_options(split, index):
    """Marked privileged ceiling options: exact gadget macros (never given to agents)."""
    _check_split(split)
    roles, ops = composition_roles(split, index), composition_ops(split, index)
    found = []
    for gadget in (0, 1):
        detour, first, second = roles[gadget][:3]
        initiation = tuple(sorted(((detour, 0), (first, 0), (second, 0))))
        effect = tuple(sorted(((first, 1), (second, 1))))
        found.append(skill_options.Option(
            tuple(ops[4 * gadget:4 * gadget + 4]), initiation, effect, 0))
    return tuple(found)


def _counts_delta(before, after):
    return {key: after[key] - before[key] for key in i1_life.STAT_KEYS}


def _acquire(agent, env, seed, start, count=i1_life.NEW_LEARN):
    acquirer = i1_life._make_acquirer("gap_voi", seed, agent)
    state, observations = start, []
    started = time.process_time_ns()
    for _ in range(count):
        choice = acquirer.choose(state)
        result = env.apply(state, choice)
        if hasattr(agent, "stats"):
            agent.stats["lived"] += 1
        acquirer.observe(state, choice, result)
        i1_life._observe_source(agent, state, choice, result, "own")
        observations.append((state, choice, result))
        state = result
    return observations, (time.process_time_ns() - started) / 1000.0


def _replay(agent, observations):
    received = []
    for item, op, result in observations:
        if hasattr(agent, "stats"):
            agent.stats["lived"] += 1
        i1_life._observe_source(agent, item, op, result, "own")
        received.append((item, op, result))
    return received


def _measure(agent, env, tasks):
    """Frozen per-task measurement on a deep copy; reports real skill use/decisions."""
    snapshot = copy.deepcopy(agent)
    before = {key: int(getattr(snapshot, key, 0) or 0)
              for key in ("skill_uses", "skill_plan_decisions", "fallback_decisions")}
    outcomes, actions, ticks, nodes, missing, wrong, max_tick = [], 0, 0, 0, 0, 0, 0
    started = time.process_time_ns()
    for task in tasks:
        one = i1_nt2._play_usage(snapshot, env, task)
        outcomes.append(int(one["solved"]))
        actions += one["actions"]
        ticks += one["ticks"]
        nodes += one["nodes"]
        missing += one["missing"]
        wrong += one["wrong"]
        max_tick = max(max_tick, one["max_tick_nodes"])
    cpu_us = (time.process_time_ns() - started) / 1000.0
    solved = sum(outcomes)
    return {
        "tasks": len(tasks), "solved": solved,
        "solved_rate": solved / len(tasks) if tasks else None,
        "outcomes": outcomes, "actions": actions, "ticks": ticks,
        "nodes": nodes, "max_tick_nodes": max_tick,
        "prediction_missing": missing, "prediction_mismatch": wrong,
        "skill_uses": int(getattr(snapshot, "skill_uses", 0) or 0) - before["skill_uses"],
        "skill_plan_decisions": (int(getattr(snapshot, "skill_plan_decisions", 0) or 0)
                                 - before["skill_plan_decisions"]),
        "fallback_decisions": (int(getattr(snapshot, "fallback_decisions", 0) or 0)
                               - before["fallback_decisions"]),
        "cpu_us": cpu_us,
    }


def _condition(agent, env, eval_tasks, name, before, replay0, acquisition_cpu_us):
    metrics = _measure(agent, env, eval_tasks)
    after = i1_life._counts(agent)
    delta = _counts_delta(before, after)
    memory = dict(skill_i0._memory_stats(agent))
    memory["state_bytes"] = len(pickle.dumps(agent))
    choices = tuple(getattr(agent, "skills", ()))
    invocation = {"tests": 0, "experiences": 0, "invalidations": 0, "relearned": 0}
    metrics.update({
        "experiences": delta["lived"], "own": delta["own"],
        "delivered": delta["delivered"], "updates": delta["updates"],
        "predictions": delta["predictions"],
        "replays": i1_life._replays(agent) - replay0,
        "memory": memory,
        "skills_library": len(choices),
        "skills_ops": sum(len(option.ops) for option in choices),
        "skills_literals": sum(len(option.initiation) for option in choices),
        "acquisition_cpu_us": acquisition_cpu_us, **_meta(name)})
    return metrics, invocation


def _run_world(split, index, seeds):
    env, eval_tasks, training = tasks_for_w10(split, index)
    reverse = i1_life._reverse(env)
    stream = composition_practice(split, index, PRACTICE)
    heldout = composition_practice(split, index, PRACTICE + HELDOUT)[PRACTICE:]
    options = true_options(split, index)
    rows = []
    for seed in seeds:
        base = i1_life._i1e_resident("with_skills", env, seed)
        base_before = i1_life._counts(base.transition)
        base_replay = i1_life._replays(base.transition)
        samples = []
        s1 = i1_life._stage1(base, env, stream, heldout, learn=True, source="own",
                             cpu_samples=samples)
        trajectories = base.skill_trajectories
        s2 = i1_life._stage2(base, env, training, reverse, source="own",
                             cpu_samples=samples, trajectories=trajectories)
        minimum, extra, skills_res = (copy.deepcopy(base) for _ in range(3))
        verification = []
        skill_stats = i1_life._learn_skills_stage(
            skills_res, samples, env=env, start=eval_tasks[0].start,
            observations=verification)
        received = _replay(extra.transition, verification)
        verification_match = (i1_life._observation_hash(verification)
                              == i1_life._observation_hash(received))
        if not verification_match:
            raise RuntimeError("minimal_extra verification stream differs from with_skills")
        min_obs, min_cpu = _acquire(minimum.transition, env, seed, eval_tasks[0].start)
        extra_obs, extra_cpu = _acquire(extra.transition, env, seed, eval_tasks[0].start)
        skill_obs, skill_cpu = _acquire(skills_res.transition, env, seed,
                                        eval_tasks[0].start)
        stage6_match = (i1_life._observation_hash(skill_obs)
                        == i1_life._observation_hash(extra_obs))
        if not stage6_match:
            raise RuntimeError("with_skills and minimal_extra stage-6 streams differ")
        fresh = i1_life._i1e_fresh_transition("minimal", env, seed)
        fresh_before = i1_life._counts(fresh)
        fresh_obs, fresh_cpu = _acquire(fresh, env, seed, eval_tasks[0].start)
        fresh_budget = len(fresh_obs) == i1_life.NEW_LEARN
        if not fresh_budget:
            raise RuntimeError("fresh stage-6 stream budget differs")
        scratch = i1_life._i1e_fresh_transition("minimal", env, seed)
        given = i1_life.SkillI0Agent(TrueRules(env), seed)
        given.skills = options
        ceiling = I0Agent(TrueRules(env), seed)
        agents = {
            "fresh": fresh, "minimal": minimum.transition,
            "minimal_extra": extra.transition, "with_skills": skills_res.transition,
            "scratch": scratch, "given": given, "ceiling": ceiling}
        conditions = {}
        for name in CONDITIONS:
            agent = agents[name]
            if name == "fresh":
                before, replay0 = fresh_before, 0
            elif name in ("scratch", "given", "ceiling"):
                before, replay0 = {key: 0 for key in i1_life.STAT_KEYS}, 0
            else:
                before, replay0 = base_before, base_replay
            cpu = {"fresh": fresh_cpu, "minimal": min_cpu, "minimal_extra": extra_cpu,
                   "with_skills": skill_cpu}.get(name, 0.0)
            conditions[name], _ = _condition(agent, env, eval_tasks, name,
                                             before, replay0, cpu)
            conditions[name]["verification_experiences"] = (
                len(verification) if name in ("minimal_extra", "with_skills") else 0)
            if name == "with_skills":
                inv = skill_stats.get("invalidation", {})
                conditions[name].update({
                    "skill_learned": skill_stats.get("library", 0),
                    "verification_tests": inv.get("tests", 0),
                    "verification_invalidations": inv.get("invalidations", 0),
                    "verification_relearned": inv.get("relearned", 0),
                    "skill_learning_cpu_us": skill_stats.get("cpu_us", 0.0)})
        rates = {name: conditions[name]["solved_rate"] for name in CONDITIONS}
        row = {
            "split": split, "world": index, "seed": seed,
            "tasks": len(eval_tasks), "stratum": i1_nt2._stratum(rates["fresh"]),
            "conditions": conditions,
            "differences": {
                "skills_minus_extra": rates["with_skills"] - rates["minimal_extra"],
                "extra_minus_minimal": rates["minimal_extra"] - rates["minimal"],
                "minimal_minus_fresh": rates["minimal"] - rates["fresh"],
                "skills_minus_minimal": rates["with_skills"] - rates["minimal"],
                "skills_minus_fresh": rates["with_skills"] - rates["fresh"]},
            "matched": {
                "verification": verification_match,
                "stage6_skills_extra": stage6_match,
                "fresh_budget": fresh_budget},
            "discovery": {
                "practice_steps": PRACTICE, "training_tasks": len(training),
                "training_solved": s2.get("solved", 0),
                "trajectories": len(trajectories),
                "verification_experiences": len(verification),
                "verification_hash": i1_life._observation_hash(verification),
                "stage6_observations": len(min_obs),
                "fresh_stage6_observations": len(fresh_obs),
                "knowledge_accuracy": s1.get("knowledge_accuracy"),
                "skill_stats": skill_stats,
                "prior_experiences": (s1.get("lived", 0) + s2.get("experiences", 0)),
            },
        }
        rows.append(row)
    return rows


def _summary(rows, seeds):
    out = []
    for seed in seeds:
        group = [row for row in rows if row["seed"] == seed]
        entry = {"seed": seed, "runs": len(group), "strata": {
            stratum: sum(row["stratum"] == stratum for row in group)
            for stratum in STRATA}, "conditions": {}, "differences": {}}
        for name in CONDITIONS:
            values = [row["conditions"][name] for row in group]
            item = {"agent": name in AGENTS, "privileged": name in PRIVILEGED}
            for key in ("solved_rate", "outcomes", "nodes", "actions", "ticks",
                        "skill_uses", "skill_plan_decisions", "fallback_decisions",
                        "skills_library", "skills_ops", "skills_literals",
                        "experiences", "own", "delivered", "updates", "predictions",
                        "replays", "cpu_us", "acquisition_cpu_us"):
                if key == "outcomes":
                    item["outcomes_rows"] = [value[key] for value in values]
                    continue
                if key in ("skills_library", "skills_ops", "skills_literals"):
                    item[f"{key}_median"] = i1_nt2._stat(
                        [value[key] for value in values])["median"]
                    continue
                item[key] = i1_nt2._stat([value[key] for value in values])
            item["state_bytes"] = i1_nt2._stat(
                [value["memory"]["state_bytes"] for value in values])
            entry["conditions"][name] = item
        for name in DIFFERENCES:
            entry["differences"][name] = i1_nt2._stat(
                [row["differences"][name] for row in group])
        out.append(entry)
    return out


def _pooled(rows):
    total = sum(row["tasks"] for row in rows)
    rates = {name: sum(row["conditions"][name]["solved"] for row in rows) / total
             if total else None for name in CONDITIONS}
    uses = sum(row["conditions"]["with_skills"]["skill_uses"] for row in rows)
    decisions = sum(row["conditions"]["with_skills"]["skill_plan_decisions"]
                    for row in rows)
    by_stratum = {}
    for stratum in STRATA:
        group = [row for row in rows if row["stratum"] == stratum]
        sub_total = sum(row["tasks"] for row in group)
        by_stratum[stratum] = {
            "rows": len(group), "tasks": sub_total,
            "rates": {name: (sum(row["conditions"][name]["solved"] for row in group)
                             / sub_total if sub_total else None)
                      for name in CONDITIONS},
            "skills_minus_extra_median": i1_nt2._stat(
                [row["differences"]["skills_minus_extra"] for row in group])["median"],
        }
    fresh_rates = [row["conditions"]["fresh"]["solved_rate"] for row in rows]
    intermediate = sum(LOW < rate < HIGH for rate in fresh_rates)
    stds = [math.sqrt(rate * (1.0 - rate)) for rate in fresh_rates
            if rate is not None]
    return {
        "rows": len(rows), "tasks": total, "rates": rates,
        "differences": {name: i1_nt2._stat(
            [row["differences"][name] for row in rows]) for name in DIFFERENCES},
        "skill_uses_total": uses, "skill_plan_decisions_total": decisions,
        "by_stratum": by_stratum,
        "fresh_intermediate_fraction": intermediate / len(rows) if rows else None,
        "fresh_mean_within_std": sum(stds) / len(stds) if stds else None,
    }


def _criterion(pooled, rows):
    groups = [row["conditions"] for row in rows]
    complete = all(row["tasks"] == EVAL_TASKS for row in rows)
    ceiling = all(c["given"]["solved_rate"] == 1.0 and c["ceiling"]["solved_rate"] == 1.0
                  for c in groups)
    scratch = all(c["scratch"]["solved_rate"] == 0.0 for c in groups)
    fresh_ok = (pooled["rates"]["fresh"] is not None
                and LOW < pooled["rates"]["fresh"] < HIGH
                and (pooled["fresh_intermediate_fraction"] or 0) >= MIN_INTERMEDIATE_FRACTION
                and (pooled["fresh_mean_within_std"] or 0) >= MIN_MEAN_WITHIN_STD)
    return {"complete": complete, "ceiling_one": ceiling, "scratch_zero": scratch,
            "fresh_non_saturated": fresh_ok,
            "criterion_met": bool(complete and ceiling and scratch and fresh_ok)}


def _decision(summary, pooled, criterion):
    diffs = pooled["differences"]
    medians = [summary[i]["differences"]["skills_minus_extra"]["median"]
               for i in range(len(summary)) if summary[i]["runs"]]
    positive_seeds = sum((value is not None and value >= 0.2) for value in medians)
    primary_gap = (pooled["rates"]["with_skills"]
                   - pooled["rates"]["minimal_extra"]
                   if pooled["rates"]["with_skills"] is not None
                   and pooled["rates"]["minimal_extra"] is not None else None)
    real_use = (pooled["skill_uses_total"] > 0
                and pooled["skill_plan_decisions_total"] > 0)
    if not real_use:
        verdict = "inconclusive_skill_use_floor"
    elif (primary_gap is not None and primary_gap >= 0.2
          and positive_seeds >= max(1, len(medians) - len(medians) // 3)):
        verdict = "positive_active_skill_advantage"
    else:
        verdict = "negative_no_demonstrated_gain"
    return {
        "skills_minus_extra_pooled": primary_gap,
        "skills_minus_extra_median": diffs["skills_minus_extra"]["median"],
        "positive_seed_medians": positive_seeds,
        "extra_minus_minimal_pooled": diffs["extra_minus_minimal"]["median"],
        "real_use": real_use, "skill_uses_total": pooled["skill_uses_total"],
        "skill_plan_decisions_total": pooled["skill_plan_decisions_total"],
        "train_calibrated": criterion.get("criterion_met", False),
        "verdict": verdict,
    }


def _manifest(commit, dirty, image):
    return {"commit": commit, "dirty": dirty, "image": image,
            "python": platform.python_version()}


def evaluate(split="val", worlds=5, seeds=(0, 1, 2), *, commit=UNKNOWN,
             dirty=UNKNOWN, image=UNKNOWN):
    """Run W10 on train/val only; ``test`` is refused."""
    _check_split(split)
    seeds = tuple(seeds)
    if (not isinstance(worlds, int) or worlds < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)):
        raise ValueError("worlds positive and seeds must be integers")
    started = time.process_time()
    rows = [row for index in range(worlds) for row in _run_world(split, index, seeds)]
    summary = _summary(rows, seeds)
    pooled = _pooled(rows)
    criterion = _criterion(pooled, rows)
    report = {
        "experiment": "w10", "split": split, "worlds": worlds,
        "seeds": list(seeds), "tasks_per_world": EVAL_TASKS,
        "conditions": list(CONDITIONS), "agents": list(AGENTS),
        "privileged": list(PRIVILEGED), "oracle": list(ORACLE),
        "strata": list(STRATA), "differences": list(DIFFERENCES),
        "settings": {
            "family": partial.FAMILY, "practice": PRACTICE, "heldout": HELDOUT,
            "training_tasks": TRAIN_TASKS, "eval_tasks": EVAL_TASKS,
            "new_learn": i1_life.NEW_LEARN, "new_chunks": list(i1_life.NEW_CHUNKS),
            "acquisition": "gap_voi", "task_actions": skill_i0.TASK_ACTIONS,
            "task_ticks": skill_i0.TASK_TICKS, "task_budget": skill_i0.BUDGET,
            "criterion_range": [LOW, HIGH],
            "min_intermediate_fraction": MIN_INTERMEDIATE_FRACTION,
            "min_mean_within_std": MIN_MEAN_WITHIN_STD},
        "criterion": CRITERION, "decision_rule": DECISION,
        "manifest": _manifest(commit, dirty, image),
        "cpu_s": time.process_time() - started,
        "rows": rows, "summary": summary, "pooled": pooled, "criterion": criterion,
        "decision": _decision(summary, pooled, criterion),
    }
    return report


def _fresh_row(split, index, seed):
    env, eval_tasks, _ = tasks_for_w10(split, index)
    fresh = i1_life._i1e_fresh_transition("minimal", env, seed)
    fresh_before = i1_life._counts(fresh)
    observations, cpu = _acquire(fresh, env, seed, eval_tasks[0].start)
    fresh_metrics = _measure(fresh, env, eval_tasks)
    delta = _counts_delta(fresh_before, i1_life._counts(fresh))
    scratch = i1_life._i1e_fresh_transition("minimal", env, seed)
    ceiling = I0Agent(TrueRules(env), seed)
    fresh_metrics.update({
        "experiences": delta["lived"], "own": delta["own"],
        "delivered": delta["delivered"], "updates": delta["updates"],
        "replays": i1_life._replays(fresh), "acquisition_cpu_us": cpu,
        "observations": len(observations)})
    return {
        "split": split, "world": index, "seed": seed,
        "tasks": len(eval_tasks), "fresh_rate": fresh_metrics["solved_rate"],
        "stratum": i1_nt2._stratum(fresh_metrics["solved_rate"]),
        "within_std": math.sqrt(fresh_metrics["solved_rate"]
                                * (1.0 - fresh_metrics["solved_rate"])),
        "scratch_rate": _measure(scratch, env, eval_tasks)["solved_rate"],
        "ceiling_rate": _measure(ceiling, env, eval_tasks)["solved_rate"],
        "fresh": fresh_metrics}


def calibrate(train_worlds=8, seeds=(0, 1, 2), *, commit=UNKNOWN, dirty=UNKNOWN,
              image=UNKNOWN):
    """Train-only fresh calibration; val and test are refused."""
    seeds = tuple(seeds)
    if (not isinstance(train_worlds, int) or train_worlds < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)):
        raise ValueError("train_worlds positive and seeds must be integers")
    rows = [_fresh_row("train", index, seed)
            for index in range(train_worlds) for seed in seeds]
    rates = [row["fresh_rate"] for row in rows]
    intermediate = sum(LOW < rate < HIGH for rate in rates)
    pooled = {
        "rows": len(rows), "tasks": sum(row["tasks"] for row in rows),
        "rates": {"fresh": sum(row["fresh_rate"] for row in rows) / len(rows),
                  "scratch": sum(row["scratch_rate"] for row in rows) / len(rows),
                  "ceiling": sum(row["ceiling_rate"] for row in rows) / len(rows)},
        "fresh_intermediate_fraction": intermediate / len(rows),
        "fresh_mean_within_std": sum(row["within_std"] for row in rows) / len(rows),
    }
    complete = all(row["tasks"] == EVAL_TASKS for row in rows)
    ceiling = all(row["ceiling_rate"] == 1.0 for row in rows)
    scratch = all(row["scratch_rate"] == 0.0 for row in rows)
    fresh_ok = (LOW < pooled["rates"]["fresh"] < HIGH
                and pooled["fresh_intermediate_fraction"] >= MIN_INTERMEDIATE_FRACTION
                and pooled["fresh_mean_within_std"] >= MIN_MEAN_WITHIN_STD)
    criterion = {"complete": complete, "ceiling_one": ceiling, "scratch_zero": scratch,
                 "fresh_non_saturated": fresh_ok,
                 "criterion_met": bool(complete and ceiling and scratch and fresh_ok)}
    return {
        "experiment": "w10", "mode": "calibrate", "split": "train",
        "worlds": train_worlds, "seeds": list(seeds),
        "tasks_per_world": EVAL_TASKS, "settings": {
            "family": partial.FAMILY, "practice": PRACTICE, "heldout": HELDOUT,
            "training_tasks": TRAIN_TASKS, "eval_tasks": EVAL_TASKS,
            "new_learn": i1_life.NEW_LEARN, "new_chunks": list(i1_life.NEW_CHUNKS),
            "acquisition": "gap_voi", "task_actions": skill_i0.TASK_ACTIONS,
            "task_ticks": skill_i0.TASK_TICKS, "task_budget": skill_i0.BUDGET,
            "criterion_range": [LOW, HIGH],
            "min_intermediate_fraction": MIN_INTERMEDIATE_FRACTION,
            "min_mean_within_std": MIN_MEAN_WITHIN_STD},
        "criterion": CRITERION, "decision_rule": DECISION,
        "manifest": _manifest(commit, dirty, image),
        "rows": rows, "pooled": pooled, "criterion": criterion}


def screen(train_worlds=8, val_worlds=5, seeds=(0, 1, 2), *, commit=UNKNOWN,
           dirty=UNKNOWN, image=UNKNOWN):
    """Train calibration then frozen val evaluation; raw JSON holds both."""
    train = calibrate(train_worlds, seeds, commit=commit, dirty=dirty, image=image)
    val = evaluate("val", val_worlds, seeds, commit=commit, dirty=dirty, image=image)
    val["experiment"] = "w10"
    val["train"] = {
        "worlds": train["worlds"], "seeds": train["seeds"],
        "pooled": train["pooled"], "criterion": train["criterion"]}
    val["criterion"] = CRITERION
    val["decision_rule"] = DECISION
    return val


def _f(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_report(report):
    """Deterministic compact tables rendered from the W10 JSON report."""
    lines = [f"experiment=w10 split={report['split']} worlds={report['worlds']} "
             f"seeds={report['seeds']} conditions={report['conditions']}"]
    if "train" in report:
        tr = report["train"]
        lines += [f"train criterion={tr['criterion']} "
                  f"fresh_rate={_f(tr['pooled']['rates']['fresh'])} "
                  f"fresh_intermediate={_f(tr['pooled']['fresh_intermediate_fraction'])} "
                  f"fresh_mean_std={_f(tr['pooled']['fresh_mean_within_std'])}"]
    lines += ["", "Val pooled solved rates.",
              "| condition | agent | privileged | solved | opportunities | "
              "skill_uses | skill_decisions | state_bytes_median |",
              "|---|---|---|---|---|---|---|---|"]
    for name in CONDITIONS:
        rows = report["rows"]
        solved = sum(r["conditions"][name]["solved"] for r in rows)
        total = sum(r["tasks"] for r in rows)
        uses = sum(r["conditions"][name]["skill_uses"] for r in rows)
        decisions = sum(r["conditions"][name]["skill_plan_decisions"] for r in rows)
        bytes_ = i1_nt2._median(
            [r["conditions"][name]["memory"]["state_bytes"] for r in rows])
        lines.append(f"| {name} | {'yes' if name in AGENTS else 'no'} | "
                     f"{'yes' if name in PRIVILEGED else 'no'} | "
                     f"{_f(report['pooled']['rates'][name])} | {total} | {uses} | "
                     f"{decisions} | {bytes_:.0f} |")
    lines += ["", "Per-world-seed rows (solved rate per condition; stratum=fresh stratum).",
              "| world | seed | stratum | " + " | ".join(CONDITIONS) +
              " | ws-me | me-min | skill_uses | skill_dec |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in sorted(report["rows"], key=lambda r: (r["seed"], r["world"])):
        cells = [_f(row["conditions"][name]["solved_rate"]) for name in CONDITIONS]
        lines.append(
            f"| {row['world']} | {row['seed']} | {row['stratum']} | "
            + " | ".join(cells) +
            f" | {_f(row['differences']['skills_minus_extra'])} | "
            f"{_f(row['differences']['extra_minus_minimal'])} | "
            f"{row['conditions']['with_skills']['skill_uses']} | "
            f"{row['conditions']['with_skills']['skill_plan_decisions']} |")
    lines += ["", "Per-seed summary (medians and ranges over worlds; "
              "CPU is shared-host non-citable).",
              "| seed | condition | solved median | solved min..max | nodes median | "
              "skill_uses median | skill_decisions median | exp median | upd median | "
              "rep median | state_bytes median | cpu_us median |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for seed_entry in report["summary"]:
        for name in CONDITIONS:
            item = seed_entry["conditions"][name]
            solved = item["solved_rate"]
            nodes = item["nodes"]
            uses = item["skill_uses"]
            decisions = item["skill_plan_decisions"]
            exp = item["experiences"]
            upd = item["updates"]
            rep = item["replays"]
            bytes_ = item["state_bytes"]
            cpu = item["cpu_us"]
            lines.append(
                f"| {seed_entry['seed']} | {name} | {_f(solved['median'])} | "
                f"{_f(solved['min'])}..{_f(solved['max'])} | "
                f"{_f(nodes['median'], 1)} | {_f(uses['median'], 1)} | "
                f"{_f(decisions['median'], 1)} | {_f(exp['median'], 1)} | "
                f"{_f(upd['median'], 1)} | {_f(rep['median'], 0)} | "
                f"{_f(bytes_['median'], 0)} | {_f(cpu['median'], 1)} |")
    lines += ["", "Per-seed paired differences (median and range over worlds).",
              "| seed | " + " | ".join(DIFFERENCES) + " |",
              "|---|" + "---|" * len(DIFFERENCES)]
    for seed_entry in report["summary"]:
        cells = []
        for name in DIFFERENCES:
            stat = seed_entry["differences"][name]
            cells.append(f"{_f(stat['median'])} ({_f(stat['min'])}..{_f(stat['max'])})")
        lines.append(f"| {seed_entry['seed']} | " + " | ".join(cells) + " |")
    lines += ["", "Strata and discovery (per row).",
              "| world | seed | training_solved | trajectories | verification_exp | "
              "knowledge_acc | verification_match | stage6_match | fresh_budget |",
              "|---|---|---|---|---|---|---|---|---|"]
    for row in sorted(report["rows"], key=lambda r: (r["seed"], r["world"])):
        disc = row["discovery"]
        matched = row["matched"]
        lines.append(
            f"| {row['world']} | {row['seed']} | {disc['training_solved']}/"
            f"{disc['training_tasks']} | {disc['trajectories']} | "
            f"{disc['verification_experiences']} | "
            f"{_f(disc['knowledge_accuracy'])} | "
            f"{'yes' if matched['verification'] else 'NO'} | "
            f"{'yes' if matched['stage6_skills_extra'] else 'NO'} | "
            f"{'yes' if matched['fresh_budget'] else 'NO'} |")
    lines += ["", "Strata pooled:", str(report["pooled"]["by_stratum"]),
              "Decision:", str(report["decision"]), ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.i1_w10", description=__doc__)
    parser.add_argument("--mode", choices=("screen", "evaluate", "calibrate"),
                        default="screen")
    parser.add_argument("--split", choices=SPLITS, default=None)
    parser.add_argument("--worlds", type=int, default=5)
    parser.add_argument("--train-worlds", type=int, default=8)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True)
    try:
        args = parser.parse_args(argv)
    except SystemExit as code:
        return int(code.code)
    if args.split == "test":
        print("lab.i1_w10: the test split is refused", file=sys.stderr)
        return 2
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        if args.mode == "calibrate":
            report = calibrate(args.worlds if args.split else args.train_worlds, seeds,
                               commit=args.commit, dirty=args.dirty, image=args.image)
        elif args.mode == "evaluate":
            split = args.split or "val"
            if split == "test":
                raise ValueError("the test split is refused")
            report = evaluate(split, args.worlds, seeds, commit=args.commit,
                              dirty=args.dirty, image=args.image)
        else:
            if args.split not in (None, "val"):
                raise ValueError("screen verifies on val only")
            report = screen(args.train_worlds, args.worlds, seeds,
                            commit=args.commit, dirty=args.dirty, image=args.image)
    except ValueError as error:
        print(f"lab.i1_w10: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
