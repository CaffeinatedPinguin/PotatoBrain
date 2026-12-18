"""W8 retention robustness over the existing RET1 interfaces (``val`` only, ``test`` refused).

Thin benchmark over ``lab.i1_retention`` (environments, probe/task sets, checkpoint
measurement, fresh twins and strata) on a harder noisy/sparse stream: fewer repetitions
(``phase_length`` calibrated on ``train``), partially overlapping A/B contexts (2 of 8 rules
changed and phase-specific pair subsets), i.i.d. observation noise and seeded sporadic
contradictions.  Existing agents only: default ``minimal`` latent-cause model, existing
``context`` (TrackedContext), ``window`` (WindowAgent), ``belief`` (BeliefAgent), simple
``overwrite`` (ModelAgent) and marked evaluation-only ``ceiling`` (TrueRules).  Reports false
changes, knowledge loss, retention of A rules not re-observed since return, recovery time,
interference and separate experiences/updates/replays/CPU/memory.  No learner, memory
mechanism, dependency or default strategy is added or changed.
"""
from __future__ import annotations

import argparse
import json
import pickle
import platform
import random
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from lab import i1_life, i1_ret2
from lab import i1_retention as ret
from lab.env import SPLITS, derive_seed
from lab.skill_belief import BeliefAgent
from lab.skill_i0 import I0Agent, _set_env
from lab.skill_noise import WindowAgent

SCENARIOS = {"steady": ("A", "A"), "return": ("A", "B", "A")}
SCENARIO_NAMES = tuple(SCENARIOS)
AGENT_ARMS = ("minimal", "context", "window", "belief", "overwrite")
ARMS = AGENT_ARMS + ("ceiling",)
ORACLE_ARMS = ("ceiling",)
CONTEXTUAL_ARMS = ("minimal", "context")
PHASE_LENGTHS = (24, 32, 48)
PHASE_LENGTH = 48  # frozen from train calibration (selected 48)
NOISE, SPORADIC, CHANGED = 0.2, 2, 2
TARGET, INCONCLUSIVE = 0.8, 0.2
COUNTER_KEYS = ret.COUNTER_KEYS
MEMORY_KEYS = ret.MEMORY_KEYS + ("beliefs",)
MECH_KEYS = ("contexts", "switches", "creates", "evictions", "rejected",
             "decays", "window_resets", "replays")
PRIMARY = "return_unseen_accuracy"
SUMMARY_METRICS = (
    "baseline_accuracy_a", "baseline_task_a", "current_knowledge_loss",
    "return_start_accuracy", "return_start_task", "return_unseen_accuracy",
    "return_unseen_accuracy_8", "return_end_accuracy", "return_end_task",
    "forgetting_accuracy", "forgetting_task", "recovery_experiences",
    "recovery_to_baseline_experiences", "fresh_recovery_experiences",
    "early_auc", "learning_auc", "fresh_return_end_accuracy",
    "fresh_return_end_task", "relearning_gain_accuracy", "relearning_gain_task",
    "relearning_saving_experiences", "b_end_accuracy", "b_fresh_end_accuracy",
    "b_interference_accuracy", "b_interference_task", "b_recovery_experiences",
    "false_changes", "contradictions", "final_accuracy", "final_task_success",
    "context_end_correct_share", "context_switches", "context_creates",
    "context_evictions", "context_rejected", "belief_decays", "window_resets",
    "final_contexts",
)
PAIRED_METRICS = (
    "return_start_accuracy", "return_start_task", "return_unseen_accuracy",
    "forgetting_accuracy", "forgetting_task", "recovery_experiences",
    "recovery_to_baseline_experiences", "early_auc", "learning_auc",
    "b_interference_accuracy", "b_interference_task", "relearning_gain_accuracy",
    "current_knowledge_loss", "false_changes", "contradictions",
    "context_end_correct_share", "final_task_success",
)
PAIRS = (
    ("minimal", "overwrite"), ("context", "overwrite"), ("belief", "overwrite"),
    ("window", "overwrite"), ("minimal", "window"), ("context", "window"),
    ("belief", "window"), ("minimal", "ceiling"),
)
UNKNOWN = ret.UNKNOWN


def _default_checkpoints(phase_length):
    marks = {0, 8, 16, phase_length}
    if phase_length >= 32:
        marks.add(32)
    return tuple(sorted(mark for mark in marks if mark <= phase_length))


def _validate_checkpoints(phase_length, checkpoints):
    values = tuple(int(value) for value in checkpoints)
    if (not values or values[0] != 0 or values[-1] < 1
            or any(value < 0 or value > phase_length for value in values)
            or list(values) != sorted(set(values))):
        raise ValueError("checkpoints must be sorted unique integers starting at 0 "
                         "and not above phase_length")
    return values


def _new_agent(arm, env, seed):
    if arm == "minimal":
        return i1_life._i1e_resident("minimal", env, seed).transition
    if arm == "context":
        return i1_life._i1e_resident("current", env, seed).transition
    if arm == "overwrite":
        return i1_life._transition_agent("overwrite", env, seed)
    if arm == "window":
        return I0Agent(WindowAgent(seed), seed)
    if arm == "belief":
        return I0Agent(BeliefAgent(seed), seed)
    if arm == "ceiling":
        return i1_life._transition_agent("ceiling", env, seed)
    raise ValueError(f"unknown arm {arm!r}")


def _contextual(arm):
    return arm in CONTEXTUAL_ARMS


def _mech(agent):
    model = getattr(agent, "model", agent)
    causes = getattr(model, "causes", None)
    models = getattr(model, "models", None)
    contexts = len(causes) if causes is not None else (
        len(models) if models is not None else 1)
    return {
        "contexts": contexts,
        "switches": int(getattr(model, "switches", 0)),
        "creates": int(getattr(model, "creates",
                               max(0, contexts - 1) if models is not None else 0)),
        "evictions": int(getattr(model, "evictions", 0)),
        "rejected": int(getattr(model, "rejected", 0)),
        "decays": int(getattr(model, "decays", 0)),
        "window_resets": int(getattr(model, "changes", 0)),
        "replays": int(getattr(model, "replays", 0)),
    }


def _wrong(item, truth):
    return item if item != truth else tuple(1 - bit for bit in item)


def observations(split, world, env, tag, occurrence, count, noise=NOISE,
                 sporadic=SPORADIC):
    """Shared noisy sparse observations with seeded sporadic contradictions."""
    base = ret._stream_pairs(split, world)
    order_rng = random.Random(derive_seed("i1-w8-order", split, world, tag,
                                          occurrence))
    order = [base[order_rng.randrange(len(base))] for _ in range(count)]
    rng = random.Random(derive_seed("i1-w8-noise", split, world, tag,
                                    occurrence, noise))
    events = set()
    if sporadic:
        pick = random.Random(derive_seed("i1-w8-sporadic", split, world, tag,
                                         occurrence, sporadic))
        events = set(pick.sample(range(count), min(sporadic, count)))
    out = []
    for step, (item, op) in enumerate(order):
        truth = env.apply(item, op)
        wrong = rng.random() < noise or step in events
        out.append((item, op, _wrong(item, truth) if wrong else truth))
    return out


def _split_entry(entry, tag):
    by_op = entry["probe_by_op"][tag]
    observed = set(entry["observed_ops"])
    unseen = [value for op, value in by_op.items() if op not in observed]
    seen = [value for op, value in by_op.items() if op in observed]
    entry["unseen_accuracy"] = sum(unseen) / len(unseen) if unseen else None
    entry["seen_accuracy"] = sum(seen) / len(seen) if seen else None
    entry["unseen_ops"] = len(unseen)
    entry["seen_ops"] = len(seen)


def _run_phase(agent, env, tag, envs, probes, task_map, reverses, obs, checkpoints, arm):
    _set_env(agent, env)
    chosen = set(checkpoints)
    entries, learn_ns, eval_ns, false_changes, contradictions = [], 0, 0, 0, 0
    context_pairs = list(dict.fromkeys((item, op) for item, op, _ in obs))
    seen_ops = set()

    def measure(step):
        nonlocal eval_ns
        started = time.process_time_ns()
        entry = ret._measure_checkpoint(
            agent, env, tag, envs, probes, context_pairs, task_map, reverses,
            "minimal" if _contextual(arm) else arm, step, seen_ops)
        _split_entry(entry, tag)
        entry["false_changes"] = false_changes
        entry["contradictions"] = contradictions
        entry["mech"] = _mech(agent)
        eval_ns += time.process_time_ns() - started
        entries.append(entry)

    if 0 in chosen:
        measure(0)
    for step, (item, op, result) in enumerate(obs, 1):
        started = time.process_time_ns()
        if hasattr(agent, "stats"):
            agent.stats["lived"] += 1
        truth = env.apply(item, op)
        before = agent.model.predict(item, op)
        contradictions += int(result != truth)
        seen_ops.add(op)
        i1_life._observe_source(agent, item, op, result, "delivered")
        after = agent.model.predict(item, op)
        false_changes += int(before == truth and after != truth)
        learn_ns += time.process_time_ns() - started
        if step in chosen:
            measure(step)
    return entries, learn_ns, eval_ns, false_changes, contradictions


def _fresh_curve(arm, env, tag, envs, probes, task_map, reverses, seed, obs,
                 checkpoints, cache, key):
    if cache is not None and key in cache:
        return cache[key]
    fresh = _new_agent(arm, env, seed)
    entries, learn_ns, eval_ns, false_changes, contradictions = _run_phase(
        fresh, env, tag, envs, probes, task_map, reverses, obs, checkpoints, arm)
    result = {
        "checkpoints": entries, "experiences": len(obs),
        "counters": i1_life._counts(fresh), "memory": ret._memory(fresh.model),
        "mechanism": _mech(fresh), "state_bytes": len(pickle.dumps(fresh)),
        "false_changes": false_changes, "contradictions": contradictions,
        "cpu_us": (learn_ns + eval_ns) / 1000.0,
        "learn_cpu_us": learn_ns / 1000.0, "eval_cpu_us": eval_ns / 1000.0,
        "stream_hash": i1_life._observation_hash(obs),
    }
    if cache is not None:
        cache[key] = result
    return result


def _run_row(split, world, seed, scenario, arm, phase_length, noise, sporadic,
             checkpoints, setup, fresh_cache):
    envs_all = setup["envs"]
    tags = SCENARIOS[scenario]
    active = tuple(dict.fromkeys(tags))
    envs = {tag: envs_all[tag] for tag in active}
    probes, task_map, reverses = setup["probes"], setup["tasks"], setup["reverses"]
    agent = _new_agent(arm, envs_all["A"], seed)
    occurrence, phases = {}, []
    start_counts = i1_life._counts(agent)
    learn_ns = eval_ns = 0
    for position, tag in enumerate(tags):
        occ = occurrence.get(tag, 0)
        occurrence[tag] = occ + 1
        obs = observations(split, world, envs[tag], tag, occ, phase_length,
                           noise, sporadic)
        digest = i1_life._observation_hash(obs)
        before = i1_life._counts(agent)
        entries, phase_learn, phase_eval, false_ch, contra = _run_phase(
            agent, envs[tag], tag, envs, probes, task_map, reverses, obs,
            checkpoints, arm)
        learn_ns += phase_learn
        eval_ns += phase_eval
        delta = i1_life._delta(before, i1_life._counts(agent))
        fresh_key = (split, world, seed, arm, tag, occ, digest, phase_length,
                     checkpoints, noise, sporadic)
        fresh = _fresh_curve(arm, envs[tag], tag, envs, probes, task_map,
                             reverses, seed, obs, checkpoints, fresh_cache,
                             fresh_key)
        phases.append({
            "position": position, "tag": tag, "occurrence": occ,
            "stream_hash": digest, "checkpoints": entries, "fresh": fresh,
            "counters": delta, "false_changes": false_ch, "contradictions": contra,
            "learn_cpu_us": phase_learn / 1000.0, "eval_cpu_us": phase_eval / 1000.0,
            "memory": ret._memory(agent.model), "mechanism": _mech(agent),
        })
    total = i1_life._delta(start_counts, i1_life._counts(agent))
    row = {
        "world": world, "seed": seed, "scenario": scenario, "arm": arm,
        "meta": ret._meta(arm), "phase_length": phase_length, "noise": noise,
        "sporadic": sporadic, "phases": phases,
        "counters": {
            "experiences": total["lived"], "delivered": total["delivered"],
            "updates": total["updates"], "predictions": total["predictions"],
            "own": total["own"], "replays": i1_life._replays(agent),
            "cpu_us": (learn_ns + eval_ns) / 1000.0,
            "learn_cpu_us": learn_ns / 1000.0, "eval_cpu_us": eval_ns / 1000.0,
            "state_bytes": len(pickle.dumps(agent)),
        },
        "memory": ret._memory(agent.model), "mechanism": _mech(agent),
        "stratum": None, "fresh_stratum_task_success": None, "streams_match": True,
    }
    row["metrics"] = _metrics(row)
    return row


def _auc(curve, tag, budget):
    return i1_ret2._auc([(entry["experiences"], entry["probe"][tag])
                         for entry in curve if entry["experiences"] <= budget])


def _metrics(row):
    phases = row["phases"]
    base_end = phases[0]["checkpoints"][-1]
    last = phases[-1]
    last_end = last["checkpoints"][-1]
    mech = row["mechanism"]
    out = {
        "baseline_accuracy_a": base_end["probe"]["A"],
        "baseline_task_a": base_end["task_success"],
        "final_tag": last["tag"],
        "final_accuracy": last_end["probe"][last["tag"]],
        "final_task_success": last_end["task_success"],
        "false_changes": sum(phase["false_changes"] for phase in phases),
        "contradictions": sum(phase["contradictions"] for phase in phases),
        "context_switches": mech["switches"], "context_creates": mech["creates"],
        "context_evictions": mech["evictions"], "context_rejected": mech["rejected"],
        "belief_decays": mech["decays"], "window_resets": mech["window_resets"],
        "final_contexts": mech["contexts"],
    }
    if len(phases) == 2 and phases[0]["tag"] == phases[1]["tag"]:
        out["current_knowledge_loss"] = max(
            0.0, base_end["probe"]["A"] - last_end["probe"]["A"])
    returns = [phase for phase in phases[1:]
               if phase["tag"] == "A" and phases[phase["position"] - 1]["tag"] != "A"]
    if returns:
        phase = returns[0]
        curve, fresh = phase["checkpoints"], phase["fresh"]["checkpoints"]
        start, end = curve[0], curve[-1]
        rec = ret._first_checkpoint(curve, "probe", TARGET, "A")
        fresh_rec = ret._first_checkpoint(fresh, "probe", TARGET, "A")
        at8 = next((entry for entry in curve if entry["experiences"] == 8), None)
        out.update({
            "return_start_accuracy": start["probe"]["A"],
            "return_start_task": start["task_success"],
            "return_unseen_accuracy": start["unseen_accuracy"],
            "return_unseen_accuracy_8": (at8["unseen_accuracy"]
                                         if at8 is not None else None),
            "return_end_accuracy": end["probe"]["A"],
            "return_end_task": end["task_success"],
            "forgetting_accuracy": base_end["probe"]["A"] - start["probe"]["A"],
            "forgetting_task": base_end["task_success"] - start["task_success"],
            "recovery_experiences": rec,
            "recovery_to_baseline_experiences": ret._first_checkpoint(
                curve, "probe", base_end["probe"]["A"] - INCONCLUSIVE, "A"),
            "fresh_recovery_experiences": fresh_rec,
            "early_auc": _auc(curve, "A", 16),
            "learning_auc": _auc(curve, "A", curve[-1]["experiences"]),
            "fresh_return_end_accuracy": fresh[-1]["probe"]["A"],
            "fresh_return_end_task": fresh[-1]["task_success"],
            "relearning_gain_accuracy": end["probe"]["A"] - fresh[-1]["probe"]["A"],
            "relearning_gain_task": end["task_success"] - fresh[-1]["task_success"],
            "relearning_saving_experiences": (
                fresh_rec - rec if fresh_rec is not None and rec is not None else None),
        })
    b_phase = next((phase for phase in phases if phase["tag"] == "B"), None)
    if b_phase is not None:
        bc, bf = b_phase["checkpoints"], b_phase["fresh"]["checkpoints"]
        out.update({
            "b_end_accuracy": bc[-1]["probe"]["B"],
            "b_fresh_end_accuracy": bf[-1]["probe"]["B"],
            "b_interference_accuracy": bc[-1]["probe"]["B"] - bf[-1]["probe"]["B"],
            "b_interference_task": bc[-1]["task_success"] - bf[-1]["task_success"],
            "b_recovery_experiences": ret._first_checkpoint(bc, "probe", TARGET, "B"),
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


def _stratum_info(split, world, seed, phase_length, noise, sporadic,
                  checkpoints, setup, cache):
    env_a = setup["envs"]["A"]
    obs = observations(split, world, env_a, "A", 0, phase_length, noise, sporadic)
    digest = i1_life._observation_hash(obs)
    key = (split, world, seed, "minimal", "A", 0, digest, phase_length,
           checkpoints, noise, sporadic)
    fresh = _fresh_curve("minimal", env_a, "A", {"A": env_a}, setup["probes"],
                         {"A": setup["tasks"]["A"]},
                         {"A": setup["reverses"]["A"]}, seed, obs, checkpoints,
                         cache, key)
    value = fresh["checkpoints"][-1]["task_success"]
    return {"fresh_task_success": value, "stratum": ret._stratum(value)}


def run(scenario, arm, world=0, seed=0, split="val", phase_length=PHASE_LENGTH,
        checkpoints=None, noise=NOISE, sporadic=SPORADIC):
    """One W8 world-seed-scenario-arm row; ``test`` is refused."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario; available: {', '.join(SCENARIO_NAMES)}")
    if arm not in ARMS:
        raise ValueError(f"unknown arm; available: {', '.join(ARMS)}")
    if (not isinstance(world, int) or world < 0 or not isinstance(seed, int)
            or not isinstance(phase_length, int) or phase_length < 1):
        raise ValueError("world and seed must be integers and phase_length positive")
    if not 0.0 <= noise <= 1.0 or not isinstance(sporadic, int) or sporadic < 0:
        raise ValueError("noise must be a probability and sporadic a non-negative integer")
    checkpoints = (_default_checkpoints(phase_length) if checkpoints is None
                   else _validate_checkpoints(phase_length, checkpoints))
    setup, cache = ret._setup(split, world), {}
    info = _stratum_info(split, world, seed, phase_length, noise, sporadic,
                         checkpoints, setup, cache)
    row = _run_row(split, world, seed, scenario, arm, phase_length, noise,
                   sporadic, checkpoints, setup, cache)
    row["stratum"] = info["stratum"]
    row["fresh_stratum_task_success"] = info["fresh_task_success"]
    return row


def _world_rows(args):
    (split, world, seeds, scenarios, arms, phase_length, noise, sporadic,
     checkpoints) = args
    setup, cache, rows, strata = ret._setup(split, world), {}, [], []
    for seed in seeds:
        info = _stratum_info(split, world, seed, phase_length, noise, sporadic,
                             checkpoints, setup, cache)
        strata.append({"world": world, "seed": seed, **info})
        for scenario in scenarios:
            group = []
            for arm in arms:
                row = _run_row(split, world, seed, scenario, arm, phase_length,
                               noise, sporadic, checkpoints, setup, cache)
                row["stratum"] = info["stratum"]
                row["fresh_stratum_task_success"] = info["fresh_task_success"]
                group.append(row)
            for position in range(len(SCENARIOS[scenario])):
                hashes = {row["phases"][position]["stream_hash"] for row in group}
                if len(hashes) != 1:
                    raise RuntimeError("arms observed different observation streams")
            rows.extend(group)
    return rows, strata


def _summarize(rows, seeds, scenarios, arms):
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
                summary.append({
                    "seed": seed, "scenario": scenario, "arm": arm,
                    "meta": ret._meta(arm), "runs": len(group),
                    "metrics": {key: ret._stat([row["metrics"].get(key)
                                                for row in group])
                                for key in SUMMARY_METRICS},
                    "counters": {key: ret._stat([row["counters"].get(key)
                                                 for row in group])
                                 for key in COUNTER_KEYS},
                    "memory": {key: ret._stat([row["memory"].get(key)
                                               for row in group])
                               for key in MEMORY_KEYS},
                    "mechanism": {key: ret._stat([row["mechanism"].get(key)
                                                  for row in group])
                                  for key in MECH_KEYS},
                    "context_end_choices": counts,
                    "context_end_total": sum(counts.values()),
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
                        "pair": f"{left}_minus_{right}", "stratum": a["stratum"],
                        "metrics": diffs,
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
                            "metrics": {key: ret._stat([row["metrics"].get(key)
                                                        for row in subset])
                                        for key in PAIRED_METRICS}}

                paired_summary.append({
                    "seed": seed, "scenario": scenario, "pair": name,
                    "all": block(group),
                    "by_stratum": {stratum: block([row for row in group
                                                   if row["stratum"] == stratum])
                                   for stratum in ret.STRATA},
                })
    return summary, paired_rows, paired_summary


def evaluate(split="val", worlds=8, seeds=(0, 1, 2), scenarios=SCENARIO_NAMES,
             arms=ARMS, phase_length=PHASE_LENGTH, noise=NOISE, sporadic=SPORADIC,
             checkpoints=None, workers=1, commit=UNKNOWN, dirty=UNKNOWN,
             image=UNKNOWN):
    """Run W8 on train/val only; ``test`` is refused."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, scenarios, arms = tuple(seeds), tuple(scenarios), tuple(arms)
    if (not isinstance(worlds, int) or worlds < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)
            or not scenarios or any(name not in SCENARIOS for name in scenarios)
            or not arms or any(name not in ARMS for name in arms)
            or not isinstance(workers, int) or workers < 1
            or not isinstance(phase_length, int) or phase_length < 1
            or not 0.0 <= noise <= 1.0 or not isinstance(sporadic, int) or sporadic < 0):
        raise ValueError("invalid worlds, seeds, scenarios, arms, phase_length, "
                         "noise, sporadic or workers")
    checkpoints = (_default_checkpoints(phase_length) if checkpoints is None
                   else _validate_checkpoints(phase_length, checkpoints))
    started = time.process_time()
    args = [(split, world, seeds, scenarios, arms, phase_length, noise, sporadic,
             checkpoints) for world in range(worlds)]
    rows, strata = [], []
    if workers > 1 and worlds > 1:
        with ProcessPoolExecutor(max_workers=min(workers, worlds)) as pool:
            results = list(pool.map(_world_rows, args))
        for world_rows, world_strata in results:
            rows.extend(world_rows)
            strata.extend(world_strata)
    else:
        for item in args:
            world_rows, world_strata = _world_rows(item)
            rows.extend(world_rows)
            strata.extend(world_strata)
    summary, paired_rows, paired_summary = _summarize(
        rows, seeds, scenarios, arms)
    return {
        "experiment": "w8", "split": split, "worlds": worlds,
        "seeds": list(seeds), "scenarios": list(scenarios), "arms": list(arms),
        "agents": [arm for arm in arms if ret._meta(arm)["agent"]],
        "oracle": [arm for arm in arms if ret._meta(arm)["oracle"]],
        "phase_length": phase_length, "noise": noise, "sporadic": sporadic,
        "changed": CHANGED, "checkpoints": list(checkpoints),
        "base_pairs": ret.BASE_PAIRS, "probe_pairs": ret.PROBE_PAIRS,
        "tasks_per_world": ret.TASKS, "depth": ret.DEPTH,
        "target": TARGET, "inconclusive": INCONCLUSIVE, "primary": PRIMARY,
        "strata": list(ret.STRATA),
        "settings": {
            "stream": "base 32 practice pairs shuffled and truncated/repeated to "
                      "phase_length; iid observation noise plus seeded sporadic "
                      "contradictions; A/B contexts share 6 of 8 rules",
            "delivered": True, "contextual_arms": list(CONTEXTUAL_ARMS),
            "arms": {arm: ret._meta(arm) for arm in arms},
            "recovery_target": TARGET, "inconclusive_margin": INCONCLUSIVE,
            "primary_endpoint": PRIMARY,
            "decision_rule": ">=0.2 primary gain over overwrite and window on the "
                             "return scenario with steady current_knowledge_loss<=0.1",
        },
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version(),
                     "platform": platform.platform(),
                     "peak_rss_kib": max(
                         resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                         resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)},
        "cpu_s": time.process_time() - started,
        "rows": rows, "summary": summary, "strata_rows": strata,
        "paired_rows": paired_rows, "paired_summary": paired_summary,
    }


def calibrate(split="train", worlds=4, seeds=(0,), candidates=PHASE_LENGTHS,
              noise=NOISE, sporadic=SPORADIC, workers=1, commit=UNKNOWN,
              dirty=UNKNOWN, image=UNKNOWN):
    """Train-only phase-length calibration; freezes the selected parameter for val."""
    if split != "train":
        raise ValueError("calibration runs only on train; val and test are refused")
    candidates = tuple(candidates)
    if (not candidates or any(not isinstance(value, int) or value < 1
                              for value in candidates)
            or len(set(candidates)) != len(candidates)):
        raise ValueError("candidates must be distinct positive integers")
    started = time.process_time()
    records, rows_out = [], []
    for length in candidates:
        report = evaluate(split, worlds, seeds, ("steady",), ("overwrite",),
                          length, noise, sporadic, None, workers, commit, dirty,
                          image)
        values = [row["metrics"]["baseline_accuracy_a"] for row in report["rows"]]
        present = [value for value in values if value is not None]
        losses = [row["metrics"].get("current_knowledge_loss") for row in report["rows"]]
        records.append({
            "phase_length": length, "runs": len(present),
            "baseline_accuracy_median": ret._stat(present)["median"],
            "baseline_accuracy_min": min(present) if present else None,
            "baseline_accuracy_max": max(present) if present else None,
            "baseline_task_median": ret._stat(
                [row["metrics"]["baseline_task_a"] for row in report["rows"]])["median"],
            "current_knowledge_loss_median": ret._stat(losses)["median"],
            "false_changes_median": ret._stat(
                [row["metrics"]["false_changes"] for row in report["rows"]])["median"],
            "checkpoints": list(_default_checkpoints(length)),
        })
        for row in report["rows"]:
            rows_out.append({
                "phase_length": length, "world": row["world"], "seed": row["seed"],
                "baseline_accuracy_a": row["metrics"]["baseline_accuracy_a"],
                "baseline_task_a": row["metrics"]["baseline_task_a"],
                "current_knowledge_loss": row["metrics"].get("current_knowledge_loss"),
                "false_changes": row["metrics"]["false_changes"],
                "contradictions": row["metrics"]["contradictions"],
                "experiences": row["counters"]["experiences"],
                "updates": row["counters"]["updates"],
                "state_bytes": row["counters"]["state_bytes"],
            })
    eligible = [record for record in records
                if record["baseline_accuracy_median"] is not None
                and INCONCLUSIVE < record["baseline_accuracy_median"] < TARGET]
    pool = eligible or [record for record in records
                        if record["baseline_accuracy_median"] is not None]
    if not pool:
        raise RuntimeError("calibration produced no measurable overwrite accuracy")
    chosen = min(pool, key=lambda record: (
        abs(record["baseline_accuracy_median"] - 0.5), record["phase_length"]))
    return {
        "experiment": "w8", "mode": "calibration", "split": split,
        "worlds": worlds, "seeds": list(seeds), "candidates": list(candidates),
        "criterion": "overwrite steady A-probe median closest to 0.5; require "
                     "0.2 < median < 0.8 if any candidate qualifies; ties lower "
                     "phase_length", "noise": noise, "sporadic": sporadic,
        "records": records, "rows": rows_out,
        "selected_phase_length": chosen["phase_length"],
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version(),
                     "platform": platform.platform()},
        "cpu_s": time.process_time() - started,
    }


def _markdown_table(lines, headers, rows):
    lines.append("| " + " | ".join(str(cell) for cell in headers) + " |")
    lines.append("|" + "---|" * len(headers))
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")


def render_report(report):
    """Deterministic markdown tables rendered from the W8 JSON report."""
    def f(value, digits=3):
        return "-" if value is None else f"{value:.{digits}f}"

    def span(stat, digits=3):
        if stat["median"] is None:
            return "-"
        if stat["min"] == stat["max"]:
            return f"{stat['min']:.{digits}f}"
        return f"{stat['min']:.{digits}f}..{stat['max']:.{digits}f}"

    lines = [
        f"split={report['split']} worlds={report['worlds']} seeds={report['seeds']} "
        f"scenarios={report['scenarios']} phase_length={report['phase_length']} "
        f"noise={report['noise']} sporadic={report['sporadic']} "
        f"checkpoints={report['checkpoints']} primary={report['primary']} "
        f"oracle={report['oracle']} commit={report['manifest']['commit']} "
        f"dirty={report['manifest']['dirty']}",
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
                  for name in ret.STRATA}
        lines.append(f"Fresh stratum counts by minimal fresh A task success: {counts}.")
        lines.append("")
        _markdown_table(
            lines, ["world", "seed", "fresh_task", "stratum"],
            [[row["world"], row["seed"], f(row["fresh_task_success"]), row["stratum"]]
             for row in strata])
        lines.append("")
    lines.append("Per-seed summary (median and min..max over worlds; shared-host CPU "
                 "is not citable).")
    summary_rows = []
    for entry in report["summary"]:
        m, c = entry["metrics"], entry["counters"]
        choices = entry["context_end_choices"]
        ctx = (choices["correct"] / entry["context_end_total"]
               if entry["context_end_total"] else None)
        summary_rows.append([
            entry["seed"], entry["scenario"], entry["arm"],
            f"{f(m['return_unseen_accuracy']['median'])} "
            f"({span(m['return_unseen_accuracy'])})",
            f"{f(m['return_start_accuracy']['median'])} "
            f"({span(m['return_start_accuracy'])})",
            f(m["current_knowledge_loss"]["median"]),
            f(m["forgetting_accuracy"]["median"]),
            span(m["recovery_experiences"], 0),
            f"{f(m['early_auc']['median'])}",
            f"{f(m['b_interference_accuracy']['median'])} "
            f"({span(m['b_interference_accuracy'])})",
            f"{f(m['return_end_accuracy']['median'])} "
            f"({span(m['return_end_accuracy'])})",
            f"{f(m['final_task_success']['median'])}",
            span(m["false_changes"], 0), span(m["contradictions"], 0),
            f(ctx), span(c["experiences"], 0), span(c["updates"], 0),
            span(c["replays"], 0), span(c["cpu_us"], 0),
            span(c["state_bytes"], 0),
            "yes" if entry["meta"]["oracle"] else "no",
        ])
    _markdown_table(
        lines,
        ["seed", "scenario", "arm", "unseen", "start", "curr_loss", "forget",
         "rec_exp", "early_auc", "b_interf", "return_end", "end_task",
         "false_ch", "contrad", "ctx_end", "experiences", "updates", "replays",
         "cpu_us", "state_bytes", "oracle"],
        summary_rows)
    lines += ["", "Per-seed mechanism counters (median and min..max over worlds)."]
    mech_rows = []
    for entry in report["summary"]:
        mech, mem = entry["mechanism"], entry["memory"]
        mech_rows.append([
            entry["seed"], entry["scenario"], entry["arm"],
            span(mech["contexts"], 0), span(mech["switches"], 0),
            span(mech["creates"], 0), span(mech["evictions"], 0),
            span(mech["rejected"], 0), span(mech["decays"], 0),
            span(mech["window_resets"], 0), span(mech["replays"], 0),
            span(mem["pairs"], 0), span(mem["log"], 0),
            span(mem["beliefs"], 0),
        ])
    _markdown_table(
        lines,
        ["seed", "scenario", "arm", "contexts", "switches", "creates",
         "evictions", "rejected", "decays", "window_resets", "replays", "pairs",
         "log", "beliefs"],
        mech_rows)
    lines += ["", "Per-seed paired differences by fresh stratum (left minus right; "
              "median (min..max), n worlds; differences < 0.2 inconclusive)."]
    paired_rows = []
    for entry in report["paired_summary"]:
        for stratum in ("all",) + ret.STRATA:
            block = (entry["all"] if stratum == "all"
                     else entry["by_stratum"][stratum])
            if not block["n"]:
                continue
            m = block["metrics"]
            paired_rows.append([
                entry["seed"], entry["scenario"], entry["pair"], stratum,
                block["n"],
                f"{f(m['return_unseen_accuracy']['median'])} "
                f"({span(m['return_unseen_accuracy'])})",
                f"{f(m['return_start_accuracy']['median'])} "
                f"({span(m['return_start_accuracy'])})",
                f"{f(m['forgetting_accuracy']['median'])}",
                span(m["recovery_experiences"], 0),
                f"{f(m['early_auc']['median'])}",
                f"{f(m['b_interference_accuracy']['median'])}",
                f"{f(m['current_knowledge_loss']['median'])}",
                f"{f(m['false_changes']['median'])}",
                f"{f(m['final_task_success']['median'])}",
            ])
    _markdown_table(
        lines,
        ["seed", "scenario", "pair", "stratum", "n", "unseen", "start",
         "forget", "rec_exp", "early_auc", "b_interf", "curr_loss", "false_ch",
         "end_task"],
        paired_rows)
    lines += ["", "Per world-seed return curves (experiences: probe accuracy; "
              "unseen/seen A-rule accuracy; context choices)."]
    curve_rows = []
    for row in report["rows"]:
        if row["scenario"] != "return":
            continue
        for phase in row["phases"]:
            if phase["tag"] != "A" or phase["position"] == 0:
                continue
            curve = ";".join(
                f"{c['experiences']}:{f(c['probe']['A'], 2)}"
                for c in phase["checkpoints"])
            split_curve = ";".join(
                f"{c['experiences']}:{f(c['unseen_accuracy'], 2)}/"
                f"{f(c['seen_accuracy'], 2)}" for c in phase["checkpoints"])
            choices = ",".join(str(c["context_choice"])
                               for c in phase["checkpoints"])
            curve_rows.append([row["world"], row["seed"], row["arm"], curve,
                               split_curve, choices])
    _markdown_table(
        lines, ["world", "seed", "arm", "curve", "unseen_seen", "choices"],
        curve_rows)
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.i1_w8", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--calibrate", action="store_true",
                        help="train-only phase-length calibration")
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--scenarios", default=",".join(SCENARIO_NAMES))
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--phase-length", type=int, default=PHASE_LENGTH)
    parser.add_argument("--candidates", default=",".join(map(str, PHASE_LENGTHS)))
    parser.add_argument("--noise", type=float, default=NOISE)
    parser.add_argument("--sporadic", type=int, default=SPORADIC)
    parser.add_argument("--checkpoints", default=None)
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
        if args.calibrate:
            report = calibrate(
                args.split, args.worlds, seeds,
                [int(part) for part in args.candidates.split(",") if part.strip()],
                args.noise, args.sporadic, args.jobs, args.commit, args.dirty,
                args.image)
        else:
            scenarios = [part.strip() for part in args.scenarios.split(",")
                         if part.strip()]
            arms = [part.strip() for part in args.arms.split(",") if part.strip()]
            checkpoints = (None if args.checkpoints is None else
                           [int(part) for part in args.checkpoints.split(",")
                            if part.strip()])
            report = evaluate(
                args.split, args.worlds, seeds, scenarios, arms, args.phase_length,
                args.noise, args.sporadic, checkpoints, args.jobs, args.commit,
                args.dirty, args.image)
    except (ValueError, RuntimeError) as error:
        print(f"lab.i1_w8: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    if args.markdown and not args.calibrate:
        target = Path(args.markdown)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_report(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
