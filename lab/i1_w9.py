"""W9 long-life plasticity screening on ``val`` (not citable).

One uninterrupted existing LL resident (``context`` as current mechanism, strong control
``overwrite``, bounded ``latent``) lives for up to 10 000 ticks; at each registered prior-life
length an isolated copy learns the same new task (unrelated ``changed=8`` world, existing LL2
hard family) as a same-architecture fresh twin.  Separate copies probe old-entry interference
(``_clean_stale``), latent-cause capacity, stored new facts, old knowledge retention, learning
speed, evictions, state and CPU.  Train-only calibration selects the new-task budget with fresh
rate in [0.2, 0.8) before the frozen ``val`` run.  No resident algorithm changes; the true-rule
ceiling and copy diagnostics are marked privileged and never reach an agent; ``test`` is refused.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, platform, sys, time
from pathlib import Path

from lab import long_life, skill_i0
from lab.env import SPLITS
from lab.skill_i0 import TrueRules
from lab.skill_i0r import _clean_stale
from lab.skill_tasks import practice, tasks
from lab.skill_transfer import target_world

VARIANTS = ("context", "overwrite", "latent")
LIFE_LENGTHS = (1000, 4000, 10000)
NEW_CHANGED = 8
NEW_TASKS = 8
NEW_LEARN = 96
PROBE_PAIRS = 32
BUDGETS = (8, 16, 24, 32, 48, 64)
STEPS = (0, 8, 16, 24, 32, 48, 64, 96)
FROZEN_BUDGET = 32
THRESHOLD, SATURATION, PRACTICAL, SPEED_LIMIT, RETENTION_LIMIT = 0.5, 0.8, 0.2, 1.25, 0.2
UNKNOWN = "unknown"


def _new_plan(split, index):
    env = target_world(split, index, NEW_CHANGED)
    pairs = practice(split, index, long_life.LEARN + NEW_LEARN)[long_life.LEARN:]
    probes = practice(split, index, long_life.LEARN + NEW_LEARN + PROBE_PAIRS)[
        long_life.LEARN + NEW_LEARN:]
    task_list = tasks(split, index, long_life.DEPTH, NEW_TASKS, env=env)
    return {"env": env, "pairs": pairs, "probes": probes, "tasks": task_list,
            "rev": long_life._reverse(env)}


def _stream_hash(plan):
    digest = hashlib.sha256()
    for item, op in plan["pairs"]:
        digest.update(repr((item, op)).encode())
    for task in plan["tasks"]:
        digest.update(repr((task.start, task.goal, task.depth)).encode())
    return digest.hexdigest()


def _evictions(model):
    return int(getattr(model, "evictions", 0) or 0)


def _contexts(model):
    if hasattr(model, "causes"):
        return len(model.causes)
    if hasattr(model, "models"):
        return len(model.models)
    return 1


def _pair_stats(model, pairs, env):
    long_life._prepare(model)
    correct = wrong = missing = 0
    for item, op in pairs:
        predicted, truth = model.predict(item, op), env.apply(item, op)
        if predicted is None:
            missing += 1
        elif predicted == truth:
            correct += 1
        else:
            wrong += 1
    total = len(pairs) or 1
    return {"pairs": len(pairs), "correct": correct, "wrong": wrong,
            "missing": missing, "conflict_rate": wrong / total,
            "coverage": (correct + wrong) / total}


def _learn_curve(agent, variant, seed, plan, steps, budget, old=None,
                 eval_steps=None):
    steps = tuple(sorted(set(int(step) for step in steps)))
    eval_set = set(steps if eval_steps is None else eval_steps)
    if budget not in eval_set:
        eval_set.add(budget)
    if steps[-1] not in eval_set:
        eval_set.add(steps[-1])
    pairs, env = plan["pairs"], plan["env"]
    before_updates = agent.stats["updates"]
    ev0, ctx0, bytes0 = (_evictions(agent.model), _contexts(agent.model),
                         long_life._model_bytes(agent.model))
    old_before = None
    if old is not None:
        old_before = long_life._rate_model(copy.deepcopy(agent.model), variant, seed,
                                           old["env"], old["held"], old["rev"])
    curve, previous, learn_ns, budget_ns = [], 0, 0, None
    captured = None
    for step in steps:
        started = time.process_time_ns()
        for item, op in pairs[previous:step]:
            skill_i0._observe(agent, item, op, env.apply(item, op))
        elapsed = time.process_time_ns() - started
        learn_ns += elapsed
        previous = step
        if step == budget:
            budget_ns = learn_ns
            captured = copy.deepcopy(agent)
        if step not in eval_set:
            continue
        model = agent.model
        long_life._prepare(model)
        rate = long_life._rate_model(copy.deepcopy(model), variant, seed, env,
                                     plan["tasks"], plan["rev"])
        unseen = long_life._accuracy(model, plan["probes"], env)
        active = long_life._accuracy(model, pairs[:step], env) if step else None
        facts, wrong = (long_life._facts_in_state(model, pairs[:step], env)
                        if step else (None, None))
        curve.append({
            "experiences": step, "rate": rate, "unseen": unseen,
            "active_exact": active, "facts_stored": facts, "facts_wrong": wrong,
            "contexts": _contexts(model), "evictions": _evictions(model),
            "evictions_total": _evictions(model)})
    half = next((entry["experiences"] for entry in curve
                 if entry["rate"] is not None and entry["rate"] >= THRESHOLD), None)
    after = _evictions(agent.model)
    old_after = None
    if old is not None and captured is not None:
        old_after = long_life._rate_model(copy.deepcopy(captured.model), variant, seed,
                                          old["env"], old["held"], old["rev"])
    return {
        "curve": curve, "budget": budget, "steps": list(steps),
        "rate_at_budget": next((entry["rate"] for entry in curve
                                if entry["experiences"] == budget), None),
        "rate_at_end": curve[-1]["rate"] if curve else None,
        "unseen_at_budget": next((entry["unseen"] for entry in curve
                                  if entry["experiences"] == budget), None),
        "speed_to_half": half,
        "updates_during": agent.stats["updates"] - before_updates,
        "experiences_during": len(pairs[:steps[-1]]) if steps else 0,
        "evictions_before": ev0, "evictions_after": after,
        "evictions_during": after - ev0, "contexts_before": ctx0,
        "contexts_after": _contexts(agent.model),
        "capacity": getattr(agent.model, "capacity", None),
        "model_bytes_before": bytes0,
        "model_bytes_after": long_life._model_bytes(agent.model),
        "learn_cpu_us": learn_ns / 1000.0,
        "budget_cpu_us": (budget_ns / 1000.0 if budget_ns is not None else None),
        "old_retention_before": old_before, "old_retention_after": old_after,
    }


def _fresh_arm(variant, seed, plan, steps, budget):
    agent = long_life._make_agent(variant, plan["env"], seed)
    return _learn_curve(agent, variant, seed, plan, steps, budget)


def _probe(snapshot_resident, variant, seed, plan, steps, budget, fresh, old):
    agent = copy.deepcopy(snapshot_resident.agent)
    stats = _pair_stats(agent.model, plan["pairs"][:budget], plan["env"])
    main = _learn_curve(copy.deepcopy(agent), variant, seed, plan, steps, budget, old)
    wrapped = long_life._wrap_agent(variant, copy.deepcopy(agent.model), seed)
    cleaned, removed = _clean_stale(wrapped, plan["env"])
    clean = _learn_curve(cleaned, variant, seed, plan, steps, budget,
                         eval_steps=(budget, steps[-1]))
    capacity = None
    model = agent.model
    capacity_value = getattr(model, "capacity", None)
    if isinstance(capacity_value, int) and capacity_value > 0:
        expanded = copy.deepcopy(agent)
        expanded.model.capacity = capacity_value + 8
        capacity = _learn_curve(expanded, variant, seed, plan, steps, budget,
                                eval_steps=(budget, steps[-1]))
        capacity["capacity_before"] = capacity_value
        capacity["capacity_after"] = expanded.model.capacity
    clean["removed_stale"] = removed
    clean["privileged"] = True
    if capacity is not None:
        capacity["privileged"] = True
        capacity["capacity_before"] = capacity.get("capacity_before", capacity_value)
        capacity["capacity_after"] = capacity.get("capacity_after",
                                                  model.capacity + 8)
    fresh_rate = fresh["rate_at_budget"]
    main_rate = main["rate_at_budget"]
    clean_rate = clean["rate_at_budget"]
    cap_rate = capacity["rate_at_budget"] if capacity is not None else None
    fresh_half, main_half = fresh["speed_to_half"], main["speed_to_half"]
    speed_ratio = (main_half / fresh_half
                   if fresh_half not in (None, 0) and main_half is not None else None)
    gap = (fresh_rate - main_rate
           if fresh_rate is not None and main_rate is not None else None)
    clean_gain = (clean_rate - main_rate
                  if clean_rate is not None and main_rate is not None else None)
    capacity_gain = (cap_rate - main_rate
                     if cap_rate is not None and main_rate is not None else None)
    old_drop = (main["old_retention_before"] - main["old_retention_after"]
                if main["old_retention_before"] is not None
                and main["old_retention_after"] is not None else None)
    end_gap = (fresh["rate_at_end"] - main["rate_at_end"]
               if fresh["rate_at_end"] is not None and main["rate_at_end"] is not None
               else None)
    rising = (main["rate_at_end"] is not None and main_rate is not None
              and main["rate_at_end"] > main_rate)
    flags = {
        "fresh_saturated": bool(fresh_rate is not None and fresh_rate >= SATURATION),
        "fresh_below_0_8": bool(fresh_rate is not None and fresh_rate < SATURATION),
        "learning_deficit": bool(gap is not None and gap >= PRACTICAL),
        "negative_transfer": bool(clean_gain is not None and clean_gain >= PRACTICAL),
        "capacity_unavailable": bool(capacity_gain is not None
                                     and capacity_gain >= PRACTICAL),
        "old_knowledge_loss": bool((old_drop is not None and old_drop >= PRACTICAL)
                                   or (main.get("retention_loss_life") is not None
                                       and main["retention_loss_life"] >= RETENTION_LIMIT)),
        "insufficient_new_observations": bool(gap is not None and gap >= PRACTICAL
                                              and end_gap is not None
                                              and end_gap < PRACTICAL and rising),
        "plasticity_loss": bool(gap is not None and gap >= PRACTICAL
                                and (clean_gain is None or clean_gain < PRACTICAL)
                                and (capacity_gain is None
                                     or capacity_gain < PRACTICAL)
                                and not (end_gap is not None and end_gap < PRACTICAL)),
    }
    return {
        "new_stream_hash": _stream_hash(plan), "budget": budget,
        "conflict": stats, "fresh_saturated": flags["fresh_saturated"],
        "main": main, "fresh": fresh, "clean": clean, "capacity": capacity,
        "gap_at_budget": gap, "clean_gain": clean_gain,
        "capacity_gain": capacity_gain, "speed_ratio": speed_ratio,
        "old_retention_drop": old_drop, "extended_gap": end_gap,
        "fresh_rate_at_budget": fresh_rate, "main_rate_at_budget": main_rate,
        "flags": flags, "privileged": False,
    }


def _seen_families(tick, phase_ticks):
    phases = (0 if tick <= long_life.LEARN
              else (tick - long_life.LEARN + phase_ticks - 1) // phase_ticks)
    seen = []
    for number in range(phases):
        family = long_life.SCHEDULE[number % len(long_life.SCHEDULE)]
        if family not in seen:
            seen.append(family)
    return seen


def _life_checkpoint(snapshot, plan, tick, interval_ns, variant):
    seen = _seen_families(tick, long_life.PHASE_TICKS)
    retention = {family: long_life._checkpoint(
        snapshot.agent, plan["envs"][family], plan["held"][family],
        plan["revs"][family]) for family in seen}
    memory = long_life._memory_info(snapshot.agent)
    memory = {**memory, "evictions": _evictions(snapshot.agent.model),
              "state_bytes": long_life._state_bytes(snapshot),
              "persistent_bytes": long_life._model_bytes(snapshot.agent.model),
              "planning_bytes": long_life._planning_bytes(snapshot.agent)}
    agent = snapshot.agent
    return {
        "tick": tick, "seen_families": seen, "retention": retention,
        "memory": memory, "cpu_interval": long_life._cpu_stats(interval_ns),
        "experiences": agent.stats["delivered"], "updates": agent.stats["updates"],
        "predictions": agent.stats["predictions"], "lived": agent.stats["lived"],
        "replays": 0,
    }


def _run_world(split, index, seeds, variants, lengths, budget, steps):
    life_plan = long_life._make_plan(split, index, long_life.CHECK_TASKS,
                                     long_life.NEW_LEARN, long_life.NEW_TASKS)
    new_plan = _new_plan(split, index)
    old = {"env": life_plan["envs"]["A"], "held": life_plan["held"]["A"],
           "rev": life_plan["revs"]["A"]}
    rows, ceilings = [], []
    ceiling_agent = skill_i0.I0Agent(TrueRules(new_plan["env"]), 0)
    ceilings.append({
        "world": index, "privileged": True,
        "new_tasks": long_life._play_tasks(
            ceiling_agent, new_plan["env"], new_plan["tasks"], new_plan["rev"],
            False, None)["solved_rate"],
        "old_A": long_life._rate_model(skill_i0.I0Agent(TrueRules(old["env"]), 0).model,
                                       "context", 0, old["env"], old["held"], old["rev"])
        if old["held"] else None})
    for seed in seeds:
        for variant in variants:
            resident = long_life._new_runner(split, index, seed, variant)
            fresh = _fresh_arm(variant, seed, new_plan, steps, budget)
            fresh["stream_hash"] = _stream_hash(new_plan)
            interval, tick, first_retention = [], 0, None
            for length in sorted(set(int(value) for value in lengths)):
                while tick < length:
                    started = time.process_time_ns()
                    long_life._tick(resident, life_plan, variant != "idle",
                                    long_life.PHASE_TICKS)
                    interval.append(time.process_time_ns() - started)
                    tick += 1
                snapshot = copy.deepcopy(resident)
                life = _life_checkpoint(snapshot, life_plan, tick, interval,
                                        variant)
                interval = []
                ret_a = life["retention"].get("A")
                if first_retention is None:
                    first_retention = ret_a
                loss_life = (max(0.0, first_retention - ret_a)
                             if first_retention is not None and ret_a is not None else None)
                probe = _probe(snapshot, variant, seed, new_plan, steps, budget,
                               fresh, old)
                probe["main"]["retention_loss_life"] = loss_life
                probe["fresh"]["retention_loss_life"] = loss_life
                probe["flags"]["old_knowledge_loss"] = bool(
                    probe["old_retention_drop"] is not None
                    and probe["old_retention_drop"] >= PRACTICAL
                    or (loss_life is not None and loss_life >= RETENTION_LIMIT))
                rows.append({
                    "split": split, "world": index, "seed": seed,
                    "variant": variant, "length": length, "ticks": tick,
                    "privileged": False, "life": life,
                    "retention_loss_life": loss_life,
                    "retention_A": ret_a, "probe": probe,
                    "fresh": fresh,
                    "new_stream_hash": probe["new_stream_hash"],
                    "life_stream_hash": None,
                })
    return rows, ceilings


def calibrate(split="train", worlds=4, seed=0, budgets=BUDGETS, steps=STEPS,
              commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    if split != "train":
        raise ValueError("calibration runs only on train; val and test are refused")
    budgets = tuple(sorted(set(int(value) for value in budgets)))
    if not budgets or any(value < 1 for value in budgets):
        raise ValueError("budgets must be positive")
    if any(value not in steps for value in budgets):
        raise ValueError("each candidate budget must be a registered step")
    rows = []
    for index in range(worlds):
        plan = _new_plan(split, index)
        fresh = _fresh_arm("context", seed, plan, steps, budgets[0])
        curve = fresh["curve"]
        rates = {str(entry["experiences"]): entry["rate"] for entry in curve}
        rows.append({"world": index, "seed": seed, "rates": rates,
                     "budget": budgets[-1]})
    means = {}
    for budget in budgets:
        values = [row["rates"].get(str(budget)) for row in rows]
        values = [value for value in values if value is not None]
        means[str(budget)] = sum(values) / len(values) if values else None
    selected, calibrated = _select_budget(means, budgets)
    return {"split": split, "worlds": worlds, "seed": seed, "variants": ["context"],
            "budgets": list(budgets), "steps": list(steps), "means": means,
            "selected_budget": selected, "calibrated": calibrated,
            "criterion": {"low": PRACTICAL, "high": SATURATION,
                          "rule": "mean fresh rate in [0.2, 0.8); closest to 0.5; "
                                  "tie earlier; else closest to 0.5 flagged uncalibrated"},
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "rows": rows}


def _select_budget(means, budgets):
    valid = [(abs(means[str(budget)] - 0.5), budget)
             for budget in budgets if means.get(str(budget)) is not None]
    eligible = [(distance, budget) for distance, budget in valid
                if PRACTICAL <= means[str(budget)] < SATURATION]
    if eligible:
        return min(eligible)[1], True
    if valid:
        return min(valid)[1], False
    return None, False


def evaluate(split="val", worlds=4, seeds=(0,), variants=VARIANTS,
             lengths=LIFE_LENGTHS, budget=None, steps=STEPS, jobs=1,
             commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    if split != "val":
        raise ValueError("only val is allowed; train calibration and test are refused")
    budget = FROZEN_BUDGET if budget is None else budget
    if budget is None or not isinstance(budget, int) or budget not in steps:
        raise ValueError("a frozen registered budget in steps is required")
    seeds, variants = tuple(seeds), tuple(variants)
    lengths = tuple(sorted(set(int(value) for value in lengths)))
    if (not isinstance(worlds, int) or worlds < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)
            or not variants or any(name not in VARIANTS for name in variants)
            or not lengths or lengths[0] < 1
            or not isinstance(jobs, int) or jobs < 1):
        raise ValueError("invalid worlds, seeds, variants, lengths or jobs")
    jobs_args = [(split, index, seeds, variants, lengths, budget, steps)
                 for index in range(worlds)]
    started = time.process_time_ns()
    if jobs > 1 and len(jobs_args) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(jobs, len(jobs_args))) as pool:
            parts = list(pool.map(_world_job, jobs_args))
    else:
        parts = [_world_job(args) for args in jobs_args]
    rows = [row for part in parts for row in part[0]]
    ceilings = [entry for part in parts for entry in part[1]]
    summary = _summarize(rows, variants, lengths)
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "variants": list(variants), "lengths": list(lengths),
        "new_changed": NEW_CHANGED, "new_tasks": NEW_TASKS, "new_learn": NEW_LEARN,
        "probe_pairs": PROBE_PAIRS, "budget": budget, "steps": list(steps),
        "variants_label": {"context": "current/unbounded context log",
                           "overwrite": "strong single-model control",
                           "latent": "bounded latent causes"},
        "thresholds": {"fresh_saturation": SATURATION, "practical": PRACTICAL,
                       "speed_limit": SPEED_LIMIT,
                       "retention_limit": RETENTION_LIMIT,
                       "target_rate": THRESHOLD},
        "privileged": ["ceiling_true_rules", "clean_stale_copy",
                       "capacity_expanded_copy"],
        "settings": {
            "life_schedule": list(long_life.SCHEDULE),
            "life_phase_ticks": long_life.PHASE_TICKS,
            "life_learn": long_life.LEARN,
            "life_depth": long_life.DEPTH,
            "life_checkpoints": list(long_life.SCHEDULE)[:3],
            "cpu_note": "shared-host timings are non-citable",
            "experiences_note": "new-task curve uses identical shared pairs/tasks for "
                                "experienced and fresh; hash checks identify stream",
        },
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version(),
                     "platform": platform.platform()},
        "rows": rows, "ceiling": ceilings, "summary": summary,
        "cpu_s": (time.process_time_ns() - started) / 1e9,
    }


def _world_job(args):
    return _run_world(*args)


def _median(values):
    values = sorted(value for value in values
                    if isinstance(value, (int, float))
                    and not isinstance(value, bool))
    if not values:
        return None
    middle = len(values) // 2
    return (values[middle] if len(values) % 2
            else (values[middle - 1] + values[middle]) / 2.0)


def _stat(values, digits=None):
    values = [value for value in values
              if isinstance(value, (int, float)) and not isinstance(value, bool)]
    if not values:
        return None
    med = _median(values)
    if digits is not None:
        med = round(med, digits)
    return {"median": med, "min": min(values), "max": max(values),
            "n": len(values)}


def _summary_verdict(entry):
    if not entry["fresh_below_0_8_all"]:
        return "inconclusive_fresh_saturation"
    gap, ratio, loss = (entry["gap_at_budget"], entry["speed_ratio"],
                        entry["retention_loss_life"])
    degraded = ((gap is not None and gap["median"] >= PRACTICAL)
                or (ratio is not None and ratio["median"] > SPEED_LIMIT)
                or (loss is not None and loss["median"] >= RETENTION_LIMIT))
    if degraded:
        return "negative_justify_21"
    return "positive_keep_minimal"


def _summarize(rows, variants, lengths):
    summary = []
    final_length = max(lengths)
    for variant in variants:
        groups = [row for row in rows if row["variant"] == variant]
        by_length = []
        for length in lengths:
            group = [row for row in groups if row["length"] == length]
            if not group:
                continue
            def med(path):
                vals = []
                for row in group:
                    value = path(row)
                    if value is not None:
                        vals.append(value)
                return _stat(vals)
            probes = [row["probe"] for row in group]
            flags = {}
            for flag in ("fresh_saturated", "fresh_below_0_8", "learning_deficit",
                         "negative_transfer", "capacity_unavailable",
                         "old_knowledge_loss", "insufficient_new_observations",
                         "plasticity_loss"):
                flags[flag] = sum(int(bool(probe["flags"].get(flag)))
                                  for probe in probes)
            summary.append({
                "variant": variant, "length": length, "runs": len(group),
                "fresh_rate_at_budget": med(
                    lambda row: row["probe"]["fresh"]["rate_at_budget"]),
                "main_rate_at_budget": med(
                    lambda row: row["probe"]["main"]["rate_at_budget"]),
                "clean_rate_at_budget": med(
                    lambda row: row["probe"]["clean"]["rate_at_budget"]),
                "capacity_rate_at_budget": med(
                    lambda row: (row["probe"]["capacity"]["rate_at_budget"]
                                 if row["probe"]["capacity"] else None)),
                "gap_at_budget": med(lambda row: row["probe"]["gap_at_budget"]),
                "clean_gain": med(lambda row: row["probe"]["clean_gain"]),
                "capacity_gain": med(lambda row: row["probe"]["capacity_gain"]),
                "speed_ratio": med(lambda row: row["probe"]["speed_ratio"]),
                "fresh_speed_to_half": med(
                    lambda row: row["probe"]["fresh"]["speed_to_half"]),
                "main_speed_to_half": med(
                    lambda row: row["probe"]["main"]["speed_to_half"]),
                "extended_gap": med(lambda row: row["probe"]["extended_gap"]),
                "conflict_rate": med(
                    lambda row: row["probe"]["conflict"]["conflict_rate"]),
                "facts_stored_at_budget": med(
                    lambda row: row["probe"]["main"]["curve"][
                        [e["experiences"] for e in row["probe"]["main"]["curve"]].index(
                            row["probe"]["budget"])]["facts_stored"]),
                "active_exact_at_budget": med(
                    lambda row: row["probe"]["main"]["curve"][
                        [e["experiences"] for e in row["probe"]["main"]["curve"]].index(
                            row["probe"]["budget"])]["active_exact"]),
                "old_retention_A": med(lambda row: row["retention_A"]),
                "old_retention_after": med(
                    lambda row: row["probe"]["main"]["old_retention_after"]),
                "old_retention_drop": med(
                    lambda row: row["probe"]["old_retention_drop"]),
                "retention_loss_life": med(
                    lambda row: row["retention_loss_life"]),
                "evictions_probe": med(
                    lambda row: row["probe"]["main"]["evictions_during"]),
                "evictions_life": med(
                    lambda row: row["life"]["memory"].get("evictions", 0)),
                "removed_stale": med(
                    lambda row: row["probe"]["clean"].get("removed_stale", 0)),
                "model_bytes": med(lambda row: row["life"]["memory"][
                    "persistent_bytes"]),
                "state_bytes": med(lambda row: row["life"]["memory"]["state_bytes"]),
                "cpu_us_mean": med(
                    lambda row: row["life"]["cpu_interval"]["mean_us"]),
                "cpu_us_p99": med(
                    lambda row: row["life"]["cpu_interval"]["p99_us"]),
                "cpu_us_max": med(
                    lambda row: row["life"]["cpu_interval"]["max_us"]),
                "flags": flags,
                "fresh_below_0_8_all": flags["fresh_below_0_8"] == len(group),
                "fresh_saturated_any": flags["fresh_saturated"] > 0,
            })
        final_entries = [entry for entry in summary
                         if entry["variant"] == variant
                         and entry["length"] == final_length]
        verdict = _summary_verdict(final_entries[0]) if final_entries else None
        for entry in summary:
            if entry["variant"] == variant:
                entry["decision_final"] = verdict
    return summary


def _fmt(value, digits=3):
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _stat_fmt(stat, digits=3):
    if stat is None:
        return "n/a"
    return (f"{_fmt(stat['median'], digits)} "
            f"[{_fmt(stat['min'], digits)}..{_fmt(stat['max'], digits)}]")


def render_report(report):
    lines = [
        f"split={report['split']} worlds={report['worlds']} seeds={report['seeds']} "
        f"variants={report['variants']} lengths={report['lengths']} "
        f"budget={report['budget']} tasks={report['new_tasks']} "
        f"changed={report['new_changed']} steps={report['steps']}",
        "",
        "| variant | length | fresh@B | main@B | clean@B | cap@B | gap | clean_gain | "
        "cap_gain | speed_ratio | ext_gap | conflict | facts | active | retA | "
        "ret_after | ret_loss_life | evict_probe | evict_life | removed | modelB | "
        "stateB | cpu mean/p99 (us) | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for entry in report["summary"]:
        cpu = f"{_fmt(entry['cpu_us_mean'], 1)}/{_fmt(entry['cpu_us_p99'], 1)}"
        lines.append(
            f"| {entry['variant']} | {entry['length']} | "
            f"{_stat_fmt(entry['fresh_rate_at_budget'])} | "
            f"{_stat_fmt(entry['main_rate_at_budget'])} | "
            f"{_stat_fmt(entry['clean_rate_at_budget'])} | "
            f"{_stat_fmt(entry['capacity_rate_at_budget'])} | "
            f"{_stat_fmt(entry['gap_at_budget'])} | "
            f"{_stat_fmt(entry['clean_gain'])} | "
            f"{_stat_fmt(entry['capacity_gain'])} | "
            f"{_stat_fmt(entry['speed_ratio'])} | "
            f"{_stat_fmt(entry['extended_gap'])} | "
            f"{_stat_fmt(entry['conflict_rate'])} | "
            f"{_stat_fmt(entry['facts_stored_at_budget'])} | "
            f"{_stat_fmt(entry['active_exact_at_budget'])} | "
            f"{_stat_fmt(entry['old_retention_A'])} | "
            f"{_stat_fmt(entry['old_retention_after'])} | "
            f"{_stat_fmt(entry['retention_loss_life'])} | "
            f"{_stat_fmt(entry['evictions_probe'])} | "
            f"{_stat_fmt(entry['evictions_life'])} | "
            f"{_stat_fmt(entry['removed_stale'])} | "
            f"{_stat_fmt(entry['model_bytes'])} | "
            f"{_stat_fmt(entry['state_bytes'])} | {cpu} | "
            f"{entry['decision_final']} |")
    lines += [
        "", "| variant | length | world | seed | fresh@B | main@B | clean@B | cap@B | "
        "gap | speed_ratio | conflict | retA | ret_after | ret_loss_life | "
        "evict_probe | evict_life | modelB | cpu_mean | flags |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in report["rows"]:
        probe = row["probe"]
        flags = ",".join(key for key, value in probe["flags"].items() if value) or "-"
        lines.append(
            f"| {row['variant']} | {row['length']} | {row['world']} | {row['seed']} | "
            f"{_fmt(probe['fresh_rate_at_budget'])} | "
            f"{_fmt(probe['main_rate_at_budget'])} | "
            f"{_fmt(probe['clean']['rate_at_budget'])} | "
            f"{_fmt(probe['capacity']['rate_at_budget'] if probe['capacity'] else None)} | "
            f"{_fmt(probe['gap_at_budget'])} | {_fmt(probe['speed_ratio'])} | "
            f"{_fmt(probe['conflict']['conflict_rate'])} | "
            f"{_fmt(row['retention_A'])} | "
            f"{_fmt(probe['main']['old_retention_after'])} | "
            f"{_fmt(row['retention_loss_life'])} | "
            f"{_fmt(probe['main']['evictions_during'])} | "
            f"{_fmt(row['life']['memory'].get('evictions', 0))} | "
            f"{_fmt(row['life']['memory']['persistent_bytes'])} | "
            f"{_fmt(row['life']['cpu_interval']['mean_us'], 1)} | {flags} |")
    lines.append("")
    lines.append("Ceiling (privileged): " + json.dumps(report["ceiling"],
                                                       sort_keys=True))
    return "\n".join(lines)


def render_manifest(report, command, json_sha256=""):
    lines = [
        "W9 long-life plasticity screening on val (not citable; not final proof)",
        f"status: val screening; base commit {report['manifest']['commit']}; "
        f"dirty: {report['manifest']['dirty']}; image: {report['manifest']['image']} "
        f"(Python {report['manifest']['python']}); shared-host timings non-citable",
        f"split: val; worlds: 0..{report['worlds'] - 1}; seeds: {report['seeds']}; "
        f"variants: {report['variants']}; prior life lengths: {report['lengths']}; "
        f"ticks max: {max(report['lengths'])}; new world changed: "
        f"{report['new_changed']}; new tasks: {report['new_tasks']}; new learn: "
        f"{report['new_learn']}; probes: {report['probe_pairs']}; frozen budget: "
        f"{report['budget']}; steps: {report['steps']}",
        f"settings: {json.dumps(report['settings'], sort_keys=True)}",
        f"thresholds: {json.dumps(report['thresholds'], sort_keys=True)}",
        "command: " + command,
        f"report JSON sha256: {json_sha256}",
        "per-world rows (variant length world seed fresh/main/clean/cap rate@B gap "
        "speed_ratio conflict retA ret_after ret_loss_life evict_probe evict_life "
        "modelB cpu_mean flags):",
    ]
    for row in report["rows"]:
        probe = row["probe"]
        flags = ",".join(key for key, value in probe["flags"].items() if value) or "-"
        lines.append(
            f"{row['variant']} {row['length']} w{row['world']} s{row['seed']} "
            f"f={_fmt(probe['fresh_rate_at_budget'])} "
            f"m={_fmt(probe['main_rate_at_budget'])} "
            f"c={_fmt(probe['clean']['rate_at_budget'])} "
            f"cap={_fmt(probe['capacity']['rate_at_budget'] if probe['capacity'] else None)} "
            f"gap={_fmt(probe['gap_at_budget'])} "
            f"sr={_fmt(probe['speed_ratio'])} "
            f"con={_fmt(probe['conflict']['conflict_rate'])} "
            f"retA={_fmt(row['retention_A'])} "
            f"retAfter={_fmt(probe['main']['old_retention_after'])} "
            f"lossLife={_fmt(row['retention_loss_life'])} "
            f"evP={_fmt(probe['main']['evictions_during'])} "
            f"evL={_fmt(row['life']['memory'].get('evictions', 0))} "
            f"modelB={_fmt(row['life']['memory']['persistent_bytes'], 0)} "
            f"cpu={_fmt(row['life']['cpu_interval']['mean_us'], 1)} "
            f"flags={flags}")
    lines.append("summary decisions (per variant at final length):")
    for entry in report["summary"]:
        if entry["length"] != max(report["lengths"]):
            continue
        lines.append(
            f"{entry['variant']} final length {entry['length']} "
            f"decision={entry['decision_final']} "
            f"fresh={_stat_fmt(entry['fresh_rate_at_budget'])} "
            f"main={_stat_fmt(entry['main_rate_at_budget'])} "
            f"gap={_stat_fmt(entry['gap_at_budget'])} "
            f"speed_ratio={_stat_fmt(entry['speed_ratio'])} "
            f"ret_loss_life={_stat_fmt(entry['retention_loss_life'])} "
            f"flags={json.dumps(entry['flags'], sort_keys=True)}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.i1_w9", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--lengths", default=",".join(str(v) for v in LIFE_LENGTHS))
    parser.add_argument("--budget", type=int, default=FROZEN_BUDGET)
    parser.add_argument("--steps", default=",".join(str(v) for v in STEPS))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--budgets", default=",".join(str(v) for v in BUDGETS))
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    output = Path(args.out)
    try:
        steps = [int(part) for part in args.steps.split(",") if part.strip()]
        if args.calibrate:
            budgets = [int(part) for part in args.budgets.split(",") if part.strip()]
            report = calibrate(args.split, args.worlds, int(args.seeds.split(",")[0]),
                               budgets, steps, args.commit, args.dirty, args.image)
        else:
            seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
            variants = [part.strip() for part in args.variants.split(",")
                        if part.strip()]
            lengths = [int(part) for part in args.lengths.split(",") if part.strip()]
            report = evaluate(args.split, args.worlds, seeds, variants, lengths,
                              args.budget, steps, args.jobs, args.commit,
                              args.dirty, args.image)
    except ValueError as error:
        print(f"lab.i1_w9: {error}", file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
