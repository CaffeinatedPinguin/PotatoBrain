"""EXP1 acquisition screening on ``val`` (not citable).

One shared ``I0Agent``/``ContextAgent`` memory per resident arm; existing
``i1_life`` acquirers (``RandomExplorer``, ``SelfAcquirer``, ``GapVoiAcquirer``)
are reused unchanged and two thin policies read the same model's exact
observations/feature trees: count-based state/transition diversity and
leaf-committee prediction disagreement.  Arms share one sequential
experience/action budget on ``composition_world``; delivered diagnostic
controls reproduce LL3 r2 diverse/repeat/true-path-coverage streams.  The task
suite is graded and calibrated on ``train`` (fresh diverse rate strictly
between 0 and 1 in every train world).  Probes separate rule generalization,
path coverage, unique transitions and planner action; zero-shot transfer is
measured on new task families and a partially changed-rule family.  ``val`` is
the only evaluated split; ``train`` is calibration-only; ``test`` is refused.
No oracle or privileged field reaches a resident arm.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import sys
import time
from functools import lru_cache
from pathlib import Path

from lab import i1_life, long_life
from lab.env import SPLITS, derive_seed
from lab.i1_life import GapVoiAcquirer, RandomExplorer, SelfAcquirer
from lab.skill import OPS, composition_world, items
from lab.skill_i0 import I0Agent, UNKNOWN, _new_model
from lab.skill_tasks import composition_open_tasks, composition_practice, composition_tasks, practice, tasks

BUDGET = 48
CAL_BUDGET = 48
CAL_BUDGETS = (48, 32, 24, 16)
OWN_ARMS = ("random", "self", "gap_voi", "diversity", "disagreement")
DELIVERED_ARMS = ("delivered_diverse", "delivered_repeat", "delivered_coverage")
ARMS = OWN_ARMS + DELIVERED_ARMS
CAL_SUITES = (
    ("depth1x4_depth8x5", ((1, 4), (8, 5))),
    ("depth1x2_depth8x5", ((1, 2), (8, 5))),
    ("depth1x4_depth8x4_depth7x1", ((1, 4), (8, 4), (7, 1))),
    ("depth2x4_depth8x4", ((2, 4), (8, 4))),
    ("depth1x6_depth8x5", ((1, 6), (8, 5))),
    ("depth3x4_depth8x4", ((3, 4), (8, 4))),
)
CAL_SUITE_MAP = dict(CAL_SUITES)
PRACTICAL = 0.2
PROBE_PAIRS = 256
LARGE_BUDGET = 256
TRANSFER_FAMILIES = ("chain", "open", "changed")


def _observed_tables(model):
    learner = i1_life._active_model(model)
    return getattr(learner, "_results", {}) or {}


def _state_counts(model):
    counts = {}
    for table in _observed_tables(model).values():
        for item, result in table.items():
            counts[item] = counts.get(item, 0) + 1
            counts[result] = counts.get(result, 0) + 1
    return counts


def _outgoing_counts(model):
    counts = {}
    for table in _observed_tables(model).values():
        for item in table:
            counts[item] = counts.get(item, 0) + 1
    return counts


class DiversityAcquirer(SelfAcquirer):
    """Count-based diversity using the shared model's exact observations (no copy)."""

    def choose(self, state):
        model = self._model()
        known = self.known(state)
        counts, outgoing = _state_counts(model), _outgoing_counts(model)
        scored = []
        for op in range(OPS):
            novel = 0 if op in known else 1
            if op in known:
                result = known[op]
            else:
                result = model.predict(state, op) if model is not None else None
            target = state if result is None else result
            scored.append(((novel, -counts.get(target, 0), -outgoing.get(target, 0)), op))
        best = max(score for score, _ in scored)
        return self.rng.choice([op for score, op in scored if score == best])


def _leaf_disagreement(model, item, op):
    """Minority-vote disagreement among observed samples in the shared feature leaf."""
    learner = i1_life._active_model(model)
    if learner is None:
        return 2.0
    if item in getattr(learner, "_results", {}).get(op, {}):
        return 0.0
    samples = getattr(learner, "_flips", {}).get(op)
    if not samples:
        return 2.0
    prepare = getattr(learner, "prepare", None)
    if prepare is not None:
        prepare()
    trees = getattr(learner, "_trees", {}).get(op)
    if not trees:
        return 2.0
    score = 0.0
    for bit_index, tree in enumerate(trees):
        examples = list(samples.items())
        node = tree
        while isinstance(node, tuple):
            split, children, majority = node
            key = tuple(item[bit] for bit in split)
            examples = [(sample, labels) for sample, labels in examples
                        if tuple(sample[bit] for bit in split) == key]
            node = children.get(key, majority)
        if not examples:
            score += 1.0
            continue
        votes = sum(int(labels[bit_index]) for _, labels in examples)
        total = len(examples)
        score += min(votes, total - votes) / total
    return score


class DisagreementAcquirer(SelfAcquirer):
    """Prediction-uncertainty acquisition from the shared model's leaf committee."""

    def choose(self, state):
        model = self._model()
        prepare = getattr(model, "prepare", None)
        if prepare is not None:
            prepare()
        scored = [(_leaf_disagreement(model, state, op), op) for op in range(OPS)]
        best = max(value for value, _ in scored)
        if best <= 0.0 and model is not None:
            options = []
            for op in range(OPS):
                predicted = model.predict(state, op)
                next_state = state if predicted is None else predicted
                value = sum(_leaf_disagreement(model, next_state, other)
                            for other in range(OPS))
                options.append((value, op))
            best = max(value for value, _ in options)
            scored = options
        return self.rng.choice([op for value, op in scored
                                if abs(value - best) <= 1e-9])


def _make_acquirer(name, seed, agent):
    if name == "random":
        return RandomExplorer(seed, agent)
    if name == "self":
        return SelfAcquirer(seed, agent)
    if name == "gap_voi":
        return GapVoiAcquirer(seed, agent)
    if name == "diversity":
        return DiversityAcquirer(seed, agent)
    if name == "disagreement":
        return DisagreementAcquirer(seed, agent)
    raise ValueError(f"unknown own acquisition arm {name!r}")


@lru_cache(maxsize=None)
def _transfer_bundle(split, index):
    env = composition_world(split, index)
    chain = tuple(composition_tasks(split, index, 8, 4))
    open_tasks = tuple(composition_open_tasks(split, index, 6, 4))
    changed_env, changed_tasks = long_life._changed_composition_tasks(split, index, 4)
    changed_tasks = tuple(changed_tasks)
    return (("chain", env, chain, long_life._reverse(env)),
            ("open", env, open_tasks, long_life._reverse(env)),
            ("changed", changed_env, changed_tasks, long_life._reverse(changed_env)))


def transfer_info(split, index):
    return {name: (env, list(task_list), reverse)
            for name, env, task_list, reverse in _transfer_bundle(split, index)}


@lru_cache(maxsize=None)
def _suite_tasks(split, index, suite_name):
    if suite_name not in CAL_SUITE_MAP:
        raise ValueError(f"unknown graded suite {suite_name!r}")
    env = composition_world(split, index)
    transfer = _transfer_bundle(split, index)
    seen = {(task.start, task.goal)
            for _, _, task_list, _ in transfer for task in task_list}
    found = []
    for depth, count in CAL_SUITE_MAP[suite_name]:
        got = 0
        for attempt in (count * 8 + len(seen) + 8, count * 64 + len(seen) + 16):
            pool = tasks(split, index, depth, attempt, env=env)
            for task in pool:
                key = (task.start, task.goal)
                if key in seen:
                    continue
                seen.add(key)
                found.append(task)
                got += 1
                if got >= count:
                    break
            if got >= count:
                break
        if got < count:
            raise ValueError(f"not enough depth-{depth} tasks for {suite_name}")
    return tuple(found)


def graded_tasks(split, index, suite_name):
    return list(_suite_tasks(split, index, suite_name))


@lru_cache(maxsize=None)
def _start_item(split, index):
    return composition_practice(split, index, 1)[0][0]


@lru_cache(maxsize=None)
def _rule_probes(split, index):
    pool = [(item, op) for item in items() for op in range(OPS)]
    random.Random(derive_seed("acquisition-rule-probes", split, index)).shuffle(pool)
    return tuple(pool[:PROBE_PAIRS])


def _rule_accuracies(model, seen_states, env):
    """Split full transition-table (2048 pairs) accuracy by seen/unseen input states."""
    seen_ok = seen_total = unseen_ok = unseen_total = 0
    for item in items():
        is_seen = item in seen_states
        for op in range(OPS):
            correct = int(model.predict(item, op) == env.apply(item, op))
            if is_seen:
                seen_total += 1
                seen_ok += correct
            else:
                unseen_total += 1
                unseen_ok += correct
    overall_total = seen_total + unseen_total
    return {
        "rule_seen_state_accuracy": seen_ok / seen_total if seen_total else None,
        "rule_unseen_state_accuracy": unseen_ok / unseen_total if unseen_total else None,
        "rule_overall_accuracy": ((seen_ok + unseen_ok) / overall_total
                                  if overall_total else None),
        "rule_seen_states": len(set(seen_states) & set(items())),
        "rule_unseen_states": len(set(items()) - set(seen_states)),
    }


def _acquire_own(agent, env, acquirer, start, budget, timings=None):
    observations, half_agent = [], copy.deepcopy(agent) if budget // 2 == 0 else None
    state, policy_ns, update_ns = start, 0, 0
    for step in range(budget):
        started = time.process_time_ns()
        op = acquirer.choose(state)
        policy_ns += time.process_time_ns() - started
        if not isinstance(op, int) or not 0 <= op < OPS:
            raise ValueError(f"acquirer returned invalid operation {op!r}")
        started = time.process_time_ns()
        result = env.apply(state, op)
        stats = getattr(agent, "stats", None)
        if stats is not None:
            stats["lived"] = stats.get("lived", 0) + 1
        update_ns += time.process_time_ns() - started
        acquirer.observe(state, op, result)
        started = time.process_time_ns()
        i1_life._observe_source(agent, state, op, result, "own")
        update_ns += time.process_time_ns() - started
        observations.append((state, op, result))
        state = result
        if half_agent is None and len(observations) == budget // 2:
            half_agent = copy.deepcopy(agent)
    acquire_ns = policy_ns + update_ns
    if timings is not None:
        timings.update({"policy_ns": policy_ns, "update_ns": update_ns,
                        "acquire_ns": acquire_ns})
    return observations, half_agent, acquire_ns


def _deliver_observations(agent, env, pairs, budget, timings=None):
    """Deliver a fixed observation stream into the shared model with timed update work."""
    sequence = long_life._fit_stream(pairs, budget)
    observations = []
    half_agent = copy.deepcopy(agent) if budget // 2 == 0 else None
    update_ns = 0
    for position, (item, op) in enumerate(sequence):
        if position == budget // 2 and half_agent is None:
            half_agent = copy.deepcopy(agent)
        started = time.process_time_ns()
        result = env.apply(item, op)
        stats = getattr(agent, "stats", None)
        if stats is not None:
            stats["lived"] = stats.get("lived", 0) + 1
        update_ns += time.process_time_ns() - started
        started = time.process_time_ns()
        long_life._observe(agent, item, op, result)
        update_ns += time.process_time_ns() - started
        observations.append((item, op, result))
    if half_agent is None:
        half_agent = copy.deepcopy(agent)
    if timings is not None:
        timings.update({"policy_ns": 0, "update_ns": update_ns,
                        "acquire_ns": update_ns})
    return observations, half_agent, update_ns


def _ceilings(split, index, suite):
    env = composition_world(split, index)
    reverse = long_life._reverse(env)
    out = {"world": index, "privileged": True, "tasks": {}}
    out["tasks"]["graded"] = long_life._play_tasks(
        _new_model("ceiling", env, 0), env, suite, reverse, False, None)["solved_rate"]
    for name, (tenv, task_list, trev) in transfer_info(split, index).items():
        out["tasks"][name] = long_life._play_tasks(
            _new_model("ceiling", tenv, 0), tenv, task_list, trev, False, None)["solved_rate"]
    return out


def _acq_row(index, seed, arm, agent, observations, actions, env, reverse, suite,
             path_pairs, path_keys, rule_probes, transfer, ceiling_suite,
             half_rate, final_rate, total_ns, acq_ns, timing=None):
    model = agent.model
    long_life._prepare(model)
    memory = long_life._memory_info(agent)
    probes = copy.deepcopy(model)
    long_life._prepare(probes)
    obs_pairs = {(item, op) for item, op, _ in observations}
    states = {item for item, _, _ in observations} | {result for _, _, result in observations}
    rule_acc = long_life._accuracy(probes, rule_probes, env)
    rule_split = _rule_accuracies(probes, states, env)
    path_acc = long_life._accuracy(probes, path_pairs, env) if path_pairs else None
    stored_cov, wrong_cov = (long_life._facts_in_state(probes, path_pairs, env)
                             if path_pairs else (None, None))
    no_plan_agent = long_life._NoPlanAgent(copy.deepcopy(probes), seed)
    no_plan_rate = long_life._agent_rate(no_plan_agent, env, suite, reverse)
    large_agent = I0Agent(copy.deepcopy(probes), seed, budget=LARGE_BUDGET)
    large_rate = long_life._agent_rate(large_agent, env, suite, reverse)
    transfer_rates = {}
    for name, (tenv, task_list, trev) in transfer.items():
        transfer_rates[name] = long_life._rate_model(
            copy.deepcopy(probes), "context", seed, tenv, task_list, trev)
    coverage = (len(path_keys & obs_pairs) / len(path_keys)) if path_keys else None
    owned = agent.stats.get("own", 0)
    delivered = agent.stats.get("delivered", 0)
    experiences = owned + delivered
    total_us = total_ns / 1000.0
    timing = timing or {}
    acquire_us = timing.get("acquire_ns", acq_ns) / 1000.0
    policy_us = timing.get("policy_ns", 0) / 1000.0
    update_us = timing.get("update_ns", acq_ns) / 1000.0
    return {
        "world": index, "seed": seed, "variant": "context", "arm": arm,
        "source": "own" if arm in OWN_ARMS else "delivered",
        "diagnostic": arm not in OWN_ARMS,
        "privileged": arm == "delivered_coverage",
        "actions": actions, "experiences": experiences, "own": owned,
        "delivered": delivered, "replays": 0,
        "unique_pairs": len(obs_pairs), "unique_states": len(states),
        "distinct_ops": len({op for _, op, _ in observations}),
        "updates": agent.stats.get("updates", 0),
        "predictions": agent.stats.get("predictions", 0),
        "half_rate": half_rate, "final_rate": final_rate,
        "experience_gain": (final_rate - half_rate
                            if final_rate is not None and half_rate is not None else None),
        "rule_probe_accuracy": rule_acc, **rule_split, "path_prediction": path_acc,
        "facts_in_state": stored_cov, "facts_wrong": wrong_cov,
        "path_pairs": len(path_pairs), "observed_path_coverage": coverage,
        "stored_path_coverage": stored_cov,
        "no_plan_rate": no_plan_rate, "large_budget_rate": large_rate,
        "full_model_rate": ceiling_suite,
        "transfer": transfer_rates,
        "cpu_us_total": total_us, "cpu_us_acq": acquire_us,
        "cpu_acquire_us": acquire_us, "cpu_policy_us": policy_us,
        "cpu_observe_update_us": update_us,
        "cpu_us_mean": total_us / max(1, experiences),
        "persistent_bytes": long_life._model_bytes(model),
        "planning_bytes": long_life._planning_bytes(agent),
        "state_bytes": long_life._model_bytes(agent),
        "memory": memory,
        "sequence_hash": long_life._ll3_hash(observations),
        "probes_privileged": True,
    }


def _evaluate_world(payload):
    split, index, seeds, suite_name, budget = payload
    env = composition_world(split, index)
    reverse = long_life._reverse(env)
    suite = graded_tasks(split, index, suite_name)
    path_pairs = long_life._path_pairs(env, suite)
    path_keys = set(path_pairs)
    rule_probes = list(_rule_probes(split, index))
    transfer = transfer_info(split, index)
    ceiling_suite = _ceilings(split, index, suite)
    ceiling_rate = ceiling_suite["tasks"]["graded"]
    diverse_stream = composition_practice(split, index, budget)
    repeat_stream = composition_practice(split, index, 4)
    coverage_stream = list(path_pairs)
    start = _start_item(split, index)
    rows = []
    for seed in seeds:
        for arm in OWN_ARMS:
            started = time.process_time_ns()
            agent = long_life._make_agent("context", env, seed)
            acquirer = _make_acquirer(arm, seed, agent)
            timing = {}
            observations, half_agent, acq_ns = _acquire_own(
                agent, env, acquirer, start, budget, timings=timing)
            final_rate = long_life._rate_model(
                copy.deepcopy(agent.model), "context", seed, env, suite, reverse)
            half_rate = long_life._rate_model(
                copy.deepcopy(half_agent.model), "context", seed, env, suite, reverse)
            rows.append(_acq_row(
                index, seed, arm, agent, observations, budget, env, reverse, suite,
                path_pairs, path_keys, rule_probes, transfer, ceiling_rate,
                half_rate, final_rate, time.process_time_ns() - started, acq_ns,
                timing=timing))
        for arm in DELIVERED_ARMS:
            started = time.process_time_ns()
            if arm == "delivered_diverse":
                stream = diverse_stream
            elif arm == "delivered_repeat":
                stream = repeat_stream
            else:
                stream = coverage_stream
            agent = long_life._make_agent("context", env, seed)
            timing = {}
            observations, half_agent, acq_ns = _deliver_observations(
                agent, env, stream, budget, timings=timing)
            final_rate = long_life._rate_model(
                copy.deepcopy(agent.model), "context", seed, env, suite, reverse)
            half_rate = long_life._rate_model(
                copy.deepcopy(half_agent.model), "context", seed, env, suite, reverse)
            rows.append(_acq_row(
                index, seed, arm, agent, observations, 0, env, reverse, suite,
                path_pairs, path_keys, rule_probes, transfer, ceiling_rate,
                half_rate, final_rate, time.process_time_ns() - started, acq_ns,
                timing=timing))
    return rows, ceiling_suite


def _summary(rows):
    keys = ("half_rate", "final_rate", "experience_gain", "rule_probe_accuracy",
            "rule_seen_state_accuracy", "rule_unseen_state_accuracy",
            "rule_overall_accuracy", "rule_seen_states", "rule_unseen_states",
            "path_prediction", "facts_in_state", "facts_wrong", "observed_path_coverage",
            "no_plan_rate", "large_budget_rate", "full_model_rate", "actions",
            "experiences", "own", "delivered", "unique_pairs", "unique_states",
            "distinct_ops", "updates", "predictions", "replays", "persistent_bytes",
            "planning_bytes", "state_bytes", "cpu_us_total", "cpu_us_acq",
            "cpu_acquire_us", "cpu_policy_us", "cpu_observe_update_us", "cpu_us_mean")
    out = []
    for arm in ARMS:
        data = [row for row in rows if row["arm"] == arm]
        if not data:
            continue
        entry = {"arm": arm, "runs": len(data), "source": data[0]["source"],
                 "diagnostic": data[0]["diagnostic"],
                 "privileged": any(row["privileged"] for row in data)}
        for key in keys:
            values = [row[key] for row in data
                      if isinstance(row.get(key), (int, float))
                      and not isinstance(row.get(key), bool)]
            entry[key] = long_life._median(values) if values else None
            entry[key + "_min"] = min(values) if values else None
            entry[key + "_max"] = max(values) if values else None
            entry[key + "_mean"] = sum(values) / len(values) if values else None
        for family in TRANSFER_FAMILIES:
            values = [row["transfer"].get(family) for row in data
                      if isinstance(row["transfer"].get(family), (int, float))]
            entry["transfer_" + family] = long_life._median(values) if values else None
            entry["transfer_" + family + "_min"] = min(values) if values else None
            entry["transfer_" + family + "_max"] = max(values) if values else None
        out.append(entry)
    return out


def _candidate_key(budget, suite):
    return f"b{budget}:{suite}"


def _calibrate_world(payload):
    split, index, seed, budgets = payload
    env = composition_world(split, index)
    reverse = long_life._reverse(env)
    candidates = {}
    for budget in budgets:
        agent = long_life._make_agent("context", env, seed)
        stream = long_life._fit_stream(composition_practice(split, index, budget), budget)
        for item, op in stream:
            if hasattr(agent, "stats"):
                agent.stats["lived"] = agent.stats.get("lived", 0) + 1
            long_life._observe(agent, item, op, env.apply(item, op))
        for name, _ in CAL_SUITES:
            suite = graded_tasks(split, index, name)
            candidates[_candidate_key(budget, name)] = {
                "budget": budget, "suite": name, "tasks": len(suite),
                "rate": long_life._rate_model(
                    copy.deepcopy(agent.model), "context", seed, env, suite, reverse)}
    return {"world": index, "candidates": candidates}


def calibrate_acquisition(split="train", worlds=8, seed=0, budgets=CAL_BUDGETS, jobs=1):
    """Train-only graded-suite/budget calibration; val and test are refused."""
    if split != "train":
        raise ValueError("calibration runs only on train; val and test are refused")
    budgets = tuple(budgets)
    if (worlds < 1 or not isinstance(seed, int) or not isinstance(jobs, int) or jobs < 1
            or not budgets or any(not isinstance(budget, int) or budget < 1
                                  for budget in budgets)):
        raise ValueError("invalid calibration settings")
    payloads = [(split, index, seed, budgets) for index in range(worlds)]
    if jobs > 1 and len(payloads) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(jobs, len(payloads))) as pool:
            rows = list(pool.map(_calibrate_world, payloads))
    else:
        rows = [_calibrate_world(payload) for payload in payloads]
    keys = [_candidate_key(budget, name) for budget in budgets
            for name, _ in CAL_SUITES]
    summary = {}
    for budget in budgets:
        for name, _ in CAL_SUITES:
            key = _candidate_key(budget, name)
            rates = [row["candidates"][key]["rate"] for row in rows]
            usable = [rate for rate in rates if rate is not None]
            summary[key] = {
                "budget": budget, "suite": name, "rates": rates,
                "tasks": rows[0]["candidates"][key]["tasks"] if rows else 0,
                "min": min(usable) if usable else None,
                "max": max(usable) if usable else None,
                "mean": sum(usable) / len(usable) if usable else None,
                "all_between": bool(usable) and all(0.0 < rate < 1.0 for rate in usable)
                and len(usable) == len(rates)}
    selected_budget = selected_suite = None
    calibrated = False
    for budget in budgets:
        for name, _ in CAL_SUITES:
            if summary[_candidate_key(budget, name)]["all_between"]:
                selected_budget, selected_suite, calibrated = budget, name, True
                break
        if calibrated:
            break
    if selected_suite is None:
        selected_budget, selected_suite = min(
            ((budget, name) for budget in budgets for name, _ in CAL_SUITES),
            key=lambda pair: (
                sum(1 for rate in summary[_candidate_key(*pair)]["rates"]
                    if rate is None or rate <= 0.0 or rate >= 1.0),
                abs((summary[_candidate_key(*pair)]["mean"]
                     if summary[_candidate_key(*pair)]["mean"] is not None else 0.0) - 0.5),
                budgets.index(pair[0]), [n for n, _ in CAL_SUITES].index(pair[1])))
    return {
        "experiment": "acquisition-calibration", "split": split, "worlds": worlds,
        "seed": seed, "budgets": list(budgets),
        "suites": [name for name, _ in CAL_SUITES],
        "criterion": {"low_exclusive": 0.0, "high_exclusive": 1.0,
                      "rule": "first registered (budget, suite) pair whose fresh diverse "
                              "context rate at that experience budget is strictly between "
                              "0 and 1 in every train world; else fewest extreme worlds, "
                              "mean closest to 0.5, calibrated=false"},
        "selected_budget": selected_budget, "selected_suite": selected_suite,
        "calibrated": calibrated, "summary": summary, "rows": rows,
    }


def evaluate_acquisition(split="val", worlds=6, seeds=(0, 1), budget=None,
                         suite_name=None, jobs=1, calibration=None, commit=UNKNOWN,
                         dirty=UNKNOWN, image=UNKNOWN):
    """Val-only acquisition comparison on the calibrated graded suite."""
    if split != "val":
        raise ValueError("only val is allowed; train calibration and test are refused")
    seeds = tuple(seeds)
    if budget is None:
        budget = (calibration or {}).get("selected_budget") or BUDGET
    if (worlds < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds)
            or not isinstance(budget, int) or budget < 1
            or not isinstance(jobs, int) or jobs < 1):
        raise ValueError("invalid worlds, seeds, budget or jobs")
    if suite_name is None:
        suite_name = (calibration or {}).get("selected_suite") or CAL_SUITES[0][0]
    if suite_name not in CAL_SUITE_MAP:
        raise ValueError(f"unknown graded suite {suite_name!r}")
    payloads = [(split, index, seeds, suite_name, budget) for index in range(worlds)]
    if jobs > 1 and len(payloads) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(jobs, len(payloads))) as pool:
            parts = list(pool.map(_evaluate_world, payloads))
    else:
        parts = [_evaluate_world(payload) for payload in payloads]
    rows = [row for part in parts for row in part[0]]
    ceilings = [part[1] for part in parts]
    return {
        "experiment": "acquisition", "split": split, "worlds": worlds,
        "seeds": list(seeds), "arms": list(ARMS), "own_arms": list(OWN_ARMS),
        "delivered_arms": list(DELIVERED_ARMS), "budget": budget,
        "suite": suite_name, "suite_buckets": [list(b) for b in CAL_SUITE_MAP[suite_name]],
        "target_family": "composition_world",
        "transfer_families": list(TRANSFER_FAMILIES),
        "practical_threshold": PRACTICAL,
        "calibration": calibration,
        "cpu_definition": {
            "acquire_us": "per-arm B-experience loop: policy.choose (own only) + "
                          "env.apply + lived/stats + shared model observation update; "
                          "excludes agent construction, half/final evaluation, probes, "
                          "transfer evaluation and serialization",
            "policy_us": "policy.choose only (0 for delivered controls)",
            "observe_update_us": "env.apply + lived/stats + shared model observation "
                                 "update; identical work scope for own and delivered arms "
                                 "(policy.observe hooks are no-ops and not timed)",
            "cpu_us_total_definition": "agent construction + acquisition loop + "
                                       "half/final graded evaluation",
            "cpu_us_total_excludes": ["diagnostic probes", "transfer evaluation",
                                      "memory serialization"],
            "timing_note": "parallel jobs container; not citable",
        },
        "privileged": ["ceiling_true_rules", "coverage_true_path_pairs",
                       "diagnostic_probes_and_rule_probes"],
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "ceilings": ceilings, "rows": rows, "summary": _summary(rows),
    }


def render_report(report):
    """Render markdown tables directly from the report JSON (no pending markers)."""
    lines = [f"# Acquisition report ({report.get('split')})", "",
             "Settings: suite=%s budget=%s worlds=%s seeds=%s arms=%s" % (
                 report.get("suite"), report.get("budget"), report.get("worlds"),
                 report.get("seeds"), report.get("arms")),
             "Manifest: %s" % json.dumps(report.get("manifest", {}), sort_keys=True), ""]
    calibration = report.get("calibration")
    if calibration:
        lines.append("## Calibration")
        lines.append("selected_budget=%s selected_suite=%s calibrated=%s" % (
            calibration.get("selected_budget"), calibration.get("selected_suite"),
            calibration.get("calibrated")))
        for key, entry in sorted(calibration.get("summary", {}).items()):
            lines.append("- %s: rates=%s mean=%s min=%s max=%s all_between=%s" % (
                key, entry["rates"], entry["mean"], entry["min"], entry["max"],
                entry["all_between"]))
        lines.append("")
    lines.append("## Ceilings (privileged TrueRules, limited planner)")
    for entry in report.get("ceilings", []):
        lines.append(json.dumps(entry, sort_keys=True))
    lines.append("")
    lines.append("## Summary per arm (median; min..max over world-seed rows)")
    lines.append("| arm | source | final | final_range | half | gain | rule | path | cov | "
                 "no_plan | large | transfer(chain/open/changed) | actions | exp | unique | "
                 "updates | cpu_us | pers/plan/state |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for entry in report.get("summary", []):
        def fmt(value):
            return f"{value:.3f}" if isinstance(value, float) else str(value)
        def span(key):
            return f"{fmt(entry.get(key))} [{fmt(entry.get(key + '_min'))}.." \
                   f"{fmt(entry.get(key + '_max'))}]"
        transfer = "/".join(fmt(entry.get("transfer_" + family))
                            for family in TRANSFER_FAMILIES)
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | "
                     "%s | %s | %s | %s | %s | %s |" % (
                         entry["arm"], entry["source"], fmt(entry.get("final_rate")),
                         f"{fmt(entry.get('final_rate_min'))}..{fmt(entry.get('final_rate_max'))}",
                         fmt(entry.get("half_rate")), fmt(entry.get("experience_gain")),
                         fmt(entry.get("rule_probe_accuracy")), fmt(entry.get("path_prediction")),
                         span("observed_path_coverage"), fmt(entry.get("no_plan_rate")),
                         fmt(entry.get("large_budget_rate")), transfer,
                         entry.get("actions"), entry.get("experiences"),
                         entry.get("unique_pairs"), entry.get("updates"),
                         fmt(entry.get("cpu_us_total")),
                         "%s/%s/%s" % (entry.get("persistent_bytes"),
                                       entry.get("planning_bytes"), entry.get("state_bytes"))))
    lines.append("")
    lines.append("## Per-world/seed rows")
    lines.append("| arm | w | s | actions | exp | unique | distinct_states | updates | "
                 "half | final | rule | path | cov | no_plan | large | transfer c/o/chg | "
                 "cpu_us | pers/plan/state |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in sorted(report.get("rows", []),
                      key=lambda item: (item["arm"], item["world"], item["seed"])):
        transfer = row.get("transfer", {})
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | "
                     "%s | %s | %s | %s | %s |" % (
                         row["arm"], row["world"], row["seed"], row["actions"],
                         row["experiences"], row["unique_pairs"], row["unique_states"],
                         row["updates"], _fmt(row["half_rate"]), _fmt(row["final_rate"]),
                         _fmt(row["rule_probe_accuracy"]), _fmt(row["path_prediction"]),
                         _fmt(row["observed_path_coverage"]), _fmt(row["no_plan_rate"]),
                         _fmt(row["large_budget_rate"]),
                         "/".join(_fmt(transfer.get(family)) for family in TRANSFER_FAMILIES),
                         _fmt(row["cpu_us_total"]),
                         "%s/%s/%s" % (row["persistent_bytes"], row["planning_bytes"],
                                       row["state_bytes"])))
    lines.append("")
    lines.append("## Per-seed summary")
    lines.append("| arm | seed | final_median | final_range | half_median | rule_median | "
                 "path_median | cov_median | transfer_chain | transfer_open | transfer_changed |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    rows = report.get("rows", [])
    for arm in report.get("arms", []):
        for seed in report.get("seeds", []):
            data = [row for row in rows if row["arm"] == arm and row["seed"] == seed]
            if not data:
                continue
            def med(key):
                values = [row[key] for row in data
                          if isinstance(row.get(key), (int, float))]
                return long_life._median(values)
            finals = [row["final_rate"] for row in data
                      if isinstance(row.get("final_rate"), (int, float))]
            transfer_medians = [long_life._median(
                [row["transfer"].get(family) for row in data
                 if isinstance(row["transfer"].get(family), (int, float))])
                for family in TRANSFER_FAMILIES]
            lines.append("| %s | %s | %s | %s..%s | %s | %s | %s | %s | %s | %s | %s |" % (
                arm, seed, _fmt(med("final_rate")),
                _fmt(min(finals) if finals else None), _fmt(max(finals) if finals else None),
                _fmt(med("half_rate")), _fmt(med("rule_probe_accuracy")),
                _fmt(med("path_prediction")), _fmt(med("observed_path_coverage")),
                *[_fmt(value) for value in transfer_medians]))
    lines.append("")
    lines.append("## Rule accuracy split (seen/unseen/overall states) and comparable "
                 "acquisition CPU per arm")
    lines.append("| arm | rule_seen | rule_unseen | rule_overall | seen_states | "
                 "cpu_acquire_us | cpu_policy_us | cpu_observe_update_us |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for entry in report.get("summary", []):
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            entry["arm"], _fmt(entry.get("rule_seen_state_accuracy")),
            _fmt(entry.get("rule_unseen_state_accuracy")),
            _fmt(entry.get("rule_overall_accuracy")),
            _fmt(entry.get("rule_seen_states")),
            _fmt(entry.get("cpu_acquire_us")), _fmt(entry.get("cpu_policy_us")),
            _fmt(entry.get("cpu_observe_update_us"))))
    lines.append("")
    lines.append("## Per-world/seed rule split and acquisition CPU")
    lines.append("| arm | w | s | rule_seen | rule_unseen | rule_overall | seen_states | "
                 "cpu_acquire_us | cpu_policy_us | cpu_observe_update_us |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for row in sorted(report.get("rows", []),
                      key=lambda item: (item["arm"], item["world"], item["seed"])):
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            row["arm"], row["world"], row["seed"],
            _fmt(row.get("rule_seen_state_accuracy")),
            _fmt(row.get("rule_unseen_state_accuracy")),
            _fmt(row.get("rule_overall_accuracy")),
            _fmt(row.get("rule_seen_states")),
            _fmt(row.get("cpu_acquire_us")), _fmt(row.get("cpu_policy_us")),
            _fmt(row.get("cpu_observe_update_us"))))
    return "\n".join(lines) + "\n"


def _fmt(value):
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.acquire")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=6)
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--suite-name", default=None)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    for flag in ("--commit", "--dirty", "--image"):
        parser.add_argument(flag, default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    args = parser.parse_args(argv)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        if args.calibrate:
            report = calibrate_acquisition(args.split, args.worlds,
                                           seeds[0] if seeds else 0, jobs=args.jobs)
        else:
            report = evaluate_acquisition(
                args.split, args.worlds, seeds, args.budget, args.suite_name,
                args.jobs, commit=args.commit, dirty=args.dirty, image=args.image)
    except ValueError as error:
        print(f"lab.acquire: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
