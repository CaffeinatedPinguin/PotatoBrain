"""Bounded diagnostics of the learned-feature SF negative result on N1 needs (val only).

Diagnoses capacity (width), optimization (existing nonlinear learner epochs/lr), state
coverage, the prediction objective f(s) vs action-conditioned f(s,a), a marked supervised
known-feature probe, and representation quality vs reward readout fit on 64 vs more states.
Reuses ``lab.skill_sf`` and ``lab.skill_sf_features``; ``test`` is refused.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from statistics import median

from lab.env import SPLITS, derive_seed
from lab.skill import BITS, OPS
from lab.skill_needs import TICKS, needs_task
from lab.skill import world
from lab import skill_sf as sf
from lab import skill_sf_features as base

WIDTHS = (3, 8, 16)
FEATURE_BUDGET = 512
READOUT_SAMPLES = (64, 512, 4096)
OBJECTIVE_WIDTHS = (3, 8, 16)
OBJECTIVE_EVAL = 512
OPT_CONFIGS = ((1, 0.2), (10, 0.2), (50, 0.2), (50, 0.05))
DIAG_ARMS = ("provided", "random_features", "linear_features", "supervised_features",
             "needs_plan", "needs_fixed", "table_value", "oracle")
FEATURE_ARMS = ("provided", "random_features", "linear_features", "supervised_features")
READOUT_ARMS = ("random_features", "linear_features", "supervised_features")
CONTROL_ARMS = ("needs_plan", "needs_fixed", "table_value", "oracle")
MIN_GAP = 0.2
METRICS = ("score", "alive", "reward_r2", "feature_r2_both", "feature_r2_need0",
           "feature_r2_need1", "experiences", "total_interactions", "practice_experiences",
           "feature_experiences", "reward_readout_experiences", "readout_states",
           "readout_unique_states", "replays", "updates", "shared_updates", "memory_cells",
           "feature_params_cells", "supervision_states", "feature_probe_examples",
           "feature_learn_cpu_us", "feature_prepare_cpu_us", "readout_cpu_us", "solve_cpu_us",
           "shared_cpu_us", "act_cpu_us")
AVERAGED = ("score", "alive", "reward_r2", "feature_r2_both", "feature_r2_need0",
            "feature_r2_need1")


def total_states(max_level):
    return (1 << BITS) * (max_level + 1) ** 2


def _knowledge(arm, feature_supervised=False):
    if arm == "provided":
        return "features+weights"
    if arm == "oracle":
        return "true_rules"
    if arm == "random_features":
        return "random_features"
    if arm == "linear_features":
        return "unsupervised_predictive_features"
    if arm == "supervised_features":
        return "supervised_known_features_probe"
    return "task_weights"


def action_observation(state, op, max_level):
    raw = base.raw_observation(state, max_level)
    return raw + [1.0 if index == op else 0.0 for index in range(OPS)]


def supervised_encoder(inputs, targets):
    """Least-squares linear encoder from raw observations to known target features."""
    width = len(targets[0])
    W = [[0.0] * width for _ in range(len(inputs[0]))]
    for column in range(width):
        weights, _ = base.least_squares(inputs, [row[column] for row in targets])
        for i, weight in enumerate(weights):
            W[i][column] = weight
    mean = [sum(row[i] for row in inputs) / len(inputs) for i in range(len(inputs[0]))]
    return W, mean


def prediction_r2(train_features, train_targets, eval_features, eval_targets):
    """Train linear decoders on features and report centered R^2 on train and eval."""
    n, d = len(train_features), len(train_features[0])
    m = len(train_targets[0])
    mean_x = [sum(row[i] for row in train_features) / n for i in range(d)]
    mean_y = [sum(row[j] for row in train_targets) / n for j in range(m)]
    xc = [[row[i] - mean_x[i] for i in range(d)] for row in train_features]
    yc = [[row[j] - mean_y[j] for j in range(m)] for row in train_targets]
    gram = [[sum(row[i] * row[j] for row in xc) for j in range(d)] for i in range(d)]
    rhs = [[sum(row[i] * target[j] for row, target in zip(xc, yc))
            for j in range(m)] for i in range(d)]
    trace = sum(gram[i][i] for i in range(d))
    ridge = 1e-9 * max(trace, 1.0)
    for i in range(d):
        gram[i][i] += ridge
    inverse = [[0.0] * d for _ in range(d)]
    for value, vector in base._sym_eigen(gram):
        if value <= 1e-12:
            continue
        scale = 1.0 / value
        for i in range(d):
            for j in range(d):
                inverse[i][j] += scale * vector[i] * vector[j]
    weights = [[sum(inverse[i][r] * rhs[r][j] for r in range(d)) for j in range(m)]
               for i in range(d)]

    def r2(features, targets):
        mean_t = [sum(row[j] for row in targets) / len(targets) for j in range(m)]
        sst = [sum((row[j] - mean_t[j]) ** 2 for row in targets) for j in range(m)]
        predictions = [[mean_y[j] + sum((row[i] - mean_x[i]) * weights[i][j]
                                        for i in range(d)) for j in range(m)]
                       for row in features]
        sse = [sum((row[j] - pred[j]) ** 2 for row, pred in zip(targets, predictions))
               for j in range(m)]
        values = [1.0 - sse[j] / sst[j] for j in range(m) if sst[j] > 1e-12]
        return sum(values) / len(values) if values else 0.0

    return {"train_r2": r2(train_features, train_targets),
            "eval_r2": r2(eval_features, eval_targets)}


def successors_dim(nexts, actions, features, dim, bases=sf.BASES):
    """Exact weight-independent SF tables for any feature width (reuses SuccessorSolve)."""
    result, times = {}, {}
    for name in bases:
        nxt = [nexts[s][actions[name][s]] for s in range(len(nexts))]
        started = time.process_time()
        solve = sf.SuccessorSolve(nxt, features, dim=dim, gamma=sf.GAMMA)
        while not solve.done:
            solve.step(max(1, len(nxt) * 2))
        result[name], times[name] = solve.psi, time.process_time() - started
    return result, times


def gpi_policy_wide(nexts, table, bases, weights):
    """GPI need choice for a readout weight vector of arbitrary width."""
    tables = [table[name] for name in bases]
    action = bytearray(len(nexts))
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


def nonlinear_train_metrics(model, pairs):
    """Training next-state reconstruction R^2 and MSE of the existing nonlinear model."""
    n, m = len(pairs), len(pairs[0][1])
    mean_y = [sum(pair[1][j] for pair in pairs) / n for j in range(m)]
    predictions = []
    for x, _ in pairs:
        z = base.encode_nonlinear(model, x)
        predictions.append([
            mean_y[j] + sum(model["W3"][j][k] * z[k] for k in range(len(z)))
            + model["b3"][j] for j in range(m)])
    sst = [sum((pair[1][j] - mean_y[j]) ** 2 for pair in pairs) for j in range(m)]
    sse = [sum((pair[1][j] - pred[j]) ** 2 for pair, pred in zip(pairs, predictions))
           for j in range(m)]
    values = [1.0 - sse[j] / sst[j] for j in range(m) if sst[j] > 1e-12]
    return (sum(values) / len(values) if values else 0.0), sum(sse) / (n * m)


def coverage_rows(setups, split, model_seeds, max_level, budgets, readout_samples):
    """Unique observed states in feature streams and readout streams (raw JSON rows)."""
    total = total_states(max_level)
    rows = []
    for index, env, task, *_ in setups:
        for model_seed in model_seeds:
            transitions = base.observe_transitions(
                env, task, max_level, max(budgets),
                derive_seed("sf-features-stream", split, index, model_seed))
            for count in budgets:
                rows.append({"kind": "feature_stream", "world": index,
                             "model_seed": model_seed, "weight": None,
                             "states_seen": count, "unique_states":
                             len({left for left, _, _ in transitions[:count]}),
                             "total_states": total, "privileged": False})
            for weight_name, _ in sf.WEIGHTS:
                seed = derive_seed("sf-features2-readout", split, index, model_seed,
                                   weight_name)
                stream_counts = [n for n in readout_samples if n < total]
                stream = (base.observe_transitions(env, task, max_level,
                                                   max(stream_counts), seed)
                          if stream_counts else [])
                for count in readout_samples:
                    if count >= total:
                        rows.append({"kind": "readout_all_states", "world": index,
                                     "model_seed": model_seed, "weight": weight_name,
                                     "states_seen": count, "unique_states": total,
                                     "total_states": total, "privileged": True})
                    else:
                        lefts = [left for left, _, _ in stream[:count]]
                        rows.append({"kind": "readout_stream", "world": index,
                                     "model_seed": model_seed, "weight": weight_name,
                                     "states_seen": count,
                                     "unique_states": len(set(lefts)),
                                     "total_states": total, "privileged": False})
    return rows


def objective_rows(setups, split, model_seeds, max_level, budget, eval_count, widths):
    """Next-state prediction f(s) vs action-conditioned f(s,a) on the same stream/budget."""
    rows = []
    for index, env, task, *_ in setups:
        for model_seed in model_seeds:
            train = base.observe_transitions(
                env, task, max_level, budget,
                derive_seed("sf-features-stream", split, index, model_seed))
            evaluation = base.observe_transitions(
                env, task, max_level, eval_count,
                derive_seed("sf-diagnostics-eval", split, index, model_seed))
            cache = {}
            for left, _, right in train + evaluation:
                for state in (left, right):
                    if state not in cache:
                        cache[state] = base.raw_observation(state, max_level)
            state_train = [(cache[left], cache[right]) for left, _, right in train]
            state_eval = [(cache[left], cache[right]) for left, _, right in evaluation]
            aug_train = [(cache[left] + [1.0 if k == op else 0.0 for k in range(OPS)],
                          cache[right]) for left, op, right in train]
            aug_eval = [(cache[left] + [1.0 if k == op else 0.0 for k in range(OPS)],
                         cache[right]) for left, op, right in evaluation]
            for kind, pairs_train, pairs_eval in (
                    ("state_only", state_train, state_eval),
                    ("action_conditioned", aug_train, aug_eval)):
                started = time.process_time()
                W_full, mean = base.learn_predictive_features(
                    pairs_train, dim=max(widths))
                learn_us = (time.process_time() - started) * 1e6
                for width in widths:
                    W = [row[:width] for row in W_full]
                    train_x = [base.encode(W, x, mean) for x, _ in pairs_train]
                    eval_x = [base.encode(W, x, mean) for x, _ in pairs_eval]
                    result = prediction_r2(train_x, [y for _, y in pairs_train],
                                           eval_x, [y for _, y in pairs_eval])
                    rows.append({
                        "world": index, "model_seed": model_seed, "kind": kind,
                        "width": width, "feature_budget": budget,
                        "eval_pairs": eval_count,
                        "train_next_r2": result["train_r2"],
                        "eval_next_r2": result["eval_r2"],
                        "feature_learn_cpu_us": learn_us,
                        "feature_params_cells": len(W) * width + len(mean)})
    return rows


def optimization_rows(setups, split, model_seeds, max_level, budget, configs):
    """Training-loss progress of the existing small nonlinear learner."""
    rows = []
    for index, env, task, *_ in setups:
        for model_seed in model_seeds:
            transitions = base.observe_transitions(
                env, task, max_level, budget,
                derive_seed("sf-features-stream", split, index, model_seed))
            pairs = base._raw_pairs([(left, right) for left, _, right in transitions],
                                    max_level)
            for epochs, lr in configs:
                started = time.process_time()
                model = base.learn_nonlinear_features(
                    pairs, dim=base.FEATURE_DIM, epochs=epochs, lr=lr,
                    seed=derive_seed("sf-features2-nonlinear", split, index, model_seed))
                learn_us = (time.process_time() - started) * 1e6
                train_r2, mse = nonlinear_train_metrics(model, pairs)
                rows.append({
                    "world": index, "model_seed": model_seed,
                    "feature_budget": budget, "epochs": epochs, "lr": lr,
                    "hidden": base.MLP_HIDDEN, "train_next_r2": train_r2,
                    "train_next_mse": mse, "feature_learn_cpu_us": learn_us,
                    "feature_params_cells": base.nonlinear_params(model)})
    return rows


def _normalize_base_row(row):
    arm = row["arm"]
    row.setdefault("feature_width", base.FEATURE_DIM if arm == "provided" else None)
    row.setdefault("feature_budget", row.get("feature_budget"))
    row.update({"readout_states": 0, "readout_unique_states": 0,
                "readout_source": "none", "readout_privileged": False,
                "readout_supervision": False, "readout_knowledge": "none",
                "feature_supervision": False, "feature_probe_examples": 0,
                "reward_readout_experiences": 0})
    row["supervision"] = False
    row["supervision_states"] = 0
    return row


def _feature_arm_rows(arm, setups, split, model_seeds, rollout_seeds, practice_pairs,
                      ticks, max_level, budget, widths, readout_samples):
    total = total_states(max_level)
    rows = []
    for (index, env, task, cache, nexts, provided, actions, _true_cache, _true_nexts,
         _true_features, states, targets) in setups:
        for model_seed in model_seeds:
            tables = []
            if arm == "random_features":
                started = time.process_time()
                W = base.random_encoder(max_level,
                                        derive_seed("sf-features-random", split, index,
                                                    model_seed))
                phi = base.features_from_encoder(W, max_level)
                tables.append({"width": base.FEATURE_DIM, "budget": None, "phi": phi,
                               "learn_us": 0.0,
                               "prep_us": (time.process_time() - started) * 1e6,
                               "params": len(W) * base.FEATURE_DIM,
                               "feature_supervised": False, "probe_examples": 0,
                               "probe_unique": 0})
            elif arm == "linear_features":
                transitions = base.observe_transitions(
                    env, task, max_level, budget,
                    derive_seed("sf-features-stream", split, index, model_seed))
                pairs = base._raw_pairs([(left, right) for left, _, right in transitions],
                                        max_level)
                started = time.process_time()
                W_full, mean = base.learn_predictive_features(pairs, dim=max(widths))
                learn_us = (time.process_time() - started) * 1e6
                for width in widths:
                    W = [row[:width] for row in W_full]
                    started = time.process_time()
                    phi = base.features_from_encoder(W, max_level, mean)
                    tables.append({"width": width, "budget": budget, "phi": phi,
                                   "learn_us": learn_us,
                                   "prep_us": (time.process_time() - started) * 1e6,
                                   "params": len(W) * width + len(mean),
                                   "feature_supervised": False, "probe_examples": 0,
                                   "probe_unique": 0})
            else:  # supervised_features diagnostic probe
                transitions = base.observe_transitions(
                    env, task, max_level, budget,
                    derive_seed("sf-features-stream", split, index, model_seed))
                observed = [left for left, _, _ in transitions]
                inputs = [base.raw_observation(state, max_level) for state in observed]
                targets_known = [provided[state] for state in observed]
                started = time.process_time()
                W, mean = supervised_encoder(inputs, targets_known)
                learn_us = (time.process_time() - started) * 1e6
                started = time.process_time()
                phi = base.features_from_encoder(W, max_level, mean)
                tables.append({"width": base.FEATURE_DIM, "budget": budget, "phi": phi,
                               "learn_us": learn_us,
                               "prep_us": (time.process_time() - started) * 1e6,
                               "params": len(W) * base.FEATURE_DIM + len(mean),
                               "feature_supervised": True,
                               "probe_examples": len(inputs),
                               "probe_unique": len(set(observed))})
            for table in tables:
                width, phi = table["width"], table["phi"]
                feature_r2 = [base._r2(phi, [row[d] for row in provided])[1]
                              for d in range(base.FEATURE_DIM)]
                table_psi, psi_times = successors_dim(nexts, actions, phi, width)
                shared_cpu = sum(psi_times.values()) * 1e6
                for weight_name, weights in sf.WEIGHTS:
                    for readout_n in readout_samples:
                        if readout_n >= total:
                            obs_states = list(range(total))
                            source, unique, privileged = "all_states", total, True
                            readout_targets = targets[weight_name]
                            gen_us = 0.0
                        else:
                            seed = derive_seed("sf-features2-readout", split, index,
                                               model_seed, weight_name)
                            started = time.process_time()
                            stream = base.observe_transitions(
                                env, task, max_level, readout_n, seed)
                            obs_states = [left for left, _, _ in stream]
                            gen_us = (time.process_time() - started) * 1e6
                            source, privileged = "observation_stream", False
                            unique = len(set(obs_states))
                            readout_targets = targets[weight_name]
                        started = time.process_time()
                        w_hat = base.limited_readout(phi, readout_targets, obs_states)
                        readout_us = gen_us + (time.process_time() - started) * 1e6
                        reward_r2 = base._r2(phi, readout_targets, w_hat)[1]
                        started = time.process_time()
                        action_map = gpi_policy_wide(nexts, table_psi, sf.BASES, w_hat)
                        solve_cpu = (time.process_time() - started) * 1e6
                        readout_supervision = arm in READOUT_ARMS
                        feature_supervision = table["feature_supervised"]
                        readout_exp = 0 if privileged else readout_n
                        experiences = practice_pairs + (table["budget"] or 0) + readout_exp
                        readout_knowledge = ("full_state_reward_readout" if privileged
                                             else f"observation_reward_readout_{readout_n}")
                        for rollout_seed in rollout_seeds:
                            started = time.process_time()
                            out = sf.rollout(env, task, cache, weights,
                                             action_map=action_map, seed=rollout_seed,
                                             ticks=ticks, max_level=max_level)
                            act_cpu = (time.process_time() - started) * 1e6
                            row = base._row(
                                index, model_seed, rollout_seed, weight_name, arm, out,
                                feature_budget=table["budget"],
                                provided_features=False,
                                supervision=readout_supervision or feature_supervision,
                                supervision_states=readout_n,
                                provided_knowledge=_knowledge(arm),
                                feature_experiences=table["budget"] or 0,
                                practice_experiences=practice_pairs,
                                reward_readout_experiences=readout_exp,
                                readout_states=readout_n,
                                experiences=experiences, total_interactions=experiences,
                                updates=states,
                                shared_updates=len(sf.BASES) * states * width,
                                memory_cells=len(sf.BASES) * states * width + states
                                + table["params"] + (width if readout_n else 0),
                                feature_params_cells=table["params"],
                                feature_learn_cpu_us=table["learn_us"],
                                feature_prepare_cpu_us=table["prep_us"],
                                readout_cpu_us=readout_us, solve_cpu_us=solve_cpu,
                                shared_cpu_us=shared_cpu,
                                act_cpu_us=act_cpu,
                                reward_r2=reward_r2, feature_r2=feature_r2,
                                feature_r2_both=feature_r2[0],
                                feature_r2_need0=feature_r2[1],
                                feature_r2_need1=feature_r2[2])
                            row.update({
                                "feature_width": width,
                                "readout_unique_states": unique,
                                "readout_source": source,
                                "readout_privileged": privileged,
                                "readout_supervision": readout_supervision,
                                "readout_knowledge": readout_knowledge,
                                "feature_supervision": feature_supervision,
                                "feature_probe_examples": table["probe_examples"],
                                "feature_probe_unique_states": table["probe_unique"]})
                            rows.append(row)
    return rows


def summarize_rows(rows, model_seeds, rollout_seeds, metrics=METRICS):
    groups = {}
    for row in rows:
        key = (row["arm"], row["feature_width"], row["feature_budget"],
               row["readout_states"], row["readout_source"], row["weight"])
        groups.setdefault(key, []).append(row)
    summary = []
    for key in sorted(groups, key=lambda item: (
            item[0], -1 if item[1] is None else item[1],
            -1 if item[2] is None else item[2], item[3], item[5])):
        arm, width, budget, readout_n, source, weight_name = key
        data = groups[key]
        per_seed = {}
        for seed in model_seeds:
            by_rollout = []
            for rollout_seed in rollout_seeds:
                runs = [row for row in data if row["model_seed"] == seed
                        and row["rollout_seed"] == rollout_seed]
                if runs:
                    by_rollout.append({
                        metric: (sum(row.get(metric) for row in runs) / len(runs)
                                 if all(row.get(metric) is not None for row in runs)
                                 else None) for metric in metrics})
            if by_rollout:
                per_seed[str(seed)] = {}
                for metric in metrics:
                    values = [item[metric] for item in by_rollout
                              if item.get(metric) is not None]
                    if values:
                        per_seed[str(seed)][metric] = (
                            median(values) if metric in AVERAGED
                            else sum(values) / len(values))
                    else:
                        per_seed[str(seed)][metric] = None
        entry = {"arm": arm, "feature_width": width, "feature_budget": budget,
                 "readout_states": readout_n, "readout_source": source,
                 "weight": weight_name, "runs": len(data),
                 "privileged": arm == "oracle",
                 "provided_features": arm == "provided",
                 "provided_knowledge": data[0].get("provided_knowledge"),
                 "supervision": data[0].get("supervision"),
                 "feature_supervision": data[0].get("feature_supervision"),
                 "readout_privileged": data[0].get("readout_privileged"),
                 "per_seed": per_seed}
        for metric in metrics:
            values = [seed_row[metric] for seed_row in per_seed.values()
                      if seed_row.get(metric) is not None]
            entry[metric] = median(values) if values else None
        entry["readout_states"] = readout_n
        scores = [seed_row["score"] for seed_row in per_seed.values()
                  if seed_row.get("score") is not None]
        entry["score_min"] = min(scores) if scores else None
        entry["score_max"] = max(scores) if scores else None
        summary.append(entry)
    return summary


def summarize_objective(rows, model_seeds):
    groups = {}
    for row in rows:
        groups.setdefault((row["kind"], row["width"], row["feature_budget"]), []).append(row)
    summary = []
    for (kind, width, budget), data in sorted(groups.items()):
        per_seed = {}
        for seed in model_seeds:
            runs = [row for row in data if row["model_seed"] == seed]
            if runs:
                per_seed[str(seed)] = {
                    key: sum(row[key] for row in runs) / len(runs)
                    for key in ("train_next_r2", "eval_next_r2")}
        entry = {"kind": kind, "width": width, "feature_budget": budget,
                 "runs": len(data), "per_seed": per_seed}
        for key in ("train_next_r2", "eval_next_r2"):
            values = [seed_row[key] for seed_row in per_seed.values()]
            entry[key] = median(values) if values else None
        summary.append(entry)
    return summary


def summarize_coverage(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["kind"], row["states_seen"]), []).append(row)
    summary = []
    for (kind, seen), data in sorted(groups.items()):
        values = [row["unique_states"] for row in data]
        summary.append({"kind": kind, "states_seen": seen, "runs": len(data),
                        "unique_states": median(values), "unique_min": min(values),
                        "unique_max": max(values)})
    return summary


def summarize_optimization(rows, model_seeds):
    groups = {}
    for row in rows:
        groups.setdefault((row["epochs"], row["lr"]), []).append(row)
    summary = []
    for (epochs, lr), data in sorted(groups.items()):
        per_seed = {}
        for seed in model_seeds:
            runs = [row for row in data if row["model_seed"] == seed]
            if runs:
                per_seed[str(seed)] = {
                    key: sum(row[key] for row in runs) / len(runs)
                    for key in ("train_next_r2", "train_next_mse")}
        entry = {"epochs": epochs, "lr": lr, "runs": len(data), "per_seed": per_seed}
        for key in ("train_next_r2", "train_next_mse"):
            values = [seed_row[key] for seed_row in per_seed.values()]
            entry[key] = median(values) if values else None
        summary.append(entry)
    return summary


def calibrate(summary):
    cells = {}
    for entry in summary:
        cells[(entry["arm"], entry["feature_width"], entry["feature_budget"],
               entry["readout_states"], entry["weight"])] = entry["score"]
    calibration = {}
    for weight_name, _ in sf.WEIGHTS:
        entry = {}
        for arm in ("provided", "oracle", "needs_plan", "needs_fixed", "table_value"):
            values = [value for key, value in cells.items()
                      if key[0] == arm and key[4] == weight_name]
            if values:
                entry[arm] = values[0]
        for (arm, width, budget, readout_n, weight), score in cells.items():
            if weight != weight_name or arm not in READOUT_ARMS:
                continue
            label = (f"{arm}_w{width}_r{readout_n}" if arm == "linear_features"
                     else f"{arm}_r{readout_n}")
            entry[label] = score
            if entry.get("provided") is not None and score is not None:
                gap = entry["provided"] - score
                entry[f"provided_minus_{label}"] = gap
                entry[f"inconclusive_provided_{label}"] = abs(gap) < MIN_GAP
        oracle = entry.get("oracle")
        entry["oracle_below_one"] = oracle is not None and oracle < 1.0
        calibration[weight_name] = entry
    return calibration


def evaluate_diagnostics(split, worlds=5, model_seeds=base.MODEL_SEEDS,
                         rollout_seeds=base.ROLLOUT_SEEDS, practice_pairs=sf.PRACTICE,
                         ticks=TICKS, max_level=sf.PILOT_MAX_LEVEL,
                         feature_budget=FEATURE_BUDGET, widths=WIDTHS,
                         readout_samples=READOUT_SAMPLES, arms=DIAG_ARMS,
                         objective_widths=OBJECTIVE_WIDTHS,
                         objective_eval=OBJECTIVE_EVAL, opt_configs=OPT_CONFIGS,
                         coverage_budgets=(32, 128, 512)):
    """Run bounded diagnostics; ``test`` is refused before any setup or output."""
    base._check(split)
    model_seeds, rollout_seeds = tuple(model_seeds), tuple(rollout_seeds)
    widths, readout_samples = tuple(widths), tuple(readout_samples)
    arms, objective_widths = tuple(arms), tuple(objective_widths)
    opt_configs = tuple(tuple(config) for config in opt_configs)
    total = total_states(max_level)
    raw_dims = base.raw_dims(max_level)
    if (worlds < 1 or ticks < 1 or practice_pairs < 0 or max_level < 1
            or feature_budget < 1
            or not model_seeds or any(not isinstance(s, int) for s in model_seeds)
            or not rollout_seeds or any(not isinstance(s, int) for s in rollout_seeds)
            or not widths or any(not isinstance(w, int) or not 1 <= w <= raw_dims
                                 for w in widths)
            or not readout_samples
            or any(not isinstance(n, int) or not 1 <= n <= total
                   for n in readout_samples)
            or not arms or any(arm not in DIAG_ARMS for arm in arms)
            or not objective_widths
            or any(not isinstance(w, int) or not 1 <= w <= raw_dims
                   for w in objective_widths)
            or not isinstance(objective_eval, int) or objective_eval < 1
            or not opt_configs
            or any(len(config) != 2 or config[0] < 1 or config[1] <= 0
                   for config in opt_configs)
            or not coverage_budgets
            or any(not isinstance(b, int) or b < 1 for b in coverage_budgets)):
        raise ValueError("invalid diagnostics settings")
    started = time.process_time()
    setups = base._setups(split, worlds, practice_pairs, max_level)
    coverage = coverage_rows(setups, split, model_seeds, max_level,
                             coverage_budgets, readout_samples)
    objective = objective_rows(setups, split, model_seeds, max_level, feature_budget,
                               objective_eval, objective_widths)
    optimization = optimization_rows(setups, split, model_seeds, max_level,
                                     feature_budget, opt_configs)
    rows = []
    for arm in arms:
        if arm in CONTROL_ARMS or arm == "provided":
            base_rows = base._arm_rows(
                arm, setups, split, model_seeds, rollout_seeds, practice_pairs, ticks,
                max_level, (feature_budget,))
            rows.extend(_normalize_base_row(row) for row in base_rows)
        else:
            rows.extend(_feature_arm_rows(
                arm, setups, split, model_seeds, rollout_seeds, practice_pairs, ticks,
                max_level, feature_budget, widths, readout_samples))
    summary = summarize_rows(rows, model_seeds, rollout_seeds)
    report = {
        "split": split, "worlds": worlds, "model_seeds": list(model_seeds),
        "rollout_seeds": list(rollout_seeds), "practice": practice_pairs,
        "ticks": ticks, "max_level": max_level, "gamma": sf.GAMMA,
        "feature_budget": feature_budget, "widths": list(widths),
        "readout_samples": list(readout_samples), "total_states": total,
        "objective_widths": list(objective_widths),
        "objective_eval": objective_eval,
        "optimization": [{"epochs": e, "lr": lr} for e, lr in opt_configs],
        "arms": list(arms), "replays": 0,
        "provided_knowledge": {arm: _knowledge(arm) for arm in arms},
        "weights": {name: list(weights) for name, weights in sf.WEIGHTS},
        "transfer_weights": list(sf.TRANSFER_WEIGHTS),
        "sanity_weights": list(sf.SANITY_WEIGHTS),
        "cpu_s": time.process_time() - started,
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "rows": rows, "coverage": coverage, "objective": objective,
        "optimization_rows": optimization, "summary": summary,
        "coverage_summary": summarize_coverage(coverage),
        "objective_summary": summarize_objective(objective, model_seeds),
        "optimization_summary": summarize_optimization(optimization, model_seeds),
        "calibration": calibrate(summary)}
    return report


def render_report(report):
    """Render the main diagnostics tables from one JSON report (markdown text)."""
    def fmt(value, digits=3):
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    summary = report["summary"]
    weights = [name for name, _ in sf.WEIGHTS]
    lines = ["## Scores (median over model seeds)", "",
             "| arm | width | budget | readout | " + " | ".join(weights) + " |",
             "|---|---|---|---|" + "---|" * len(weights)]
    groups = {}
    for entry in summary:
        key = (entry["arm"], entry["feature_width"], entry["feature_budget"],
               entry["readout_states"])
        groups.setdefault(key, {})[entry["weight"]] = entry["score"]
    for key in sorted(groups, key=lambda item: (item[0], -1 if item[1] is None else item[1],
                       -1 if item[2] is None else item[2], item[3])):
        arm, width, budget, readout = key
        lines.append(f"| {arm} | {fmt(width)} | {fmt(budget)} | {readout} | "
                     + " | ".join(fmt(groups[key].get(weight)) for weight in weights)
                     + " |")
    lines += ["", "## Quality (feature decodability vs 64/full readout)", "",
              "| arm | width | budget | readout | f_both | f_need0 | f_need1 | "
              "r_mix | supervision | shared_states |", "|---|---|---|---|---|---|---|---|---|---|"]
    seen = set()
    for entry in summary:
        if entry["arm"] not in FEATURE_ARMS or entry["weight"] != "mix":
            continue
        key = (entry["arm"], entry["feature_width"], entry["feature_budget"],
               entry["readout_states"])
        if key in seen:
            continue
        seen.add(key)
        lines.append(
            f"| {entry['arm']} | {fmt(entry['feature_width'])} | "
            f"{fmt(entry['feature_budget'])} | {entry['readout_states']} | "
            f"{fmt(entry['feature_r2_both'])} | {fmt(entry['feature_r2_need0'])} | "
            f"{fmt(entry['feature_r2_need1'])} | {fmt(entry['reward_r2'])} | "
            f"{entry['feature_supervision']} | {entry['supervision_states']} |")
    lines += ["", "## Feature/reward quality by weight (readout 64 and full)", "",
              "| arm | width | readout | r_alive | r_need0 | r_need1 | r_mix | "
              "r_even | f_both | f_need0 | f_need1 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in sorted(set(entry["arm"] for entry in summary
                          if entry["arm"] in READOUT_ARMS)):
        widths = sorted(set(entry["feature_width"] for entry in summary
                            if entry["arm"] == arm))
        for width in widths:
            for readout in sorted(set(entry["readout_states"] for entry in summary
                                      if entry["arm"] == arm and
                                      entry["feature_width"] == width)):
                entries = {entry["weight"]: entry for entry in summary
                           if entry["arm"] == arm and entry["feature_width"] == width
                           and entry["readout_states"] == readout}
                sample = next(iter(entries.values()))
                lines.append(
                    f"| {arm} | {fmt(width)} | {readout} | "
                    + " | ".join(fmt(entries[w]["reward_r2"]) if w in entries else "-"
                                 for w in weights)
                    + f" | {fmt(sample['feature_r2_both'])} | "
                    f"{fmt(sample['feature_r2_need0'])} | {fmt(sample['feature_r2_need1'])} |")
    lines += ["", "## Per-model-seed `mix` score / reward R^2", "",
              "| arm | width | readout | scores | reward_r2 |", "|---|---|---|---|---|"]
    for entry in summary:
        if entry["weight"] != "mix" or entry["arm"] not in FEATURE_ARMS + CONTROL_ARMS:
            continue
        seeds = [fmt(entry["per_seed"].get(str(seed), {}).get("score"))
                 for seed in report["model_seeds"]]
        r2s = [fmt(entry["per_seed"].get(str(seed), {}).get("reward_r2"))
               for seed in report["model_seeds"]]
        lines.append(f"| {entry['arm']} | {fmt(entry['feature_width'])} | "
                     f"{entry['readout_states']} | " + " / ".join(seeds) +
                     " | " + " / ".join(r2s) + " |")
    rows = report.get("rows", [])
    if rows:
        min_readout = min(report["readout_samples"])
        selected = {("provided", 3, 0), ("needs_plan", None, 0),
                    ("oracle", None, 0)}
        for entry in summary:
            if entry["arm"] in ("linear_features", "supervised_features",
                                "random_features") and entry["readout_states"]:
                if entry["arm"] == "linear_features":
                    if entry["readout_states"] == min_readout or (
                            entry["feature_width"] == max(report["widths"]) and
                            entry["readout_states"] == max(report["readout_samples"])):
                        selected.add((entry["arm"], entry["feature_width"],
                                      entry["readout_states"]))
                elif entry["readout_states"] == min_readout:
                    selected.add((entry["arm"], entry["feature_width"],
                                  entry["readout_states"]))
        lines += ["", "## Per-world/model-seed `mix` score (mean over rollout seeds)", "",
                  "| world | seed | "
                  + " | ".join(f"{a}:{w}:{r}" for a, w, r in sorted(
                      selected, key=lambda x: (str(x[0]), -1 if x[1] is None else x[1], x[2])))
                  + " |", "|---|---|" + "---|" * len(selected)]
        grouped = {}
        for row in rows:
            if row["weight"] != "mix":
                continue
            key = (row["arm"], row["feature_width"], row["readout_states"],
                   row["world"], row["model_seed"])
            grouped.setdefault(key, []).append(row["score"])
        ordered = sorted(selected, key=lambda x: (str(x[0]),
                          -1 if x[1] is None else x[1], x[2]))
        for world in range(report["worlds"]):
            for seed in report["model_seeds"]:
                values = []
                for arm, width, readout in ordered:
                    key = (arm, width, readout, world, seed)
                    values.append(fmt(sum(grouped[key]) / len(grouped[key]))
                                  if key in grouped else "-")
                lines.append(f"| {world} | {seed} | " + " | ".join(values) + " |")
    lines += ["", "## Coverage", "",
              "| kind | states_seen | runs | unique | min | max |",
              "|---|---|---|---|---|---|"]
    for entry in report["coverage_summary"]:
        lines.append(f"| {entry['kind']} | {entry['states_seen']} | {entry['runs']} | "
                     f"{fmt(entry['unique_states'])} | {entry['unique_min']} | "
                     f"{entry['unique_max']} |")
    lines += ["", "## Objective f(s) vs f(s,a) next-state prediction", "",
              "| kind | width | budget | train R2 | eval R2 | seeds train/eval |",
              "|---|---|---|---|---|---|"]
    for entry in report["objective_summary"]:
        seeds = " / ".join(
            f"{fmt(entry['per_seed'].get(str(seed), {}).get('train_next_r2'))}/"
            f"{fmt(entry['per_seed'].get(str(seed), {}).get('eval_next_r2'))}"
            for seed in report["model_seeds"])
        lines.append(f"| {entry['kind']} | {entry['width']} | {entry['feature_budget']} | "
                     f"{fmt(entry['train_next_r2'])} | {fmt(entry['eval_next_r2'])} | "
                     f"{seeds} |")
    lines += ["", "## Optimization of the existing nonlinear learner", "",
              "| epochs | lr | train R2 | train MSE | seeds R2 |",
              "|---|---|---|---|---|"]
    for entry in report["optimization_summary"]:
        seeds = " / ".join(fmt(entry["per_seed"].get(str(seed), {}).get("train_next_r2"))
                           for seed in report["model_seeds"])
        lines.append(f"| {entry['epochs']} | {entry['lr']} | {fmt(entry['train_next_r2'])} | "
                     f"{fmt(entry['train_next_mse'], 5)} | {seeds} |")
    lines += ["", "## Costs (mix, median over seeds; CPU us, not citable)", "",
              "| arm | width | readout | practice | feature | readout | total | updates | "
              "shared_updates | memory_cells | params | supervision_states | probe | "
              "learn | prep | readout_cpu | solve | shared_cpu | act |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for entry in summary:
        if entry["weight"] != "mix":
            continue
        lines.append(
            f"| {entry['arm']} | {fmt(entry['feature_width'])} | "
            f"{entry['readout_states']} | {fmt(entry['practice_experiences'], 0)} | "
            f"{fmt(entry['feature_experiences'], 0)} | "
            f"{fmt(entry['reward_readout_experiences'], 0)} | "
            f"{fmt(entry['experiences'], 0)} | {fmt(entry['updates'], 0)} | "
            f"{fmt(entry['shared_updates'], 0)} | {fmt(entry['memory_cells'], 0)} | "
            f"{fmt(entry['feature_params_cells'], 0)} | "
            f"{fmt(entry['supervision_states'], 0)} | "
            f"{fmt(entry['feature_probe_examples'], 0)} | "
            f"{fmt(entry['feature_learn_cpu_us'], 0)} | "
            f"{fmt(entry['feature_prepare_cpu_us'], 0)} | "
            f"{fmt(entry['readout_cpu_us'], 0)} | {fmt(entry['solve_cpu_us'], 0)} | "
            f"{fmt(entry['shared_cpu_us'], 0)} | {fmt(entry['act_cpu_us'], 0)} |")
    lines += ["", f"cpu_s={fmt(report['cpu_s'], 1)} peak_rss_kib={report['peak_rss_kib']} "
              f"total_states={report['total_states']} replays=0", ""]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.skill_sf_literature",
                                     description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=5)
    parser.add_argument("--model-seeds", default="0,1,2")
    parser.add_argument("--rollout-seeds", default="0,1,2")
    parser.add_argument("--practice", type=int, default=sf.PRACTICE)
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--max-level", type=int, default=sf.PILOT_MAX_LEVEL)
    parser.add_argument("--feature-budget", type=int, default=FEATURE_BUDGET)
    parser.add_argument("--widths", default="3,8,16")
    parser.add_argument("--readout-states", default="64,512,4096")
    parser.add_argument("--arms", default=None)
    parser.add_argument("--render-json", default=None)
    parser.add_argument("--out", default=None)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    if args.render_json:
        report = json.loads(Path(args.render_json).read_text(encoding="utf-8"))
        print(render_report(report), end="")
        return 0
    if not args.out:
        parser.error("--out is required unless --render-json is used")
    try:
        ints = lambda text: [int(part) for part in text.split(",") if part.strip()]
        arms = (DIAG_ARMS if args.arms is None
                else tuple(part.strip() for part in args.arms.split(",") if part.strip()))
        report = evaluate_diagnostics(
            args.split, args.worlds, ints(args.model_seeds), ints(args.rollout_seeds),
            args.practice, args.ticks, args.max_level, args.feature_budget,
            ints(args.widths), ints(args.readout_states), arms)
    except ValueError as error:
        print(f"lab.skill_sf_literature: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
