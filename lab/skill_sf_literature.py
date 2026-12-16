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
READOUT2_RIDGES = (0.0, 1e-3, 1e-2, 1e-1, 1.0)
READOUT2_ARMS = ("random_features", "linear_features", "supervised_features")
CONTROL2_ARMS = ("provided", "needs_plan", "needs_fixed", "table_value", "oracle")
INTERACTION_KINDS = ("state_only", "action_conditioned", "bilinear_action")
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


def ridge_readout(phi, targets, states, ridge):
    """Least-squares reward readout with an L2 penalty relative to mean Gram diagonal.

    ``ridge == 0`` is the existing unregularized ``least_squares`` baseline.  The
    penalty is ``ridge * trace(Gram) / d`` added to the centered feature Gram.
    """
    features = [phi[state] for state in states]
    target = [targets[state] for state in states]
    if ridge == 0.0:
        return base.least_squares(features, target)[0]
    n, d = len(features), len(features[0])
    mean_f = [sum(row[i] for row in features) / n for i in range(d)]
    mean_t = sum(target) / n
    centered = [[row[i] - mean_f[i] for i in range(d)] for row in features]
    target_c = [value - mean_t for value in target]
    gram = [[sum(row[i] * row[j] for row in centered) for j in range(d)]
            for i in range(d)]
    rhs = [sum(row[i] * value for row, value in zip(centered, target_c))
           for i in range(d)]
    trace = sum(gram[i][i] for i in range(d))
    penalty = ridge * max(trace / d, 1e-12) + 1e-12 * max(trace, 1.0)
    for i in range(d):
        gram[i][i] += penalty
    aug = [gram[i][:] + [rhs[i]] for i in range(d)]
    for col in range(d):
        pivot = max(range(col, d), key=lambda row: abs(aug[row][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        if abs(aug[col][col]) < 1e-14:
            continue
        for row in range(col + 1, d):
            factor = aug[row][col] / aug[col][col]
            if factor:
                for k in range(col, d + 1):
                    aug[row][k] -= factor * aug[col][k]
    weights = [0.0] * d
    for row in range(d - 1, -1, -1):
        if abs(aug[row][row]) >= 1e-14:
            weights[row] = (aug[row][d] - sum(aug[row][k] * weights[k]
                                              for k in range(row + 1, d))) / aug[row][row]
    return weights


def stream_coverage(transitions, count):
    """Unique states and unique (state, operation) pairs in a transition prefix."""
    subset = transitions[:count]
    return (len({left for left, _, _ in subset}),
            len({(left, op) for left, op, _ in subset}))


def _fit_linear(features, targets, ridge=1e-6):
    """Multi-output centered ridge linear fit; returns (weights[d][m], intercept[m])."""
    n, d = len(features), len(features[0])
    m = len(targets[0])
    mean_f = [sum(row[i] for row in features) / n for i in range(d)]
    mean_y = [sum(row[j] for row in targets) / n for j in range(m)]
    centered = [[row[i] - mean_f[i] for i in range(d)] for row in features]
    target_c = [[row[j] - mean_y[j] for j in range(m)] for row in targets]
    gram = [[sum(row[i] * row[j] for row in centered) for j in range(d)]
            for i in range(d)]
    rhs = [[sum(row[i] * target[j] for row, target in zip(centered, target_c))
            for j in range(m)] for i in range(d)]
    trace = sum(gram[i][i] for i in range(d))
    penalty = ridge * max(trace / d, 1e-12) + 1e-12 * max(trace, 1.0)
    for i in range(d):
        gram[i][i] += penalty
    aug = [gram[i][:] + rhs[i][:] for i in range(d)]
    for col in range(d):
        pivot = max(range(col, d), key=lambda row: abs(aug[row][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        if abs(aug[col][col]) < 1e-14:
            continue
        for row in range(col + 1, d):
            factor = aug[row][col] / aug[col][col]
            if factor:
                for k in range(col, d + m):
                    aug[row][k] -= factor * aug[col][k]
    weights = [[0.0] * m for _ in range(d)]
    for row in range(d - 1, -1, -1):
        if abs(aug[row][row]) < 1e-14:
            continue
        for j in range(m):
            value = aug[row][d + j] - sum(aug[row][k] * weights[k][j]
                                          for k in range(row + 1, d))
            weights[row][j] = value / aug[row][row]
    intercept = [mean_y[j] - sum(mean_f[i] * weights[i][j] for i in range(d))
                 for j in range(m)]
    return weights, intercept


def _predict_linear(model, features):
    weights, intercept = model
    return [[intercept[j] + sum(row[i] * weights[i][j]
                                for i in range(len(weights)))
             for j in range(len(intercept))] for row in features]


def _r2_multi(targets, predictions):
    m = len(targets[0])
    mean_t = [sum(row[j] for row in targets) / len(targets) for j in range(m)]
    sst = [sum((row[j] - mean_t[j]) ** 2 for row in targets) for j in range(m)]
    sse = [sum((row[j] - pred[j]) ** 2 for row, pred in zip(targets, predictions))
           for j in range(m)]
    values = [1.0 - sse[j] / sst[j] for j in range(m) if sst[j] > 1e-12]
    return sum(values) / len(values) if values else 0.0


def action_encoding_r2(train, eval_pairs, ridge=1e-6):
    """Next-state prediction with state-only, additive-action and bilinear-action encodings.

    ``train`` and ``eval_pairs`` contain ``(raw_state, op, raw_next_state)`` rows.
    Additive appends an action one-hot to the raw state (shared state slopes).
    Bilinear fits action-specific linear slopes/intercepts (equiv. action x state
    product features) using the same train rows; a missing train action falls back to
    the state-only model.  Diagnostic only, never a resident mechanism.
    """
    actions = sorted({op for _, op, _ in train} | {op for _, op, _ in eval_pairs})
    train_x = [x for x, _, _ in train]
    train_y = [y for _, _, y in train]
    eval_x = [x for x, _, _ in eval_pairs]
    eval_y = [y for _, _, y in eval_pairs]
    results = {}
    for kind in ("state_only", "action_conditioned"):
        started = time.process_time()

        def featurize(rows):
            out = []
            for x, op, _ in rows:
                if kind == "state_only":
                    out.append(list(x))
                else:
                    out.append(list(x) + [1.0 if k == op else 0.0 for k in actions])
            return out

        train_features, eval_features = featurize(train), featurize(eval_pairs)
        model = _fit_linear(train_features, train_y, ridge)
        learn_us = (time.process_time() - started) * 1e6
        d = len(train_features[0])
        results[kind] = {
            "train_next_r2": _r2_multi(train_y, _predict_linear(model, train_features)),
            "eval_next_r2": _r2_multi(eval_y, _predict_linear(model, eval_features)),
            "feature_learn_cpu_us": learn_us,
            "feature_params_cells": (d + 1) * len(train_y[0])}
    started = time.process_time()
    shared_model = _fit_linear(train_x, train_y, ridge)
    per_action = {}
    for op in actions:
        subset_x = [x for x, a, _ in train if a == op]
        subset_y = [y for _, a, y in train if a == op]
        if subset_x:
            per_action[op] = _fit_linear(subset_x, subset_y, ridge)
    learn_us = (time.process_time() - started) * 1e6

    def predict_rows(rows):
        predictions = []
        for x, op, _ in rows:
            model = per_action.get(op, shared_model)
            predictions.extend(_predict_linear(model, [x]))
        return predictions

    params = sum((len(model[0]) + 1) * len(train_y[0])
                 for model in per_action.values())
    results["bilinear_action"] = {
        "train_next_r2": _r2_multi(train_y, predict_rows(train)),
        "eval_next_r2": _r2_multi(eval_y, predict_rows(eval_pairs)),
        "feature_learn_cpu_us": learn_us,
        "feature_params_cells": params}
    return results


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


def coverage_rows(setups, split, model_seeds, max_level, budgets, readout_samples,
                  state_actions=False):
    """Unique observed states and state-action pairs in feature/readout streams."""
    total = total_states(max_level)
    rows = []
    for index, env, task, *_ in setups:
        for model_seed in model_seeds:
            transitions = base.observe_transitions(
                env, task, max_level, max(budgets),
                derive_seed("sf-features-stream", split, index, model_seed))
            for count in budgets:
                unique_states, unique_pairs = stream_coverage(transitions, count)
                row = {"kind": "feature_stream", "world": index,
                       "model_seed": model_seed, "weight": None,
                       "states_seen": count, "unique_states": unique_states,
                       "total_states": total, "privileged": False}
                if state_actions:
                    row["unique_state_actions"] = unique_pairs
                    row["total_state_actions"] = total * OPS
                rows.append(row)
            for weight_name, _ in sf.WEIGHTS:
                seed = derive_seed("sf-features2-readout", split, index, model_seed,
                                   weight_name)
                stream_counts = [n for n in readout_samples if n < total]
                stream = (base.observe_transitions(env, task, max_level,
                                                   max(stream_counts), seed)
                          if stream_counts else [])
                for count in readout_samples:
                    if count >= total:
                        row = {"kind": "readout_all_states", "world": index,
                               "model_seed": model_seed, "weight": weight_name,
                               "states_seen": count, "unique_states": total,
                               "total_states": total, "privileged": True}
                        if state_actions:
                            row["unique_state_actions"] = total * OPS
                            row["total_state_actions"] = total * OPS
                        rows.append(row)
                    else:
                        unique_states, unique_pairs = stream_coverage(stream, count)
                        row = {"kind": "readout_stream", "world": index,
                               "model_seed": model_seed, "weight": weight_name,
                               "states_seen": count, "unique_states": unique_states,
                               "total_states": total, "privileged": False}
                        if state_actions:
                            row["unique_state_actions"] = unique_pairs
                            row["total_state_actions"] = total * OPS
                        rows.append(row)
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


def interaction_rows(setups, split, model_seeds, max_level, budget, eval_count):
    """Next-state linear predictors: state-only, additive-action and bilinear-action."""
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
            train_raw = [(cache[left], op, cache[right]) for left, op, right in train]
            eval_raw = [(cache[left], op, cache[right]) for left, op, right in evaluation]
            scores = action_encoding_r2(train_raw, eval_raw)
            for kind in INTERACTION_KINDS:
                rows.append({
                    "world": index, "model_seed": model_seed, "kind": kind,
                    "width": None, "feature_budget": budget,
                    "eval_pairs": eval_count, "train_experiences": budget,
                    "replays": 0, "updates": 0,
                    "train_next_r2": scores[kind]["train_next_r2"],
                    "eval_next_r2": scores[kind]["eval_next_r2"],
                    "feature_learn_cpu_us": scores[kind]["feature_learn_cpu_us"],
                    "feature_params_cells": scores[kind]["feature_params_cells"]})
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
                      ticks, max_level, budget, widths, readout_samples,
                      readout_ridges=None):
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
                table_psi, psi_times = sf.successors(nexts, actions, phi, dim=width)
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
                        for ridge in ((None,) if readout_ridges is None
                                      else readout_ridges):
                            started = time.process_time()
                            if ridge is None:
                                w_hat = base.limited_readout(
                                    phi, readout_targets, obs_states)
                            else:
                                w_hat = ridge_readout(
                                    phi, readout_targets, obs_states, ridge)
                            readout_us = (gen_us
                                          + (time.process_time() - started) * 1e6)
                            reward_r2 = base._r2(phi, readout_targets, w_hat)[1]
                            started = time.process_time()
                            action_map = sf.gpi_policy(
                                nexts, table_psi, sf.BASES, w_hat)
                            solve_cpu = (time.process_time() - started) * 1e6
                            readout_supervision = arm in READOUT_ARMS
                            feature_supervision = table["feature_supervised"]
                            readout_exp = 0 if privileged else readout_n
                            experiences = (practice_pairs + (table["budget"] or 0)
                                           + readout_exp)
                            readout_knowledge = (
                                "full_state_reward_readout" if privileged
                                else f"observation_reward_readout_{readout_n}")
                            for rollout_seed in rollout_seeds:
                                started = time.process_time()
                                out = sf.rollout(
                                    env, task, cache, weights,
                                    action_map=action_map, seed=rollout_seed,
                                    ticks=ticks, max_level=max_level)
                                act_cpu = (time.process_time() - started) * 1e6
                                row = base._row(
                                    index, model_seed, rollout_seed, weight_name,
                                    arm, out,
                                    feature_budget=table["budget"],
                                    provided_features=False,
                                    supervision=(readout_supervision
                                                 or feature_supervision),
                                    supervision_states=readout_n,
                                    provided_knowledge=_knowledge(arm),
                                    feature_experiences=table["budget"] or 0,
                                    practice_experiences=practice_pairs,
                                    reward_readout_experiences=readout_exp,
                                    readout_states=readout_n,
                                    experiences=experiences,
                                    total_interactions=experiences,
                                    updates=states,
                                    shared_updates=(len(sf.BASES) * states * width),
                                    memory_cells=(len(sf.BASES) * states * width
                                                  + states + table["params"]
                                                  + (width if readout_n else 0)),
                                    feature_params_cells=table["params"],
                                    feature_learn_cpu_us=table["learn_us"],
                                    feature_prepare_cpu_us=table["prep_us"],
                                    readout_cpu_us=readout_us,
                                    solve_cpu_us=solve_cpu,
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
                                    "feature_probe_examples":
                                        table["probe_examples"],
                                    "feature_probe_unique_states":
                                        table["probe_unique"]})
                                if readout_ridges is not None:
                                    row["readout_ridge"] = ridge
                                rows.append(row)
    return rows


def summarize_rows(rows, model_seeds, rollout_seeds, metrics=METRICS, extra_keys=()):
    groups = {}
    for row in rows:
        key = (row["arm"], row["feature_width"], row["feature_budget"],
               row["readout_states"], row["readout_source"], row["weight"],
               *(row.get(name) for name in extra_keys))
        groups.setdefault(key, []).append(row)
    summary = []
    for key in sorted(groups, key=lambda item: (
            item[0], -1 if item[1] is None else item[1],
            -1 if item[2] is None else item[2], item[3], item[5],
            *( -1 if value is None else value for value in item[6:]))):
        arm, width, budget, readout_n, source, weight_name = key[:6]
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
        for name, value in zip(extra_keys, key[6:]):
            entry[name] = value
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
        entry = {"kind": kind, "states_seen": seen, "runs": len(data),
                 "unique_states": median(values), "unique_min": min(values),
                 "unique_max": max(values)}
        if all("unique_state_actions" in row for row in data):
            pairs = [row["unique_state_actions"] for row in data]
            entry.update({"unique_state_actions": median(pairs),
                          "unique_state_actions_min": min(pairs),
                          "unique_state_actions_max": max(pairs)})
        summary.append(entry)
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


def evaluate_diagnostics2(split, worlds=5, model_seeds=base.MODEL_SEEDS,
                          rollout_seeds=base.ROLLOUT_SEEDS,
                          practice_pairs=sf.PRACTICE, ticks=TICKS,
                          max_level=sf.PILOT_MAX_LEVEL,
                          feature_budget=FEATURE_BUDGET,
                          readout_samples=READOUT_SAMPLES,
                          readout_ridges=READOUT2_RIDGES,
                          readout_arms=READOUT2_ARMS,
                          readout_widths=(max(WIDTHS),),
                          coverage_budgets=(32, 128, 512),
                          interaction_eval=OBJECTIVE_EVAL,
                          control_arms=CONTROL2_ARMS):
    """Bounded readout-regularization, coverage and interaction diagnostics (val only)."""
    base._check(split)
    model_seeds, rollout_seeds = tuple(model_seeds), tuple(rollout_seeds)
    readout_samples = tuple(readout_samples)
    readout_ridges = tuple(readout_ridges)
    readout_arms = tuple(readout_arms)
    readout_widths = tuple(readout_widths)
    coverage_budgets = tuple(coverage_budgets)
    control_arms = tuple(control_arms)
    total = total_states(max_level)
    raw_dims = base.raw_dims(max_level)
    if (worlds < 1 or ticks < 1 or practice_pairs < 0 or max_level < 1
            or feature_budget < 1
            or not model_seeds or any(not isinstance(s, int) for s in model_seeds)
            or not rollout_seeds or any(not isinstance(s, int) for s in rollout_seeds)
            or not readout_samples
            or any(not isinstance(n, int) or not 1 <= n <= total
                   for n in readout_samples)
            or not readout_ridges
            or any(not isinstance(r, (int, float)) or r < 0
                   or r == float("inf") for r in readout_ridges)
            or not readout_arms
            or any(arm not in READOUT2_ARMS for arm in readout_arms)
            or not readout_widths
            or any(not isinstance(w, int) or not 1 <= w <= raw_dims
                   for w in readout_widths)
            or not coverage_budgets
            or any(not isinstance(b, int) or b < 1 for b in coverage_budgets)
            or not isinstance(interaction_eval, int) or interaction_eval < 1
            or any(arm not in CONTROL2_ARMS for arm in control_arms)):
        raise ValueError("invalid diagnostics2 settings")
    started = time.process_time()
    setups = base._setups(split, worlds, practice_pairs, max_level)
    coverage = coverage_rows(setups, split, model_seeds, max_level,
                             coverage_budgets, readout_samples, state_actions=True)
    interaction = interaction_rows(setups, split, model_seeds, max_level,
                                   feature_budget, interaction_eval)
    readout_rows = []
    for arm in readout_arms:
        readout_rows.extend(_feature_arm_rows(
            arm, setups, split, model_seeds, rollout_seeds, practice_pairs,
            ticks, max_level, feature_budget, readout_widths, readout_samples,
            readout_ridges))
    control_rows = []
    for arm in control_arms:
        control_rows.extend(_normalize_base_row(row) for row in base._arm_rows(
            arm, setups, split, model_seeds, rollout_seeds, practice_pairs, ticks,
            max_level, (feature_budget,)))
    return {
        "experiment": "diagnostics2", "split": split, "worlds": worlds,
        "model_seeds": list(model_seeds), "rollout_seeds": list(rollout_seeds),
        "practice": practice_pairs, "ticks": ticks, "max_level": max_level,
        "gamma": sf.GAMMA, "total_states": total,
        "total_state_actions": total * OPS, "feature_budget": feature_budget,
        "readout_arms": list(readout_arms), "readout_widths": list(readout_widths),
        "readout_samples": list(readout_samples),
        "readout_ridges": list(readout_ridges),
        "coverage_budgets": list(coverage_budgets),
        "interaction_eval": interaction_eval, "control_arms": list(control_arms),
        "replays": 0,
        "provided_knowledge": {
            arm: _knowledge(arm) for arm in readout_arms + control_arms},
        "weights": {name: list(weights) for name, weights in sf.WEIGHTS},
        "transfer_weights": list(sf.TRANSFER_WEIGHTS),
        "sanity_weights": list(sf.SANITY_WEIGHTS),
        "cpu_s": time.process_time() - started,
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "readout_rows": readout_rows,
        "readout_summary": summarize_rows(
            readout_rows, model_seeds, rollout_seeds,
            extra_keys=("readout_ridge",)),
        "control_rows": control_rows,
        "control_summary": summarize_rows(control_rows, model_seeds, rollout_seeds),
        "coverage": coverage,
        "coverage_summary": summarize_coverage(coverage),
        "interaction": interaction,
        "interaction_summary": summarize_objective(interaction, model_seeds)}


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


def render_report2(report):
    """Render diagnostics2 tables from one JSON report (markdown text)."""
    def fmt(value, digits=3):
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    weights = [name for name, _ in sf.WEIGHTS]
    seeds = report["model_seeds"]
    summary = report["readout_summary"]
    lines = [
        "## Readout regularization (median over model seeds)", "",
        "| arm | width | readout | ridge | weight | score | reward_r2 | "
        + " | ".join(f"seed {seed}" for seed in seeds) + " |",
        "|---|---|---|---|---|---|---|" + "---|" * len(seeds)]
    for entry in summary:
        seeds_r2 = " | ".join(
            fmt(entry["per_seed"].get(str(seed), {}).get("reward_r2"))
            for seed in seeds)
        lines.append(
            f"| {entry['arm']} | {fmt(entry['feature_width'])} | "
            f"{entry['readout_states']} | {fmt(entry.get('readout_ridge'))} | "
            f"{entry['weight']} | {fmt(entry['score'])} | "
            f"{fmt(entry['reward_r2'])} | {seeds_r2} |")
    lines += ["", "## Controls (median over model seeds)", "",
              "| arm | width | " + " | ".join(weights) + " | seeds mix |",
              "|---|---|" + "---|" * (len(weights) + 1)]
    control_groups = {}
    for entry in report["control_summary"]:
        control_groups.setdefault((entry["arm"], entry["feature_width"]), {})[
            entry["weight"]] = entry
    for (arm, width), entries in sorted(
            control_groups.items(),
            key=lambda item: (item[0][0],
                              -1 if item[0][1] is None else item[0][1])):
        mix_entry = entries.get("mix")
        seed_scores = " / ".join(
            fmt(mix_entry["per_seed"].get(str(seed), {}).get("score"))
            for seed in seeds) if mix_entry else "-"
        lines.append(
            f"| {arm} | {fmt(width)} | "
            + " | ".join(fmt(entries[weight]["score"]) if weight in entries
                         else "-" for weight in weights)
            + f" | {seed_scores} |")
    lines += ["", "## State coverage", "",
              "| kind | states_seen | runs | unique states | min | max | "
              "unique state-actions | min | max |", "|---|---|---|---|---|---|---|---|---|"]
    for entry in report["coverage_summary"]:
        lines.append(
            f"| {entry['kind']} | {entry['states_seen']} | {entry['runs']} | "
            f"{fmt(entry['unique_states'], 1)} | {entry['unique_min']} | "
            f"{entry['unique_max']} | "
            f"{fmt(entry.get('unique_state_actions'), 1)} | "
            f"{fmt(entry.get('unique_state_actions_min'), 0)} | "
            f"{fmt(entry.get('unique_state_actions_max'), 0)} |")
    lines += ["", "## Interaction next-state prediction", "",
              "| kind | budget | train R2 | eval R2 | seeds eval |",
              "|---|---|---|---|---|"]
    for entry in report["interaction_summary"]:
        seed_evals = " / ".join(
            fmt(entry["per_seed"].get(str(seed), {}).get("eval_next_r2"))
            for seed in seeds)
        lines.append(
            f"| {entry['kind']} | {entry['feature_budget']} | "
            f"{fmt(entry['train_next_r2'])} | {fmt(entry['eval_next_r2'])} | "
            f"{seed_evals} |")
    lines += ["", "## Costs (mix; median over seeds; CPU us not citable)", "",
              "| arm | width | readout | ridge | practice | feature | readout_exp | "
              "total_exp | replays | updates | shared_updates | memory_cells | params | "
              "learn_cpu | readout_cpu | solve_cpu | shared_cpu | act_cpu |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for entry in summary:
        if entry["weight"] != "mix":
            continue
        lines.append(
            f"| {entry['arm']} | {fmt(entry['feature_width'])} | "
            f"{entry['readout_states']} | {fmt(entry.get('readout_ridge'))} | "
            f"{fmt(entry['practice_experiences'], 0)} | "
            f"{fmt(entry['feature_experiences'], 0)} | "
            f"{fmt(entry['reward_readout_experiences'], 0)} | "
            f"{fmt(entry['experiences'], 0)} | {fmt(entry['replays'], 0)} | "
            f"{fmt(entry['updates'], 0)} | {fmt(entry['shared_updates'], 0)} | "
            f"{fmt(entry['memory_cells'], 0)} | "
            f"{fmt(entry['feature_params_cells'], 0)} | "
            f"{fmt(entry['feature_learn_cpu_us'], 0)} | "
            f"{fmt(entry['readout_cpu_us'], 0)} | {fmt(entry['solve_cpu_us'], 0)} | "
            f"{fmt(entry['shared_cpu_us'], 0)} | {fmt(entry['act_cpu_us'], 0)} |")
    lines += ["", f"cpu_s={fmt(report['cpu_s'], 1)} "
              f"peak_rss_kib={report['peak_rss_kib']} "
              f"total_states={report['total_states']} "
              f"total_state_actions={report['total_state_actions']} replays=0", ""]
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
    parser.add_argument("--readout-ridges", default="0,0.001,0.01,0.1,1")
    parser.add_argument("--coverage-budgets", default="32,128,512")
    parser.add_argument("--control-arms", default=None)
    parser.add_argument("--experiment", choices=("diagnostics", "diagnostics2"),
                        default="diagnostics")
    parser.add_argument("--arms", default=None)
    parser.add_argument("--render-json", default=None)
    parser.add_argument("--out", default=None)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    if args.render_json:
        report = json.loads(Path(args.render_json).read_text(encoding="utf-8"))
        renderer = (render_report2 if report.get("experiment") == "diagnostics2"
                    else render_report)
        print(renderer(report), end="")
        return 0
    if not args.out:
        parser.error("--out is required unless --render-json is used")
    try:
        ints = lambda text: [int(part) for part in text.split(",") if part.strip()]
        floats = lambda text: [float(part) for part in text.split(",")
                               if part.strip()]
        arms = (DIAG_ARMS if args.arms is None
                else tuple(part.strip() for part in args.arms.split(",")
                           if part.strip()))
        if args.experiment == "diagnostics2":
            readout_arms = (READOUT2_ARMS if args.arms is None
                            else tuple(part.strip() for part in args.arms.split(",")
                                       if part.strip()))
            control_arms = (CONTROL2_ARMS if args.control_arms is None
                            else tuple(part.strip()
                                       for part in args.control_arms.split(",")
                                       if part.strip()))
            report = evaluate_diagnostics2(
                args.split, args.worlds, ints(args.model_seeds),
                ints(args.rollout_seeds), args.practice, args.ticks,
                args.max_level, args.feature_budget, ints(args.readout_states),
                floats(args.readout_ridges), readout_arms,
                (max(ints(args.widths)),), ints(args.coverage_budgets),
                OBJECTIVE_EVAL, control_arms)
        else:
            report = evaluate_diagnostics(
                args.split, args.worlds, ints(args.model_seeds),
                ints(args.rollout_seeds), args.practice, args.ticks,
                args.max_level, args.feature_budget, ints(args.widths),
                ints(args.readout_states), arms)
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
