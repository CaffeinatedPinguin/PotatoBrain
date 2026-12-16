"""Learned-feature successor-feature pilot on the N1 needs world (val only, not citable).

The SF pilot in ``lab.skill_sf`` was given three hand-made level features (both alive,
need 0 alive, need 1 alive).  Here the same N1 needs task keeps the same SF base policies,
weights and marked true-rule oracle, but the feature vector is either provided (marked
feature ceiling), a seeded random projection of the raw observation, or learned from a
reward-free stream of observed one-step consequences by a small linear predictive
autoencoder (whitened PCA of next raw observation from current raw observation).  Controls
are the current ``skill_needs`` plan/fixed strategies, tabular Q-learning from scratch
(``table_value``) and the marked privileged true-rule oracle.  Raw observations are the
8 item bits plus one-hot (need 0 level, need 1 level); no level indicator is given to the
learned arm.  ``test`` is refused.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import random
import resource
import sys
import time
from pathlib import Path
from statistics import median

from lab.env import SPLITS, derive_seed
from lab.skill import BITS, OPS, world
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import MAX_LEVEL, TICKS, needs_task
from lab.skill_tasks import practice
from lab import skill_sf as sf

FEATURE_DIM = sf.FEATURES
FEATURE_BUDGETS = (32, 128, 512)
MODEL_SEEDS = (0, 1, 2)
ROLLOUT_SEEDS = (0, 1, 2)
ARMS = ("provided", "random_features", "learned_features", "table_value",
        "needs_plan", "needs_fixed", "oracle")
FEATURE_ARMS = ("provided", "random_features", "learned_features")
METRICS = ("score", "alive", "experiences", "total_interactions", "practice_experiences",
           "feature_experiences", "replays", "updates", "shared_updates", "memory_cells",
           "feature_params_cells", "feature_learn_cpu_us", "feature_prepare_cpu_us",
           "readout_cpu_us", "solve_cpu_us", "shared_cpu_us", "act_cpu_us",
           "supervision_states", "reward_r2", "feature_r2_both", "feature_r2_need0",
           "feature_r2_need1")
# Representation experiment (p125b): learn features reward-free, then fit the new goal
# reward from a small number of own reward observations (not the full state space).
REP_LEARNERS = ("linear_features", "nonlinear_features", "sr_features")
REP_LIMITED = ("random_features",) + REP_LEARNERS
REP_FEATURE_ARMS = ("provided", "no_features") + REP_LIMITED
REP_ARMS = REP_FEATURE_ARMS + ("table_value", "needs_plan", "needs_fixed", "oracle")
REP_METRICS = METRICS + ("reward_readout_experiences", "readout_states")
READOUT_STATES = 64
SR_HORIZON = 8
MLP_HIDDEN, MLP_EPOCHS, MLP_LR = 6, 50, 0.2


def _knowledge(arm):
    if arm == "provided":
        return "features+weights"
    if arm in ("random_features", "learned_features"):
        return "full_state_reward_readout"
    if arm == "oracle":
        return "true_rules"
    return "task_weights"


def _check(split: str, index: int = 0) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; only val is screened")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def _code(item) -> int:
    return sum(bit << position for position, bit in enumerate(item))


def raw_dims(max_level: int) -> int:
    return BITS + (max_level + 1) ** 2


def raw_observation(state: int, max_level: int) -> list[float]:
    """Generic raw observation: item bits + one-hot joint (need 0 level, need 1 level)."""
    count = max_level + 1
    level2 = count * count
    code, rem = divmod(state, level2)
    l0, l1 = divmod(rem, count)
    vec = [float((code >> bit) & 1) for bit in range(BITS)] + [0.0] * level2
    vec[BITS + l0 * count + l1] = 1.0
    return vec


def _sym_eigen(matrix):
    """Cyclic Jacobi eigendecomposition of a small symmetric matrix, descending."""
    a = [list(row) for row in matrix]
    n, v = len(a), [[float(i == j) for j in range(len(a))] for i in range(len(a))]
    for _ in range(80):
        off = sum(a[i][j] ** 2 for i in range(n) for j in range(i + 1, n))
        diag = sum(a[i][i] ** 2 for i in range(n))
        if off <= 1e-18 * max(diag, 1.0):
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) < 1e-15:
                    continue
                theta = 0.5 * math.atan2(2.0 * apq, a[q][q] - a[p][p])
                c, s = math.cos(theta), math.sin(theta)
                for k in range(n):
                    if k != p and k != q:
                        akp, akq = a[k][p], a[k][q]
                        a[k][p] = a[p][k] = c * akp - s * akq
                        a[k][q] = a[q][k] = s * akp + c * akq
                app, aqq = a[p][p], a[q][q]
                a[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq
                a[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq
                a[p][q] = a[q][p] = 0.0
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    return sorted(((a[i][i], [v[k][i] for k in range(n)]) for i in range(n)),
                  key=lambda pair: -pair[0])


def _matmul(left, right):
    return [[sum(row[k] * right[k][j] for k in range(len(right)))
             for j in range(len(right[0]))] for row in left]


def _transpose(matrix):
    return [list(row) for row in zip(*matrix)]


def learn_predictive_features(pairs, dim=FEATURE_DIM, ridge=1e-6):
    """Centered linear autoencoder of consequences: x' - mean' ~ D W^T (x - mean).

    Closed-form solution: whiten centered current observations with the covariance
    Sigma = E[(x-mx)(x-mx)^T], take the top-dim eigenvectors of
    Sigma^{-1/2} C^T C Sigma^{-1/2}, C = E[(x'-mx')(x-mx)^T].  Returns (W, mean_x).
    """
    if not pairs:
        raise ValueError("need at least one observed transition")
    m, n = len(pairs[0][0]), len(pairs)
    y_dim = len(pairs[0][1])
    xs, ys = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
    mx = [sum(x[i] for x in xs) / n for i in range(m)]
    my = [sum(y[i] for y in ys) / n for i in range(y_dim)]
    xc = [[x[i] - mx[i] for i in range(m)] for x in xs]
    yc = [[y[i] - my[i] for i in range(y_dim)] for y in ys]
    sigma = [[sum(x[i] * x[j] for x in xc) / n for j in range(m)] for i in range(m)]
    c = [[sum(y[i] * x[j] for y, x in zip(yc, xc)) / n for j in range(m)]
         for i in range(y_dim)]
    for i in range(m):
        sigma[i][i] += ridge
    inv = [[0.0] * m for _ in range(m)]
    for value, vector in _sym_eigen(sigma):
        scale = 1.0 / math.sqrt(max(value, 1e-12))
        for i in range(m):
            for j in range(m):
                inv[i][j] += scale * vector[i] * vector[j]
    ctc = _matmul(_transpose(c), c)
    a = _matmul(_matmul(inv, ctc), inv)
    basis = [vector for _, vector in _sym_eigen(a)[:dim]]
    W = [[sum(inv[i][r] * basis[d][r] for r in range(m)) for d in range(dim)]
         for i in range(m)]
    return W, mx


def project(W, x):
    return [sum(x[i] * W[i][k] for i in range(len(x))) for k in range(len(W[0]))]


def encode(W, x, mean=None):
    centered = x if mean is None else [value - shift for value, shift in zip(x, mean)]
    return project(W, centered)


def features_from_encoder(W, max_level, mean=None):
    count, level2 = max_level + 1, (max_level + 1) ** 2
    return [tuple(encode(W, raw_observation(state, max_level), mean))
            for state in range((1 << BITS) * level2)]


def random_encoder(max_level, seed, dim=FEATURE_DIM):
    rng, m = random.Random(seed), raw_dims(max_level)
    scale = 1.0 / math.sqrt(m)
    return [[rng.gauss(0.0, 1.0) * scale for _ in range(dim)] for _ in range(m)]


def observe_transitions(env, task, max_level, count, seed):
    """Reward-free stream of observed (state, operation, next_state) transitions."""
    count_lv = max_level + 1
    level2 = count_lv * count_lv
    rng = random.Random(seed)
    item, l0, l1 = task.start, max_level, max_level
    rows = []
    for _ in range(count):
        code = _code(item)
        state = code * level2 + l0 * count_lv + l1
        d0, d1 = max(l0 - 1, 0), max(l1 - 1, 0)
        op = rng.randrange(OPS)
        new_item = env.apply(item, op)
        ncode = _code(new_item)
        n0 = max_level if (((code >> task.bits[0]) & 1) == 0
                           and ((ncode >> task.bits[0]) & 1)) else d0
        n1 = max_level if (((code >> task.bits[1]) & 1) == 0
                           and ((ncode >> task.bits[1]) & 1)) else d1
        rows.append((state, op, ncode * level2 + n0 * count_lv + n1))
        item, l0, l1 = new_item, n0, n1
    return rows


def observe_stream(env, task, max_level, count, seed):
    """Reward-free stream of observed state transitions under seeded uniform operations."""
    return [(left, right)
            for left, _, right in observe_transitions(env, task, max_level, count, seed)]


def _raw_pairs(pairs, max_level):
    cache = {}
    out = []
    for left, right in pairs:
        for state in (left, right):
            if state not in cache:
                cache[state] = raw_observation(state, max_level)
        out.append((cache[left], cache[right]))
    return out


def learn_nonlinear_features(pairs, dim=FEATURE_DIM, hidden=MLP_HIDDEN,
                             epochs=MLP_EPOCHS, lr=MLP_LR, seed=0):
    """Small tanh-hidden predictive autoencoder: x -> h -> z (dim) -> next y'."""
    if not pairs:
        raise ValueError("need at least one observed transition")
    m, n = len(pairs[0][0]), len(pairs)
    mean_x = [sum(pair[0][i] for pair in pairs) / n for i in range(m)]
    mean_y = [sum(pair[1][i] for pair in pairs) / n for i in range(m)]
    xs = [[pair[0][i] - mean_x[i] for i in range(m)] for pair in pairs]
    ys = [[pair[1][i] - mean_y[i] for i in range(m)] for pair in pairs]
    rng = random.Random(seed)

    def matrix(rows, cols, scale):
        return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]

    W1 = matrix(hidden, m, 1.0 / math.sqrt(m))
    b1 = [0.0] * hidden
    W2 = matrix(dim, hidden, 1.0 / math.sqrt(hidden))
    b2 = [0.0] * dim
    W3 = matrix(m, dim, 1.0 / math.sqrt(dim))
    b3 = [0.0] * m
    for _ in range(epochs):
        gW1 = [[0.0] * m for _ in range(hidden)]
        gb1 = [0.0] * hidden
        gW2 = [[0.0] * hidden for _ in range(dim)]
        gb2 = [0.0] * dim
        gW3 = [[0.0] * dim for _ in range(m)]
        gb3 = [0.0] * m
        for x, y in zip(xs, ys):
            h = [math.tanh(sum(W1[j][i] * x[i] for i in range(m)) + b1[j])
                 for j in range(hidden)]
            z = [sum(W2[k][j] * h[j] for j in range(hidden)) + b2[k]
                 for k in range(dim)]
            err = [(sum(W3[i][k] * z[k] for k in range(dim)) + b3[i] - y[i]) / n
                   for i in range(m)]
            for i in range(m):
                gb3[i] += err[i]
                for k in range(dim):
                    gW3[i][k] += err[i] * z[k]
            dz = [sum(W3[i][k] * err[i] for i in range(m)) for k in range(dim)]
            for k in range(dim):
                gb2[k] += dz[k]
                for j in range(hidden):
                    gW2[k][j] += dz[k] * h[j]
            dh = [sum(W2[k][j] * dz[k] for k in range(dim)) * (1.0 - h[j] * h[j])
                  for j in range(hidden)]
            for j in range(hidden):
                gb1[j] += dh[j]
                for i in range(m):
                    gW1[j][i] += dh[j] * x[i]
        clip = lambda value: max(-1.0, min(1.0, value))
        for rows, grads in ((W1, gW1), (W2, gW2), (W3, gW3)):
            for row, grad in zip(rows, grads):
                for i in range(len(row)):
                    row[i] -= lr * clip(grad[i])
        for vec, grad in ((b1, gb1), (b2, gb2), (b3, gb3)):
            for i in range(len(vec)):
                vec[i] -= lr * clip(grad[i])
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3,
            "mean": mean_x, "dim": dim}


def encode_nonlinear(model, x):
    xc = [x[i] - model["mean"][i] for i in range(len(x))]
    h = [math.tanh(sum(row[i] * xc[i] for i in range(len(xc))) + b)
         for row, b in zip(model["W1"], model["b1"])]
    return [sum(row[j] * h[j] for j in range(len(h))) + b
            for row, b in zip(model["W2"], model["b2"])]


def nonlinear_features_from_model(model, max_level):
    count = (max_level + 1) ** 2
    return [tuple(encode_nonlinear(model, raw_observation(state, max_level)))
            for state in range((1 << BITS) * count)]


def nonlinear_params(model):
    return (sum(len(row) for row in model["W1"]) + len(model["b1"])
            + sum(len(row) for row in model["W2"]) + len(model["b2"])
            + sum(len(row) for row in model["W3"]) + len(model["b3"])
            + len(model["mean"]))


def sr_target_pairs(pairs, max_level, horizon=SR_HORIZON, gamma=sf.GAMMA):
    """Raw observation pairs with discounted multi-step consequence targets."""
    if not pairs:
        raise ValueError("need at least one observed transition")
    states = [pairs[0][0]] + [right for _, right in pairs]
    raws = [raw_observation(state, max_level) for state in states]
    m, out = len(raws[0]), []
    for t in range(len(states) - 1):
        target, factor = [0.0] * m, 1.0
        for k in range(1, min(horizon, len(states) - 1 - t) + 1):
            row = raws[t + k]
            for d in range(m):
                target[d] += factor * row[d]
            factor *= gamma
        out.append((raws[t], target))
    return out


def least_squares(features, target):
    """Least-squares readout with intercept: returns (slope weights, centered R^2).

    The intercept is omitted from the GPI weight vector because a state-independent
    constant reward has the same value for every policy/action choice; the R^2 metric
    is centered (incremented) and includes that intercept.
    """
    n, d = len(features), len(features[0])
    mean_f = [sum(row[i] for row in features) / n for i in range(d)]
    mean_t = sum(target) / n
    centered = [[row[i] - mean_f[i] for i in range(d)] for row in features]
    target_c = [value - mean_t for value in target]
    gram = [[sum(row[i] * row[j] for row in centered) for j in range(d)] for i in range(d)]
    rhs = [sum(row[i] * value for row, value in zip(centered, target_c)) for i in range(d)]
    trace = sum(gram[i][i] for i in range(d))
    for i in range(d):
        gram[i][i] += 1e-12 * max(trace, 1.0)
    aug = [gram[i][:] + [rhs[i]] for i in range(d)]
    for col in range(d):
        pivot = max(range(col, d), key=lambda row: abs(aug[row][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        if abs(aug[col][col]) < 1e-14:
            continue
        for row in range(col + 1, d):
            factor = aug[row][col] / aug[col][col]
            for k in range(col, d + 1):
                aug[row][k] -= factor * aug[col][k]
    weights = [0.0] * d
    for row in range(d - 1, -1, -1):
        if abs(aug[row][row]) >= 1e-14:
            weights[row] = (aug[row][d] - sum(aug[row][k] * weights[k]
                                              for k in range(row + 1, d))) / aug[row][row]
    intercept = mean_t - sum(mean_f[i] * weights[i] for i in range(d))
    pred = [intercept + sum(row[i] * weights[i] for i in range(d)) for row in features]
    sst = sum((value - mean_t) ** 2 for value in target)
    sse = sum((value - other) ** 2 for value, other in zip(target, pred))
    return weights, (1.0 - sse / sst if sst > 0 else 0.0)


def _r2(features, target, known_weights=None):
    if known_weights is None:
        return least_squares(features, target)
    mean_f = [sum(row[i] for row in features) / len(features)
              for i in range(len(known_weights))]
    mean_t = sum(target) / len(target)
    intercept = mean_t - sum(mean_f[i] * known_weights[i]
                             for i in range(len(known_weights)))
    pred = [intercept + sum(row[i] * known_weights[i] for i in range(len(known_weights)))
            for row in features]
    sst = sum((value - mean_t) ** 2 for value in target)
    sse = sum((value - other) ** 2 for value, other in zip(target, pred))
    return list(known_weights), (1.0 - sse / sst if sst > 0 else 0.0)


def _setups(split, worlds, practice_pairs, max_level):
    setups = []
    for index in range(worlds):
        env, task = world(split, index), needs_task(split, index)
        model = FeatureModelAgent(0)
        for item, op in practice(split, index, practice_pairs):
            model.observe(item, op, env.apply(item, op))
        model.prepare()
        item_next, cache = sf.model_transitions(model.predict, task)
        nexts, provided = sf.state_tables(item_next, task, max_level)
        actions = sf.base_actions(nexts, cache, max_level)
        true_next, true_cache = sf.model_transitions(env.apply, task)
        true_nexts, true_features = sf.state_tables(true_next, task, max_level)
        targets = {name: [sum(row[d] * weights[d] for d in range(FEATURE_DIM))
                          for row in true_features] for name, weights in sf.WEIGHTS}
        setups.append((index, env, task, cache, nexts, provided, actions, true_cache,
                       true_nexts, true_features, len(nexts), targets))
    return setups


def _row(index, model_seed, rollout_seed, weight_name, arm, out, **values):
    row = {"world": index, "model_seed": model_seed, "rollout_seed": rollout_seed,
           "weight": weight_name, "arm": arm, "feature_budget": None, "privileged": False,
           "provided_features": False, "provided_knowledge": _knowledge(arm),
           "supervision": arm in ("random_features", "learned_features"),
           "supervision_states": 0, "replays": 0, "practice_experiences": 0,
           "feature_experiences": 0, "experiences": 0, "total_interactions": 0,
           "updates": 0, "shared_updates": 0, "memory_cells": 0,
           "feature_params_cells": 0, "feature_learn_cpu_us": 0.0,
           "feature_prepare_cpu_us": 0.0, "readout_cpu_us": 0.0, "solve_cpu_us": 0.0,
           "shared_cpu_us": 0.0, "act_cpu_us": 0.0, "reward_r2": None, "feature_r2": None,
           "feature_r2_both": None, "feature_r2_need0": None, "feature_r2_need1": None}
    row.update(out)
    row.update(values)
    if row["supervision"]:
        row["supervision_states"] = values.get("supervision_states", 0)
    return row


def _feature_tables(arm, index, env, task, provided, max_level, model_seed,
                    feature_budgets, split):
    if arm == "provided":
        return [(None, provided, 0.0, 0.0, 0)]
    if arm == "random_features":
        began = time.process_time()
        W = random_encoder(max_level, derive_seed("sf-features-random", split, index,
                                                  model_seed))
        phi = features_from_encoder(W, max_level)
        return [(None, phi, 0.0, (time.process_time() - began) * 1e6,
                 len(W) * FEATURE_DIM)]
    stream = observe_stream(env, task, max_level, max(feature_budgets),
                            derive_seed("sf-features-stream", split, index, model_seed))
    tables = []
    for budget in feature_budgets:
        began = time.process_time()
        W, mean = learn_predictive_features(_raw_pairs(stream[:budget], max_level))
        learned = (time.process_time() - began) * 1e6
        began = time.process_time()
        phi = features_from_encoder(W, max_level, mean)
        tables.append((budget, phi, learned, (time.process_time() - began) * 1e6,
                       len(W) * FEATURE_DIM + len(mean)))
    return tables


def _arm_rows(arm, setups, split, model_seeds, rollout_seeds, practice_pairs, ticks,
              max_level, feature_budgets):
    rows = []
    for (index, env, task, cache, nexts, provided, actions, true_cache, true_nexts,
         true_features, states, targets) in setups:
        for model_seed in model_seeds:
            if arm in FEATURE_ARMS:
                tables = _feature_tables(arm, index, env, task, provided, max_level,
                                         model_seed, feature_budgets, split)
                for budget, phi, learn_us, prep_us, params in tables:
                    feature_r2 = [_r2(phi, [row[d] for row in provided])[1]
                                  for d in range(FEATURE_DIM)]
                    table, psi_times = sf.successors(nexts, actions, phi)
                    shared_cpu = sum(psi_times.values()) * 1e6
                    for weight_name, weights in sf.WEIGHTS:
                        began = time.process_time()
                        w_hat, reward_r2 = _r2(
                            phi, targets[weight_name], weights if arm == "provided"
                            else None)
                        readout_cpu = (time.process_time() - began) * 1e6
                        began = time.process_time()
                        action_map = sf.gpi_policy(nexts, table, sf.BASES, w_hat)
                        solve_cpu = (time.process_time() - began) * 1e6
                        for rollout_seed in rollout_seeds:
                            began = time.process_time()
                            out = sf.rollout(env, task, cache, weights,
                                             action_map=action_map, seed=rollout_seed,
                                             ticks=ticks, max_level=max_level)
                            exp = practice_pairs + (budget or 0)
                            rows.append(_row(
                                index, model_seed, rollout_seed, weight_name, arm, out,
                                feature_budget=budget,
                                provided_features=arm == "provided",
                                supervision_states=states if arm != "provided" else 0,
                                experiences=exp, total_interactions=exp,
                                practice_experiences=practice_pairs,
                                feature_experiences=budget or 0, updates=states,
                                shared_updates=len(sf.BASES) * states * FEATURE_DIM,
                                memory_cells=len(sf.BASES) * states * FEATURE_DIM
                                + states + params,
                                feature_params_cells=params, feature_learn_cpu_us=learn_us,
                                feature_prepare_cpu_us=prep_us,
                                readout_cpu_us=readout_cpu, solve_cpu_us=solve_cpu,
                                shared_cpu_us=shared_cpu,
                                act_cpu_us=(time.process_time() - began) * 1e6,
                                reward_r2=reward_r2, feature_r2=feature_r2,
                                feature_r2_both=feature_r2[0],
                                feature_r2_need0=feature_r2[1],
                                feature_r2_need1=feature_r2[2]))
            elif arm in ("needs_plan", "needs_fixed"):
                strategy = "plan" if arm == "needs_plan" else "fixed"
                for weight_name, weights in sf.WEIGHTS:
                    for rollout_seed in rollout_seeds:
                        began = time.process_time()
                        out = sf.rollout(env, task, cache, weights, strategy=strategy,
                                         seed=rollout_seed, ticks=ticks, max_level=max_level)
                        rows.append(_row(
                            index, model_seed, rollout_seed, weight_name, arm, out,
                            experiences=practice_pairs, total_interactions=practice_pairs,
                            practice_experiences=practice_pairs,
                            act_cpu_us=(time.process_time() - began) * 1e6))
            elif arm == "table_value":
                for weight_index, (weight_name, weights) in enumerate(sf.WEIGHTS):
                    training_seed = index * 1009 + weight_index * 17 + model_seed * 101
                    began = time.process_time()
                    policy, updates = sf.q_learning(env, task, cache, weights,
                                                    training_seed, ticks, max_level)
                    solve_cpu = (time.process_time() - began) * 1e6
                    td_exp = sf.TD_EPISODES * ticks
                    for rollout_seed in rollout_seeds:
                        began = time.process_time()
                        out = sf.rollout(env, task, cache, weights, action_map=policy,
                                         seed=rollout_seed, ticks=ticks, max_level=max_level)
                        rows.append(_row(
                            index, model_seed, rollout_seed, weight_name, arm, out,
                            experiences=practice_pairs + td_exp,
                            total_interactions=practice_pairs + td_exp,
                            practice_experiences=practice_pairs, updates=updates,
                            memory_cells=2 * states, solve_cpu_us=solve_cpu,
                            act_cpu_us=(time.process_time() - began) * 1e6))
            else:  # oracle
                for weight_name, weights in sf.WEIGHTS:
                    began = time.process_time()
                    layers = sf.value_layers(true_nexts, true_features, weights, ticks)
                    solve_cpu = (time.process_time() - began) * 1e6
                    for rollout_seed in rollout_seeds:
                        began = time.process_time()
                        out = sf.rollout(env, task, true_cache, weights, layers=layers,
                                         seed=rollout_seed, ticks=ticks, max_level=max_level)
                        rows.append(_row(
                            index, model_seed, rollout_seed, weight_name, arm, out,
                            privileged=True, updates=ticks * states,
                            memory_cells=ticks * states, solve_cpu_us=solve_cpu,
                            act_cpu_us=(time.process_time() - began) * 1e6))
    return rows


def _worker(conn, job):
    try:
        rows = _arm_rows(*job)
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        conn.send(("ok", rows, rss))
    except BaseException as error:  # propagate a child failure to the caller
        conn.send(("error", repr(error), 0))
    finally:
        conn.close()


def evaluate(split: str, worlds: int = 5, model_seeds=MODEL_SEEDS,
             rollout_seeds=ROLLOUT_SEEDS, practice_pairs: int = sf.PRACTICE,
             ticks: int = TICKS, max_level: int = sf.PILOT_MAX_LEVEL,
             feature_budgets=FEATURE_BUDGETS, arms=ARMS):
    """Run one small val pilot; ``test`` is refused before any output is written."""
    _check(split)
    model_seeds, rollout_seeds = tuple(model_seeds), tuple(rollout_seeds)
    feature_budgets = tuple(sorted(set(feature_budgets)))
    arms = tuple(arms)
    if (worlds < 1 or ticks < 1 or practice_pairs < 0 or max_level < 1
            or not model_seeds or any(not isinstance(s, int) for s in model_seeds)
            or not rollout_seeds or any(not isinstance(s, int) for s in rollout_seeds)
            or not feature_budgets
            or any(not isinstance(b, int) or b < 1 for b in feature_budgets)
            or not arms or any(arm not in ARMS for arm in arms)):
        raise ValueError("invalid worlds, ticks, practice, level, seeds, budgets or arms")
    started = time.process_time()
    setups = _setups(split, worlds, practice_pairs, max_level)
    rows, arm_rss = [], {}
    context = multiprocessing.get_context("fork") if hasattr(os, "fork") else None
    for arm in arms:
        job = (arm, setups, split, model_seeds, rollout_seeds, practice_pairs, ticks,
               max_level, feature_budgets)
        if context is None:
            rows.extend(_arm_rows(*job))
            arm_rss[arm] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            continue
        parent, child = context.Pipe(duplex=False)
        process = context.Process(target=_worker, args=(child, job))
        process.start()
        child.close()
        status, payload, rss = parent.recv()
        parent.close()
        process.join()
        if status != "ok":
            raise RuntimeError(f"arm {arm} failed in child process: {payload}")
        rows.extend(payload)
        arm_rss[arm] = rss
    report = {"split": split, "worlds": worlds, "model_seeds": list(model_seeds),
              "rollout_seeds": list(rollout_seeds), "practice": practice_pairs,
              "ticks": ticks, "max_level": max_level, "gamma": sf.GAMMA,
              "feature_dim": FEATURE_DIM, "feature_budgets": list(feature_budgets),
              "arms": list(arms), "replays": 0,
              "provided_knowledge": {arm: _knowledge(arm) for arm in arms},
              "supervision": {arm: arm in ("random_features", "learned_features")
                              for arm in arms},
              "weights": {name: list(weights) for name, weights in sf.WEIGHTS},
              "transfer_weights": list(sf.TRANSFER_WEIGHTS),
              "sanity_weights": list(sf.SANITY_WEIGHTS),
              "cpu_s": time.process_time() - started,
              "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
              "arm_peak_rss_kib": arm_rss, "rows": rows}
    report["summary"] = summarize(rows, arms, feature_budgets, model_seeds, rollout_seeds)
    report["calibration"] = calibrate(report["summary"], arms, feature_budgets)
    return report


def summarize(rows, arms, feature_budgets, model_seeds, rollout_seeds=ROLLOUT_SEEDS,
              metrics=METRICS, budget_arms=("learned_features",)):
    """Per model-seed mean over worlds, median over rollout seeds, then median over seeds."""
    groups = {}
    for row in rows:
        groups.setdefault((row["arm"], row["feature_budget"], row["weight"]), []).append(row)
    summary, averaged = [], ("score", "alive", "reward_r2", "feature_r2_both",
                             "feature_r2_need0", "feature_r2_need1")
    order = {arm: position for position, arm in enumerate(
        ARMS + tuple(name for name in REP_ARMS if name not in ARMS))}
    for arm in sorted(arms, key=lambda name: order.get(name, 99)):
        for budget in (feature_budgets if arm in budget_arms else (None,)):
            for weight_name, _ in sf.WEIGHTS:
                data = groups.get((arm, budget, weight_name), [])
                if not data:
                    continue
                per_seed = {}
                for seed in model_seeds:
                    by_rollout = []
                    for rollout_seed in rollout_seeds:
                        runs = [row for row in data if row["model_seed"] == seed
                                and row["rollout_seed"] == rollout_seed]
                        if runs:
                            by_rollout.append({
                                key: (sum(row[key] for row in runs) / len(runs)
                                      if all(row.get(key) is not None for row in runs)
                                      else None) for key in metrics})
                    if by_rollout:
                        per_seed[str(seed)] = {}
                        for key in metrics:
                            values = [item[key] for item in by_rollout
                                      if item.get(key) is not None]
                            if values:
                                per_seed[str(seed)][key] = (
                                    median(values) if key in averaged
                                    else sum(values) / len(values))
                            else:
                                per_seed[str(seed)][key] = None
                entry = {"arm": arm, "feature_budget": budget, "weight": weight_name,
                         "runs": len(data), "privileged": arm == "oracle",
                         "provided_features": arm == "provided",
                         "provided_knowledge": data[0].get("provided_knowledge",
                                                           _knowledge(arm)),
                         "supervision": data[0].get("supervision",
                                                    arm in REP_LIMITED),
                         "per_seed": per_seed}
                for key in metrics:
                    values = [seed_row[key] for seed_row in per_seed.values()
                              if seed_row.get(key) is not None]
                    entry[key] = median(values) if values else None
                scores = [seed_row["score"] for seed_row in per_seed.values()
                          if seed_row.get("score") is not None]
                entry["score_min"] = min(scores) if scores else None
                entry["score_max"] = max(scores) if scores else None
                summary.append(entry)
    return summary


def calibrate(summary, arms, feature_budgets):
    """Gaps and the registered 0.2 inconclusive rule per weight."""
    cells = {(entry["arm"], entry["feature_budget"], entry["weight"]): entry["score"]
             for entry in summary}
    final_budget = max(feature_budgets) if feature_budgets else None
    calibration = {}
    for weight_name, _ in sf.WEIGHTS:
        entry = {}
        for arm in arms:
            if arm == "learned_features":
                entry["learned_by_budget"] = {
                    str(budget): cells.get((arm, budget, weight_name))
                    for budget in feature_budgets}
                if final_budget is not None:
                    entry["learned_final"] = cells.get((arm, final_budget, weight_name))
            else:
                entry[arm] = cells.get((arm, None, weight_name))
        oracle_score = entry.get("oracle")
        entry["oracle_below_one"] = oracle_score is not None and oracle_score < 1.0
        for left, right in (("provided", "learned_final"),
                            ("learned_final", "random_features"),
                            ("learned_final", "needs_plan"),
                            ("learned_final", "table_value"),
                            ("provided", "needs_plan")):
            lval, rval = entry.get(left), entry.get(right)
            if lval is not None and rval is not None:
                gap = lval - rval
                entry[f"{left}_minus_{right}"] = gap
                entry[f"inconclusive_{left}_vs_{right}"] = abs(gap) < 0.2
        calibration[weight_name] = entry
    return calibration


def limited_readout(phi, targets, states):
    """Least-squares readout fit using only the observed reward states."""
    w_hat, _ = least_squares([phi[s] for s in states],
                             [targets[s] for s in states])
    return w_hat


def _rep_knowledge(arm, readout_n):
    if arm == "provided":
        return "features+weights"
    if arm == "oracle":
        return "true_rules"
    if arm == "no_features":
        return "none"
    if arm in REP_LIMITED:
        return f"limited_reward_readout_{readout_n}"
    return "task_weights"


def _rep_tables(arm, index, provided, max_level, model_seed, feature_budgets, split,
                stream):
    if arm == "provided":
        return [(None, provided, 0.0, 0.0, 0)]
    if arm == "no_features":
        return [(None, [(0.0,) * FEATURE_DIM for _ in provided], 0.0, 0.0, 0)]
    if arm == "random_features":
        began = time.process_time()
        W = random_encoder(max_level, derive_seed("sf-features-random", split, index,
                                                  model_seed))
        phi = features_from_encoder(W, max_level)
        return [(None, phi, 0.0, (time.process_time() - began) * 1e6,
                 len(W) * FEATURE_DIM)]
    tables = []
    for budget in feature_budgets:
        began = time.process_time()
        if arm == "linear_features":
            W, mean = learn_predictive_features(_raw_pairs(stream[:budget], max_level))
            params = len(W) * FEATURE_DIM + len(mean)
        elif arm == "nonlinear_features":
            model = learn_nonlinear_features(
                _raw_pairs(stream[:budget], max_level),
                seed=derive_seed("sf-features2-nonlinear", split, index, model_seed))
            params = nonlinear_params(model)
        else:
            W, mean = learn_predictive_features(
                sr_target_pairs(stream[:budget], max_level))
            params = len(W) * FEATURE_DIM + len(mean)
        learn_us = (time.process_time() - began) * 1e6
        began = time.process_time()
        if arm == "nonlinear_features":
            phi = nonlinear_features_from_model(model, max_level)
        else:
            phi = features_from_encoder(W, max_level, mean)
        prep_us = (time.process_time() - began) * 1e6
        tables.append((budget, phi, learn_us, prep_us, params))
    return tables


def _arm_rows_rep(arm, setups, split, model_seeds, rollout_seeds, practice_pairs, ticks,
                  max_level, feature_budgets, readout_states):
    rows = []
    for (index, env, task, cache, nexts, provided, actions, true_cache, true_nexts,
         true_features, states, targets) in setups:
        for model_seed in model_seeds:
            stream = None
            if arm in REP_LEARNERS:
                stream = observe_stream(
                    env, task, max_level, max(feature_budgets),
                    derive_seed("sf-features-stream", split, index, model_seed))
            tables = _rep_tables(arm, index, provided, max_level, model_seed,
                                 feature_budgets, split, stream)
            for budget, phi, learn_us, prep_us, params in tables:
                feature_r2 = [_r2(phi, [row[d] for row in provided])[1]
                              for d in range(FEATURE_DIM)]
                table, psi_times = sf.successors(nexts, actions, phi)
                shared_cpu = sum(psi_times.values()) * 1e6
                for weight_name, weights in sf.WEIGHTS:
                    limited = arm in REP_LIMITED
                    if arm == "provided":
                        w_hat, readout_us, readout_n = list(weights), 0.0, 0
                    elif arm == "no_features":
                        w_hat, readout_us, readout_n = [0.0] * FEATURE_DIM, 0.0, 0
                    else:
                        began = time.process_time()
                        obs = observe_stream(
                            env, task, max_level, readout_states,
                            derive_seed("sf-features2-readout", split, index,
                                        model_seed, weight_name))
                        obs_states = [left for left, _ in obs]
                        w_hat = limited_readout(phi, targets[weight_name], obs_states)
                        readout_us = (time.process_time() - began) * 1e6
                        readout_n = len(obs_states)
                    reward_r2 = _r2(phi, targets[weight_name], w_hat)[1]
                    began = time.process_time()
                    action_map = sf.gpi_policy(nexts, table, sf.BASES, w_hat)
                    solve_cpu = (time.process_time() - began) * 1e6
                    for rollout_seed in rollout_seeds:
                        began = time.process_time()
                        out = sf.rollout(env, task, cache, weights,
                                         action_map=action_map, seed=rollout_seed,
                                         ticks=ticks, max_level=max_level)
                        exp = practice_pairs + (budget or 0) + readout_n
                        rows.append(_row(
                            index, model_seed, rollout_seed, weight_name, arm, out,
                            feature_budget=budget,
                            provided_features=arm == "provided",
                            supervision=limited, supervision_states=readout_n,
                            provided_knowledge=_rep_knowledge(arm, readout_n),
                            reward_readout_experiences=readout_n,
                            readout_states=readout_n,
                            experiences=exp, total_interactions=exp,
                            practice_experiences=practice_pairs,
                            feature_experiences=budget or 0,
                            updates=states,
                            shared_updates=len(sf.BASES) * states * FEATURE_DIM,
                            memory_cells=len(sf.BASES) * states * FEATURE_DIM + states
                            + params + (FEATURE_DIM if readout_n else 0),
                            feature_params_cells=params,
                            feature_learn_cpu_us=learn_us,
                            feature_prepare_cpu_us=prep_us,
                            readout_cpu_us=readout_us, solve_cpu_us=solve_cpu,
                            shared_cpu_us=shared_cpu,
                            act_cpu_us=(time.process_time() - began) * 1e6,
                            reward_r2=reward_r2, feature_r2=feature_r2,
                            feature_r2_both=feature_r2[0],
                            feature_r2_need0=feature_r2[1],
                            feature_r2_need1=feature_r2[2]))
    return rows


def _worker_rep(conn, job):
    try:
        rows = _arm_rows_rep(*job)
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        conn.send(("ok", rows, rss))
    except BaseException as error:
        conn.send(("error", repr(error), 0))
    finally:
        conn.close()


def calibrate_representations(summary, arms, feature_budgets):
    cells = {(entry["arm"], entry["feature_budget"], entry["weight"]): entry["score"]
             for entry in summary}
    final_budget = max(feature_budgets) if feature_budgets else None
    calibration = {}
    for weight_name, _ in sf.WEIGHTS:
        entry = {}
        for arm in arms:
            if arm in REP_LEARNERS:
                entry[arm + "_by_budget"] = {
                    str(budget): cells.get((arm, budget, weight_name))
                    for budget in feature_budgets}
                entry[arm] = cells.get((arm, final_budget, weight_name))
            else:
                entry[arm] = cells.get((arm, None, weight_name))
        for left, right in (
                ("provided", "linear_features"), ("provided", "nonlinear_features"),
                ("provided", "sr_features"), ("nonlinear_features", "linear_features"),
                ("sr_features", "linear_features"),
                ("linear_features", "random_features"),
                ("nonlinear_features", "random_features"),
                ("sr_features", "random_features"),
                ("provided", "no_features"), ("linear_features", "no_features")):
            lval, rval = entry.get(left), entry.get(right)
            if lval is not None and rval is not None:
                gap = lval - rval
                entry[f"{left}_minus_{right}"] = gap
                entry[f"inconclusive_{left}_vs_{right}"] = abs(gap) < 0.2
        oracle = entry.get("oracle")
        entry["oracle_below_one"] = oracle is not None and oracle < 1.0
        calibration[weight_name] = entry
    return calibration


def evaluate_representations(split: str, worlds: int = 5, model_seeds=MODEL_SEEDS,
                             rollout_seeds=ROLLOUT_SEEDS, practice_pairs: int = sf.PRACTICE,
                             ticks: int = TICKS, max_level: int = sf.PILOT_MAX_LEVEL,
                             feature_budgets=FEATURE_BUDGETS, arms=REP_ARMS,
                             readout_states: int = READOUT_STATES):
    """Reward-free representation learners with a limited reward readout; ``test`` refused."""
    _check(split)
    model_seeds, rollout_seeds = tuple(model_seeds), tuple(rollout_seeds)
    feature_budgets = tuple(sorted(set(feature_budgets)))
    arms = tuple(arms)
    total_states = (1 << BITS) * (max_level + 1) ** 2
    if (worlds < 1 or ticks < 1 or practice_pairs < 0 or max_level < 1
            or not model_seeds or any(not isinstance(s, int) for s in model_seeds)
            or not rollout_seeds or any(not isinstance(s, int) for s in rollout_seeds)
            or not feature_budgets
            or any(not isinstance(b, int) or b < 1 for b in feature_budgets)
            or not isinstance(readout_states, int) or not 0 < readout_states < total_states
            or not arms or any(arm not in REP_ARMS for arm in arms)):
        raise ValueError("invalid worlds, ticks, practice, level, seeds, budgets, arms"
                         " or limited readout_states")
    started = time.process_time()
    setups = _setups(split, worlds, practice_pairs, max_level)
    rows, arm_rss = [], {}
    context = multiprocessing.get_context("fork") if hasattr(os, "fork") else None
    for arm in arms:
        if arm in REP_FEATURE_ARMS:
            job = (arm, setups, split, model_seeds, rollout_seeds, practice_pairs, ticks,
                   max_level, feature_budgets, readout_states)
            worker = _worker_rep
        else:
            job = (arm, setups, split, model_seeds, rollout_seeds, practice_pairs, ticks,
                   max_level, feature_budgets)
            worker = _worker
        if context is None:
            payload = (_arm_rows_rep(*job) if arm in REP_FEATURE_ARMS
                       else _arm_rows(*job))
            arm_rss[arm] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        else:
            parent, child = context.Pipe(duplex=False)
            process = context.Process(target=worker, args=(child, job))
            process.start()
            child.close()
            status, payload, rss = parent.recv()
            parent.close()
            process.join()
            if status != "ok":
                raise RuntimeError(f"arm {arm} failed in child process: {payload}")
            arm_rss[arm] = rss
        for row in payload:
            row.setdefault("reward_readout_experiences", 0)
            row.setdefault("readout_states", 0)
        rows.extend(payload)
    report = {"split": split, "worlds": worlds, "model_seeds": list(model_seeds),
              "rollout_seeds": list(rollout_seeds), "practice": practice_pairs,
              "ticks": ticks, "max_level": max_level, "gamma": sf.GAMMA,
              "feature_dim": FEATURE_DIM, "feature_budgets": list(feature_budgets),
              "readout_states": readout_states, "sr_horizon": SR_HORIZON,
              "mlp": {"hidden": MLP_HIDDEN, "epochs": MLP_EPOCHS, "lr": MLP_LR},
              "arms": list(arms), "replays": 0,
              "provided_knowledge": {
                  arm: _rep_knowledge(arm, readout_states if arm in REP_LIMITED else 0)
                  for arm in arms},
              "supervision": {arm: arm in REP_LIMITED for arm in arms},
              "weights": {name: list(weights) for name, weights in sf.WEIGHTS},
              "transfer_weights": list(sf.TRANSFER_WEIGHTS),
              "sanity_weights": list(sf.SANITY_WEIGHTS),
              "cpu_s": time.process_time() - started,
              "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
              "arm_peak_rss_kib": arm_rss, "rows": rows}
    report["summary"] = summarize(rows, arms, feature_budgets, model_seeds, rollout_seeds,
                                  REP_METRICS, REP_LEARNERS)
    report["calibration"] = calibrate_representations(report["summary"], arms,
                                                      feature_budgets)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.skill_sf_features",
                                     description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=5)
    parser.add_argument("--model-seeds", "--seeds", dest="model_seeds", default="0,1,2")
    parser.add_argument("--rollout-seeds", default="0,1,2")
    parser.add_argument("--practice", type=int, default=sf.PRACTICE)
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--max-level", type=int, default=sf.PILOT_MAX_LEVEL)
    parser.add_argument("--feature-budgets", default="32,128,512")
    parser.add_argument("--experiment", choices=("linear", "representations"),
                        default="linear")
    parser.add_argument("--readout-states", type=int, default=READOUT_STATES)
    parser.add_argument("--arms", default=None)
    parser.add_argument("--out", required=True)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        ints = lambda text: [int(part) for part in text.split(",") if part.strip()]
        if args.arms is None:
            arms = REP_ARMS if args.experiment == "representations" else ARMS
        else:
            arms = tuple(part.strip() for part in args.arms.split(",") if part.strip())
        if args.experiment == "representations":
            report = evaluate_representations(
                args.split, args.worlds, ints(args.model_seeds),
                ints(args.rollout_seeds), args.practice, args.ticks, args.max_level,
                ints(args.feature_budgets), arms, args.readout_states)
        else:
            report = evaluate(args.split, args.worlds, ints(args.model_seeds),
                              ints(args.rollout_seeds), args.practice, args.ticks,
                              args.max_level, ints(args.feature_budgets), arms)
    except ValueError as error:
        print(f"lab.skill_sf_features: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
