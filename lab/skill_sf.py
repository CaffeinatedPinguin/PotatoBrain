"""Successor-feature pilot on the N1 needs world (val only, not citable).

Learned consequence prediction (feature model from practice observations) and valuation
(non-negative weights over observable need features: both alive, need 0 alive, need 1
alive) are separate. Successor features are solved once from the learned model for a few
base policies; new weights are valued by recombination/GPI without new experiences or a
new successor solve. Controls: current skill_needs strategies, value-from-scratch DP per
weight, marked true-rule ceiling (N1 constrained optimum for alive). ``test`` is refused.
"""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
from statistics import median
from lab.env import SPLITS
from lab.skill import BITS, OPS, Item, Rule, World, items, world
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import (MAX_LEVEL, PRACTICE, TICKS, PlanCache, needs_task, refill_plan,
                             select_need)
from lab.skill_tasks import practice

GAMMA, FEATURES, PILOT_MAX_LEVEL = 0.95, 3, 3
TD_EPISODES, TD_ALPHA, TD_EPS, TD_GAMMA = 30, 0.2, 0.1, 0.95
WEIGHTS = (("alive", (1.0, 0.0, 0.0)), ("need0", (0.0, 1.0, 0.0)),
           ("need1", (0.0, 0.0, 1.0)), ("mix", (0.5, 1.0, 2.0)),
           ("even", (0.0, 1.0, 1.0)))
SANITY_WEIGHTS = ("alive", "need0", "need1")
TRANSFER_WEIGHTS = ("mix", "even")
BASES = ("need0", "need1", "greedy", "plan")
CURRENT = ("fixed", "greedy", "plan", "random")
STRATEGIES = CURRENT + ("value_scratch", "sf_plan", "sf_greedy", "sf_gpi", "oracle")
SHIFTED = ("sf_stale", "sf_tables_stale")
METRICS = ("score", "alive", "experiences", "total_interactions", "replays", "updates",
           "shared_updates", "memory_cells", "solve_cpu_us", "act_cpu_us", "shared_cpu_us")
SF2_WEIGHTS = (("alive", (1.0, 0.0, 0.0)),
               ("bias0", (0.5, 4.0, 1.0)), ("bias1", (0.5, 1.0, 4.0)))
SF2_TRANSFER_WEIGHTS = ("bias0", "bias1")
SF2_SANITY_WEIGHTS = ("alive",)
SF2_STRATEGIES = CURRENT + ("need0", "need1", "weighted_plan", "value_scratch",
                            "sf_plan", "sf_greedy", "sf_gpi", "oracle")
SF2_STALE = ("sf_stale", "sf_tables_stale")
SF2_METRICS = METRICS + ("model_cpu_us", "peak_rss_kib")



def _check(split: str, index: int = 0) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; only val is screened")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def _code(item: Item) -> int:
    return sum(bit << position for position, bit in enumerate(item))

def _item(code: int) -> Item:
    return tuple((code >> bit) & 1 for bit in range(BITS))


class TransitionJob:
    """Resumable ``model_transitions``: each step spends at most ``budget`` PlanCache nodes."""
    def __init__(self, predict, task):
        self.predict, self.task = predict, task
        self.cache, self.item_next = PlanCache(predict, task.bits), [None] * (1 << BITS)
        self.code, self.need, self.row, self.last_nodes = 0, 0, [], 0
        self.done = self.code >= (1 << BITS)

    def step(self, budget):
        used = 0
        while self.code < (1 << BITS) and used < budget:
            item = _item(self.code)
            key = (self.task.bits[self.need], item)
            before = self.cache.nodes
            path = self.cache.path(item, self.need, limit=max(1, budget - used))
            spent = self.cache.nodes - before
            if spent == 0 and key in self.cache.pending:
                break
            used += spent
            if path is None and key in self.cache.pending:
                continue
            nxt = self.predict(item, path[0] if path else 0)
            self.row.append(self.code if nxt is None else _code(nxt))
            self.need += 1
            if self.need == 2:
                self.item_next[self.code], self.code, self.need, self.row = (
                    tuple(self.row), self.code + 1, 0, [])
        self.last_nodes, self.done = used, self.code >= (1 << BITS)
        return self.done


def model_transitions(predict, task):
    """Item transitions of the two need choices under ``predict`` and their plan cache."""
    job = TransitionJob(predict, task)
    while not job.done:
        job.step(2 * (1 << BITS))
    return job.item_next, job.cache


class StateTableJob:
    """Resumable ``state_tables``: one state cell per work node."""
    def __init__(self, item_next, task, max_level=MAX_LEVEL):
        self.item_next, self.max_level = item_next, max_level
        self.count, self.level2 = max_level + 1, (max_level + 1) ** 2
        self.total = (1 << BITS) * self.level2
        self.nexts, self.features = [None] * self.total, [None] * self.total
        self.first, self.second, self.index, self.last_nodes = (
            task.bits[0], task.bits[1], 0, 0)
        self.done = self.total == 0

    def step(self, budget):
        used = 0
        while self.index < self.total and used < budget:
            state = self.index
            code, rem = divmod(state, self.level2)
            l0, l1 = divmod(rem, self.count)
            d0, d1 = max(l0 - 1, 0), max(l1 - 1, 0)
            self.features[state] = (int(d0 > 0 and d1 > 0), int(d0 > 0), int(d1 > 0))
            row = []
            for ncode in self.item_next[code]:
                n0 = (self.max_level if ((code >> self.first) & 1) == 0
                      and ((ncode >> self.first) & 1) else d0)
                n1 = (self.max_level if ((code >> self.second) & 1) == 0
                      and ((ncode >> self.second) & 1) else d1)
                row.append(ncode * self.level2 + n0 * self.count + n1)
            self.nexts[state], self.index, used = tuple(row), state + 1, used + 1
        self.last_nodes, self.done = used, self.index >= self.total
        return self.done


def state_tables(item_next, task, max_level=MAX_LEVEL):
    """Constrained need-transition table and observable feature vectors per state."""
    job = StateTableJob(item_next, task, max_level)
    while not job.done:
        job.step(len(job.nexts))
    return job.nexts, job.features


class BaseActionJob:
    """Resumable ``base_actions``: one state of the four base policies per work node."""
    def __init__(self, nexts, cache, max_level=MAX_LEVEL):
        self.nexts, self.cache = nexts, cache
        self.count, self.level2 = max_level + 1, (max_level + 1) ** 2
        self.actions = {name: bytearray(len(nexts)) for name in BASES}
        self.lengths, self.code, self.index, self.last_nodes = None, -1, 0, 0
        self.done = len(nexts) == 0

    def step(self, budget):
        used = 0
        while self.index < len(self.nexts) and used < budget:
            state = self.index
            code, rem = divmod(state, self.level2)
            l0, l1 = divmod(rem, self.count)
            if code != self.code:
                self.code = code
                self.lengths = [None if (p := self.cache.path(_item(code), i)) is None
                                else len(p) for i in range(2)]
            pair = [max(l0 - 1, 0), max(l1 - 1, 0)]
            self.actions["need0"][state], self.actions["need1"][state] = 0, 1
            self.actions["greedy"][state] = select_need(
                "greedy", pair, self.lengths, None, 0)
            self.actions["plan"][state] = select_need("plan", pair, self.lengths, None, 0)
            self.index, used = state + 1, used + 1
        self.last_nodes, self.done = used, self.index >= len(self.nexts)
        return self.done


def base_actions(nexts, cache, max_level=MAX_LEVEL):
    """State -> need choices of the four stationary base policies."""
    job = BaseActionJob(nexts, cache, max_level)
    while not job.done:
        job.step(len(nexts))
    return job.actions


class SuccessorSolve:
    """Resumable exact psi(s) = phi(s) + gamma psi(nxt(s)) on a functional graph.

    ``step(budget)`` advances at most ``budget`` work nodes and reports ``last_nodes``. The
    state is plain values (no generator), so lab.skill_save can serialize a partial solve.
    """
    def __init__(self, nxt, features, dim=FEATURES, gamma=GAMMA):
        self.nxt, self.features, self.dim, self.gamma = list(nxt), features, dim, gamma
        self.psi = [None] * len(self.nxt)
        self.start, self.stage = 0, "next"
        self.path, self.pos, self.s = [], {}, None
        self.cycle, self.prefix = [], []
        self.total, self.factor, self.index = None, gamma, 0
        self.done, self.last_nodes = len(self.nxt) == 0, 0

    def _advance(self):
        if self.stage == "next":
            while self.start < len(self.nxt) and self.psi[self.start] is not None:
                self.start += 1
            if self.start >= len(self.nxt):
                self.done = True
                return
            self.path, self.pos, self.s, self.stage = [], {}, self.start, "walk"
        elif self.stage == "walk":
            s = self.s
            if self.psi[s] is not None:
                self.prefix, self.index, self.stage = self.path, len(self.path) - 1, "unwind"
            elif s in self.pos:
                cut = self.pos[s]
                self.cycle, self.prefix = self.path[cut:], self.path[:cut]
                self.total = [float(v) for v in self.features[self.cycle[0]]]
                self.factor, self.index, self.stage = self.gamma, 1, "cycle_total"
            else:
                self.pos[s] = len(self.path)
                self.path.append(s)
                self.s = self.nxt[s]
        elif self.stage == "cycle_total":
            if self.index < len(self.cycle):
                for d in range(self.dim):
                    self.total[d] += self.factor * self.features[self.cycle[self.index]][d]
                self.factor *= self.gamma
                self.index += 1
            else:
                size = len(self.cycle)
                self.psi[self.cycle[0]] = [v / (1.0 - self.gamma ** size)
                                            for v in self.total]
                if size > 1:
                    self.index, self.stage = size - 1, "cycle_fill"
                else:
                    self.index, self.stage = len(self.prefix) - 1, "unwind"
        elif self.stage == "cycle_fill":
            if self.index >= 1:
                node, nxt_node = self.cycle[self.index], self.cycle[(self.index + 1) % len(self.cycle)]
                self.psi[node] = [self.features[node][d] + self.gamma * self.psi[nxt_node][d]
                                  for d in range(self.dim)]
                self.index -= 1
            else:
                self.index, self.stage = len(self.prefix) - 1, "unwind"
        else:  # unwind
            if self.index >= 0:
                node, other = self.prefix[self.index], self.psi[self.nxt[self.prefix[self.index]]]
                self.psi[node] = [self.features[node][d] + self.gamma * other[d]
                                  for d in range(self.dim)]
                self.index -= 1
            else:
                self.start, self.stage = self.start + 1, "next"

    def step(self, budget):
        if budget < 0:
            raise ValueError("SF solve budget must be non-negative")
        used = 0
        if not self.done:
            while used < budget and not self.done:
                self._advance()
                used += 1
        self.last_nodes = used
        return self.done


class SuccessorSolveSet:
    """Resumable multi-base SF solve sharing one per-tick node budget."""
    def __init__(self, nexts, actions, features, bases=BASES, dim=FEATURES, gamma=GAMMA):
        self.nexts, self.actions, self.features = nexts, actions, features
        self.bases, self.dim, self.gamma = tuple(bases), dim, gamma
        self.tables, self.index, self.current = {}, 0, None
        self.done, self.last_nodes, self.total_nodes = not self.bases, 0, 0
        self._start_base()

    def _start_base(self):
        self.current = None
        if self.index >= len(self.bases):
            self.done = True
            return
        name = self.bases[self.index]
        nxt = [self.nexts[s][self.actions[name][s]] for s in range(len(self.nexts))]
        self.current = SuccessorSolve(nxt, self.features, self.dim, self.gamma)

    def step(self, budget):
        if budget < 0:
            raise ValueError("SF solve budget must be non-negative")
        used = 0
        while used < budget and not self.done:
            cur = self.current
            cur.step(budget - used)
            used += cur.last_nodes
            if cur.done:
                self.tables[self.bases[self.index]] = cur.psi
                self.index += 1
                self._start_base()
            elif cur.last_nodes == 0:
                break
        self.last_nodes, self.total_nodes = used, self.total_nodes + used
        return self.done


def _successor_table(nxt, features, dim=FEATURES, gamma=GAMMA):
    """Exact psi(s) = phi(s) + gamma psi(nxt(s)) on a functional graph."""
    solve = SuccessorSolve(nxt, features, dim, gamma)
    while not solve.done:
        solve.step(max(1, len(nxt) * 2))
    return solve.psi


def successors(nexts, actions, features, bases=BASES, dim=FEATURES):
    """Solve weight-independent SF tables of the base policies, timing each base."""
    result, times = {}, {}
    for name in bases:
        nxt = [nexts[s][actions[name][s]] for s in range(len(nexts))]
        started = time.process_time()
        result[name] = _successor_table(nxt, features, dim=dim)
        times[name] = time.process_time() - started
    return result, times


class GPISolve:
    """Resumable ``gpi_policy``: one state cell per work node."""
    def __init__(self, nexts, table, bases, weights):
        self.nexts, self.tables, self.weights = nexts, [table[name] for name in bases], tuple(weights)
        self.policy, self.index = bytearray(len(nexts)), 0
        self.done, self.last_nodes = len(nexts) == 0, 0

    def step(self, budget):
        w = self.weights
        used = 0
        while self.index < len(self.nexts) and used < budget:
            state = self.index
            n0, n1 = self.nexts[state]
            best, choice = None, 0
            for psi in self.tables:
                for need, nxt in ((0, n0), (1, n1)):
                    value = psi[nxt]
                    score = sum(value[d] * w[d] for d in range(len(w)))
                    if best is None or score > best:
                        best, choice = score, need
            self.policy[state], self.index, used = choice, state + 1, used + 1
        self.last_nodes, self.done = used, self.index >= len(self.nexts)
        return self.done


def gpi_policy(nexts, table, bases, weights):
    """GPI need choice per state from SF tables and one new weight vector."""
    job = GPISolve(nexts, table, bases, weights)
    if not job.done:
        job.step(len(nexts))
    return job.policy


class TruncatedLocalPolicy:
    """On-demand truncated-horizon GPI policy without a stored successor table.

    ``__getitem__(state)`` follows each base policy for at most ``horizon`` steps from the
    immediate next state and discounts the observable features; ``work`` counts simulated steps.
    """
    def __init__(self, nexts, actions, features, bases, weights, horizon, gamma=GAMMA):
        self.nexts, self.features = nexts, features
        self.bases, self.weights, self.horizon, self.gamma = tuple(bases), tuple(weights), horizon, gamma
        self.actions = {name: actions[name] for name in self.bases}
        self.dim, self.calls, self.work, self.cache = len(weights), 0, 0, {}

    def _value(self, node, base):
        total, factor, actions = [0.0] * self.dim, 1.0, self.actions[base]
        for _ in range(self.horizon):
            if node is None:
                break
            features = self.features[node]
            for d in range(self.dim):
                total[d] += factor * features[d]
            node = self.nexts[node][actions[node]]
            factor *= self.gamma
            self.work += 1
        return total

    def __getitem__(self, state):
        self.calls += 1
        if state in self.cache:
            return self.cache[state]
        best, choice = None, 0
        n0, n1 = self.nexts[state]
        for base in self.bases:
            for need, nxt in ((0, n0), (1, n1)):
                value = self._value(nxt, base)
                score = sum(value[d] * self.weights[d] for d in range(self.dim))
                if best is None or score > best:
                    best, choice = score, need
        self.cache[state] = choice
        return choice

    def memory_cells(self):
        return len(self.cache)


def value_layers(nexts, features, weights, ticks=TICKS):
    """Finite-horizon scalar DP from scratch for one weight; one action layer per tick."""
    w0, w1, w2 = weights
    reward = [f[0] * w0 + f[1] * w1 + f[2] * w2 for f in features]
    old, layers = [0.0] * len(nexts), []
    for _ in range(ticks):
        new, act = [0.0] * len(nexts), bytearray(len(nexts))
        for state, (a, b) in enumerate(nexts):
            v0, v1 = old[a], old[b]
            best, choice = (v1, 1) if v1 > v0 else (v0, 0)
            new[state], act[state] = reward[state] + best, choice
        old = new
        layers.append(act)
    return layers


def q_learning(env, task, cache, weights, training_seed, ticks=TICKS,
               max_level=MAX_LEVEL, episodes=TD_EPISODES):
    """Tabular Q-learning from scratch per weight on real task interactions."""
    count, level2 = max_level + 1, (max_level + 1) ** 2
    states, total = (1 << BITS) * level2, sum(weights)
    w0, w1, w2, q = weights[0], weights[1], weights[2], [[0.0] * states, [0.0] * states]
    rng, updates = random.Random(training_seed), 0
    for _ in range(episodes):
        item, code, levels = task.start, _code(task.start), [max_level, max_level]
        for step in range(ticks):
            state = code * level2 + levels[0] * count + levels[1]
            levels[0], levels[1] = max(levels[0] - 1, 0), max(levels[1] - 1, 0)
            d0, d1 = levels
            reward = (w0 * int(d0 > 0 and d1 > 0) + w1 * int(d0 > 0)
                      + w2 * int(d1 > 0)) / total
            if rng.random() < TD_EPS:
                target = rng.randrange(2)
            else:
                target = 1 if q[1][state] > q[0][state] else 0
            path = cache.path(item, target)
            new_item = env.apply(item, path[0] if path else 0)
            ncode = _code(new_item)
            for i, bit in enumerate(task.bits):
                if ((code >> bit) & 1) == 0 and ((ncode >> bit) & 1) == 1:
                    levels[i] = max_level
            next_state = ncode * level2 + levels[0] * count + levels[1]
            future = 0.0 if step == ticks - 1 else max(q[0][next_state], q[1][next_state])
            q[target][state] += TD_ALPHA * (reward + TD_GAMMA * future - q[target][state])
            updates, item, code = updates + 1, new_item, ncode
    policy = bytearray(1 if q[1][s] > q[0][s] else 0 for s in range(states))
    return policy, updates


def rollout(env, task, cache, weights=(1.0, 0.0, 0.0), strategy=None, action_map=None,
            layers=None, seed=0, ticks=TICKS, max_level=MAX_LEVEL, return_components=False):
    """Execute a need policy in the real world; returns weighted score and alive share."""
    count, level2 = max_level + 1, (max_level + 1) ** 2
    item, code = task.start, _code(task.start)
    levels, rng, turn = [max_level, max_level], random.Random(seed), 0
    sums = [0, 0, 0]
    for remaining in range(ticks, 0, -1):
        state = code * level2 + levels[0] * count + levels[1]
        levels[0], levels[1] = max(levels[0] - 1, 0), max(levels[1] - 1, 0)
        d0, d1 = levels
        sums[0] += int(d0 > 0 and d1 > 0)
        sums[1], sums[2] = sums[1] + int(d0 > 0), sums[2] + int(d1 > 0)
        if action_map is not None:
            target = action_map[state]
        elif layers is not None:
            target = layers[remaining - 1][state]
        else:
            lengths = [None if (p := cache.path(item, i)) is None else len(p) for i in range(2)]
            if strategy == "weighted_plan":
                target = weighted_plan_target([d0, d1], lengths, weights)
            else:
                target = select_need(strategy, [d0, d1], lengths, rng, turn)
        path = cache.path(item, target)
        if path:
            op = path[0]
        else:
            op = rng.randrange(OPS) if strategy is not None else 0
        new_item = env.apply(item, op)
        ncode, refilled = _code(new_item), [False, False]
        for i, bit in enumerate(task.bits):
            if ((code >> bit) & 1) == 0 and ((ncode >> bit) & 1) == 1:
                levels[i], refilled[i] = max_level, True
        if refilled[target]:
            turn = 1 - turn
        item, code = new_item, ncode
    w0, w1, w2 = weights
    total = (w0 * sums[0] + w1 * sums[1] + w2 * sums[2]) / (ticks * sum(weights))
    out = {"score": total, "alive": sums[0] / ticks}
    if return_components:
        out["components"] = [value / ticks for value in sums]
    return out


def _metrics(name, states, ticks, phase_exp, prior_exp, times, bases, stale=None):
    """Separate experience, update, memory and CPU fields for one arm."""
    total = prior_exp + phase_exp
    if name.startswith("sf_"):
        exp = total if stale == "tables" else (prior_exp if stale == "model" else phase_exp)
        interactions = prior_exp if stale == "model" else total
        return {"experiences": exp, "total_interactions": interactions,
                "updates": states, "shared_updates": len(bases) * states * FEATURES,
                "memory_cells": len(bases) * states * FEATURES + states,
                "shared_cpu_us": sum(times[b] for b in bases) * 1e6}
    if name == "value_scratch":
        steps = TD_EPISODES * ticks
        return {"experiences": phase_exp + steps,
                "total_interactions": prior_exp + phase_exp + steps,
                "updates": steps, "shared_updates": 0, "memory_cells": 2 * states,
                "shared_cpu_us": 0.0}
    if name == "oracle":
        return {"experiences": 0, "total_interactions": 0, "updates": ticks * states,
                "shared_updates": 0, "memory_cells": ticks * states, "shared_cpu_us": 0.0}
    return {"experiences": phase_exp, "total_interactions": total, "updates": 0,
            "shared_updates": 0, "memory_cells": 0, "shared_cpu_us": 0.0}


def evaluate(split, worlds, rollout_seeds=(0, 1, 2), practice_pairs=PRACTICE, ticks=TICKS,
             max_level=PILOT_MAX_LEVEL):
    """Evaluate SF transfer, changed dynamics (operation permutation) and controls."""
    _check(split)
    if worlds < 1 or ticks < 1 or practice_pairs < 0 or max_level < 1:
        raise ValueError("need positive worlds/ticks/level and non-negative practice")
    rollout_seeds = tuple(rollout_seeds)
    if not rollout_seeds or any(not isinstance(seed, int) for seed in rollout_seeds):
        raise ValueError("rollout_seeds must be a non-empty list of integers")
    for _, weights in WEIGHTS:
        if len(weights) != FEATURES or any(v < 0 for v in weights) or sum(weights) <= 0:
            raise ValueError("weights must be non-negative with a positive sum")
    started, rows, model_cpu = time.process_time(), [], 0.0
    for index in range(worlds):
        env_a, task = world(split, index), needs_task(split, index)
        env_b = World(tuple(reversed(env_a.rules)))
        stream = practice(split, index, practice_pairs)
        t0, models = time.process_time(), []
        for env in (env_a, env_b):
            model = FeatureModelAgent(0)
            for item, op in stream:
                model.observe(item, op, env.apply(item, op))
            models.append(model.prepare() or model)
        model_cpu += time.process_time() - t0
        stale = None
        for dynamics, env, model, prior_exp, shifted in (
                ("standard", env_a, models[0], 0, False),
                ("shifted", env_b, models[1], practice_pairs, True)):
            item_next, cache = model_transitions(model.predict, task)
            nexts, features = state_tables(item_next, task, max_level)
            table, psi_times = successors(nexts, base_actions(nexts, cache, max_level), features)
            true_next, true_cache = model_transitions(env.apply, task)
            true_nexts, _ = state_tables(true_next, task, max_level)
            if not shifted:
                stale = (nexts, table, cache, psi_times)
            for weight_index, (weight_name, weights) in enumerate(WEIGHTS):
                plans = {n: {"strategy": n, "cache": cache} for n in CURRENT}
                solve = {}
                for name, bases in (("sf_plan", ("plan",)), ("sf_greedy", ("greedy",)),
                                    ("sf_gpi", BASES)):
                    t0 = time.process_time()
                    amap = gpi_policy(nexts, table, bases, weights)
                    solve[name] = time.process_time() - t0
                    plans[name] = {"action_map": amap, "cache": cache, "bases": bases}
                t0 = time.process_time()
                oracle_layers = value_layers(true_nexts, features, weights, ticks)
                solve["oracle"] = time.process_time() - t0
                plans["oracle"] = {"layers": oracle_layers, "cache": true_cache,
                                   "privileged": True}
                t0 = time.process_time()
                training_seed = index * 1009 + weight_index * 17 + (5000 if shifted else 0)
                q_policy, _ = q_learning(env, task, cache, weights, training_seed, ticks,
                                         max_level)
                solve["value_scratch"] = time.process_time() - t0
                plans["value_scratch"] = {"action_map": q_policy, "cache": cache}
                if shifted and stale is not None:
                    s_nexts, s_table, s_cache, s_times = stale
                    t0 = time.process_time()
                    amap = gpi_policy(s_nexts, s_table, BASES, weights)
                    solve["sf_stale"] = time.process_time() - t0
                    plans["sf_stale"] = {"action_map": amap, "cache": s_cache, "bases": BASES,
                                         "psi_times": s_times, "stale": "model"}
                    t0 = time.process_time()
                    amap = gpi_policy(nexts, s_table, BASES, weights)
                    solve["sf_tables_stale"] = time.process_time() - t0
                    plans["sf_tables_stale"] = {"action_map": amap, "cache": cache,
                                                "bases": BASES, "psi_times": s_times,
                                                "stale": "tables"}
                for seed in rollout_seeds:
                    for name, spec in plans.items():
                        t0 = time.process_time()
                        out = rollout(env, task, spec["cache"], weights,
                                      strategy=spec.get("strategy"),
                                      action_map=spec.get("action_map"),
                                      layers=spec.get("layers"), seed=seed,
                                      ticks=ticks, max_level=max_level)
                        rows.append({
                            "world": index, "rollout_seed": seed, "dynamics": dynamics,
                            "weight": weight_name, "strategy": name, **out,
                            "privileged": bool(spec.get("privileged")), "replays": 0,
                            "solve_cpu_us": solve.get(name, 0.0) * 1e6,
                            "act_cpu_us": (time.process_time() - t0) * 1e6,
                            **_metrics(name, len(nexts), ticks, practice_pairs, prior_exp,
                                       spec.get("psi_times", psi_times),
                                       spec.get("bases", ()), spec.get("stale"))})
    summary = summarize(rows, rollout_seeds)
    calibration = {}
    for dynamics in ("standard", "shifted"):
        for weight_name, _ in WEIGHTS:
            cell = {r["strategy"]: r["score"] for r in summary
                    if r["dynamics"] == dynamics and r["weight"] == weight_name}
            if "oracle" not in cell:
                continue
            entry = {"oracle": cell["oracle"], "oracle_below_one": cell["oracle"] < 1.0,
                     "transfer_weight": weight_name in TRANSFER_WEIGHTS,
                     "sf_gpi": cell.get("sf_gpi"), "plan": cell.get("plan"),
                     "value_scratch": cell.get("value_scratch"), "random": cell.get("random")}
            for left, right in (("sf_gpi", "plan"), ("sf_gpi", "value_scratch")):
                if cell.get(left) is not None and cell.get(right) is not None:
                    gap = cell[left] - cell[right]
                    entry[f"{left}_minus_{right}"] = gap
                    entry[f"inconclusive_{left}_vs_{right}"] = abs(gap) < 0.2
            calibration[f"{dynamics}/{weight_name}"] = entry
    return {"split": split, "worlds": worlds, "rollout_seeds": list(rollout_seeds),
            "practice": practice_pairs, "ticks": ticks, "max_level": max_level,
            "gamma": GAMMA, "weights": {n: list(w) for n, w in WEIGHTS},
            "transfer_weights": list(TRANSFER_WEIGHTS),
            "sanity_weights": list(SANITY_WEIGHTS), "bases": list(BASES),
            "strategies": list(STRATEGIES), "replays": 0,
            "model_experiences": practice_pairs, "model_cpu_us": model_cpu * 1e6,
            "cpu_s": time.process_time() - started, "results": rows,
            "summary": summary, "calibration": calibration}


def changed_world(base, task):
    """A genuinely different consequence structure on the same items and operations.

    Every operation keeps its operation index but gets a new target bit (cyclic shift +1,
    with the condition moved off the target when it would touch it): the same operation now
    changes a different observable bit under a different condition.  A shift whose two task
    needs are still refillable from the task start is chosen; the operation labels are not
    merely permuted.
    """
    for shift in range(1, BITS):
        rules = []
        for rule in base.rules:
            target = (rule.target + shift) % BITS
            condition = rule.condition
            if condition == target:
                condition = (condition + 1) % BITS
                if condition == target:
                    condition = (condition + 1) % BITS
            rules.append(Rule(condition, rule.value, target))
        env = World(tuple(rules))
        if all(refill_plan(env.apply, task.start, bit)[0] is not None
               for bit in task.bits):
            return env
    raise ValueError("changed world has no refillable task needs")


def _peak_rss_kib():
    """Process high-water RSS in KiB (single-process limit, not isolated per arm)."""
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows-only fallback
        return 0
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        value //= 1024
    return int(value)


def weighted_plan_target(levels, lengths, weights):
    """Simple weight-aware deadline rule: choose smallest slack/need_weight."""
    need_weights = (weights[1], weights[2])
    if lengths[0] is None or lengths[1] is None:
        if need_weights[0] <= 0 and need_weights[1] <= 0:
            return 0 if levels[0] <= levels[1] else 1
        return min(range(2), key=lambda i: (
            levels[i] / need_weights[i] if need_weights[i] > 0 else float("inf"),
            levels[i], i))
    if need_weights[0] <= 0 and need_weights[1] <= 0:
        return select_need("plan", levels, lengths, None, 0)
    slack = [level - length for level, length in zip(levels, lengths)]
    return min(range(2), key=lambda i: (
        slack[i] / need_weights[i] if need_weights[i] > 0 else float("inf"),
        slack[i], levels[i], i))


def _metrics2(name, states, ticks, phase_exp, prior_exp, times, bases, stale=None,
              model_cpu_us=0.0):
    """Per-phase experience, update, memory and CPU fields for one SF2 arm.

    ``shared_updates``/``shared_cpu_us``/the base-solve part of ``memory_cells`` count
    base successor solves performed in THIS phase; stale arms reuse earlier tables and
    therefore have zero new shared solve cost. ``memory_cells`` still counts the new
    action-policy cells written in this phase. ``total_interactions`` is cumulative
    (prior standard observations plus this phase).
    """
    total = prior_exp + phase_exp
    if name.startswith("sf_"):
        reused = stale in ("model", "tables")
        phase_bases = () if reused else bases
        common = {"experiences": 0 if stale == "model" else phase_exp,
                  "total_interactions": prior_exp if stale == "model" else total,
                  "updates": states,
                  "shared_updates": len(phase_bases) * states * FEATURES,
                  "memory_cells": len(phase_bases) * states * FEATURES + states,
                  "shared_cpu_us": sum(times[b] for b in phase_bases) * 1e6,
                  "model_cpu_us": 0.0 if stale == "model" else model_cpu_us}
        return common
    if name == "value_scratch":
        steps = TD_EPISODES * ticks
        return {"experiences": phase_exp + steps, "total_interactions": total + steps,
                "updates": steps, "shared_updates": 0, "memory_cells": 2 * states,
                "shared_cpu_us": 0.0, "model_cpu_us": model_cpu_us}
    if name == "oracle":
        return {"experiences": 0, "total_interactions": 0, "updates": ticks * states,
                "shared_updates": 0, "memory_cells": ticks * states, "shared_cpu_us": 0.0,
                "model_cpu_us": 0.0}
    return {"experiences": phase_exp, "total_interactions": total, "updates": 0,
            "shared_updates": 0, "memory_cells": 0, "shared_cpu_us": 0.0,
            "model_cpu_us": model_cpu_us}


def evaluate_sf2(split, worlds, rollout_seeds=(0, 1, 2), practice_pairs=PRACTICE,
                 ticks=TICKS, max_level=PILOT_MAX_LEVEL, return_components=False):
    """SF2: real changed consequence structure, changed need weights, stale controls, cost."""
    _check(split)
    if worlds < 1 or ticks < 1 or practice_pairs < 0 or max_level < 1:
        raise ValueError("need positive worlds/ticks/level and non-negative practice")
    rollout_seeds = tuple(rollout_seeds)
    if not rollout_seeds or any(not isinstance(seed, int) for seed in rollout_seeds):
        raise ValueError("rollout_seeds must be a non-empty list of integers")
    for _, weights in SF2_WEIGHTS:
        if len(weights) != FEATURES or any(v < 0 for v in weights) or sum(weights) <= 0:
            raise ValueError("weights must be non-negative with a positive sum")
    started, rows, model_cpu = time.process_time(), [], 0.0
    checks = {"prediction_pairs": 0, "standard_learned_mismatches": 0,
              "changed_stale_mismatches": 0, "changed_adapted_mismatches": 0}
    for index in range(worlds):
        env_a, task = world(split, index), needs_task(split, index)
        env_b = changed_world(env_a, task)
        stream = practice(split, index, practice_pairs)
        fits = {}
        for label, env in (("standard", env_a), ("changed", env_b)):
            t0 = time.process_time()
            model = FeatureModelAgent(0)
            for item, op in stream:
                model.observe(item, op, env.apply(item, op))
            model.prepare()
            fits[label] = (model, time.process_time() - t0)
            model_cpu += fits[label][1]
        old_model, new_model = fits["standard"][0], fits["changed"][0]
        for item in items():
            for op in range(OPS):
                old_prediction = old_model.predict(item, op)
                new_prediction = new_model.predict(item, op)
                checks["prediction_pairs"] += 1
                checks["standard_learned_mismatches"] += old_prediction != env_a.apply(item, op)
                checks["changed_stale_mismatches"] += old_prediction != env_b.apply(item, op)
                checks["changed_adapted_mismatches"] += new_prediction != env_b.apply(item, op)
        stale = None
        for dynamics, env, label, prior_exp, shifted in (
                ("standard", env_a, "standard", 0, False),
                ("changed", env_b, "changed", practice_pairs, True)):
            model, fit_cpu = fits[label]
            fit_us = fit_cpu * 1e6
            item_next, cache = model_transitions(model.predict, task)
            nexts, features = state_tables(item_next, task, max_level)
            acts = base_actions(nexts, cache, max_level)
            table, psi_times = successors(nexts, acts, features)
            true_next, true_cache = model_transitions(env.apply, task)
            true_nexts, _ = state_tables(true_next, task, max_level)
            if not shifted:
                stale = (nexts, table, cache, psi_times, model, fit_cpu)
            for weight_index, (weight_name, weights) in enumerate(SF2_WEIGHTS):
                plans = {n: {"strategy": n, "cache": cache, "model_cpu_us": fit_us}
                         for n in CURRENT}
                plans["weighted_plan"] = {"strategy": "weighted_plan", "cache": cache,
                                          "model_cpu_us": fit_us}
                plans["need0"] = {"action_map": acts["need0"], "cache": cache,
                                  "model_cpu_us": fit_us}
                plans["need1"] = {"action_map": acts["need1"], "cache": cache,
                                  "model_cpu_us": fit_us}
                solve = {}
                for name, bases in (("sf_plan", ("plan",)), ("sf_greedy", ("greedy",)),
                                    ("sf_gpi", BASES)):
                    t0 = time.process_time()
                    amap = gpi_policy(nexts, table, bases, weights)
                    solve[name] = time.process_time() - t0
                    plans[name] = {"action_map": amap, "cache": cache, "bases": bases,
                                   "model_cpu_us": fit_us}
                t0 = time.process_time()
                oracle_layers = value_layers(true_nexts, features, weights, ticks)
                solve["oracle"] = time.process_time() - t0
                plans["oracle"] = {"layers": oracle_layers, "cache": true_cache,
                                   "privileged": True, "model_cpu_us": 0.0}
                t0 = time.process_time()
                training_seed = index * 1009 + weight_index * 17 + (5000 if shifted else 0)
                q_policy, _ = q_learning(env, task, cache, weights, training_seed, ticks,
                                         max_level)
                solve["value_scratch"] = time.process_time() - t0
                plans["value_scratch"] = {"action_map": q_policy, "cache": cache,
                                          "model_cpu_us": fit_us}
                if shifted and stale is not None:
                    s_nexts, s_table, s_cache, s_times, _, _ = stale
                    t0 = time.process_time()
                    amap = gpi_policy(s_nexts, s_table, BASES, weights)
                    solve["sf_stale"] = time.process_time() - t0
                    plans["sf_stale"] = {"action_map": amap, "cache": s_cache, "bases": BASES,
                                         "stale": "model", "model_cpu_us": 0.0}
                    t0 = time.process_time()
                    amap = gpi_policy(nexts, s_table, BASES, weights)
                    solve["sf_tables_stale"] = time.process_time() - t0
                    plans["sf_tables_stale"] = {"action_map": amap, "cache": cache,
                                                "bases": BASES, "stale": "tables",
                                                "model_cpu_us": fit_us}
                for seed in rollout_seeds:
                    for name, spec in plans.items():
                        t0 = time.process_time()
                        out = rollout(env, task, spec["cache"], weights,
                                      strategy=spec.get("strategy"),
                                      action_map=spec.get("action_map"),
                                      layers=spec.get("layers"), seed=seed,
                                      ticks=ticks, max_level=max_level,
                                      return_components=return_components)
                        rows.append({
                            "world": index, "rollout_seed": seed, "dynamics": dynamics,
                            "weight": weight_name, "strategy": name, **out,
                            "privileged": bool(spec.get("privileged")), "replays": 0,
                            "solve_cpu_us": solve.get(name, 0.0) * 1e6,
                            "act_cpu_us": (time.process_time() - t0) * 1e6,
                            "peak_rss_kib": _peak_rss_kib(),
                            **_metrics2(name, len(nexts), ticks, practice_pairs, prior_exp,
                                        spec.get("psi_times", psi_times),
                                        spec.get("bases", ()), spec.get("stale"),
                                        spec.get("model_cpu_us", 0.0))})
    summary = summarize(rows, rollout_seeds, SF2_STRATEGIES + SF2_STALE,
                        SF2_WEIGHTS, SF2_METRICS, ("standard", "changed"))
    calibration = {}
    for dynamics in ("standard", "changed"):
        for weight_name, _ in SF2_WEIGHTS:
            cell = {r["strategy"]: r["score"] for r in summary
                    if r["dynamics"] == dynamics and r["weight"] == weight_name}
            if "oracle" not in cell:
                continue
            entry = {"oracle": cell["oracle"], "oracle_below_one": cell["oracle"] < 1.0,
                     "transfer_weight": weight_name in SF2_TRANSFER_WEIGHTS,
                     "sf_gpi": cell.get("sf_gpi"), "plan": cell.get("plan"),
                     "weighted_plan": cell.get("weighted_plan"),
                     "need0": cell.get("need0"), "need1": cell.get("need1"),
                     "value_scratch": cell.get("value_scratch"), "random": cell.get("random")}
            if dynamics == "changed":
                entry["sf_stale"] = cell.get("sf_stale")
                entry["sf_tables_stale"] = cell.get("sf_tables_stale")
            for right in ("plan", "weighted_plan", "need0", "need1", "value_scratch"):
                if cell.get("sf_gpi") is not None and cell.get(right) is not None:
                    gap = cell["sf_gpi"] - cell[right]
                    entry[f"sf_gpi_minus_{right}"] = gap
                    entry[f"inconclusive_sf_gpi_vs_{right}"] = abs(gap) < 0.2
            calibration[f"{dynamics}/{weight_name}"] = entry
    return {"split": split, "worlds": worlds, "rollout_seeds": list(rollout_seeds),
            "practice": practice_pairs, "ticks": ticks, "max_level": max_level,
            "gamma": GAMMA, "weights": {n: list(w) for n, w in SF2_WEIGHTS},
            "transfer_weights": list(SF2_TRANSFER_WEIGHTS),
            "sanity_weights": list(SF2_SANITY_WEIGHTS), "bases": list(BASES),
            "strategies": list(SF2_STRATEGIES), "replays": 0,
            "model_experiences": practice_pairs, "model_cpu_us": model_cpu * 1e6,
            "peak_rss_kib": _peak_rss_kib(), "model_checks": checks,
            "cpu_s": time.process_time() - started,
            "results": rows, "summary": summary, "calibration": calibration}


def summarize(rows, rollout_seeds, strategies=None, weights=None, metrics=METRICS,
              dynamics_names=("standard", "shifted")):
    """Per-rollout-seed mean over worlds, then the median over seeds."""
    strategies = STRATEGIES + SHIFTED if strategies is None else strategies
    weights = WEIGHTS if weights is None else weights
    groups = {}
    for row in rows:
        groups.setdefault((row["dynamics"], row["weight"], row["strategy"]), []).append(row)
    summary = []
    for dynamics in dynamics_names:
        for weight_name, _ in weights:
            for name in [n for n in strategies
                         if (dynamics, weight_name, n) in groups]:
                data = groups[(dynamics, weight_name, name)]
                per_seed = [{key: sum(r[key] for r in runs) / len(runs) for key in metrics}
                            for seed in rollout_seeds
                            if (runs := [r for r in data if r["rollout_seed"] == seed])]
                entry = {"dynamics": dynamics, "weight": weight_name, "strategy": name,
                         "runs": len(data), "privileged": name == "oracle"}
                entry.update({key: median([p[key] for p in per_seed]) for key in metrics})
                summary.append(entry)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.skill_sf", description=__doc__)
    parser.add_argument("--experiment", choices=("sf", "sf2"), default="sf")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--rollout-seeds", "--seeds", dest="rollout_seeds", default="0,1,2")
    parser.add_argument("--practice", type=int, default=PRACTICE)
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--max-level", type=int, default=PILOT_MAX_LEVEL)
    parser.add_argument("--out", required=True)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        seeds = [int(part) for part in args.rollout_seeds.split(",") if part.strip()]
        run = evaluate_sf2 if args.experiment == "sf2" else evaluate
        report = run(args.split, args.worlds, seeds, args.practice, args.ticks, args.max_level)
    except ValueError as error:
        print(f"lab.skill_sf: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
