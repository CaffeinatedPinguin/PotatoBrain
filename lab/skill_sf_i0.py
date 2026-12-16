"""SF integrated into the I0 resident needs source (val only, not citable).

Thin wrapper over ``lab.skill_i0`` and ``lab.skill_sf*``: the same I0 feature model and
shared per-tick node budget, a resumable SF table solve/refresh job, need choice under
changing weights, cost measurement, feature extension and save/resume. ``oracle`` is a
marked true-rule ceiling (evaluation only) and ``test`` is refused.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

from lab import skill_i0, skill_sf, skill_sf_dynamic
from lab.env import SPLITS, derive_seed
from lab.skill import BITS, OPS, world
from lab.skill_i0 import BUDGET, I0Agent, _needs_phase, _PathMeter
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import NeedsTask, PRACTICE, TICKS, needs_task, refill_plan, select_need
from lab.skill_tasks import practice

GAMMA, BASES = skill_sf.GAMMA, skill_sf.BASES
MAX_LEVEL = skill_sf.PILOT_MAX_LEVEL
W_BEFORE, W_AFTER = skill_sf_dynamic.W_BEFORE, skill_sf_dynamic.W_AFTER
CHANGE_JITTER = skill_sf_dynamic.CHANGE_JITTER
ARMS = ("sf_i0", "fixed", "weighted_plan", "need0", "need1", "replan", "oracle")
TRACKER_ARMS = ("sf_i0", "weighted_plan", "replan")
OLD_WEIGHTS = {name: tuple(w) for name, w in skill_sf.WEIGHTS}
METRICS = (
    "score", "alive", "failures", "refills", "unknown", "experiences", "replays",
    "model_updates", "updates", "shared_updates", "revalue_cells", "revalue_updates",
    "memory_cells", "state_bytes", "model_cpu_us", "prep_cpu_us", "solve_cpu_us",
    "revalue_cpu_us", "initial_revalue_cpu_us", "act_cpu_us", "cpu_us_mean",
    "cpu_us_max", "plan_nodes", "nodes_per_tick", "nodes_max_per_tick",
    "combined_nodes_max_per_tick", "sf_nodes_total", "sf_nodes_max_per_tick",
    "fallback_ticks", "weight_changes", "peak_rss_kib")
HARD_WEIGHTS = (0.0, 1.0, 1.0)
LOCAL_HORIZON = 8
SCALING_LEVELS = (1, 2, 3, 4)
HARD_ARMS = ("sf_i0", "weighted_plan", "fixed", "replan", "oracle")
BUDGET_KEYS = ("prep", "solve", "gpi", "update")


def _extend():
    from lab import skill_sf_extend
    return skill_sf_extend


def _check(split, index=0):
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; only val is screened")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def _peak_rss_kib():
    """Process high-water RSS; /proc avoids inheriting a forked parent's ru_maxrss floor."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except ImportError:
        return 0


def _table_bytes(tables):
    return len(json.dumps(tables, separators=(",", ":")))


def _table_cells(tables, states):
    return sum(len(vec) for name in tables for vec in tables[name]) + states


class SFI0Agent(I0Agent):
    """I0 resident plus a resumable successor-feature job sharing its per-tick budget."""
    def __init__(self, model, seed=0, budget=BUDGET):
        super().__init__(model, seed, budget)
        self.sf_max_level = MAX_LEVEL
        self.sf_cache = self.sf_nexts = self.sf_features = self.sf_actions = None
        self.sf_tables = self.sf_job = self.sf_policy = None
        self.sf_bases = tuple(BASES)
        self.sf_states = self.sf_dim = 0
        self.sf_ready = False
        self.sf_weights = self.sf_pending_weights = None
        self.sf_prep_cpu_us = self.sf_solve_cpu_us = self.sf_revalue_cpu_us = 0.0
        self.sf_solve_nodes = self.sf_solve_steps = self.sf_nodes_max_per_tick = 0
        self.sf_last_tick_nodes = self.sf_revalue_cells = self.sf_revalue_updates = 0
        self.sf_updates = self.sf_shared_updates = self.sf_prepared = 0
        self.sf_task = self.sf_budget = self.sf_budget_weights = None
        self.sf_invalidations = self.sf_budget_nodes = self.sf_budget_max_per_tick = 0
        self.sf_budget_breakdown = {key: 0 for key in BUDGET_KEYS}
        self.sf_budget_cpu_us = {key: 0.0 for key in BUDGET_KEYS}

    def attach_sf(self, bundle, solve, weights=None):
        self.sf_cache, self.sf_nexts = bundle["cache"], bundle["nexts"]
        self.sf_features, self.sf_actions = bundle["features"], bundle["actions"]
        self.sf_states, self.sf_dim = bundle["states"], bundle["dim"]
        self.sf_tables, self.sf_ready, self.sf_job = solve["tables"], True, None
        self.sf_prep_cpu_us = bundle["prep_cpu_us"]
        self.sf_solve_cpu_us = solve["solve_cpu_us"]
        self.sf_solve_nodes = solve["solve_nodes"]
        self.sf_solve_steps = 1 if solve["solve_nodes"] else 0
        self.sf_updates = self.sf_states
        self.sf_shared_updates = len(self.sf_bases) * self.sf_states * self.sf_dim
        self.sf_prepared += 1
        if weights is not None:
            self.set_sf_weights(weights)

    def prepare_sf(self, task, weights=None, bundle=None, max_level=None):
        max_level = self.sf_max_level if max_level is None else max_level
        self.sf_task = task
        self.sf_budget_weights = None if weights is None else tuple(weights)
        if bundle is None:
            bundle = _model_bundle(self.predict, task, max_level)
        self.sf_prep_cpu_us = bundle["prep_cpu_us"]
        self.sf_cache, self.sf_nexts = bundle["cache"], bundle["nexts"]
        self.sf_features, self.sf_actions = bundle["features"], bundle["actions"]
        self.sf_states, self.sf_dim = bundle["states"], bundle["dim"]
        self.sf_bases, self.sf_ready, self.sf_tables = tuple(BASES), False, None
        self.sf_policy = self.sf_weights = None
        self.sf_pending_weights = None if weights is None else tuple(weights)
        self.sf_job = skill_sf.SuccessorSolveSet(
            self.sf_nexts, self.sf_actions, self.sf_features, self.sf_bases)
        self.sf_prepared += 1
        return self.sf_job

    def step_sf(self, budget):
        job = self.sf_job
        if job is None or job.done:
            self.sf_last_tick_nodes = 0
            return 0
        started = time.process_time_ns()
        job.step(budget)
        used = job.last_nodes
        self.sf_solve_cpu_us += (time.process_time_ns() - started) / 1000.0
        self.sf_solve_nodes += used
        self.sf_solve_steps += 1
        self.sf_nodes_max_per_tick = max(self.sf_nodes_max_per_tick, used)
        self.sf_last_tick_nodes = used
        if job.done:
            self.sf_tables, self.sf_ready, self.sf_job = job.tables, True, None
            self.sf_updates += self.sf_states
            self.sf_shared_updates += len(self.sf_bases) * self.sf_states * self.sf_dim
            pending, self.sf_pending_weights = self.sf_pending_weights, None
            if pending is not None:
                self.set_sf_weights(pending)
        return used

    def set_sf_weights(self, weights):
        weights = tuple(weights)
        if not self.sf_ready or self.sf_tables is None:
            self.sf_pending_weights = weights
            return None
        started = time.process_time_ns()
        policy = skill_sf.gpi_policy(self.sf_nexts, self.sf_tables, self.sf_bases, weights)
        self.sf_revalue_cpu_us += (time.process_time_ns() - started) / 1000.0
        self.sf_revalue_cells += self.sf_states
        self.sf_revalue_updates += 1
        self.sf_policy, self.sf_weights = list(policy), weights
        return self.sf_policy

    def prepare_sf_budget(self, task, weights=HARD_WEIGHTS, max_level=None):
        """Start a resumable SF job covering model preparation, solve, GPI and updates."""
        max_level = self.sf_max_level if max_level is None else max_level
        self.sf_task, self.sf_budget_weights = task, tuple(weights)
        self.sf_budget = BudgetSFJob(self.predict, task, max_level, self.sf_bases, weights)
        self.sf_ready, self.sf_tables, self.sf_policy = False, None, None
        return self.sf_budget

    def step_sf_budget(self, budget):
        job = self.sf_budget
        if job is None or job.done:
            self.sf_last_tick_nodes = 0
            return 0
        job.step(max(0, budget))
        self.sf_last_tick_nodes = job.last_nodes
        self.sf_budget_nodes += job.last_nodes
        self.sf_budget_max_per_tick = max(self.sf_budget_max_per_tick, job.last_nodes)
        for key in BUDGET_KEYS:
            self.sf_budget_breakdown[key] += job.last_breakdown[key]
            self.sf_budget_cpu_us[key] += job.last_cpu_ns[key] / 1000.0
        if job.done and not self.sf_ready:
            self.sf_tables, self.sf_policy, self.sf_ready = job.tables, list(job.policy), True
            self.sf_cache, self.sf_nexts = job.transitions.cache, job.states.nexts
            self.sf_features, self.sf_actions = job.states.features, job.actions.actions
            self.sf_states, self.sf_dim = len(job.states.nexts), len(job.states.features[0])
        return job.last_nodes

    def _invalidate_sf(self):
        if self.sf_budget is not None:
            self.sf_budget.restart()
            self.sf_ready, self.sf_tables, self.sf_policy = False, None, None
            self.sf_invalidations += 1
        elif self.sf_job is not None or self.sf_tables is not None:
            self.sf_ready, self.sf_tables, self.sf_policy = False, None, None
            self.sf_invalidations += 1
            if self.sf_task is not None:
                weights = self.sf_pending_weights or self.sf_budget_weights or self.sf_weights
                self.prepare_sf(self.sf_task, weights=weights)

    def observe(self, item, op, result):
        before_cur, before_models, old = self._knowledge(item, op)
        super().observe(item, op, result)
        after_cur, after_models, _ = self._knowledge(item, op)
        if (before_cur != after_cur or before_models != after_models
                or (old is not None and old != result)):
            self._invalidate_sf()

    def decide(self, item, goal):
        self.sf_last_tick_nodes = 0
        return super().decide(item, goal)

    def _before_search(self, budget):
        if self.sf_job is None:
            self.sf_last_tick_nodes = 0
            return budget
        used = self.step_sf(budget)
        return budget - used


def _model_bundle(predict, task, max_level):
    started = time.process_time_ns()
    item_next, cache = skill_sf.model_transitions(predict, task)
    nexts, features = skill_sf.state_tables(item_next, task, max_level)
    raw = skill_sf.base_actions(nexts, cache, max_level)
    actions = {name: tuple(raw[name]) for name in BASES}
    return {"cache": cache, "nexts": nexts, "features": features, "actions": actions,
            "states": len(nexts), "dim": len(features[0]),
            "prep_cpu_us": (time.process_time_ns() - started) / 1000.0}


class BudgetSFJob:
    """One resumable SF job whose prep, solve, GPI and update stages share a node budget."""
    def __init__(self, predict, task, max_level=MAX_LEVEL, bases=BASES, weights=None):
        self.predict, self.task, self.max_level = predict, task, max_level
        self.bases, self.weights = tuple(bases), tuple(weights or (0.0, 1.0, 0.0))
        self.nodes = {key: 0 for key in BUDGET_KEYS}
        self.cpu_ns = {key: 0 for key in BUDGET_KEYS}
        self.last_nodes = self.last_breakdown = self.last_cpu_ns = None
        self.generation = self.ticks = 0
        self._update_pending = self._update_cpu_pending_ns = 0
        self.restart()

    def restart(self):
        started = time.process_time_ns()
        self.stage = "transitions"
        self.transitions = skill_sf.TransitionJob(self.predict, self.task)
        self.item_next = self.states = self.actions = self.solve = self.gpi = None
        self.tables = self.policy = None
        self.done, self.generation = False, getattr(self, "generation", 0) + 1
        if self.generation > 1:
            self._update_pending += 1
            self._update_cpu_pending_ns += time.process_time_ns() - started

    def _stage_step(self, budget):
        if self.stage == "transitions":
            self.transitions.step(budget)
            return self.transitions.last_nodes
        if self.stage == "states":
            self.states.step(budget)
            return self.states.last_nodes
        if self.stage == "actions":
            self.actions.step(budget)
            return self.actions.last_nodes
        if self.stage == "solve":
            self.solve.step(budget)
            return self.solve.last_nodes
        self.gpi.step(budget)
        return self.gpi.last_nodes

    def _finish_stage(self):
        if self.stage == "transitions" and self.transitions.done:
            self.item_next = self.transitions.item_next
            self.states = skill_sf.StateTableJob(self.item_next, self.task, self.max_level)
            self.stage = "states"
        if self.stage == "states" and self.states.done:
            self.actions = skill_sf.BaseActionJob(
                self.states.nexts, self.transitions.cache, self.max_level)
            self.stage = "actions"
        if self.stage == "actions" and self.actions.done:
            self.solve = skill_sf.SuccessorSolveSet(
                self.states.nexts, self.actions.actions, self.states.features, self.bases)
            self.stage = "solve"
        if self.stage == "solve" and self.solve.done:
            self.tables = self.solve.tables
            self.gpi = skill_sf.GPISolve(
                self.states.nexts, self.tables, self.bases, self.weights)
            self.stage = "gpi"
        if self.stage == "gpi" and self.gpi.done:
            self.policy, self.done = self.gpi.policy, True

    def step(self, budget):
        breakdown, cpu_ns = {key: 0 for key in BUDGET_KEYS}, {key: 0 for key in BUDGET_KEYS}
        used = 0
        if self._update_pending and used < budget:
            charged = min(self._update_pending, budget - used)
            self._update_pending -= charged
            cpu_ns["update"] += self._update_cpu_pending_ns
            self._update_cpu_pending_ns = 0
            breakdown["update"] += charged
            used += charged
        while used < budget and not self.done:
            self._finish_stage()
            if self.done:
                break
            label = "prep" if self.stage in ("transitions", "states", "actions") else self.stage
            started = time.process_time_ns()
            spent = self._stage_step(budget - used)
            cpu_ns[label] += time.process_time_ns() - started
            if spent == 0:
                break
            breakdown[label] += spent
            used += spent
        self.last_nodes, self.last_breakdown, self.last_cpu_ns = used, breakdown, cpu_ns
        self.ticks += 1
        for key in BUDGET_KEYS:
            self.nodes[key] += breakdown[key]
            self.cpu_ns[key] += cpu_ns[key]
        return self.done


def job_state(job):
    """Plain, save-whitelisted snapshot of a ``BudgetSFJob`` (no job objects stored)."""
    data = {
        "task": [list(job.task.start), list(job.task.bits)],
        "max_level": job.max_level, "bases": list(job.bases),
        "weights": list(job.weights), "nodes": dict(job.nodes),
        "cpu_ns": dict(job.cpu_ns), "last_nodes": job.last_nodes,
        "last_breakdown": None if job.last_breakdown is None else dict(job.last_breakdown),
        "last_cpu_ns": None if job.last_cpu_ns is None else dict(job.last_cpu_ns),
        "generation": job.generation, "ticks": job.ticks,
        "update_pending": job._update_pending,
        "update_cpu_pending_ns": job._update_cpu_pending_ns,
        "stage": job.stage, "done": job.done, "item_next": job.item_next,
        "tables": job.tables, "policy": job.policy, "solve": job.solve,
        "transitions": None, "states": None, "actions": None, "gpi": None,
    }
    if job.transitions is not None:
        t = job.transitions
        data["transitions"] = {
            "cache": t.cache, "item_next": t.item_next, "code": t.code,
            "need": t.need, "row": t.row, "last_nodes": t.last_nodes,
            "done": t.done}
    if job.states is not None:
        s = job.states
        data["states"] = {
            "item_next": s.item_next, "count": s.count, "level2": s.level2,
            "total": s.total, "nexts": s.nexts, "features": s.features,
            "first": s.first, "second": s.second, "index": s.index,
            "last_nodes": s.last_nodes, "done": s.done}
    if job.actions is not None:
        a = job.actions
        data["actions"] = {
            "nexts": a.nexts, "cache": a.cache, "count": a.count,
            "level2": a.level2, "actions": a.actions, "lengths": a.lengths,
            "code": a.code, "index": a.index, "last_nodes": a.last_nodes,
            "done": a.done}
    if job.gpi is not None:
        g = job.gpi
        data["gpi"] = {
            "nexts": g.nexts, "tables": g.tables, "weights": list(g.weights),
            "policy": g.policy, "index": g.index, "done": g.done,
            "last_nodes": g.last_nodes}
    return data


def job_from_state(data, predict):
    """Rebuild a transient ``BudgetSFJob`` from ``job_state`` using this predict."""
    job = BudgetSFJob.__new__(BudgetSFJob)
    job.predict = predict
    job.task = NeedsTask(tuple(data["task"][0]), tuple(data["task"][1]))
    job.max_level, job.bases = data["max_level"], tuple(data["bases"])
    job.weights = tuple(data["weights"])
    job.nodes, job.cpu_ns = dict(data["nodes"]), dict(data["cpu_ns"])
    job.last_nodes = data["last_nodes"]
    job.last_breakdown = (None if data["last_breakdown"] is None
                          else dict(data["last_breakdown"]))
    job.last_cpu_ns = (None if data["last_cpu_ns"] is None
                       else dict(data["last_cpu_ns"]))
    job.generation, job.ticks = data["generation"], data["ticks"]
    job._update_pending = data["update_pending"]
    job._update_cpu_pending_ns = data["update_cpu_pending_ns"]
    job.stage, job.done = data["stage"], data["done"]
    job.item_next, job.tables, job.policy = (
        data["item_next"], data["tables"], data["policy"])
    job.transitions = job.states = job.actions = job.solve = job.gpi = None
    job.solve = data["solve"]
    t = data["transitions"]
    if t is not None:
        obj = skill_sf.TransitionJob.__new__(skill_sf.TransitionJob)
        obj.predict, obj.task, obj.cache = predict, job.task, t["cache"]
        obj.item_next, obj.code, obj.need = t["item_next"], t["code"], t["need"]
        obj.row, obj.last_nodes, obj.done = t["row"], t["last_nodes"], t["done"]
        if hasattr(obj.cache, "predict"):
            obj.cache.predict = predict
        owner = getattr(predict, "__self__", None)
        if owner is not None:
            obj.cache.owner = owner
        job.transitions = obj
    s = data["states"]
    if s is not None:
        obj = skill_sf.StateTableJob.__new__(skill_sf.StateTableJob)
        for name in ("item_next", "count", "level2", "total", "nexts", "features",
                     "first", "second", "index", "last_nodes", "done"):
            setattr(obj, name, s[name])
        obj.max_level = data["max_level"]
        job.states = obj
    a = data["actions"]
    if a is not None:
        obj = skill_sf.BaseActionJob.__new__(skill_sf.BaseActionJob)
        obj.nexts, obj.cache, obj.count = a["nexts"], a["cache"], a["count"]
        if job.transitions is not None:
            obj.cache = job.transitions.cache
        obj.level2, obj.actions, obj.lengths = a["level2"], a["actions"], a["lengths"]
        obj.code, obj.index = a["code"], a["index"]
        obj.last_nodes, obj.done = a["last_nodes"], a["done"]
        job.actions = obj
    g = data["gpi"]
    if g is not None:
        obj = skill_sf.GPISolve.__new__(skill_sf.GPISolve)
        obj.nexts, obj.tables, obj.weights = g["nexts"], g["tables"], tuple(g["weights"])
        obj.policy, obj.index = g["policy"], g["index"]
        obj.done, obj.last_nodes = g["done"], g["last_nodes"]
        job.gpi = obj
    return job


def job_weights(state, weights, predict):
    """Change only the requested reward weights of a pending job (reuse tables)."""
    job = job_from_state(state, predict)
    job.weights = tuple(weights)
    if job.stage == "gpi":
        job.gpi = skill_sf.GPISolve(
            job.states.nexts, job.tables, job.bases, job.weights)
        job.policy, job.done = None, False
    return job_state(job)


def coupled_needs_task(env, split, index, max_level=MAX_LEVEL, attempts=32):
    """Seeded hard needs task: shorter refill path incidentally refills the other need.

    Falls back to ``needs_task`` when no coupled pair is found; ``coupled`` reports which.
    """
    rng = random.Random(derive_seed("skill-sf-i0-coupled", split, index))
    for _ in range(attempts):
        start = tuple(rng.randrange(2) for _ in range(BITS))
        plans = {}
        for bit in range(BITS):
            if start[bit] != 0:
                continue
            path, _ = refill_plan(env.apply, start, bit)
            if path is not None:
                plans[bit] = path
        bits = sorted(plans)
        for i, b0 in enumerate(bits):
            for b1 in bits[i + 1:]:
                for first, second in ((b0, b1), (b1, b0)):
                    if len(plans[first]) >= len(plans[second]):
                        continue
                    cur, flips_second = start, False
                    for op in plans[first]:
                        nxt = env.apply(cur, op)
                        flips_second = flips_second or (cur[second] == 0 and nxt[second] == 1)
                        cur = nxt
                    if not flips_second or cur[first] != 1:
                        continue
                    cur2, flips_first = start, False
                    for op in plans[second]:
                        nxt = env.apply(cur2, op)
                        flips_first = flips_first or (cur2[first] == 0 and nxt[first] == 1)
                        cur2 = nxt
                    if not flips_first:
                        return NeedsTask(start, (first, second)), True
    return needs_task(split, index), False


def _solve_full(bundle):
    """Synchronous reference solve for diagnostics/controls only; resident paths use BudgetSFJob."""
    job = skill_sf.SuccessorSolveSet(
        bundle["nexts"], bundle["actions"], bundle["features"], BASES)
    started = time.process_time_ns()
    while not job.done:
        job.step(max(1, len(bundle["nexts"]) * max(1, len(BASES))))
    return {"tables": job.tables, "solve_nodes": job.total_nodes,
            "solve_cpu_us": (time.process_time_ns() - started) / 1000.0}


def _observe_stream(model, env, stream):
    updates = 0
    for item, op in stream:
        old = model._results.get(op, {}).get(item)
        model.observe(item, op, env.apply(item, op))
        updates += int(old != model._results[op][item])
    model.prepare()
    return updates


class NeedsArmSource:
    """Need choice for one arm plus changing-weight tracker and source metrics."""
    def __init__(self, arm, ticks, change_tick, max_level=MAX_LEVEL,
                 before=W_BEFORE, after=W_AFTER):
        self.arm, self.ticks, self.change_tick = arm, ticks, change_tick
        self.max_level, self.before, self.after = max_level, tuple(before), tuple(after)
        self.tracker = skill_sf_dynamic.PriorityTracker() if arm in TRACKER_ARMS else None
        self.weights = tuple(before)
        self.score_sum = 0.0
        self.weight_changes = self.fallback_ticks = 0
        self.initial_solve_cpu_us = self.revalue_cpu_us = 0.0
        self.revalue_cells = self.replan_cells = self.states = 0
        self.layers = None
        self.sf_nodes_total = self.sf_nodes_max_per_tick = 0
        self.combined_nodes_max_per_tick = self.last_revalue_ns = 0

    def bind(self, agent, true_nexts=None, true_features=None):
        if self.arm == "replan":
            self.states = len(agent.sf_nexts)
            started = time.process_time_ns()
            self.layers = skill_sf.value_layers(
                agent.sf_nexts, agent.sf_features, self.before, self.ticks)
            self.initial_solve_cpu_us = (time.process_time_ns() - started) / 1000.0
        elif self.arm == "oracle":
            self.states = len(true_nexts)
            started = time.process_time_ns()
            self.layers = skill_sf_dynamic._scheduled_layers(
                true_nexts, true_features, self.before, self.after, self.change_tick, self.ticks)
            self.initial_solve_cpu_us = (time.process_time_ns() - started) / 1000.0

    def _state(self, item, pre_levels):
        count = self.max_level + 1
        return skill_sf._code(item) * count * count + pre_levels[0] * count + pre_levels[1]

    def choose(self, agent, task, item, levels, pre_levels, lengths, paths, rng, turn, tick,
               path_nodes=0):
        self.last_revalue_ns = 0
        self.combined_nodes_max_per_tick = max(
            self.combined_nodes_max_per_tick, path_nodes)
        phi = (int(levels[0] > 0 and levels[1] > 0), int(levels[0] > 0), int(levels[1] > 0))
        true_weight = self.before if tick < self.change_tick else self.after
        reward = skill_sf_dynamic._weighted(phi, true_weight)
        self.score_sum += reward
        if self.tracker is not None and self.tracker.observe(phi, reward):
            self.weights = self.tracker.weights()
            self.weight_changes += 1
            if self.arm == "sf_i0":
                before_cells = agent.sf_revalue_cells
                started = time.process_time_ns()
                agent.set_sf_weights(self.weights)
                elapsed = time.process_time_ns() - started
                self.last_revalue_ns += elapsed
                self.revalue_cpu_us += elapsed / 1000.0
                self.revalue_cells += agent.sf_revalue_cells - before_cells
            elif self.arm == "replan":
                remaining = self.ticks - tick
                started = time.process_time_ns()
                self.layers = skill_sf.value_layers(
                    agent.sf_nexts, agent.sf_features, self.weights, ticks=remaining)
                elapsed = time.process_time_ns() - started
                self.last_revalue_ns += elapsed
                self.revalue_cpu_us += elapsed / 1000.0
                self.replan_cells += self.states * remaining
        if self.arm in ("sf_i0", "sf_budget"):
            sf_used = 0
            if self.arm == "sf_i0" and agent.sf_job is not None and not agent.sf_job.done:
                remaining = max(0, agent.budget - path_nodes)
                if remaining > 0:
                    sf_used = agent.step_sf(remaining)
            elif self.arm == "sf_budget" and agent.sf_budget is not None and not agent.sf_budget.done:
                remaining = max(0, agent.budget - path_nodes)
                if remaining > 0:
                    sf_used = agent.step_sf_budget(remaining)
            self.sf_nodes_total += sf_used
            self.sf_nodes_max_per_tick = max(self.sf_nodes_max_per_tick, sf_used)
            self.combined_nodes_max_per_tick = max(
                self.combined_nodes_max_per_tick, path_nodes + sf_used)
            if agent.sf_ready and agent.sf_policy is not None:
                return agent.sf_policy[self._state(item, pre_levels)]
            self.fallback_ticks += 1
            if self.arm == "sf_budget":
                return skill_sf.weighted_plan_target(levels, lengths, self.weights)
            return select_need("fixed", levels, lengths, rng, turn)
        if self.arm == "fixed":
            return select_need("fixed", levels, lengths, rng, turn)
        if self.arm == "need0":
            return 0
        if self.arm == "need1":
            return 1
        if self.arm == "weighted_plan":
            return skill_sf.weighted_plan_target(levels, lengths, self.weights)
        remaining = self.ticks - tick
        return self.layers[remaining - 1][self._state(item, pre_levels)]


def _run_needs(arm, model, env, task, split, index, seed, ticks, max_level, change_tick,
               bundle=None, solve=None, true_nexts=None, true_features=None,
               model_cpu_us=0.0, practice_pairs=PRACTICE, before=W_BEFORE, after=W_AFTER,
               override_task=False, budget=None):
    if arm == "oracle":
        agent = SFI0Agent(skill_i0.TrueRules(env), seed=seed, budget=budget or BUDGET)
    else:
        agent = SFI0Agent(model, seed=seed, budget=budget or BUDGET)
    initial_revalue_cpu_us = 0.0
    if arm == "sf_i0":
        agent.attach_sf(bundle, solve, weights=before)
        initial_revalue_cpu_us = agent.sf_revalue_cpu_us
    elif arm == "sf_budget":
        agent.prepare_sf_budget(task, weights=before, max_level=max_level)
    elif arm == "replan":
        agent.sf_cache, agent.sf_nexts = bundle["cache"], bundle["nexts"]
        agent.sf_features, agent.sf_actions = bundle["features"], bundle["actions"]
        agent.sf_states, agent.sf_dim = bundle["states"], bundle["dim"]
        agent.sf_prep_cpu_us = bundle["prep_cpu_us"]
    source = NeedsArmSource(arm, ticks, change_tick, max_level, before, after)
    source.bind(agent, true_nexts, true_features)
    meter, path_meter = [], _PathMeter()
    original_needs_task = skill_i0.needs_task
    if override_task:
        skill_i0.needs_task = lambda _split, _index: task
    try:
        result = _needs_phase(agent, env, split, index, seed, meter, path_meter,
                              source=source, ticks=ticks, max_level=max_level)
    finally:
        skill_i0.needs_task = original_needs_task
    fields = path_meter.fields()
    states = bundle["states"] if bundle is not None else (len(true_nexts) if true_nexts else 0)
    dim = bundle["dim"] if bundle is not None else 0
    if arm == "sf_i0":
        cells = _table_cells(solve["tables"], states)
        solve_cpu_us, revalue_cpu_us = solve["solve_cpu_us"], source.revalue_cpu_us
        revalue_cells = agent.sf_revalue_cells
        updates = states
        shared_updates = len(BASES) * states * dim
        state_bytes = _table_bytes(solve["tables"])
    elif arm == "sf_budget":
        cells = _table_cells(agent.sf_tables, states) if agent.sf_tables is not None else 0
        solve_cpu_us = agent.sf_budget_cpu_us["solve"]
        revalue_cpu_us = agent.sf_budget_cpu_us["gpi"]
        revalue_cells = agent.sf_states if agent.sf_ready else 0
        updates = agent.sf_states if agent.sf_ready else 0
        shared_updates = len(BASES) * agent.sf_states * dim if agent.sf_ready else 0
        state_bytes = _table_bytes(agent.sf_tables) if agent.sf_tables is not None else 0
    elif arm == "replan":
        solve_cpu_us, revalue_cpu_us = source.initial_solve_cpu_us, source.revalue_cpu_us
        revalue_cells = source.replan_cells
        cells, updates, shared_updates, state_bytes = states * ticks, 0, 0, 0
    elif arm == "oracle":
        solve_cpu_us, revalue_cpu_us = source.initial_solve_cpu_us, 0.0
        revalue_cells = 0
        cells, updates, shared_updates, state_bytes = states * ticks, states * ticks, 0, 0
    else:
        solve_cpu_us = revalue_cpu_us = 0.0
        revalue_cells = updates = shared_updates = cells = state_bytes = 0
    cpu = [value / 1000.0 for value in meter]
    return {
        "arm": arm, "world": index, "seed": seed, "change_tick": change_tick,
        "change_phase": skill_sf_dynamic._phase(change_tick, ticks, CHANGE_JITTER),
        "privileged": arm == "oracle",
        "score": source.score_sum / ticks if ticks else 0.0,
        "alive": result["alive"], "failures": result["failures"],
        "refills": result["refills"], "unknown": result["unknown"],
        "experiences": 0 if arm == "oracle" else practice_pairs, "replays": 0,
        "model_updates": 0,
        "updates": updates, "shared_updates": shared_updates,
        "revalue_cells": revalue_cells, "revalue_updates": 0 if arm != "sf_i0"
        else agent.sf_revalue_updates, "memory_cells": cells, "state_bytes": state_bytes,
        "model_cpu_us": 0.0 if arm == "oracle" else model_cpu_us,
        "prep_cpu_us": (agent.sf_budget_cpu_us["prep"] if arm == "sf_budget" else
                        0.0 if arm in ("oracle", "fixed", "weighted_plan", "need0", "need1")
                        else bundle["prep_cpu_us"]),
        "solve_cpu_us": solve_cpu_us, "revalue_cpu_us": revalue_cpu_us,
        "initial_revalue_cpu_us": initial_revalue_cpu_us,
        "act_cpu_us": sum(cpu), "cpu_us_mean": sum(cpu) / len(cpu) if cpu else 0.0,
        "cpu_us_max": max(cpu) if cpu else 0.0,
        "plan_nodes": fields["nodes_needs"], "nodes_per_tick": fields["nodes_needs"] / ticks,
        "nodes_max_per_tick": fields["nodes_max_per_tick"],
        "combined_nodes_max_per_tick": source.combined_nodes_max_per_tick,
        "sf_nodes_total": agent.sf_solve_nodes + source.sf_nodes_total,
        "sf_nodes_max_per_tick": max(agent.sf_nodes_max_per_tick,
                                     source.sf_nodes_max_per_tick),
        "fallback_ticks": source.fallback_ticks, "weight_changes": source.weight_changes,
        "prep_nodes": agent.sf_budget_breakdown["prep"] if arm == "sf_budget" else 0,
        "solve_nodes": agent.sf_budget_breakdown["solve"] if arm == "sf_budget" else 0,
        "gpi_nodes": agent.sf_budget_breakdown["gpi"] if arm == "sf_budget" else 0,
        "update_nodes": agent.sf_budget_breakdown["update"] if arm == "sf_budget" else 0,
        "budget_nodes_max_per_tick": agent.sf_budget_max_per_tick if arm == "sf_budget" else 0,
        "prep_cpu_budget_us": agent.sf_budget_cpu_us["prep"] if arm == "sf_budget" else 0.0,
        "gpi_cpu_budget_us": agent.sf_budget_cpu_us["gpi"] if arm == "sf_budget" else 0.0,
        "update_cpu_us": agent.sf_budget_cpu_us["update"] if arm == "sf_budget" else 0.0,
        "invalidations": agent.sf_invalidations if arm == "sf_budget" else 0,
        "peak_rss_kib": _peak_rss_kib(),
    }


def _deferred_check(bundle, budget=BUDGET):
    job = skill_sf.SuccessorSolveSet(
        bundle["nexts"], bundle["actions"], bundle["features"], BASES)
    steps = nodes = max_nodes = 0
    while not job.done:
        job.step(budget)
        steps += 1
        nodes += job.last_nodes
        max_nodes = max(max_nodes, job.last_nodes)
    expected, _ = skill_sf.successors(
        bundle["nexts"], bundle["actions"], bundle["features"], BASES)
    return {"equal_unlimited": job.tables == expected, "budget": budget,
            "steps": steps, "nodes": nodes, "nodes_max_per_tick": max_nodes,
            "nodes_le_budget": max_nodes <= budget}


def _save_resume_check(env, task, model, bundle, split, index, max_level):
    from lab import skill_save
    ticks, change_tick = 40, 20
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "sf-resident.json"
        agent = SFI0Agent(copy.deepcopy(model), seed=0, budget=BUDGET)
        agent.prepare_sf(task, weights=W_BEFORE, bundle=bundle, max_level=max_level)
        agent.step_sf(7)
        resident = skill_save.Resident(agent, env)
        saved_hash = skill_save.state_hash(resident)
        skill_save.save(path, resident)
        loaded = skill_save.load_exact(path)
        hash_match = skill_save.state_hash(loaded) == saved_hash
        original_steps = []
        loaded_steps = []
        for _ in range(8 * bundle["states"] * len(BASES) + 100):
            original_steps.append(agent.step_sf(11))
            loaded_steps.append(loaded.agent.step_sf(11))
            if agent.sf_job is None and loaded.agent.sf_job is None:
                break
        tables_match = agent.sf_tables == loaded.agent.sf_tables
        policy_match = agent.sf_policy == loaded.agent.sf_policy
        original_meter, loaded_meter = [], []
        original_source = NeedsArmSource("sf_i0", ticks, change_tick, max_level)
        loaded_source = NeedsArmSource("sf_i0", ticks, change_tick, max_level)
        original_source.bind(agent)
        loaded_source.bind(loaded.agent)
        r1 = _needs_phase(agent, env, split, index, 0, original_meter, None,
                          source=original_source, ticks=ticks, max_level=max_level)
        r2 = _needs_phase(loaded.agent, env, split, index, 0, loaded_meter, None,
                          source=loaded_source, ticks=ticks, max_level=max_level)
        def semantic_hash(resident):
            clone = copy.deepcopy(resident)
            clone.agent.sf_solve_cpu_us = 0.0
            clone.agent.sf_revalue_cpu_us = 0.0
            clone.agent.sf_prep_cpu_us = 0.0
            return skill_save.state_hash(clone)
        return {"hash_match": hash_match, "step_match": original_steps == loaded_steps,
                "tables_match": tables_match, "policy_match": policy_match,
                "needs_match": r1 == r2 and original_source.score_sum == loaded_source.score_sum,
                "state_hash_after_match":
                semantic_hash(skill_save.Resident(agent, env)) ==
                semantic_hash(skill_save.Resident(loaded.agent, loaded.env))}


def _new_feature_vectors(model, max_level):
    ext = _extend()
    count = max_level + 1
    level2 = count * count
    by_code = []
    for code in range(1 << BITS):
        result = model.predict(skill_sf._item(code), 0)
        by_code.append(float(skill_sf._code(result)) if result is not None else 0.0)
    vectors = []
    for code in range(1 << BITS):
        pred = by_code[code]
        for l0 in range(count):
            for l1 in range(count):
                base = ext._features_at(max(l0 - 1, 0), max(l1 - 1, 0), max_level)
                vectors.append((base[0], base[1], base[2], pred, 0.0, 0.0))
    return vectors, by_code, level2


def _feature_checks(bundle_a, tables_a, bundle_b, tables_b, model_a, model_b, env_a, env_b,
                    update_experiences, model_updates, update_model_cpu_us, max_level,
                    task, ticks, true_nexts_a, true_cache_a, true_nexts_b, true_cache_b,
                    solve_b_cpu_us):
    ext = _extend()
    features6 = ext.feature_vectors(max_level)
    states = bundle_a["states"]
    started = time.process_time_ns()
    combined, _ = ext.extend_tables(
        bundle_a["nexts"], bundle_a["actions"], tables_a, features6, BASES)
    computable_cpu_us = (time.process_time_ns() - started) / 1000.0
    old_columns_identical = all(
        combined[name][s][:3] == tables_a[name][s]
        for name in BASES for s in range(states))
    old_policies = sum(
        bytes(ext.gpi_policy(bundle_a["nexts"], tables_a, BASES, weights)) ==
        bytes(ext.gpi_policy(bundle_a["nexts"], combined, BASES,
                             tuple(weights) + (0.0, 0.0, 0.0)))
        for weights in OLD_WEIGHTS.values())
    features_new, learned_codes, level2 = _new_feature_vectors(model_b, max_level)
    _, old_codes, _ = _new_feature_vectors(model_a, max_level)
    truth_codes = [float(skill_sf._code(env_b.apply(skill_sf._item(code), 0)))
                   for code in range(1 << BITS)]
    # The new-feature extension stays in the changed-rule MDP: old columns come from
    # tables_b (re-solved under bundle_b), not from stale tables_a.
    started = time.process_time_ns()
    new_combined, _ = ext.extend_tables(
        bundle_b["nexts"], bundle_b["actions"], tables_b, features_new, BASES)
    new_cpu_us = (time.process_time_ns() - started) / 1000.0
    new_columns_identical = all(
        new_combined[name][s][:3] == tables_b[name][s]
        for name in BASES for s in range(states))
    new_policies = sum(
        bytes(ext.gpi_policy(bundle_b["nexts"], tables_b, BASES, weights)) ==
        bytes(ext.gpi_policy(bundle_b["nexts"], new_combined, BASES,
                             tuple(weights) + (0.0, 0.0, 0.0)))
        for weights in OLD_WEIGHTS.values())

    def old_weight_scores(env, cache, nexts, true_cache, true_nexts, tables):
        values = []
        for weights in OLD_WEIGHTS.values():
            w6 = tuple(weights) + (0.0, 0.0, 0.0)
            policy = ext.gpi_policy(nexts, tables, BASES, w6)
            oracle_layers = ext.value_layers(true_nexts, features6, w6, ticks)
            got = ext.rollout(env, task, cache, w6, action_map=policy, ticks=ticks,
                              max_level=max_level)["score"]
            ceiling = ext.rollout(env, task, true_cache, w6, layers=oracle_layers,
                                  ticks=ticks, max_level=max_level)["score"]
            values.append((got, ceiling))
        return (sum(g for g, _ in values) / len(values),
                sum(c for _, c in values) / len(values))

    comp_got, comp_ceiling = old_weight_scores(
        env_a, bundle_a["cache"], bundle_a["nexts"], true_cache_a, true_nexts_a, combined)
    new_got, new_ceiling = old_weight_scores(
        env_b, bundle_b["cache"], bundle_b["nexts"], true_cache_b, true_nexts_b, new_combined)
    return {
        "computable_experiences": 0, "computable_cpu_us": computable_cpu_us,
        "computable_cells": _table_cells(combined, states),
        "computable_bytes": _table_bytes(combined),
        "computable_updates": len(BASES) * states * 3,
        "old_columns_identical": old_columns_identical,
        "old_policies_identical": old_policies, "old_policies_total": len(OLD_WEIGHTS),
        "computable_old_score": comp_got, "computable_oracle_score": comp_ceiling,
        "computable_old_gap": comp_got - comp_ceiling,
        "new_experiences": update_experiences, "new_extra_experiences": 0,
        "new_model_updates": model_updates,
        "new_model_cpu_us": update_model_cpu_us,
        "new_prepare_cpu_us": bundle_b["prep_cpu_us"],
        "new_update_solve_cpu_us": solve_b_cpu_us,
        "new_cpu_us": new_cpu_us,
        "new_cells": _table_cells(new_combined, states),
        "new_bytes": _table_bytes(new_combined),
        "new_updates": len(BASES) * states * 3,
        "new_old_columns_identical": new_columns_identical,
        "new_old_policies_identical": new_policies,
        "new_old_policies_total": len(OLD_WEIGHTS),
        "new_old_score": new_got, "new_old_oracle_score": new_ceiling,
        "new_old_gap": new_got - new_ceiling,
        "old_code_mismatches": sum(a != b for a, b in zip(old_codes, truth_codes)),
        "learned_code_mismatches": sum(a != b for a, b in zip(learned_codes, truth_codes)),
        "feature_codes": 1 << BITS, "levels_per_code": level2,
    }


def _calibration(summary):
    by = {row["arm"]: row for row in summary}
    if "sf_i0" not in by:
        return {}
    out = {"oracle": by.get("oracle", {}).get("score"),
           "oracle_below_one": (by.get("oracle", {}).get("score") or 0.0) < 1.0}
    for arm in ARMS:
        if arm == "sf_i0" or arm not in by:
            continue
        gap = by["sf_i0"]["score"] - by[arm]["score"]
        out[f"sf_i0_minus_{arm}"] = gap
        out[f"inconclusive_sf_i0_vs_{arm}"] = abs(gap) < 0.2
    return out


def _summarize(rows, seeds):
    summary = []
    for arm in ARMS:
        data = [row for row in rows if row["arm"] == arm]
        if not data:
            continue
        per_seed = {}
        for seed in seeds:
            runs = [row for row in data if row["seed"] == seed]
            if runs:
                per_seed[str(seed)] = {
                    key: sum(float(row[key]) for row in runs) / len(runs)
                    for key in METRICS}
        entry = {"arm": arm, "runs": len(data),
                 "privileged": arm == "oracle", "per_seed": per_seed}
        entry.update({key: median([p[key] for p in per_seed.values()])
                      for key in METRICS})
        summary.append(entry)
    return summary


def _summarize_group(rows, group_keys, metrics):
    grouped = {}
    for row in rows:
        key = tuple(row[name] for name in group_keys)
        grouped.setdefault(key, []).append(row)
    out = []
    for key, data in grouped.items():
        entry = {name: value for name, value in zip(group_keys, key)}
        entry["runs"] = len(data)
        for metric in metrics:
            values = [float(row[metric]) for row in data if row.get(metric) is not None]
            entry[metric] = median(values) if values else None
        out.append(entry)
    return out


def _budget_job_check(task, model, max_level, weights, bundle, solve, seed=0, budget=BUDGET):
    agent = SFI0Agent(copy.deepcopy(model), seed=seed, budget=budget)
    agent.prepare_sf_budget(task, weights=weights, max_level=max_level)
    job = agent.sf_budget
    while not job.done:
        agent.step_sf_budget(budget)
        if job.ticks > 200000:
            raise RuntimeError("budgeted SF job did not finish")
    expected_policy = list(skill_sf.gpi_policy(
        bundle["nexts"], solve["tables"], BASES, weights))
    return {
        "world": None, "seed": seed, "job_ticks": job.ticks,
        "total_nodes": sum(job.nodes.values()),
        "prep_nodes": job.nodes["prep"], "solve_nodes": job.nodes["solve"],
        "gpi_nodes": job.nodes["gpi"], "update_nodes": job.nodes["update"],
        "max_tick_nodes": agent.sf_budget_max_per_tick,
        "budget_ok": agent.sf_budget_max_per_tick <= budget and job.last_nodes <= budget,
        "equal_tables": job.tables == solve["tables"],
        "equal_policy": list(job.policy) == expected_policy,
        "tables_cells": _table_cells(job.tables, bundle["states"]),
        "state_bytes": _table_bytes(job.tables),
        "prep_cpu_us": job.cpu_ns["prep"] / 1000.0,
        "solve_cpu_us": job.cpu_ns["solve"] / 1000.0,
        "gpi_cpu_us": job.cpu_ns["gpi"] / 1000.0,
        "update_cpu_us": job.cpu_ns["update"] / 1000.0,
        "experiences": 0, "replays": 0, "updates": bundle["states"],
        "model_cpu_us": 0.0, "prep_cpu_us_total": 0.0, "act_cpu_us": 0.0,
    }


def _invalidation_check(task, model, env_b, stream, max_level, weights, bundle_b, solve_b,
                        seed=0, budget=BUDGET):
    agent = SFI0Agent(copy.deepcopy(model), seed=seed, budget=budget)
    agent.prepare_sf_budget(task, weights=weights, max_level=max_level)
    for _ in range(4):
        if agent.sf_budget.done:
            break
        agent.step_sf_budget(budget)
    partial_before = not agent.sf_budget.done
    gen_before = agent.sf_budget.generation
    observed = 0
    for position, (item, op) in enumerate(stream):
        agent.observe(item, op, env_b.apply(item, op))
        observed += 1
        if position < 3 and not agent.sf_budget.done:
            for _ in range(2):
                agent.step_sf_budget(budget)
    extra = False
    if agent.sf_invalidations == 0:
        for op, stored in agent.model._results.items():
            for item, old in stored.items():
                result = env_b.apply(item, op)
                if old != result:
                    agent.observe(item, op, result)
                    observed += 1
                    extra = True
                    break
            if extra:
                break
    if extra:
        bundle_b = _model_bundle(agent.model.predict, task, max_level)
        solve_b = _solve_full(bundle_b)
    gen_after = agent.sf_budget.generation
    invalidated = agent.sf_invalidations > 0 and gen_after > gen_before
    restart_nodes = agent.sf_budget_nodes
    steps = 0
    max_tick = 0
    while not agent.sf_budget.done:
        agent.step_sf_budget(budget)
        steps += 1
        max_tick = max(max_tick, agent.sf_budget.last_nodes)
        if steps > 200000:
            raise RuntimeError("refreshed SF job did not finish")
    job = agent.sf_budget
    expected_policy = list(skill_sf.gpi_policy(
        bundle_b["nexts"], solve_b["tables"], BASES, weights))
    return {
        "world": None, "seed": seed, "partial_before": partial_before,
        "invalidated": invalidated, "invalidations": agent.sf_invalidations,
        "generation_before": gen_before, "generation_after": gen_after,
        "ticks_to_done": steps, "total_nodes": agent.sf_budget_nodes,
        "prep_nodes": job.nodes["prep"], "solve_nodes": job.nodes["solve"],
        "gpi_nodes": job.nodes["gpi"], "update_nodes": job.nodes["update"],
        "max_tick_nodes": max(max_tick, agent.sf_budget_max_per_tick),
        "budget_ok": max_tick <= budget and agent.sf_budget_max_per_tick <= budget,
        "equal_tables": job.tables == solve_b["tables"],
        "equal_policy": list(job.policy) == expected_policy,
        "multi_tick": steps > 1, "restart_nodes_before_change": restart_nodes,
        "tables_cells": _table_cells(job.tables, bundle_b["states"]),
        "state_bytes": _table_bytes(job.tables),
        "prep_cpu_us": job.cpu_ns["prep"] / 1000.0,
        "solve_cpu_us": job.cpu_ns["solve"] / 1000.0,
        "gpi_cpu_us": job.cpu_ns["gpi"] / 1000.0,
        "update_cpu_us": job.cpu_ns["update"] / 1000.0,
        "experiences": observed, "replays": 0, "updates": bundle_b["states"],
        "model_cpu_us": 0.0, "act_cpu_us": 0.0,
    }


def _scaling_rows(env, task, model, index, seeds, ticks, levels):
    rows, b0 = [], skill_sf.model_transitions(env.apply, task)
    true_nexts, _ = skill_sf.state_tables(b0[0], task, max(levels))
    true_cache = b0[1]
    for level in levels:
        bundle = _model_bundle(model.predict, task, level)
        solve = _solve_full(bundle)
        true_level_nexts, _ = skill_sf.state_tables(b0[0], task, level)
        oracle_layers = skill_sf.value_layers(
            true_level_nexts, bundle["features"], HARD_WEIGHTS, ticks)
        full_policy = skill_sf.gpi_policy(
            bundle["nexts"], solve["tables"], BASES, HARD_WEIGHTS)
        for seed in seeds:
            started = time.process_time_ns()
            full_score = skill_sf.rollout(
                env, task, bundle["cache"], HARD_WEIGHTS, action_map=full_policy,
                seed=seed, ticks=ticks, max_level=level)["score"]
            full_cpu = (time.process_time_ns() - started) / 1000.0
            local = skill_sf.TruncatedLocalPolicy(
                bundle["nexts"], bundle["actions"], bundle["features"], BASES,
                HARD_WEIGHTS, LOCAL_HORIZON)
            started = time.process_time_ns()
            local_score = skill_sf.rollout(
                env, task, bundle["cache"], HARD_WEIGHTS, action_map=local,
                seed=seed, ticks=ticks, max_level=level)["score"]
            local_cpu = (time.process_time_ns() - started) / 1000.0
            wplan_score = skill_sf.rollout(
                env, task, bundle["cache"], HARD_WEIGHTS, strategy="weighted_plan",
                seed=seed, ticks=ticks, max_level=level)["score"]
            oracle_score = skill_sf.rollout(
                env, task, true_cache, HARD_WEIGHTS, layers=oracle_layers,
                seed=seed, ticks=ticks, max_level=level)["score"]
            rows.append({
                "world": index, "seed": seed, "max_level": level,
                "states": bundle["states"],
                "table_cells": _table_cells(solve["tables"], bundle["states"]),
                "state_bytes": _table_bytes(solve["tables"]),
                "solve_nodes": solve["solve_nodes"],
                "prep_cpu_us": bundle["prep_cpu_us"],
                "solve_cpu_us": solve["solve_cpu_us"],
                "full_score": full_score, "local_score": local_score,
                "weighted_plan_score": wplan_score, "oracle_score": oracle_score,
                "full_cpu_us": full_cpu, "local_cpu_us": local_cpu,
                "local_calls": local.calls, "local_work": local.work,
                "local_memory_cells": local.memory_cells(),
                "local_horizon": LOCAL_HORIZON,
                "full_minus_weighted_plan": full_score - wplan_score,
                "local_minus_full": local_score - full_score,
            })
    return rows


def _summary_rows(rows, seeds, group_keys, metrics):
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row.get(key) for key in group_keys), []).append(row)
    out = []
    for key, data in grouped.items():
        entry = {name: value for name, value in zip(group_keys, key)}
        entry["runs"] = len(data)
        per_seed = {}
        for seed in seeds:
            runs = [row for row in data if row.get("seed") == seed]
            if runs:
                per_seed[str(seed)] = {
                    metric: sum(float(row[metric]) for row in runs) / len(runs)
                    for metric in metrics}
        entry["per_seed"] = per_seed
        if per_seed:
            entry.update({metric: median([p[metric] for p in per_seed.values()])
                          for metric in metrics})
        out.append(entry)
    return out


def _consistency_summary(rows):
    flags = ("partial_before", "invalidated", "budget_ok", "equal_tables",
             "equal_policy", "multi_tick")
    summary = {}
    for flag in flags:
        summary[flag] = f"{sum(bool(row[flag]) for row in rows)}/{len(rows)}"
    summary["all_true"] = all(all(bool(row[flag]) for flag in flags) for row in rows)
    summary["invalidations_median"] = median([row["invalidations"] for row in rows])
    summary["update_nodes_median"] = median([row["update_nodes"] for row in rows])
    summary["update_cpu_us_median"] = median([row["update_cpu_us"] for row in rows])
    summary["ticks_to_done_median"] = median([row["ticks_to_done"] for row in rows])
    summary["rows"] = len(rows)
    return summary


BUDGET_METRICS = (
    "score", "alive", "failures", "refills", "unknown",
    "experiences", "replays", "updates", "shared_updates", "fallback_ticks",
    "nodes_max_per_tick", "combined_nodes_max_per_tick", "sf_nodes_total",
    "sf_nodes_max_per_tick", "prep_nodes", "solve_nodes", "gpi_nodes", "update_nodes",
    "budget_nodes_max_per_tick", "prep_cpu_us", "solve_cpu_us", "prep_cpu_budget_us",
    "gpi_cpu_budget_us", "update_cpu_us", "act_cpu_us",
    "memory_cells", "state_bytes", "model_cpu_us", "peak_rss_kib")


def evaluate_sf2(split, worlds=10, seeds=(0, 1, 2), practice_pairs=PRACTICE, ticks=TICKS,
                 max_level=MAX_LEVEL, scaling_levels=SCALING_LEVELS, commit="unknown",
                 dirty="unknown", image="unknown"):
    """SF follow-up: hard needs, one budget, non-blocking consistency and scaling."""
    _check(split)
    seeds = tuple(seeds)
    if (worlds < 1 or practice_pairs < 0 or ticks < 2 or max_level < 1
            or not scaling_levels or not seeds
            or any(not isinstance(seed, int) for seed in seeds)):
        raise ValueError("need positive worlds/ticks/level, seeds and scaling levels")
    started = time.process_time()
    rows, budget_rows, consistency_rows, scaling_rows, tasks = [], [], [], [], []
    for index in range(worlds):
        env = world(split, index)
        base_task = needs_task(split, index)
        hard_task, coupled = coupled_needs_task(env, split, index, max_level)
        tasks.append({"world": index, "coupled": coupled,
                      "start": list(hard_task.start), "bits": list(hard_task.bits)})
        stream = practice(split, index, practice_pairs)
        model = FeatureModelAgent(0)
        t0 = time.process_time_ns()
        for item, op in stream:
            model.observe(item, op, env.apply(item, op))
        model.prepare()
        model_cpu_us = (time.process_time_ns() - t0) / 1000.0
        bundle = _model_bundle(model.predict, hard_task, max_level)
        solve = _solve_full(bundle)
        true_next, _ = skill_sf.model_transitions(env.apply, hard_task)
        true_nexts, true_features = skill_sf.state_tables(true_next, hard_task, max_level)
        env_b = skill_sf.changed_world(env, base_task)
        model_b = copy.deepcopy(model)
        for item, op in stream:
            model_b.observe(item, op, env_b.apply(item, op))
        model_b.prepare()
        bundle_b = _model_bundle(model_b.predict, hard_task, max_level)
        solve_b = _solve_full(bundle_b)
        job_check = _budget_job_check(
            hard_task, model, max_level, HARD_WEIGHTS, bundle, solve, seed=0)
        consistency = _invalidation_check(
            hard_task, model, env_b, stream, max_level, HARD_WEIGHTS, bundle_b, solve_b,
            seed=0)
        for seed in seeds:
            for arm in HARD_ARMS:
                row = _run_needs(
                    arm, model, env, hard_task, split, index, seed, ticks, max_level,
                    ticks, bundle, solve, true_nexts, true_features, model_cpu_us,
                    practice_pairs, before=HARD_WEIGHTS, after=HARD_WEIGHTS,
                    override_task=True)
                row.update({"task": "hard_coupled" if coupled else "hard_fallback",
                            "coupled": coupled})
                rows.append(row)
            budget_row = _run_needs(
                "sf_budget", model, env, hard_task, split, index, seed, ticks, max_level,
                ticks, bundle, solve, true_nexts, true_features, model_cpu_us,
                practice_pairs, before=HARD_WEIGHTS, after=HARD_WEIGHTS,
                override_task=True)
            budget_row["world"] = index
            budget_row["task"] = "hard_coupled" if coupled else "hard_fallback"
            budget_row["kind"] = "needs_budget"
            budget_row["experience_count"] = budget_row["experiences"]
            budget_rows.append(budget_row)
            budget_rows.append({
                **job_check, "seed": seed, "world": index, "kind": "budget_job",
                "experiences": 0, "replays": 0, "updates": bundle["states"],
                "memory_cells": job_check["tables_cells"],
                "state_bytes": job_check["state_bytes"], "act_cpu_us": 0.0,
                "model_cpu_us": 0.0, "peak_rss_kib": _peak_rss_kib(),
            })
            cop = {**consistency, "seed": seed, "world": index}
            consistency_rows.append(cop)
        scaling_rows.extend(_scaling_rows(env, base_task, model, index, seeds, ticks,
                                          tuple(scaling_levels)))
    hard_summary = _summary_rows(rows, seeds, ("arm",), METRICS)
    budget_summary = _summary_rows(
        [row for row in budget_rows if row.get("kind") == "needs_budget"],
        seeds, ("task",), BUDGET_METRICS)
    job_summary = _summary_rows(
        [row for row in budget_rows if row.get("kind") == "budget_job"], seeds, (),
        ("job_ticks", "total_nodes", "prep_nodes", "solve_nodes", "gpi_nodes",
         "update_nodes", "max_tick_nodes", "memory_cells", "state_bytes", "prep_cpu_us",
         "solve_cpu_us", "gpi_cpu_us", "update_cpu_us"))
    if job_summary:
        job_checks = [row for row in budget_rows if row.get("kind") == "budget_job"]
        job_summary[0]["budget_ok"] = f"{sum(bool(r['budget_ok']) for r in job_checks)}/{len(job_checks)}"
        job_summary[0]["equal_tables"] = f"{sum(bool(r['equal_tables']) for r in job_checks)}/{len(job_checks)}"
        job_summary[0]["equal_policy"] = f"{sum(bool(r['equal_policy']) for r in job_checks)}/{len(job_checks)}"
    scaling_summary = _summary_rows(
        scaling_rows, seeds, ("max_level",),
        ("states", "table_cells", "state_bytes", "solve_nodes", "prep_cpu_us",
         "solve_cpu_us", "full_score", "local_score", "weighted_plan_score",
         "oracle_score", "full_cpu_us", "local_cpu_us", "local_calls", "local_work",
         "local_memory_cells", "full_minus_weighted_plan", "local_minus_full"))
    calibration = {}
    by_arm = {row["arm"]: row for row in hard_summary}
    if "sf_i0" in by_arm:
        for arm in HARD_ARMS:
            if arm == "sf_i0" or arm not in by_arm:
                continue
            gap = by_arm["sf_i0"]["score"] - by_arm[arm]["score"]
            calibration[f"sf_i0_minus_{arm}"] = gap
            calibration[f"inconclusive_sf_i0_vs_{arm}"] = abs(gap) < 0.2
        oracle = by_arm.get("oracle", {}).get("score")
        controls = [by_arm[arm]["score"] for arm in HARD_ARMS
                    if arm != "oracle" and arm in by_arm]
        best_control = max(controls) if controls else None
        calibration["oracle"] = oracle
        calibration["oracle_below_one"] = (oracle or 0.0) < 1.0
        calibration["best_control"] = best_control
        calibration["ceiling_separates_controls"] = (
            oracle is not None and best_control is not None
            and oracle - best_control >= 0.2)
        calibration["ceiling_saturated"] = (
            oracle is not None and best_control is not None
            and oracle - best_control < 0.2)
        calibration["floor"] = oracle is not None and oracle <= 0.2
    for entry in scaling_summary:
        oracle = entry.get("oracle_score")
        controls = [entry.get(key) for key in
                    ("full_score", "local_score", "weighted_plan_score")
                    if entry.get(key) is not None]
        best = max(controls) if controls else None
        entry["best_control"] = best
        entry["ceiling_separates_controls"] = (
            oracle is not None and best is not None and oracle - best >= 0.2)
        entry["ceiling_saturated"] = (
            oracle is not None and best is not None and oracle - best < 0.2)
        entry["floor"] = oracle is not None and oracle <= 0.2
    return {
        "experiment": "sf2_followup", "split": split, "worlds": worlds,
        "seeds": list(seeds), "practice": practice_pairs, "ticks": ticks,
        "max_level": max_level, "budget": BUDGET, "gamma": GAMMA,
        "hard_weights": list(HARD_WEIGHTS), "local_horizon": LOCAL_HORIZON,
        "scaling_levels": list(scaling_levels), "arms": list(HARD_ARMS),
        "privileged": ["oracle"], "replays": 0,
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started, "peak_rss_kib": _peak_rss_kib(),
        "hard_tasks": tasks, "coupled_worlds": sum(int(t["coupled"]) for t in tasks),
        "rows": rows, "summary": hard_summary, "calibration": calibration,
        "budget_rows": budget_rows, "budget_summary": budget_summary,
        "budget_job_summary": job_summary, "consistency_rows": consistency_rows,
        "consistency_summary": _consistency_summary(consistency_rows),
        "scaling_rows": scaling_rows, "scaling_summary": scaling_summary,
    }


def evaluate(split, worlds=10, seeds=(0, 1, 2), practice_pairs=PRACTICE, ticks=TICKS,
             max_level=MAX_LEVEL, change_jitter=CHANGE_JITTER, commit="unknown",
             dirty="unknown", image="unknown"):
    _check(split)
    seeds = tuple(seeds)
    if worlds < 1 or practice_pairs < 0 or ticks < 2 or max_level < 1 or change_jitter < 0:
        raise ValueError("need positive worlds/ticks/level and non-negative practice/jitter")
    if not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of integers")
    started = time.process_time()
    rows, update_rows, feature_rows, deferred_rows, save_rows = [], [], [], [], []
    for index in range(worlds):
        env_a, task = world(split, index), needs_task(split, index)
        env_b = skill_sf.changed_world(env_a, task)
        stream_a = practice(split, index, practice_pairs)
        stream_b = practice(split, index, practice_pairs)
        model_a = FeatureModelAgent(0)
        t0 = time.process_time_ns()
        for item, op in stream_a:
            model_a.observe(item, op, env_a.apply(item, op))
        model_a.prepare()
        model_cpu_us = (time.process_time_ns() - t0) / 1000.0
        bundle_a = _model_bundle(model_a.predict, task, max_level)
        solve_a = _solve_full(bundle_a)
        model_b = copy.deepcopy(model_a)
        t0 = time.process_time_ns()
        model_updates = _observe_stream(model_b, env_b, stream_b)
        update_model_cpu_us = (time.process_time_ns() - t0) / 1000.0
        bundle_b = _model_bundle(model_b.predict, task, max_level)
        solve_b = _solve_full(bundle_b)
        changed_cells = sum(
            tables_a_value != tables_b_value
            for name in BASES
            for left, right in zip(solve_a["tables"][name], solve_b["tables"][name])
            for tables_a_value, tables_b_value in zip(left, right))
        deferred = _deferred_check(bundle_a, BUDGET)
        deferred_rows.append({"world": index, **deferred})
        true_next, true_cache_a = skill_sf.model_transitions(env_a.apply, task)
        true_nexts, true_features = skill_sf.state_tables(true_next, task, max_level)
        true_next_b, true_cache_b = skill_sf.model_transitions(env_b.apply, task)
        true_nexts_b, _ = skill_sf.state_tables(true_next_b, task, max_level)
        features = _feature_checks(
            bundle_a, solve_a["tables"], bundle_b, solve_b["tables"], model_a, model_b,
            env_a, env_b, len(stream_b), model_updates, update_model_cpu_us, max_level,
            task, ticks, true_nexts, true_cache_a, true_nexts_b, true_cache_b,
            solve_b["solve_cpu_us"])
        save = _save_resume_check(env_a, task, model_a, bundle_a, split, index, max_level)
        save_rows.append({"world": index, **save})
        for seed in seeds:
            change_tick = skill_sf_dynamic._change_tick(
                split, index, seed, ticks, change_jitter)
            for arm in ARMS:
                rows.append(_run_needs(
                    arm, model_a, env_a, task, split, index, seed, ticks, max_level,
                    change_tick, bundle_a, solve_a, true_nexts, true_features,
                    model_cpu_us, practice_pairs))
            stale = _run_needs(
                "sf_i0", model_a, env_b, task, split, index, seed, ticks, max_level,
                change_tick, bundle_a, solve_a, true_nexts, true_features,
                model_cpu_us, practice_pairs)
            fresh = _run_needs(
                "sf_i0", model_b, env_b, task, split, index, seed, ticks, max_level,
                change_tick, bundle_b, solve_b, true_nexts, true_features,
                model_cpu_us, practice_pairs)
            update_rows.append({
                "world": index, "seed": seed, "change_tick": change_tick,
                "update_experiences": len(stream_b), "replays": 0,
                "model_updates": model_updates,
                "model_cpu_us": update_model_cpu_us,
                "prep_cpu_us": bundle_b["prep_cpu_us"],
                "solve_cpu_us": solve_b["solve_cpu_us"],
                "solve_nodes": solve_b["solve_nodes"],
                "revalue_cpu_us": fresh["revalue_cpu_us"],
                "memory_cells": _table_cells(solve_b["tables"], bundle_b["states"]),
                "state_bytes": _table_bytes(solve_b["tables"]),
                "changed_cells": changed_cells,
                "stale_score": stale["score"], "refreshed_score": fresh["score"],
                "score_gain": fresh["score"] - stale["score"]})
            feature_rows.append({"world": index, "seed": seed, **features})
    summary = _summarize(rows, seeds)
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "practice": practice_pairs, "ticks": ticks, "max_level": max_level,
        "change_jitter": change_jitter, "gamma": GAMMA, "budget": BUDGET,
        "arms": list(ARMS), "privileged": ["oracle"], "replays": 0,
        "priorities": {"before": list(W_BEFORE), "after": list(W_AFTER)},
        "features": list(_extend().FEATURES),
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started, "peak_rss_kib": _peak_rss_kib(),
        "rows": rows, "summary": summary, "calibration": _calibration(summary),
        "update_rows": update_rows, "feature_rows": feature_rows,
        "deferred_rows": deferred_rows, "save_resume": save_rows,
        "update_summary": _summarize_group(
            update_rows, ("world",),
            ("update_experiences", "replays", "model_updates", "model_cpu_us",
             "prep_cpu_us", "solve_cpu_us", "solve_nodes", "revalue_cpu_us",
             "memory_cells", "state_bytes", "changed_cells", "stale_score",
             "refreshed_score", "score_gain")),
        "feature_summary": _summarize_group(
            feature_rows, ("world",),
            ("computable_experiences", "computable_cpu_us", "computable_cells",
             "computable_bytes", "computable_updates", "old_policies_identical",
             "old_policies_total", "old_columns_identical", "computable_old_score",
             "computable_oracle_score", "computable_old_gap", "new_experiences",
             "new_extra_experiences", "new_model_updates", "new_model_cpu_us",
             "new_prepare_cpu_us", "new_update_solve_cpu_us", "new_cpu_us", "new_cells",
             "new_bytes", "new_updates", "new_old_columns_identical",
             "new_old_policies_identical", "new_old_policies_total", "new_old_score",
             "new_old_oracle_score", "new_old_gap", "old_code_mismatches",
             "learned_code_mismatches")),
    }


def deterministic_export(report):
    """Reproducible export: all compared/retention values, no timing or RSS fields."""
    summary_keys = ("score", "alive", "failures", "refills", "unknown", "experiences",
                    "replays", "model_updates", "updates", "shared_updates",
                    "revalue_cells", "revalue_updates", "memory_cells", "state_bytes",
                    "fallback_ticks", "weight_changes")
    seed_keys = ("score", "alive", "experiences", "model_updates", "updates",
                 "shared_updates", "revalue_cells", "memory_cells", "state_bytes",
                 "fallback_ticks", "weight_changes")
    update_keys = ("world", "update_experiences", "replays", "model_updates",
                   "solve_nodes", "changed_cells", "memory_cells", "state_bytes",
                   "stale_score", "refreshed_score", "score_gain")
    feature_keys = ("world", "computable_experiences", "computable_cells",
                    "computable_bytes", "computable_updates", "old_policies_identical",
                    "old_policies_total", "old_columns_identical", "computable_old_score",
                    "computable_oracle_score", "computable_old_gap", "new_experiences",
                    "new_extra_experiences", "new_model_updates", "new_prepare_cpu_us",
                    "new_update_solve_cpu_us", "new_cells", "new_bytes", "new_updates",
                    "new_old_columns_identical", "new_old_policies_identical",
                    "new_old_policies_total", "new_old_score", "new_old_oracle_score",
                    "new_old_gap", "old_code_mismatches", "learned_code_mismatches")
    return {
        "split": report["split"], "worlds": report["worlds"], "seeds": report["seeds"],
        "practice": report["practice"], "ticks": report["ticks"],
        "max_level": report["max_level"], "change_jitter": report["change_jitter"],
        "gamma": report["gamma"], "budget": report["budget"], "arms": report["arms"],
        "privileged": report["privileged"], "priorities": report["priorities"],
        "features": report["features"], "manifest": report["manifest"],
        "summary": [{"arm": row["arm"], "privileged": row["privileged"],
                     "runs": row["runs"],
                     **{k: row[k] for k in summary_keys},
                     "per_seed": {s: {k: vals[k] for k in seed_keys}
                                  for s, vals in row["per_seed"].items()}}
                    for row in report["summary"]],
        "calibration": report["calibration"],
        "update_summary": [{k: row[k] for k in update_keys}
                           for row in report["update_summary"]],
        "feature_summary": [{k: row[k] for k in feature_keys}
                            for row in report["feature_summary"]],
        "deferred_rows": report["deferred_rows"],
        "save_resume": report["save_resume"],
    }


def deterministic_export_sf2(report):
    """Strip timing/RSS fields from an sf2 report for a reproducible hash."""
    def strip(value):
        if isinstance(value, dict):
            return {key: strip(item) for key, item in value.items()
                    if key not in ("cpu_s", "peak_rss_kib") and not key.endswith("_cpu_us")
                    and not key.endswith("_cpu_ns")}
        if isinstance(value, (list, tuple)):
            return [strip(item) for item in value]
        return value
    return strip(report)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.skill_sf_i0", description=__doc__)
    parser.add_argument("--experiment", choices=("sf_i0", "sf2"), default="sf_i0")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--practice", type=int, default=PRACTICE)
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--max-level", type=int, default=MAX_LEVEL)
    parser.add_argument("--change-jitter", type=int, default=CHANGE_JITTER)
    parser.add_argument("--scaling-levels", default=",".join(map(str, SCALING_LEVELS)))
    for flag in ("--commit", "--dirty", "--image"):
        parser.add_argument(flag, default="unknown")
    parser.add_argument("--out", required=True, help="output JSON report")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        if args.experiment == "sf2":
            levels = tuple(int(part) for part in args.scaling_levels.split(",")
                           if part.strip())
            report = evaluate_sf2(
                args.split, args.worlds, seeds, args.practice, args.ticks,
                args.max_level, levels, args.commit, args.dirty, args.image)
        else:
            report = evaluate(args.split, args.worlds, seeds, args.practice, args.ticks,
                              args.max_level, args.change_jitter, args.commit, args.dirty,
                              args.image)
    except ValueError as error:
        print(f"lab.skill_sf_i0: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
