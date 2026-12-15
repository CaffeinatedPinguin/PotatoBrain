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
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

from lab import skill_i0, skill_sf, skill_sf_dynamic
from lab.env import SPLITS
from lab.skill import BITS, OPS, world
from lab.skill_i0 import BUDGET, I0Agent, _needs_phase, _PathMeter
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import PRACTICE, TICKS, needs_task, select_need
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


def _solve_full(bundle):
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
    def __init__(self, arm, ticks, change_tick, max_level=MAX_LEVEL):
        self.arm, self.ticks, self.change_tick = arm, ticks, change_tick
        self.max_level = max_level
        self.tracker = skill_sf_dynamic.PriorityTracker() if arm in TRACKER_ARMS else None
        self.weights = tuple(W_BEFORE)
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
                agent.sf_nexts, agent.sf_features, W_BEFORE, self.ticks)
            self.initial_solve_cpu_us = (time.process_time_ns() - started) / 1000.0
        elif self.arm == "oracle":
            self.states = len(true_nexts)
            started = time.process_time_ns()
            self.layers = skill_sf_dynamic._scheduled_layers(
                true_nexts, true_features, W_BEFORE, W_AFTER, self.change_tick, self.ticks)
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
        true_weight = W_BEFORE if tick < self.change_tick else W_AFTER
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
        if self.arm == "sf_i0":
            sf_used = 0
            if agent.sf_job is not None and not agent.sf_job.done:
                remaining = max(0, agent.budget - path_nodes)
                if remaining > 0:
                    sf_used = agent.step_sf(remaining)
                self.sf_nodes_total += sf_used
                self.sf_nodes_max_per_tick = max(self.sf_nodes_max_per_tick, sf_used)
            self.combined_nodes_max_per_tick = max(
                self.combined_nodes_max_per_tick, path_nodes + sf_used)
            if agent.sf_ready and agent.sf_policy is not None:
                return agent.sf_policy[self._state(item, pre_levels)]
            self.fallback_ticks += 1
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
               model_cpu_us=0.0, practice_pairs=PRACTICE):
    if arm == "oracle":
        agent = SFI0Agent(skill_i0.TrueRules(env), seed=seed, budget=BUDGET)
    else:
        agent = SFI0Agent(model, seed=seed, budget=BUDGET)
    initial_revalue_cpu_us = 0.0
    if arm == "sf_i0":
        agent.attach_sf(bundle, solve, weights=W_BEFORE)
        initial_revalue_cpu_us = agent.sf_revalue_cpu_us
    elif arm == "replan":
        agent.sf_cache, agent.sf_nexts = bundle["cache"], bundle["nexts"]
        agent.sf_features, agent.sf_actions = bundle["features"], bundle["actions"]
        agent.sf_states, agent.sf_dim = bundle["states"], bundle["dim"]
        agent.sf_prep_cpu_us = bundle["prep_cpu_us"]
    source = NeedsArmSource(arm, ticks, change_tick, max_level)
    source.bind(agent, true_nexts, true_features)
    meter, path_meter = [], _PathMeter()
    result = _needs_phase(agent, env, split, index, seed, meter, path_meter,
                          source=source, ticks=ticks, max_level=max_level)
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
        "prep_cpu_us": 0.0 if arm in ("oracle", "fixed", "weighted_plan", "need0", "need1")
        else bundle["prep_cpu_us"],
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


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.skill_sf_i0", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--practice", type=int, default=PRACTICE)
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--max-level", type=int, default=MAX_LEVEL)
    parser.add_argument("--change-jitter", type=int, default=CHANGE_JITTER)
    for flag in ("--commit", "--dirty", "--image"):
        parser.add_argument(flag, default="unknown")
    parser.add_argument("--out", required=True, help="output JSON report")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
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
