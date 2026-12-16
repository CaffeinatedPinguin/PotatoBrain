"""Integrated latent-cause life and successor-feature context screening (val only).

One uninterrupted I1 ``Resident`` (``lab.i1_life``) carries a latent-cause memory component
through long, rare-contradiction and many-context lives with frozen task-success checks and a
fresh-individual comparison.  A second small experiment on the N1 needs world stores successor
feature consequences per latent cause: switching cause switches SF tables; stale and refresh
ablations show which consequences belong to which context.  No learner sees rules, phases,
changed lists or needed labels; ``ceiling`` is a marked true-rule oracle and ``test`` is refused.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import pickle
import platform
import random
import sys
import tempfile
import time
from pathlib import Path

from lab import i1_env, i1_life, skill_sf, skill_sf_i0
from lab.env import SPLITS, derive_seed
from lab.skill import BITS, OPS, Rule, World, world
from lab.skill_agents import ModelAgent
from lab.skill_belief import BeliefAgent, TrackedContext, unseen_pairs
from lab.skill_eval import _median
from lab.skill_i0 import (I0Agent, TrueRules, _PathMeter, _checkpoint, _needs_phase,
                          _observe, _reverse)
from lab.skill_latent import (LatentCauseAgent, ReplayUniformAgent,
                              _accuracy, _hits, _lag, _memory)
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import NeedsTask, PlanCache, TICKS as NEEDS_TICKS, needs_task
from lab.skill_noise import WindowAgent
from lab.skill_sf_dynamic import PriorityTracker
from lab.skill_tasks import practice
from lab.skill_transfer import target_world

PAIRS = 32
SCENARIOS = ("rare", "long", "contexts")
AGENTS = ("overwrite", "context", "belief", "window", "replay_uniform",
          "latent", "latent_capped", "latent_cap2", "latent_cap1", "ceiling")
PHASES = {
    "rare": (("A", 96), ("B", 96), ("A", 96)),
    "long": (("A", 10000), ("B", 256), ("A", 256)),
    "contexts": (("A", 96), ("C1", 96), ("C2", 96), ("C3", 96), ("C4", 96),
                 ("C5", 96), ("A", 96)),
}
NOISE = {"rare": 0.05, "long": 0.02, "contexts": 0.05}
CONTEXTS = 5
SF_PRACTICE, SF_PHASE = 64, 192
SF_ARMS = ("latent_sf", "stale_sf", "refresh_sf", "overwrite_sf", "context_sf",
           "fresh_sf", "ceiling")
SF_WEIGHTS = (("mix", (0.5, 1.0, 2.0)),)
SF_MAX_LEVEL = skill_sf.PILOT_MAX_LEVEL
SF_TICKS = NEEDS_TICKS
SF_CACHE_CAP, SF_WEIGHT_CAP = 4, 4
SF_RESTART_LIMIT, SF_SETTLE_TICKS = 2, 4
LCSF_PRACTICE, LCSF_TICKS = 96, 240
LCSF_MAX_LEVEL, LCSF_BUDGET, LCSF_PERIOD = 2, 512, 4
LCSF_ARMS = ("weighted_plan", "replan", "full_sf", "local_sf", "lcsf", "oracle")
LCSF_METRICS = (
    "score", "alive", "failures", "refills", "unknown", "deferred", "experiences",
    "replays", "model_updates", "weight_changes", "tracker_changes", "memory_cells",
    "table_cells", "local_cells", "local_calls", "local_work", "cache_entries",
    "cache_weights", "cache_evictions", "policy_evictions", "consequence_builds",
    "policy_builds", "solve_nodes", "sf_nodes_mean", "sf_nodes_max",
    "combined_nodes_max", "fallback_ticks", "fallback_requests", "stale_hits",
    "job_restarts", "forced_finishes", "approximate", "revalue_cells",
    "revalue_cpu_us", "solve_cpu_us", "policy_cpu_us", "model_cpu_us",
    "memory_bytes", "sf_used_ticks", "act_cpu_us", "cpu_us_max")
SFC_METRICS = LCSF_METRICS + (
    "success_ticks", "success_rate", "simple_planner_ticks", "oracle_ticks",
    "unaccounted_ticks", "cpu_us_mean", "cpu_us_p95", "budget", "budget_nodes_max",
    "prep_cpu_us", "initial_policy_cpu_us", "oracle_build_cpu_us",
    "budget_nodes_total", "budget_over_ticks",
    "planner_path_cpu_us", "planner_dp_cpu_us", "planner_cpu_us",
    "planner_path_nodes_total", "planner_path_nodes_max_per_tick",
    "planner_dp_nodes_total", "planner_dp_nodes_max_per_tick",
    "planner_nodes_total", "planner_nodes_max_per_tick", "planner_path_calls",
    "planner_dp_resolves", "sf_update_cpu_us", "sf_update_nodes_total",
    "sf_update_nodes_max_per_tick", "sf_update_count",
    "policy_rebuild_cpu_us", "policy_rebuild_nodes_total",
    "policy_rebuild_nodes_max_per_tick", "policy_rebuild_count",
    "local_policy_eval_cpu_us", "local_policy_work_max_per_tick",
    "manager_feed_cpu_us", "manager_advance_cpu_us", "manager_other_cpu_us",
    "other_tick_cpu_us", "off_tick_unbounded_cpu_us", "off_tick_unbounded_nodes")
SFC_UNBOUNDED_WORK = {
    "weighted_plan": ("shared_model_fit_off_tick",),
    "replan": ("shared_model_fit_off_tick", "bundle_prep_off_tick",
               "initial_planner_dp_off_tick"),
    "full_sf": ("shared_model_fit_off_tick", "bundle_prep_off_tick",
                "sf_table_solve_off_tick", "initial_policy_build_off_tick"),
    "local_sf": ("shared_model_fit_off_tick", "bundle_prep_off_tick",
                 "initial_policy_build_off_tick"),
    "lcsf": ("shared_model_fit_off_tick", "manager_feed_observations_off_tick"),
    "oracle": ("privileged_true_rule_build_off_tick",),
}
SFC_UNMEASURED_WORK = {
    "weighted_plan": ("shared_model_fit_nodes",),
    "replan": ("shared_model_fit_nodes", "bundle_prep_nodes"),
    "full_sf": ("shared_model_fit_nodes", "bundle_prep_nodes"),
    "local_sf": ("shared_model_fit_nodes", "bundle_prep_nodes"),
    "lcsf": ("shared_model_fit_nodes",),
    "oracle": ("privileged_true_rule_build_nodes",),
}
SFC_BUDGET_SCOPE = "per_tick_decision_work"
SFC_PRACTICE, SFC_TICKS, SFC_MAX_LEVEL, SFC_BUDGET, SFC_PERIOD = 96, 240, 2, 512, 4
SFC_DEFAULT_WORLDS = 10
SFC_DEFAULT_SEEDS = (0, 1)
UNKNOWN = "unknown"
LIFE_METRICS = (
    "experiences", "replays", "updates", "false_changes", "detection_lag", "detected",
    "recovery_lag", "recovered", "b_adoption", "b_retention", "recovery_rate",
    "retention", "prediction", "unseen", "task_success_after", "task_success_fresh",
    "task_success_b", "switches", "creates", "evictions", "rejected", "decays",
    "window_resets", "evicted_old_rule", "weight", "cpu_us_mean", "cpu_us_max")
SF_METRICS = (
    "experiences", "replays", "task_score", "alive", "prediction", "active_context",
    "sf_source", "context_switches", "creates", "evictions", "sf_builds", "sf_reuses",
    "sf_switches", "sf_prunes", "sf_cached", "sf_solve_cpu_us", "model_contexts",
    "model_pairs", "model_log", "state_bytes", "sf_cells")
INTEGRATED_ARMS = ("overwrite", "context", "latent", "fresh", "ceiling")
INTEGRATED_METRICS = (
    "experiences", "replays", "task_score", "alive", "transition_success", "prediction",
    "model_contexts", "model_pairs", "model_log", "state_bytes", "sf_cells", "sf_builds",
    "sf_reuses", "sf_switches", "sf_prunes", "sf_cached", "sf_solve_cpu_us", "cpu_us_mean",
    "cpu_us_max", "updates", "false_changes", "evictions", "creates", "switches")
LONG_A, LONG_B, LONG_NOISE = 10000, 512, 0.02
CONTEXT_PHASE, CONTEXT_NOISE = 96, 0.05


class _EmptyModel:
    """Exact-result placeholder so I0Agent._knowledge works before the first cause exists."""

    def __init__(self) -> None:
        self._results: dict = {}


class LatentModel(LatentCauseAgent):
    """Latent-cause agent exposing the ContextAgent-style ``current``/``models`` interface."""

    def __init__(self, seed: int = 0, **kwargs) -> None:
        super().__init__(seed, **kwargs)
        self._empty = _EmptyModel()

    @property
    def current(self) -> int:
        return self.active if self.causes else 0

    @property
    def models(self):
        return [cause.model for cause in self.causes] if self.causes else [self._empty]


def _model(name: str, seed: int, env):
    if name == "latent":
        return LatentModel(seed)
    if name == "latent_capped":
        return LatentModel(seed, weight_cap=32)
    if name == "latent_cap2":
        return LatentModel(seed, capacity=2)
    if name == "latent_cap1":
        return LatentModel(seed, capacity=1)
    if name == "overwrite":
        return ModelAgent(seed)
    if name == "context":
        return TrackedContext(seed)
    if name == "belief":
        return BeliefAgent(seed)
    if name == "window":
        return WindowAgent(seed)
    if name == "replay_uniform":
        return ReplayUniformAgent(seed)
    if name == "ceiling":
        return TrueRules(env)
    raise ValueError(f"unknown life agent {name!r}")


def _context_world(split: str, index: int, number: int) -> World:
    if number == 0:
        return world(split, index)
    base = world(split, index)
    rng = random.Random(derive_seed("skill-latent-life-context", split, index, number))
    replaced = set(rng.sample(range(OPS), 2))
    rules = []
    for op, rule in enumerate(base.rules):
        if op in replaced:
            choices = [(c, v) for c in range(BITS) for v in (0, 1)
                       if c != rule.target and (c, v) != (rule.condition, rule.value)]
            c, v = rng.choice(choices)
            rules.append(Rule(c, v, rule.target))
        else:
            rules.append(rule)
    return World(tuple(rules))


def _environments(split: str, index: int, scenario: str):
    env_a = world(split, index)
    if scenario == "contexts":
        envs = {"A": env_a}
        envs.update({f"C{k}": _context_world(split, index, k) for k in range(1, CONTEXTS + 1)})
        return envs, [("A", env_a)] + [(f"C{k}", envs[f"C{k}"])
                                       for k in range(1, CONTEXTS + 1)]
    env_b = target_world(split, index, 2)
    return {"A": env_a, "B": env_b}, [("A", env_a), ("B", env_b)]


def _phase_stream(base, env, scenario, index, split, position, tag, count, noise):
    order = [base[step % len(base)] for step in range(count)]
    random.Random(derive_seed("skill-latent-life-order", split, index, scenario,
                              position)).shuffle(order)
    rng = random.Random(derive_seed("skill-latent-life-noise", split, index, scenario,
                                    position, noise))
    return [(item, op, item if rng.random() < noise else env.apply(item, op))
            for item, op in order]


def _label_cause(model, base, context_envs):
    best, name = -1.0, "unknown"
    for label, env in context_envs:
        score = _accuracy(model, env, base)
        if score is not None and score > best:
            best, name = score, label
    return name, best


def evaluate_life(split: str, worlds: int = 4, seeds=(0, 1, 2), scenarios=SCENARIOS,
                  agents=AGENTS) -> dict:
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, scenarios, agents = tuple(seeds), tuple(scenarios), tuple(agents)
    if (worlds < 1 or not seeds or any(not isinstance(s, int) for s in seeds)
            or not scenarios or any(s not in SCENARIOS for s in scenarios)
            or not agents or any(a not in AGENTS for a in agents)):
        raise ValueError("invalid worlds, seeds, scenarios or agents")
    rows = []
    for scenario in scenarios:
        for index in range(worlds):
            base = practice(split, index, PAIRS)
            envs, context_envs = _environments(split, index, scenario)
            tags = PHASES[scenario]
            env_a = envs["A"]
            env_b = envs.get("B", env_a)
            env_last = envs[tags[-2][0]]
            phases = [_phase_stream(base, envs[tag], scenario, index, split, pos, tag, count,
                                    NOISE[scenario])
                      for pos, (tag, count) in enumerate(tags)]
            probes = unseen_pairs(split, index, base, PAIRS)
            affected = ({pair for pair in base if env_a.apply(*pair) != env_b.apply(*pair)}
                        if scenario != "contexts" else
                        {pair for pair in base if env_last.apply(*pair) != env_a.apply(*pair)})
            unaffected = [pair for pair in base if pair not in affected]
            truth_b = {pair: env_b.apply(*pair) for pair in affected}
            truth_a = {pair: env_a.apply(*pair) for pair in affected}
            a_tasks = i1_env.a_tasks(split, index, 4, rules=env_a)
            rev_a = _reverse(env_a)
            b_tasks = (i1_env.a_tasks(split, index, 4, rules=env_b)
                       if scenario != "contexts" else None)
            rev_b = _reverse(env_b) if scenario != "contexts" else None
            i1world = i1_env.world(split, index)
            is_b = scenario != "contexts"
            for seed in seeds:
                for name in agents:
                    agent_seed = (derive_seed("skill-latent-life-agent", split, index,
                                              scenario, seed)
                                  if name == "replay_uniform" else seed)
                    model = _model(name, agent_seed, env_a)
                    resident = i1_life.Resident("resident", i1world, seed)
                    resident.transition = I0Agent(model, agent_seed)
                    i0agent = resident.transition
                    cpu, updates, false_changes = [], 0, 0
                    b_hit, return_hit, evicted = {}, {}, []
                    b_adoption = b_retention = b_task = None
                    for position, observations in enumerate(phases):
                        tag = tags[position][0]
                        env_phase = envs[tag]
                        if isinstance(model, TrueRules):
                            model.env = env_phase  # marked oracle only
                        if is_b and tag == "B":
                            _hits(model, truth_b, b_hit, 0)
                        if position == len(phases) - 1:
                            _hits(model, truth_a, return_hit, 0)
                        for step, (item, op, result) in enumerate(observations, 1):
                            tracked = isinstance(model, LatentCauseAgent)
                            before_causes = list(model.causes) if tracked else ()
                            before = model.predict(item, op)
                            started = time.process_time_ns()
                            i0agent.stats["lived"] += 1
                            _observe(i0agent, item, op, result)
                            cpu.append(time.process_time_ns() - started)
                            after = model.predict(item, op)
                            updates += int(before != after)
                            truth = env_phase.apply(item, op)
                            false_changes += int(before == truth and after != truth)
                            if tracked:
                                alive = {id(cause) for cause in model.causes}
                                for cause in before_causes:
                                    if id(cause) not in alive:
                                        label, score = _label_cause(cause.model, base,
                                                                    context_envs)
                                        evicted.append({
                                            "context": label, "weight": cause.weight,
                                            "age": model.tick - cause.last,
                                            "stored_old_rule": _accuracy(
                                                cause.model, env_a, base) >= 0.9,
                                            "best_accuracy": score})
                            if is_b and tag == "B":
                                _hits(model, truth_b, b_hit, step)
                            if position == len(phases) - 1:
                                _hits(model, truth_a, return_hit, step)
                        if is_b and tag == "B":
                            b_adoption = _accuracy(model, env_b, list(affected))
                            b_retention = _accuracy(model, env_b, unaffected)
                            b_task = _checkpoint(i0agent, env_b, b_tasks, rev_b)
                    task_after = _checkpoint(i0agent, env_a, a_tasks, rev_a)
                    fresh = I0Agent(_model(name, seed, env_a), seed)
                    task_fresh = _checkpoint(fresh, env_a, a_tasks, rev_a)
                    memory = _memory(model)
                    weight = (model.causes[model.active].weight
                              if isinstance(model, LatentCauseAgent) and model.causes
                              else None)
                    rows.append({
                        "scenario": scenario, "world": index, "seed": seed, "agent": name,
                        "ceiling": name == "ceiling",
                        "experiences": sum(len(obs) for obs in phases),
                        "replays": int(getattr(model, "replays", 0)),
                        "updates": updates, "false_changes": false_changes,
                        "detection_lag": _lag(b_hit, affected, tags[1][1] if is_b else 0)
                        if is_b else None,
                        "detected": (sum(pair in b_hit for pair in affected)
                                     if is_b else None),
                        "recovery_lag": _lag(return_hit, affected,
                                             tags[-1][1]) if affected else None,
                        "recovered": (sum(pair in return_hit for pair in affected)
                                      if affected else None),
                        "b_adoption": b_adoption, "b_retention": b_retention,
                        "recovery_rate": _accuracy(model, env_a, list(affected)) if affected
                        else None,
                        "retention": _accuracy(model, env_a, unaffected),
                        "prediction": _accuracy(model, env_a, base),
                        "unseen": _accuracy(model, env_a, probes),
                        "task_success_after": task_after,
                        "task_success_fresh": task_fresh,
                        "task_success_b": b_task,
                        "affected_pairs": len(affected),
                        "switches": getattr(model, "switches", 0),
                        "creates": getattr(model, "creates", 0),
                        "evictions": getattr(model, "evictions", 0),
                        "rejected": getattr(model, "rejected", 0),
                        "decays": getattr(model, "decays", 0),
                        "window_resets": getattr(model, "changes", 0),
                        "evicted_old_rule": sum(e["stored_old_rule"] for e in evicted),
                        "evicted_count": len(evicted), "evicted_causes": evicted,
                        "weight": weight,
                        "cpu_us_mean": sum(cpu) / len(cpu) / 1000.0 if cpu else 0.0,
                        "cpu_us_max": max(cpu) / 1000.0 if cpu else 0.0,
                        "memory": memory})
    summary = []
    for scenario in scenarios:
        for name in agents:
            selected = [row for row in rows
                        if row["scenario"] == scenario and row["agent"] == name]
            if not selected:
                continue
            entry = {"scenario": scenario, "agent": name, "runs": len(selected),
                     "ceiling": name == "ceiling"}
            for key in LIFE_METRICS:
                values = [row[key] for row in selected if row.get(key) is not None]
                entry[key] = _median(values)
            for key in ("contexts", "causes", "pairs", "log", "extra", "state_bytes",
                        "archive_stored", "archive_dropped", "archive_bytes"):
                values = [row["memory"].get(key) for row in selected
                          if row["memory"].get(key) is not None]
                entry["memory_" + key] = _median(values)
            labels = {}
            for row in selected:
                for item in row["evicted_causes"]:
                    labels[item["context"]] = labels.get(item["context"], 0) + 1
            entry["evicted_label_counts"] = labels
            entry["per_seed"] = {}
            for seed in seeds:
                sub = [row for row in selected if row["seed"] == seed]
                entry["per_seed"][str(seed)] = {
                    "runs": len(sub),
                    **{key: _median([row[key] for row in sub
                                     if row.get(key) is not None])
                       for key in LIFE_METRICS},
                    "memory_state_bytes": _median([
                        row["memory"]["state_bytes"] for row in sub
                        if row["memory"].get("state_bytes") is not None])}
            summary.append(entry)
    return {"split": split, "worlds": worlds, "seeds": list(seeds),
            "scenarios": list(scenarios), "agents": list(agents), "noise": NOISE,
            "phases": {name: list(PHASES[name]) for name in scenarios},
            "rows": rows, "summary": summary}


SF_REPRESENTATION = "needs-alive3"


class _FallbackPolicy:
    """Cheap weight-aware need fallback while no consequence tables are ready yet."""

    def __init__(self, weights, max_level):
        self.weights, self.max_level = tuple(weights), max_level

    def __getitem__(self, state):
        count = self.max_level + 1
        l0, l1 = divmod(state % (count * count), count)
        _, w1, w2 = self.weights
        s0 = l0 / w1 if w1 > 0 else float("inf")
        s1 = l1 / w2 if w2 > 0 else float("inf")
        if s0 == float("inf") and s1 == float("inf"):
            return 0 if l0 <= l1 else 1
        return 0 if s0 <= s1 else 1


class _SFManager:
    """Per-context SF cache with a stepwise resumable job, bounded task/weight memory.

    Consequence tables are cached by (persistent context id, task, representation, max level)
    and policies by reward weight inside the entry, so a weight change only re-solves GPI.
    The cache is bounded by LRU over entries and over policy weights; evicted latent contexts
    drop all their tables in the same step. With ``tick_budget`` set, all table/GPI work is
    done by ``advance``/``bundle`` in per-tick node budgets and a cheap fallback answers
    decisions while a job is unfinished. Model changes restart an unfinished job only up to
    ``restart_limit`` times, otherwise the current job finishes as a marked approximation
    and a stable refresh is scheduled later, so frequent changes cannot loop forever.
    """

    def __init__(self, arm: str, seed: int, latent_capacity: int = 4,
                 cache_capacity: int = SF_CACHE_CAP, weight_capacity: int = SF_WEIGHT_CAP,
                 tick_budget: int | None = None, restart_limit: int = SF_RESTART_LIMIT,
                 settle_ticks: int = SF_SETTLE_TICKS) -> None:
        if arm in ("latent_sf", "stale_sf", "refresh_sf"):
            self.agent = LatentCauseAgent(seed, capacity=latent_capacity)
        elif arm == "overwrite_sf":
            self.agent = ModelAgent(seed)
        elif arm == "context_sf":
            self.agent = TrackedContext(seed)
        elif arm == "fresh_sf":
            self.agent = ModelAgent(seed)
        else:
            raise ValueError(f"unknown SF arm {arm!r}")
        for name, value in (("cache_capacity", cache_capacity), ("weight_capacity",
                           weight_capacity), ("restart_limit", restart_limit)):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if tick_budget is not None and (not isinstance(tick_budget, int) or tick_budget < 1):
            raise ValueError("tick_budget must be a positive integer or None")
        if not isinstance(settle_ticks, int) or settle_ticks < 0:
            raise ValueError("settle_ticks must be a non-negative integer")
        self.arm, self._cache, self._stale, self._fresh = arm, {}, None, None
        self._last_key, self._versions = None, {}
        self.cache_capacity, self.weight_capacity = cache_capacity, weight_capacity
        self.tick_budget, self.restart_limit = tick_budget, restart_limit
        self.settle_ticks = settle_ticks
        self.builds = self.reuses = self.switches = self.prunes = 0
        self.solve_cpu_us = self.policy_cpu_us = 0.0
        self.consequence_builds = self.policy_builds = 0
        self.cache_evictions = self.policy_evictions = 0
        self.job_restarts = self.forced_finishes = self.stale_hits = 0
        self.approximate_completions = 0
        self.fallback_requests = self.weight_requests = self.knowledge_changes = 0
        self.advance_nodes = self.advance_max = self.last_nodes = 0
        self.diagnostic_sync_calls = 0
        self.clock = self._change_clock = self._burst_starts = 0

    def observe(self, item, op, result) -> None:
        self.clock += 1
        key0, _, _, version0 = self._active()
        if not isinstance(self.agent, LatentCauseAgent):
            model = self._active_model()
            old = getattr(model, "_results", {}).get(op, {}).get(item)
        self.agent.observe(item, op, result)
        if not isinstance(self.agent, LatentCauseAgent):
            key = self._context_key()
            new_model = self._active_model()
            new = getattr(new_model, "_results", {}).get(op, {}).get(item)
            if new_model is not model or old != new:
                self._versions[key] = self._versions.get(key, 0) + 1
        key1, _, _, version1 = self._active()
        if key0 != key1 or version0 != version1:
            self.knowledge_changes += 1
            self._change_clock = self.clock
        self._prune()

    def predict(self, item, op):
        return self._active_model().predict(item, op)

    def _context_key(self):
        if isinstance(self.agent, LatentCauseAgent):
            if self.agent.causes:
                return ("cause", self.agent.causes[self.agent.active].cid)
            return ("empty",)
        return ("agent", getattr(self.agent, "current", 0))

    def _active_model(self):
        if isinstance(self.agent, LatentCauseAgent):
            if self.agent.causes:
                return self.agent.causes[self.agent.active].model
            return self.agent
        if hasattr(self.agent, "models"):
            return self.agent.models[self.agent.current]
        return self.agent

    def _active(self):
        key = self._context_key()
        model, index = self._active_model(), getattr(self.agent, "active",
                                                      getattr(self.agent, "current", 0))
        if isinstance(self.agent, LatentCauseAgent):
            model, index = (self.agent.causes[self.agent.active].model,
                            self.agent.active) if self.agent.causes else (self.agent, -1)
            version = self.agent.causes[self.agent.active].version if self.agent.causes else 0
        else:
            version = self._versions.get(key, 0)
        return key, model, index, version

    def _prune(self):
        if not isinstance(self.agent, LatentCauseAgent):
            return
        alive = {("cause", cause.cid) for cause in self.agent.causes}
        dead = [key for key in self._cache if key[0] not in alive]
        for key in dead:
            del self._cache[key]
        self.prunes += len(dead)

    def _stable(self):
        return self.clock - self._change_clock >= self.settle_ticks

    def _can_start(self):
        if self.tick_budget is None or self._stable():
            self._burst_starts = 0
            return True
        return self._burst_starts < self.restart_limit + 1

    def _start_job(self, entry, model, task, max_level, version, index, weights):
        job = skill_sf_i0.BudgetSFJob(
            model.predict, task, max_level, skill_sf.BASES, tuple(weights))
        entry["job_state"] = skill_sf_i0.job_state(job)
        entry["job_version"], entry["seen_version"] = version, version
        entry["requested_weights"] = tuple(weights)
        entry["ready"], entry["approximate"], entry["stale"] = False, False, False
        entry["tables"] = entry["nexts"] = entry["features"] = None
        entry["actions"] = entry["cache"] = None
        entry["cells"], entry["source_index"] = 0, index
        entry["policies"], entry["policy_order"] = {}, []
        entry["policy_job"], entry["start_pending"] = None, False
        self.consequence_builds += 1
        self.builds += 1
        if self.tick_budget is not None and not self._stable():
            self._burst_starts += 1

    def _evict_for_new(self):
        if len(self._cache) >= self.cache_capacity:
            victim = min(self._cache, key=lambda key: self._cache[key]["last_used"])
            del self._cache[victim]
            self.cache_evictions += 1

    def _note_version(self, entry, model, task, max_level, version, index):
        entry["seen_version"] = version
        if entry["job_state"] is not None:
            if entry["restarts"] < self.restart_limit and self._can_start():
                entry["restarts"] += 1
                self.job_restarts += 1
                self._start_job(entry, model, task, max_level, version, index,
                                entry["requested_weights"])
            else:
                entry["approximate"] = True
                if not entry["forced_counted"]:
                    entry["forced_counted"] = True
                    self.forced_finishes += 1
                entry["dirty"] = True
            return True
        if self.tick_budget is not None and not self._stable():
            entry["stale"] = True
            self.stale_hits += 1
            return False
        entry["restarts"], entry["forced_counted"] = 0, False
        self._start_job(entry, model, task, max_level, version, index,
                        entry["requested_weights"])
        return True

    def _store_policy(self, entry, weights, bundle):
        policies, order = entry["policies"], entry["policy_order"]
        if weights in policies:
            order.remove(weights)
        policies[weights] = bundle
        order.append(weights)
        self.policy_builds += 1
        while len(order) > self.weight_capacity:
            old = order.pop(0)
            policies.pop(old, None)
            self.policy_evictions += 1

    def _finish_job(self, entry, job, model, version):
        entry["job_state"] = None
        entry["ready"] = True
        entry["tables"] = job.tables
        entry["nexts"] = job.states.nexts if job.states is not None else None
        entry["features"] = job.states.features if job.states is not None else None
        entry["actions"] = (job.actions.actions if job.actions is not None
                            else (job.solve.actions if job.solve is not None else None))
        cache = job.transitions.cache if job.transitions is not None else None
        if cache is None and job.actions is not None:
            cache = job.actions.cache
        entry["cache"] = cache
        if cache is not None:
            cache.owner = model
        entry["bases"] = tuple(job.bases)
        entry["cells"] = (sum(len(v) for v in job.tables.values()) * skill_sf.FEATURES
                          + len(entry["nexts"]))
        changed = entry.get("job_version") != entry.get("seen_version")
        entry["approximate"] = bool(entry.get("approximate")) or changed
        if entry["approximate"]:
            self.approximate_completions += 1
        if changed:
            entry["stale"] = True
        entry["build_version"], entry["job_version"] = entry.get("seen_version"), None
        if job.policy is not None:
            weights = tuple(job.weights)
            bundle = {"cache": entry["cache"], "policy": job.policy,
                      "cells": entry["cells"], "source_index": entry["source_index"],
                      "tables": entry["tables"], "nexts": entry["nexts"],
                      "features": entry["features"], "actions": entry["actions"],
                      "bases": entry["bases"], "weights": weights, "ready": True,
                      "approximate": entry["approximate"],
                      "exact": not entry["approximate"], "current": not entry["approximate"],
                      "diagnostic_sync": False}
            self._store_policy(entry, weights, bundle)

    def _record_job_stats(self, job):
        pass

    def _record_policy_stats(self, nodes, elapsed):
        pass

    def _step_job(self, entry, model, task, max_level, version, budget):
        started = time.process_time()
        job = skill_sf_i0.job_from_state(entry["job_state"], model.predict)
        job.step(max(0, budget))
        nodes = job.last_nodes
        elapsed = time.process_time() - started
        self.solve_cpu_us += elapsed
        self._record_job_stats(job)
        entry["job_state"] = skill_sf_i0.job_state(job)
        if job.done:
            self._finish_job(entry, job, model, version)
        return nodes

    def _start_policy_job(self, entry, weights):
        entry["policy_job"] = {
            "weights": tuple(weights), "policy": bytearray(len(entry["nexts"])),
            "index": 0, "done": False, "last_nodes": 0}
        self.builds += 1

    def _step_policy(self, entry, budget):
        pj = entry["policy_job"]
        started = time.process_time()
        job = skill_sf.GPISolve(entry["nexts"], entry["tables"], entry["bases"],
                                pj["weights"])
        job.policy, job.index, job.done = pj["policy"], pj["index"], pj["done"]
        job.step(max(0, budget))
        pj["policy"], pj["index"] = job.policy, job.index
        pj["done"], pj["last_nodes"] = job.done, job.last_nodes
        elapsed = time.process_time() - started
        self.policy_cpu_us += elapsed
        self._record_policy_stats(job.last_nodes, elapsed)
        if job.done:
            weights = tuple(pj["weights"])
            bundle = {"cache": entry["cache"], "policy": job.policy,
                      "cells": entry["cells"], "source_index": entry["source_index"],
                      "tables": entry["tables"], "nexts": entry["nexts"],
                      "features": entry["features"], "actions": entry["actions"],
                      "bases": entry["bases"], "weights": weights, "ready": True,
                      "approximate": entry["approximate"],
                      "exact": not entry["approximate"], "current": not entry["approximate"],
                      "diagnostic_sync": False}
            entry["policy_job"] = None
            self._store_policy(entry, weights, bundle)
        return job.last_nodes

    def _fallback(self, entry, weights, max_level):
        self.fallback_requests += 1
        return {"cache": entry.get("cache"), "policy": _FallbackPolicy(weights, max_level),
                "cells": 0, "source_index": entry["source_index"], "ready": False,
                "approximate": entry.get("approximate", False), "exact": False,
                "current": False, "fallback": "greedy", "diagnostic_sync": False,
                "weights": tuple(weights)}

    def advance(self, budget=None):
        """Step unfinished SF work of the ACTIVE context only; inactive jobs stay suspended."""
        if budget is None:
            budget = self.tick_budget if self.tick_budget is not None else skill_sf_i0.BUDGET
        self.clock += 1
        if self._stable():
            self._burst_starts = 0
        self.last_nodes = 0
        if budget <= 0:
            return 0
        key, model, index, version = self._active()
        active = [(ckey, entry) for ckey, entry in self._cache.items()
                  if ckey[0] == key and (entry["job_state"] is not None
                                         or entry["policy_job"] is not None)]
        active.sort(key=lambda pair: pair[1]["last_used"], reverse=True)
        used = 0
        for ckey, entry in active:
            if used >= budget:
                break
            remaining = budget - used
            start, bits = entry["task_key"]
            task = NeedsTask(tuple(start), tuple(bits))
            max_level = ckey[3]
            if entry["seen_version"] != version:
                self._note_version(entry, model, task, max_level, version, index)
            if entry["job_state"] is not None and remaining > 0:
                nodes = self._step_job(entry, model, task, max_level, version, remaining)
                used += nodes
                remaining = budget - used
            if (entry["job_state"] is None and entry["policy_job"] is not None
                    and remaining > 0):
                used += self._step_policy(entry, remaining)
        self.advance_nodes += used
        self.advance_max = max(self.advance_max, used)
        self.last_nodes = used
        return used

    def step(self, budget=None):
        return self.advance(budget)

    def _diagnostic_sync_build(self, model, task, max_level, weights, index):
        """Synchronous reference build: explicit diagnostic tool, never a tick decision path."""
        self.diagnostic_sync_calls += 1
        started = time.process_time()
        prepare = getattr(model, "prepare", None)
        if prepare is not None:
            prepare()
        job = skill_sf_i0.BudgetSFJob(
            model.predict, task, max_level, skill_sf.BASES, tuple(weights))
        guard = 0
        while not job.done:
            job.step(1 << 16)
            guard += 1
            if not job.done and job.last_nodes == 0:
                job.step(1)
            if guard > 100000:
                raise RuntimeError("budgeted SF job did not finish")
        table = job.tables
        cache = job.transitions.cache
        cache.owner = model  # restore per-context bound predict after save/resume
        self.builds += 1
        self.consequence_builds += 1
        self.policy_builds += 1
        elapsed = time.process_time() - started
        self.solve_cpu_us += elapsed
        self.policy_cpu_us += elapsed
        cells = sum(len(v) for v in table.values()) * skill_sf.FEATURES + len(job.states.nexts)
        return {"cache": cache, "policy": job.policy, "cells": cells, "source_index": index,
                "tables": table, "nexts": job.states.nexts, "features": job.states.features,
                "actions": job.actions.actions, "bases": tuple(job.bases),
                "weights": tuple(weights), "ready": True, "approximate": False,
                "exact": True, "current": True, "diagnostic_sync": True}

    def bundle(self, task, max_level=SF_MAX_LEVEL, weights=None, representation=None,
               budget=None):
        self.clock += 1
        key, model, index, version = self._active()
        weights = tuple(SF_WEIGHTS[0][1] if weights is None else weights)
        representation = SF_REPRESENTATION if representation is None else representation
        task_key = (tuple(task.start), tuple(task.bits))
        if self.arm == "fresh_sf":
            if self._fresh is None:
                self._fresh = self._diagnostic_sync_build(model, task, max_level, weights, index)
            return self._fresh
        if self.arm == "stale_sf":
            if self._stale is None:
                self._stale = self._diagnostic_sync_build(model, task, max_level, weights, index)
            return self._stale
        if self.arm != "latent_sf":
            if self.arm == "refresh_sf":
                if self._last_key is not None and key != self._last_key:
                    self.switches += 1
                self._last_key = key
            return self._diagnostic_sync_build(model, task, max_level, weights, index)
        if self._last_key is not None and key != self._last_key:
            self.switches += 1
        self._last_key = key
        if self._stable():
            self._burst_starts = 0
        ckey = (key, task_key, representation, max_level)
        entry = self._cache.get(ckey)
        if entry is None:
            self._evict_for_new()
            entry = {"task_key": task_key, "bases": tuple(skill_sf.BASES),
                     "ready": False, "job_state": None, "tables": None,
                     "nexts": None, "features": None, "actions": None, "cache": None,
                     "cells": 0, "source_index": index, "build_version": version,
                     "seen_version": version, "job_version": None, "restarts": 0,
                     "approximate": False, "stale": False, "last_used": self.clock,
                     "policies": {}, "policy_order": [], "policy_job": None,
                     "requested_weights": weights, "forced_counted": False,
                     "start_pending": False}
            self._cache[ckey] = entry
            if self.tick_budget is None or self._can_start():
                self._start_job(entry, model, task, max_level, version, index, weights)
            else:
                entry["start_pending"] = True
            new_entry = True
        else:
            new_entry = False
            entry["last_used"] = self.clock
            if entry["seen_version"] != version:
                self._note_version(entry, model, task, max_level, version, index)
            elif (entry["job_state"] is None and entry["stale"] and self._stable()
                  and self._can_start()):
                entry["restarts"], entry["forced_counted"] = 0, False
                self._start_job(entry, model, task, max_level, version, index,
                                entry["requested_weights"])
            if entry["requested_weights"] != weights:
                entry["requested_weights"] = weights
                self.weight_requests += 1
                if entry["job_state"] is not None:
                    entry["job_state"] = skill_sf_i0.job_weights(
                        entry["job_state"], weights, model.predict)
        if (entry["job_state"] is None and not entry["ready"]
                and entry.get("start_pending")
                and (self.tick_budget is None or self._can_start())):
            self._start_job(entry, model, task, max_level, version, index,
                            entry["requested_weights"])
        total_budget = None if (budget is None and self.tick_budget is None) else (
            self.tick_budget if budget is None else budget)
        if total_budget is None:
            self.diagnostic_sync_calls += 1
        used = 0
        if entry["job_state"] is not None:
            if total_budget is None:
                guard = 0
                while entry["job_state"] is not None:
                    nodes = self._step_job(entry, model, task, max_level, version, 1 << 16)
                    used += nodes
                    guard += 1
                    if entry["job_state"] is not None and nodes == 0:
                        break
                    if guard > 100000:
                        raise RuntimeError("SF job did not finish")
            elif total_budget > 0:
                used = self._step_job(entry, model, task, max_level, version, total_budget)
        if entry["job_state"] is None and entry["ready"]:
            had_policy = weights in entry["policies"]
            if not had_policy:
                if entry["policy_job"] is None or entry["policy_job"]["weights"] != weights:
                    self._start_policy_job(entry, weights)
                remaining = None if total_budget is None else max(0, total_budget - used)
                if remaining is None:
                    guard = 0
                    while entry["policy_job"] is not None:
                        nodes = self._step_policy(entry, 1 << 16)
                        used += nodes
                        guard += 1
                        if entry["policy_job"] is not None and nodes == 0:
                            break
                        if guard > 100000:
                            raise RuntimeError("SF policy did not finish")
                elif remaining > 0 and entry["policy_job"] is not None:
                    used += self._step_policy(entry, remaining)
            if weights in entry["policies"]:
                bundle = entry["policies"][weights]
                exact = bool(entry["ready"] and not entry["approximate"]
                             and not entry["stale"] and entry["build_version"] == version)
                bundle["approximate"] = bool(entry["approximate"])
                bundle["exact"] = exact
                bundle["current"] = exact
                bundle["diagnostic_sync"] = total_budget is None
                self.last_nodes = used
                if had_policy and not new_entry:
                    self.reuses += 1
                return bundle
        self.last_nodes = used
        return self._fallback(entry, weights, max_level)


class _SFCompareManager(_SFManager):
    """Instrumented ``_SFManager``: separates SF-update and policy-rebuild work.

    The extra counters are transient and excluded from serialization, so they do not
    change the measured state size; existing ``evaluate_lcsf`` uses the plain manager.
    """

    @staticmethod
    def _empty_stats():
        return {
            "sf_update_cpu_us": 0.0, "sf_update_nodes": 0,
            "sf_update_nodes_max_step": 0, "policy_rebuild_cpu_us": 0.0,
            "policy_rebuild_nodes": 0, "policy_rebuild_nodes_max_step": 0,
        }

    def __init__(self, *args, **kwargs):
        self.compare_stats = self._empty_stats()
        super().__init__(*args, **kwargs)

    def __getstate__(self):
        return {key: value for key, value in self.__dict__.items()
                if key != "compare_stats"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.compare_stats = self._empty_stats()

    def _record_job_stats(self, job):
        breakdown = job.last_breakdown or {}
        cpu = job.last_cpu_ns or {}
        update_nodes = sum(breakdown.get(key, 0) for key in ("prep", "solve", "update"))
        gpi_nodes = breakdown.get("gpi", 0)
        update_cpu_us = sum(cpu.get(key, 0) for key in ("prep", "solve", "update")) / 1000.0
        gpi_cpu_us = cpu.get("gpi", 0) / 1000.0
        stats = self.compare_stats
        stats["sf_update_cpu_us"] += update_cpu_us
        stats["sf_update_nodes"] += update_nodes
        stats["sf_update_nodes_max_step"] = max(
            stats["sf_update_nodes_max_step"], update_nodes)
        stats["policy_rebuild_cpu_us"] += gpi_cpu_us
        stats["policy_rebuild_nodes"] += gpi_nodes
        stats["policy_rebuild_nodes_max_step"] = max(
            stats["policy_rebuild_nodes_max_step"], gpi_nodes)

    def _record_policy_stats(self, nodes, elapsed):
        stats = self.compare_stats
        stats["policy_rebuild_cpu_us"] += elapsed * 1e6
        stats["policy_rebuild_nodes"] += nodes
        stats["policy_rebuild_nodes_max_step"] = max(
            stats["policy_rebuild_nodes_max_step"], nodes)


def evaluate_sf(split: str, worlds: int = 2, seeds=(0, 1, 2), arms=SF_ARMS) -> dict:
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, arms = tuple(seeds), tuple(arms)
    if (worlds < 1 or not seeds or any(not isinstance(s, int) for s in seeds)
            or not arms or any(a not in SF_ARMS for a in arms)):
        raise ValueError("invalid worlds, seeds or SF arms")
    rows = []
    weights = SF_WEIGHTS[0][1]
    for index in range(worlds):
        env_a = world(split, index)
        task = needs_task(split, index)
        env_b = skill_sf.changed_world(env_a, task)
        pairs = practice(split, index, SF_PRACTICE)
        phases = []
        for pos, (tag, env) in enumerate((("A1", env_a), ("B", env_b), ("A2", env_a))):
            order = [pairs[step % len(pairs)] for step in range(SF_PHASE)]
            random.Random(derive_seed("skill-latent-sf-order", split, index, pos)).shuffle(order)
            phases.append((tag, env, [(item, op, env.apply(item, op))
                                      for item, op in order]))
        oracle = {}
        if "ceiling" in arms:
            for tag, env in (("A1", env_a), ("B", env_b)):
                true_next, true_cache = skill_sf.model_transitions(env.apply, task)
                true_nexts, features = skill_sf.state_tables(true_next, task, SF_MAX_LEVEL)
                layers = skill_sf.value_layers(true_nexts, features, weights, SF_TICKS)
                oracle[tag] = (true_cache, layers, len(layers) * len(true_nexts))
            oracle["A2"] = oracle["A1"]
        for seed in seeds:
            for arm in arms:
                manager = _SFManager(arm, seed) if arm != "ceiling" else None
                experiences = 0
                for tag, env, observations in phases:
                    if manager is not None:
                        if arm != "fresh_sf":
                            for item, op, result in observations:
                                manager.observe(item, op, result)
                            experiences += len(observations)
                        bundle = manager.bundle(task)
                        out = skill_sf.rollout(env, task, bundle["cache"], weights,
                                               action_map=bundle["policy"], seed=seed,
                                               ticks=SF_TICKS, max_level=SF_MAX_LEVEL)
                        _, active_model, active_index, _ = manager._active()
                        prediction = _accuracy(active_model, env, pairs)
                        memory = _memory(manager.agent)
                        row = {
                            "replays": int(getattr(manager.agent, "replays", 0)),
                            "task_score": out["score"], "alive": out["alive"],
                            "prediction": prediction, "active_context": active_index,
                            "sf_source": bundle["source_index"],
                            "context_switches": getattr(manager.agent, "switches", 0),
                            "creates": getattr(manager.agent, "creates", 0),
                            "evictions": getattr(manager.agent, "evictions", 0),
                            "sf_builds": manager.builds, "sf_reuses": manager.reuses,
                            "sf_switches": manager.switches,
                            "sf_prunes": manager.prunes,
                            "sf_cached": len(manager._cache),
                            "sf_solve_cpu_us": manager.solve_cpu_us,
                            "model_contexts": memory.get("contexts"),
                            "model_pairs": memory.get("pairs"),
                            "model_log": memory.get("log"),
                            "state_bytes": memory.get("state_bytes"),
                            "sf_cells": bundle["cells"]}
                    else:
                        true_cache, layers, cells = oracle[tag]
                        out = skill_sf.rollout(env, task, true_cache, weights, layers=layers,
                                               seed=seed, ticks=SF_TICKS,
                                               max_level=SF_MAX_LEVEL)
                        experiences = 0
                        row = {
                            "replays": 0, "task_score": out["score"], "alive": out["alive"],
                            "prediction": 1.0, "active_context": None, "sf_source": None,
                            "context_switches": 0, "creates": 0, "evictions": 0,
                            "sf_builds": 0, "sf_reuses": 0, "sf_switches": 0,
                            "sf_prunes": 0, "sf_cached": 0,
                            "sf_solve_cpu_us": 0.0, "model_contexts": 0,
                            "model_pairs": 0, "model_log": 0, "state_bytes": 0,
                            "sf_cells": cells}
                    rows.append({"arm": arm, "phase": tag, "world": index, "seed": seed,
                                 "experiences": experiences, "ceiling": arm == "ceiling",
                                 **row})
    summary = []
    for arm in arms:
        for tag in ("A1", "B", "A2"):
            selected = [row for row in rows if row["arm"] == arm and row["phase"] == tag]
            if not selected:
                continue
            entry = {"arm": arm, "phase": tag, "runs": len(selected),
                     "ceiling": arm == "ceiling"}
            for key in SF_METRICS:
                values = [row[key] for row in selected if row.get(key) is not None]
                entry[key] = _median(values)
            entry["per_seed"] = {}
            for seed in seeds:
                sub = [row for row in selected if row["seed"] == seed]
                entry["per_seed"][str(seed)] = {
                    "runs": len(sub),
                    **{key: _median([row[key] for row in sub
                                     if row.get(key) is not None])
                       for key in ("task_score", "alive", "prediction", "sf_builds",
                                   "sf_reuses", "sf_switches", "state_bytes")}}
            summary.append(entry)
    return {"split": split, "worlds": worlds, "seeds": list(seeds), "arms": list(arms),
            "practice": SF_PRACTICE, "phase": SF_PHASE, "ticks": SF_TICKS,
            "max_level": SF_MAX_LEVEL, "weights": {n: list(w) for n, w in SF_WEIGHTS},
            "rows": rows, "summary": summary}


INTEGRATED_ARMS = ("overwrite", "context", "latent", "latent_cap2", "fresh", "ceiling")


def _integrated_manager(arm, seed):
    if arm == "overwrite":
        return _SFManager("overwrite_sf", seed)
    if arm == "context":
        return _SFManager("context_sf", seed)
    if arm == "latent":
        return _SFManager("latent_sf", seed, latent_capacity=4)
    if arm == "latent_cap2":
        return _SFManager("latent_sf", seed, latent_capacity=2)
    if arm == "fresh":
        return _SFManager("fresh_sf", seed)
    if arm == "ceiling":
        return None
    raise ValueError(f"unknown integrated arm {arm!r}")


def _integrated_stream(split, index, scenario, long_a, long_b, context_phase,
                       long_noise, context_noise):
    base = practice(split, index, PAIRS)
    task = needs_task(split, index)
    if scenario == "long":
        env_a = world(split, index)
        env_b = skill_sf.changed_world(env_a, task)
        specs = (("A1", "A", env_a, long_a), ("B", "B", env_b, long_b),
                 ("A2", "A", env_a, long_b))
        context_envs = [("A", env_a), ("B", env_b)]
        noise, name = long_noise, "int-long"
    else:
        envs, context_envs = _environments(split, index, "contexts")
        specs = [("A1", "A", envs["A"], context_phase)]
        specs += [(f"C{k}", f"C{k}", envs[f"C{k}"], context_phase)
                  for k in range(1, CONTEXTS + 1)]
        specs.append(("A2", "A", envs["A"], context_phase))
        noise, name = context_noise, "int-contexts"
    phases = []
    for position, (phase_name, label, env, count) in enumerate(specs):
        observations = _phase_stream(base, env, name, index, split, position, phase_name,
                                     count, noise)
        phases.append((phase_name, label, env, observations))
    return phases, context_envs, task, base


def _semantic_hash(manager, env):
    from lab import skill_save
    clone = copy.deepcopy(manager)
    clone.solve_cpu_us = clone.policy_cpu_us = 0.0
    return skill_save.state_hash(skill_save.Resident(clone, env))


def _continuity_check(split, index, long_a=LONG_A, long_b=LONG_B,
                      long_noise=LONG_NOISE, seed=0):
    """Save mid-life, resume exactly and compare state and policy-action hashes on the long stream."""
    from lab import skill_save
    phases, _, task, _ = _integrated_stream(split, index, "long", long_a, long_b,
                                            0, long_noise, 0.0)
    weights = tuple(SF_WEIGHTS[0][1])
    manager = _SFManager("latent_sf", seed)
    env_a = phases[0][2]
    flat, ends, total = [], set(), 0
    for _, _, _, observations in phases:
        for observation in observations:
            flat.append(observation)
        total += len(observations)
        ends.add(total - 1)
    midpoint = max(1, len(flat) // 2)
    actions, mid_hash, twin = [], False, None
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "latent-sf.json"
        for step, observation in enumerate(flat):
            if step == midpoint:
                manager.bundle(task, weights=weights)
                saved = skill_save.state_hash(skill_save.Resident(manager, env_a))
                skill_save.save(path, skill_save.Resident(manager, env_a))
                loaded = skill_save.load_exact(path)
                mid_hash = skill_save.state_hash(loaded) == saved
                twin = loaded.agent
            manager.observe(*observation)
            if twin is not None:
                twin.observe(*observation)
            if step in ends and twin is not None:
                bundle = manager.bundle(task, weights=weights)
                actions.append(hashlib.sha256(bytes(bundle["policy"])).hexdigest())
                other = twin.bundle(task, weights=weights)
                actions.append(hashlib.sha256(bytes(other["policy"])).hexdigest())
        final_env = phases[-1][2]
        state_match = (twin is not None and
                       _semantic_hash(manager, final_env) == _semantic_hash(twin, final_env))
        action_match = bool(actions) and actions[::2] == actions[1::2]
    return {"mid_hash_match": mid_hash, "state_hash_match": state_match,
            "actions_match": action_match, "midpoint": midpoint,
            "actions": len(actions) // 2}


def evaluate_integrated(split: str, worlds: int = 8, seeds=(0,), arms=INTEGRATED_ARMS,
                        scenarios=("long", "contexts"),
                        long_a: int = LONG_A, long_b: int = LONG_B,
                        context_phase: int = CONTEXT_PHASE, long_noise: float = LONG_NOISE,
                        context_noise: float = CONTEXT_NOISE, transition_tasks: int = 4,
                        continuity: bool = True, commit: str = UNKNOWN,
                        dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    """Latent context memory + per-context SF solving problem tasks on long and many-context lives."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, arms, scenarios = tuple(seeds), tuple(arms), tuple(scenarios)
    if (worlds < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds)
            or not arms or any(arm not in INTEGRATED_ARMS for arm in arms)
            or not scenarios or any(name not in ("long", "contexts") for name in scenarios)
            or long_a < 1 or long_b < 1 or context_phase < 1 or transition_tasks < 1):
        raise ValueError("invalid worlds, seeds, arms, scenarios or stream sizes")
    weights = tuple(SF_WEIGHTS[0][1])
    rows = []
    for scenario in scenarios:
        for index in range(worlds):
            phases, context_envs, task, base = _integrated_stream(
                split, index, scenario, long_a, long_b, context_phase,
                long_noise, context_noise)
            for seed in seeds:
                for arm in arms:
                    manager = _integrated_manager(arm, seed)
                    oracle, task_cache, rev_cache = {}, {}, {}
                    cpu, updates, false_changes, experiences = [], 0, 0, 0
                    evicted = []
                    for position, (phase_name, label, env, observations) in enumerate(phases):
                        if manager is not None and arm != "fresh":
                            for item, op, result in observations:
                                before_causes = (list(manager.agent.causes)
                                                 if isinstance(manager.agent, LatentCauseAgent)
                                                 else ())
                                before = manager.predict(item, op)
                                started = time.process_time_ns()
                                manager.observe(item, op, result)
                                cpu.append(time.process_time_ns() - started)
                                after = manager.predict(item, op)
                                updates += int(before != after)
                                truth = env.apply(item, op)
                                false_changes += int(before == truth and after != truth)
                                if before_causes:
                                    alive = {cause.cid for cause in manager.agent.causes}
                                    for cause in before_causes:
                                        if cause.cid not in alive:
                                            ev_label, score = _label_cause(
                                                cause.model, base, context_envs)
                                            evicted.append({
                                                "context": ev_label, "cid": cause.cid,
                                                "weight": cause.weight,
                                                "stored_old_rule": _accuracy(
                                                    cause.model, world(split, index),
                                                    base) >= 0.9,
                                                "best_accuracy": score})
                            experiences += len(observations)
                        if arm == "ceiling":
                            if label not in oracle:
                                true_next, true_cache = skill_sf.model_transitions(
                                    env.apply, task)
                                true_nexts, features = skill_sf.state_tables(
                                    true_next, task, SF_MAX_LEVEL)
                                layers = skill_sf.value_layers(
                                    true_nexts, features, weights, SF_TICKS)
                                oracle[label] = (true_cache, layers,
                                                 len(layers) * len(true_nexts))
                            true_cache, layers, cells = oracle[label]
                            out = skill_sf.rollout(
                                env, task, true_cache, weights, layers=layers, seed=seed,
                                ticks=SF_TICKS, max_level=SF_MAX_LEVEL)
                            prediction = 1.0
                            builds = reuses = switches = prunes = cached = 0
                            solve_us = 0.0
                            memory = {"contexts": 0, "pairs": 0, "log": 0,
                                      "state_bytes": 0}
                            agent = None
                        else:
                            bundle = manager.bundle(task, weights=weights)
                            out = skill_sf.rollout(
                                env, task, bundle["cache"], weights,
                                action_map=bundle["policy"], seed=seed, ticks=SF_TICKS,
                                max_level=SF_MAX_LEVEL)
                            active_model = manager._active_model()
                            prediction = _accuracy(active_model, env, base)
                            builds, reuses = manager.builds, manager.reuses
                            switches, prunes = manager.switches, manager.prunes
                            cached, solve_us = len(manager._cache), manager.solve_cpu_us
                            cells = bundle["cells"]
                            memory = _memory(manager.agent)
                            agent = manager.agent
                        if label not in task_cache:
                            task_cache[label] = i1_env.a_tasks(
                                split, index, transition_tasks, rules=env)
                            rev_cache[label] = _reverse(env)
                        t_model = TrueRules(env) if arm == "ceiling" else manager._active_model()
                        transition_success = _checkpoint(
                            I0Agent(t_model, seed), env, task_cache[label], rev_cache[label])
                        row = {
                            "scenario": scenario, "phase": phase_name, "label": label,
                            "world": index, "seed": seed, "agent": arm,
                            "ceiling": arm == "ceiling", "privileged": arm == "ceiling",
                            "experiences": experiences,
                            "replays": int(getattr(agent, "replays", 0)),
                            "task_score": out["score"], "alive": out["alive"],
                            "transition_success": transition_success,
                            "prediction": prediction,
                            "model_contexts": memory.get("contexts"),
                            "model_pairs": memory.get("pairs"),
                            "model_log": memory.get("log"),
                            "state_bytes": memory.get("state_bytes"),
                            "sf_cells": cells, "sf_builds": builds, "sf_reuses": reuses,
                            "sf_switches": switches, "sf_prunes": prunes,
                            "sf_cached": cached, "sf_solve_cpu_us": solve_us,
                            "cpu_us_mean": (sum(cpu) / len(cpu) / 1000.0 if cpu else 0.0),
                            "cpu_us_max": (max(cpu) / 1000.0 if cpu else 0.0),
                            "updates": updates, "false_changes": false_changes,
                            "evictions": getattr(agent, "evictions", 0),
                            "creates": getattr(agent, "creates", 0),
                            "switches": getattr(agent, "switches", 0),
                            "evicted_causes": (evicted if position == len(phases) - 1
                                               else []),
                            "sf_cache_keys": ([list(key[0]) for key in manager._cache]
                                              if manager is not None else []),
                            "active_cids": ([cause.cid for cause in agent.causes]
                                            if isinstance(agent, LatentCauseAgent) else [])}
                        rows.append(row)
    continuity_rows = ([{"world": index, "scenario": "long",
                         **_continuity_check(split, index, long_a, long_b,
                                             long_noise, seeds[0])}
                        for index in range(worlds)]
                       if continuity and "long" in scenarios else [])
    summary = []
    for scenario in scenarios:
        for arm in arms:
            tags = []
            for row in rows:
                if (row["scenario"] == scenario and row["agent"] == arm
                        and row["phase"] not in tags):
                    tags.append(row["phase"])
            for tag in tags:
                selected = [row for row in rows if row["scenario"] == scenario
                            and row["agent"] == arm and row["phase"] == tag]
                if not selected:
                    continue
                entry = {"scenario": scenario, "agent": arm, "phase": tag,
                         "runs": len(selected), "ceiling": arm == "ceiling",
                         "privileged": arm == "ceiling"}
                for key in INTEGRATED_METRICS:
                    entry[key] = _median([row[key] for row in selected])
                labels = {}
                for row in selected:
                    for item_evicted in row["evicted_causes"]:
                        labels[item_evicted["context"]] = labels.get(
                            item_evicted["context"], 0) + 1
                entry["evicted_label_counts"] = labels
                entry["per_seed"] = {}
                for seed in seeds:
                    sub = [row for row in selected if row["seed"] == seed]
                    entry["per_seed"][str(seed)] = {
                        "runs": len(sub),
                        **{key: _median([row[key] for row in sub])
                           for key in ("task_score", "alive", "transition_success",
                                       "experiences", "sf_builds", "sf_reuses",
                                       "sf_prunes", "state_bytes", "cpu_us_mean")}}
                summary.append(entry)
    continuity_summary = {
        "runs": len(continuity_rows),
        "all_mid_hash_match": (all(row["mid_hash_match"] for row in continuity_rows)
                               if continuity_rows else None),
        "all_state_hash_match": (all(row["state_hash_match"] for row in continuity_rows)
                                 if continuity_rows else None),
        "all_actions_match": (all(row["actions_match"] for row in continuity_rows)
                              if continuity_rows else None)}
    return {"split": split, "worlds": worlds, "seeds": list(seeds), "arms": list(arms),
            "scenarios": list(scenarios), "long_a": long_a, "long_b": long_b,
            "context_phase": context_phase,
            "long_noise": long_noise, "context_noise": context_noise,
            "transition_tasks": transition_tasks, "weights": list(weights),
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "rows": rows, "summary": summary, "continuity": continuity_rows,
            "continuity_summary": continuity_summary}


def _lcsf_weight(tick, period):
    return skill_sf_i0.W_BEFORE if (tick // period) % 2 == 0 else skill_sf_i0.W_AFTER


def _weighted_score(phi, weights):
    total = sum(weights)
    return sum(f * w for f, w in zip(phi, weights)) / total if total else 0.0


def _lcsf_layers(nexts, features, ticks, period):
    old, layers = [0.0] * len(nexts), [None] * ticks
    for tick in range(ticks - 1, -1, -1):
        weights = _lcsf_weight(tick, period)
        reward = [_weighted_score(f, weights) for f in features]
        new, act = [0.0] * len(nexts), bytearray(len(nexts))
        for state, (left, right) in enumerate(nexts):
            v0, v1 = old[left], old[right]
            if v1 > v0:
                new[state], act[state] = reward[state] + v1, 1
            else:
                new[state] = reward[state] + v0
        old, layers[tick] = new, act
    return layers


def _fit_lcsf_model(split, index, practice_pairs):
    env, task = world(split, index), needs_task(split, index)
    model = FeatureModelAgent(0)
    updates, started = 0, time.process_time_ns()
    for item, op in practice(split, index, practice_pairs):
        old = model._results.get(op, {}).get(item)
        result = env.apply(item, op)
        model.observe(item, op, result)
        updates += int(old != model._results[op][item])
    model.prepare()
    return env, task, model, updates, (time.process_time_ns() - started) / 1000.0


def _table_cells(tables, states):
    return sum(len(v) for v in tables.values()) * skill_sf.FEATURES + states


def _structure_bytes(obj):
    """Whole-structure serialized bytes (pickle, then JSON fallback) for memory comparisons."""
    try:
        return len(pickle.dumps(obj, protocol=4))
    except Exception:
        try:
            return len(json.dumps(obj, sort_keys=True, default=str).encode("utf-8"))
        except Exception:
            return sys.getsizeof(obj)


def _diagnostic_solve_full(bundle):
    """Synchronous reference solve for controls/diagnostics only; never a resident decision path."""
    return skill_sf_i0._solve_full(bundle)


def _feed_manager(manager, env, split, index, practice_pairs):
    for item, op in practice(split, index, practice_pairs):
        manager.observe(item, op, env.apply(item, op))


class _TimedPlanCache(PlanCache):
    """PlanCache wrapper timing the common path planner work for cost separation."""

    def __init__(self, predict, bits):
        super().__init__(predict, bits)
        self.cpu_ns = 0
        self.nodes_timed = 0
        self.calls = 0

    def path(self, item, position, limit=None):
        started = time.process_time_ns()
        before = self.nodes
        result = super().path(item, position, limit=limit)
        self.cpu_ns += time.process_time_ns() - started
        self.nodes_timed += self.nodes - before
        self.calls += 1
        return result


class _LCSFSource:
    """Weight-changing needs source for one lcsf arm (one changing-weight task family)."""

    def __init__(self, arm, manager, task, bundle, tables, oracle_layers, ticks, max_level,
                 period, instrumented=False):
        self.arm, self.manager, self.task = arm, manager, task
        self.nexts, self.features, self.actions = (
            bundle["nexts"], bundle["features"], bundle["actions"])
        self.tables, self.oracle_layers = tables, oracle_layers
        self.ticks, self.max_level, self.period = ticks, max_level, period
        self.states = len(self.nexts)
        self.tracker, self.weights = PriorityTracker(), tuple(skill_sf_i0.W_BEFORE)
        self.score_sum = self.revalue_cells = self.replan_cells = 0
        self.revalue_cpu_us = self.table_cells = 0.0
        self.local_calls = self.local_work = self.local_cells = 0
        self.old_local_calls = self.old_local_work = 0
        self.sf_nodes_total = self.sf_nodes_max = self.combined_nodes_max = 0
        self.fallback_ticks = self.sf_used_ticks = self.memory_bytes = 0
        self.success_ticks = 0
        self.initial_policy_cpu_us = 0.0
        self.instrumented = instrumented
        self.last_revalue_ns = 0
        self.planner_path_nodes_total = self.planner_path_nodes_max = 0
        self.planner_dp_cpu_us = 0.0
        self.planner_dp_nodes_total = self.planner_dp_nodes_max = 0
        self.planner_dp_resolves = 0
        self.planner_nodes_max_per_tick = 0
        self.policy_rebuild_cpu_us = 0.0
        self.policy_rebuild_count = 0
        self.policy_rebuild_nodes_total = 0
        self.policy_rebuild_nodes_max = 0
        self.sf_update_cpu_us = 0.0
        self.sf_update_nodes_total = 0
        self.sf_update_nodes_max = 0
        self.sf_update_count = 0
        self.local_policy_eval_cpu_us = 0.0
        self.local_policy_work_max = 0
        self.manager_advance_cpu_us = 0.0
        self.budget_nodes_total = 0
        self.budget_nodes_max = 0
        self.budget_over_ticks = 0
        self.initial_off_tick_cpu_us = 0.0
        self.initial_off_tick_nodes = 0
        self.policy = self.layers = self.local = None
        if arm == "full_sf":
            started = time.process_time_ns()
            self.policy = skill_sf.gpi_policy(
                self.nexts, tables, skill_sf.BASES, self.weights)
            self.initial_policy_cpu_us = (
                time.process_time_ns() - started) / 1000.0
            self.table_cells = _table_cells(tables, self.states)
            if instrumented:
                self.policy_rebuild_cpu_us = self.initial_policy_cpu_us
                self.policy_rebuild_count = 1
                self.policy_rebuild_nodes_total = self.states
                self.initial_off_tick_cpu_us = self.initial_policy_cpu_us
                self.initial_off_tick_nodes = self.states
        elif arm == "local_sf":
            if instrumented:
                started = time.process_time_ns()
                self.local = skill_sf.TruncatedLocalPolicy(
                    self.nexts, self.actions, self.features, skill_sf.BASES,
                    self.weights, skill_sf_i0.LOCAL_HORIZON)
                self.initial_policy_cpu_us = (
                    time.process_time_ns() - started) / 1000.0
                self.policy_rebuild_cpu_us = self.initial_policy_cpu_us
                self.policy_rebuild_count = 1
                self.initial_off_tick_cpu_us = self.initial_policy_cpu_us
            else:
                self.local = skill_sf.TruncatedLocalPolicy(
                    self.nexts, self.actions, self.features, skill_sf.BASES,
                    self.weights, skill_sf_i0.LOCAL_HORIZON)
        elif arm == "replan":
            started = time.process_time_ns()
            self.layers = skill_sf.value_layers(
                self.nexts, self.features, self.weights, ticks=self.ticks)
            elapsed = time.process_time_ns() - started
            self.initial_policy_cpu_us = elapsed / 1000.0
            self.revalue_cpu_us += elapsed / 1000.0
            self.revalue_cells += self.states * self.ticks
            self.replan_cells += self.states * self.ticks
            if instrumented:
                self.planner_dp_cpu_us = elapsed / 1000.0
                self.planner_dp_nodes_total = self.states * self.ticks
                self.planner_dp_resolves = 1
                self.initial_off_tick_cpu_us = elapsed / 1000.0
                self.initial_off_tick_nodes = self.states * self.ticks
        elif arm == "oracle":
            self.layers = oracle_layers

    def choose(self, agent, task, item, levels, pre_levels, lengths, paths, rng, turn,
               tick, path_nodes=0):
        if self.instrumented:
            budget = getattr(agent, "budget", LCSF_BUDGET)
            self.last_revalue_ns = 0
            tick_work_nodes = path_nodes
            planner_tick_nodes = path_nodes
            self.planner_path_nodes_total += path_nodes
            self.planner_path_nodes_max = max(
                self.planner_path_nodes_max, path_nodes)
        phi = (int(levels[0] > 0 and levels[1] > 0), int(levels[0] > 0),
               int(levels[1] > 0))
        reward = _weighted_score(phi, _lcsf_weight(tick, self.period))
        self.score_sum += reward
        self.success_ticks += int(reward >= 1.0 - 1e-9)
        if self.tracker.observe(phi, reward):
            self.weights = self.tracker.weights()
            started = time.process_time_ns()
            if self.arm == "replan":
                remaining = self.ticks - tick
                self.layers = skill_sf.value_layers(
                    self.nexts, self.features, self.weights, ticks=remaining)
                elapsed_ns = time.process_time_ns() - started
                self.revalue_cpu_us += elapsed_ns / 1000.0
                self.revalue_cells += self.states * remaining
                self.replan_cells += self.states * remaining
                if self.instrumented:
                    dp_nodes = self.states * remaining
                    self.planner_dp_cpu_us += elapsed_ns / 1000.0
                    self.planner_dp_nodes_total += dp_nodes
                    self.planner_dp_nodes_max = max(
                        self.planner_dp_nodes_max, dp_nodes)
                    self.planner_dp_resolves += 1
                    self.last_revalue_ns += elapsed_ns
                    tick_work_nodes += dp_nodes
                    planner_tick_nodes += dp_nodes
            elif self.arm == "full_sf":
                self.policy = skill_sf.gpi_policy(
                    self.nexts, self.tables, skill_sf.BASES, self.weights)
                elapsed_ns = time.process_time_ns() - started
                self.revalue_cpu_us += elapsed_ns / 1000.0
                self.revalue_cells += self.states
                if self.instrumented:
                    policy_nodes = self.states
                    self.policy_rebuild_cpu_us += elapsed_ns / 1000.0
                    self.policy_rebuild_count += 1
                    self.policy_rebuild_nodes_total += policy_nodes
                    self.policy_rebuild_nodes_max = max(
                        self.policy_rebuild_nodes_max, policy_nodes)
                    self.last_revalue_ns += elapsed_ns
                    tick_work_nodes += policy_nodes
            elif self.arm == "local_sf":
                self.old_local_calls += self.local.calls
                self.old_local_work += self.local.work
                if self.instrumented:
                    local_started = time.process_time_ns()
                    self.local = skill_sf.TruncatedLocalPolicy(
                        self.nexts, self.actions, self.features, skill_sf.BASES,
                        self.weights, skill_sf_i0.LOCAL_HORIZON)
                    local_elapsed_ns = time.process_time_ns() - local_started
                    self.policy_rebuild_cpu_us += local_elapsed_ns / 1000.0
                    self.policy_rebuild_count += 1
                    self.last_revalue_ns += local_elapsed_ns
                else:
                    self.local = skill_sf.TruncatedLocalPolicy(
                        self.nexts, self.actions, self.features, skill_sf.BASES,
                        self.weights, skill_sf_i0.LOCAL_HORIZON)
        count = self.max_level + 1
        state = skill_sf._code(item) * count * count + pre_levels[0] * count + pre_levels[1]
        if self.arm == "weighted_plan":
            target = skill_sf.weighted_plan_target(levels, lengths, self.weights)
        elif self.arm == "replan":
            target = self.layers[self.ticks - tick - 1][state]
        elif self.arm == "oracle":
            target = self.layers[tick][state]
        elif self.arm == "full_sf":
            target = self.policy[state]
            self.sf_used_ticks += 1
        elif self.arm == "local_sf":
            if self.instrumented:
                work_before = self.local.work
                eval_started = time.process_time_ns()
                target = self.local[state]
                eval_elapsed_ns = time.process_time_ns() - eval_started
                tick_local_work = self.local.work - work_before
                self.local_policy_eval_cpu_us += eval_elapsed_ns / 1000.0
                self.local_policy_work_max = max(
                    self.local_policy_work_max, tick_local_work)
                self.last_revalue_ns += eval_elapsed_ns
                tick_work_nodes += tick_local_work
            else:
                target = self.local[state]
            self.sf_used_ticks += 1
            self.local_calls = self.old_local_calls + self.local.calls
            self.local_work = self.old_local_work + self.local.work
            self.local_cells = max(self.local_cells, self.local.memory_cells())
        else:
            if self.instrumented:
                manager_started = time.process_time_ns()
            remaining = max(0, getattr(agent, "budget", LCSF_BUDGET) - path_nodes)
            nodes = self.manager.advance(remaining)
            self.sf_nodes_total += nodes
            self.sf_nodes_max = max(self.sf_nodes_max, nodes)
            self.combined_nodes_max = max(self.combined_nodes_max, path_nodes + nodes)
            bundle = self.manager.bundle(
                task, max_level=self.max_level, weights=self.weights, budget=0)
            if bundle.get("exact"):
                self.sf_used_ticks += 1
                target = bundle["policy"][state]
            else:
                self.fallback_ticks += 1
                target = _FallbackPolicy(self.weights, self.max_level)[state]
            if self.instrumented:
                manager_elapsed_ns = time.process_time_ns() - manager_started
                self.manager_advance_cpu_us += manager_elapsed_ns / 1000.0
                self.last_revalue_ns += manager_elapsed_ns
                tick_work_nodes += nodes
        if self.instrumented:
            self.planner_nodes_max_per_tick = max(
                self.planner_nodes_max_per_tick, planner_tick_nodes)
            self.budget_nodes_total += tick_work_nodes
            self.budget_nodes_max = max(self.budget_nodes_max, tick_work_nodes)
            self.budget_over_ticks += int(tick_work_nodes > budget)
        return int(target)

    def metrics(self):
        out = {key: 0 for key in LCSF_METRICS}
        out.update({
            "score": self.score_sum / self.ticks if self.ticks else 0.0,
            "weight_changes": self.tracker.changes,
            "tracker_changes": self.tracker.changes,
            "table_cells": self.table_cells,
            "local_cells": self.local_cells,
            "local_calls": self.local_calls,
            "local_work": self.local_work,
            "sf_nodes_mean": self.sf_nodes_total / self.ticks if self.ticks else 0.0,
            "sf_nodes_max": self.sf_nodes_max,
            "combined_nodes_max": self.combined_nodes_max,
            "fallback_ticks": self.fallback_ticks,
            "sf_used_ticks": self.sf_used_ticks,
            "revalue_cells": self.revalue_cells,
            "revalue_cpu_us": self.revalue_cpu_us,
            "solve_cpu_us": 0.0, "policy_cpu_us": 0.0,
        })
        shared = (self.nexts, self.features, self.actions)
        if self.arm == "full_sf":
            out.update({
                "memory_cells": self.table_cells,
                "memory_bytes": _structure_bytes(
                    {"shared": shared, "tables": self.tables, "policy": self.policy}),
                "consequence_builds": 1,
                "policy_builds": 1 + self.tracker.changes})
        elif self.arm == "local_sf":
            out.update({"memory_cells": self.local_cells, "local_cells": self.local_cells,
                        "memory_bytes": _structure_bytes(self.local)})
        elif self.arm == "replan":
            out["memory_cells"] = self.states * self.ticks
            out["memory_bytes"] = _structure_bytes(
                {"shared": shared, "layers": self.layers})
        elif self.arm == "oracle":
            out["memory_cells"] = self.states * self.ticks
            out["memory_bytes"] = _structure_bytes(
                {"shared": shared, "layers": self.layers})
        elif self.arm == "lcsf":
            mgr = self.manager
            cells = sum(entry["cells"] for entry in mgr._cache.values())
            policies = sum(
                len(bundle["policy"]) for entry in mgr._cache.values()
                for bundle in entry["policies"].values()
                if isinstance(bundle.get("policy"), (bytes, bytearray)))
            out.update({
                "weight_changes": mgr.weight_requests,
                "memory_cells": cells + policies, "table_cells": cells,
                "cache_entries": len(mgr._cache),
                "cache_weights": sum(len(e["policies"]) for e in mgr._cache.values()),
                "cache_evictions": mgr.cache_evictions,
                "policy_evictions": mgr.policy_evictions,
                "consequence_builds": mgr.consequence_builds,
                "policy_builds": mgr.policy_builds,
                "solve_nodes": mgr.advance_nodes,
                "sf_nodes_mean": mgr.advance_nodes / self.ticks if self.ticks else 0.0,
                "fallback_requests": mgr.fallback_requests,
                "stale_hits": mgr.stale_hits,
                "job_restarts": mgr.job_restarts,
                "forced_finishes": mgr.forced_finishes,
                "approximate": int(any(e.get("approximate") for e in mgr._cache.values())),
                "revalue_cells": mgr.policy_builds * self.states,
                "solve_cpu_us": mgr.solve_cpu_us * 1e6,
                "policy_cpu_us": mgr.policy_cpu_us * 1e6,
                "memory_bytes": _structure_bytes(mgr),
            })
        return out


def _p95(values):
    """Nearest-rank 95th percentile (stdlib only)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return ordered[index]


def _compare_extras(source, arm, ticks, meter, budget, prep_cpu_us=0.0,
                    cache=None, feed_cpu_us=0.0, full_solve=None,
                    oracle_build_cpu_us=0.0, model_cpu_us=0.0):
    cpu_us = [value / 1000.0 for value in meter]
    act_cpu_us = sum(cpu_us)
    manager = source.manager
    stats = getattr(manager, "compare_stats", None) or {}
    full_solve = full_solve or {}
    path_cpu = cache.cpu_ns / 1000.0 if cache is not None else 0.0
    path_calls = cache.calls if cache is not None else 0
    planner_path_nodes_total = source.planner_path_nodes_total
    planner_dp_cpu = source.planner_dp_cpu_us
    planner_cpu = path_cpu + planner_dp_cpu
    planner_nodes_total = planner_path_nodes_total + source.planner_dp_nodes_total
    if arm == "full_sf":
        sf_update_cpu = full_solve.get("solve_cpu_us", 0.0)
        sf_update_nodes_total = full_solve.get("solve_nodes", 0.0)
        sf_update_nodes_max = 0.0
        sf_update_count = 1
        policy_rebuild_cpu = source.policy_rebuild_cpu_us
        policy_rebuild_nodes_total = source.policy_rebuild_nodes_total
        policy_rebuild_nodes_max = source.policy_rebuild_nodes_max
        policy_rebuild_count = source.policy_rebuild_count
        off_tick_cpu = (model_cpu_us + prep_cpu_us
                        + full_solve.get("solve_cpu_us", 0.0)
                        + source.initial_off_tick_cpu_us)
        off_tick_nodes = (full_solve.get("solve_nodes", 0.0)
                          + source.initial_off_tick_nodes)
        initial_policy_cpu = source.initial_policy_cpu_us
    elif arm == "local_sf":
        sf_update_cpu = 0.0
        sf_update_nodes_total = 0.0
        sf_update_nodes_max = 0.0
        sf_update_count = 0.0
        policy_rebuild_cpu = source.policy_rebuild_cpu_us
        policy_rebuild_nodes_total = source.policy_rebuild_nodes_total
        policy_rebuild_nodes_max = source.policy_rebuild_nodes_max
        policy_rebuild_count = source.policy_rebuild_count
        off_tick_cpu = model_cpu_us + prep_cpu_us + source.initial_off_tick_cpu_us
        off_tick_nodes = source.initial_off_tick_nodes
        initial_policy_cpu = source.initial_policy_cpu_us
    elif arm == "replan":
        sf_update_cpu = 0.0
        sf_update_nodes_total = 0.0
        sf_update_nodes_max = 0.0
        sf_update_count = 0.0
        policy_rebuild_cpu = 0.0
        policy_rebuild_nodes_total = 0.0
        policy_rebuild_nodes_max = 0.0
        policy_rebuild_count = 0.0
        off_tick_cpu = model_cpu_us + prep_cpu_us + source.initial_off_tick_cpu_us
        off_tick_nodes = source.initial_off_tick_nodes
        initial_policy_cpu = source.initial_policy_cpu_us
    elif arm == "lcsf":
        sf_update_cpu = stats.get("sf_update_cpu_us", 0.0)
        sf_update_nodes_total = stats.get("sf_update_nodes", 0.0)
        sf_update_nodes_max = stats.get("sf_update_nodes_max_step", 0.0)
        sf_update_count = manager.consequence_builds if manager is not None else 0
        policy_rebuild_cpu = stats.get("policy_rebuild_cpu_us", 0.0)
        policy_rebuild_nodes_total = stats.get("policy_rebuild_nodes", 0.0)
        policy_rebuild_nodes_max = stats.get("policy_rebuild_nodes_max_step", 0.0)
        policy_rebuild_count = manager.policy_builds if manager is not None else 0
        off_tick_cpu = model_cpu_us + feed_cpu_us
        off_tick_nodes = 0.0
        initial_policy_cpu = 0.0
    elif arm == "weighted_plan":
        sf_update_cpu = 0.0
        sf_update_nodes_total = 0.0
        sf_update_nodes_max = 0.0
        sf_update_count = 0.0
        policy_rebuild_cpu = 0.0
        policy_rebuild_nodes_total = 0.0
        policy_rebuild_nodes_max = 0.0
        policy_rebuild_count = 0.0
        off_tick_cpu = model_cpu_us
        off_tick_nodes = 0.0
        initial_policy_cpu = 0.0
    else:  # oracle (marked privileged ceiling)
        sf_update_cpu = 0.0
        sf_update_nodes_total = 0.0
        sf_update_nodes_max = 0.0
        sf_update_count = 0.0
        policy_rebuild_cpu = 0.0
        policy_rebuild_nodes_total = 0.0
        policy_rebuild_nodes_max = 0.0
        policy_rebuild_count = 0.0
        off_tick_cpu = oracle_build_cpu_us
        off_tick_nodes = 0.0
        initial_policy_cpu = 0.0
    if arm == "lcsf":
        manager_advance = source.manager_advance_cpu_us
        manager_other = max(0.0, manager_advance - sf_update_cpu - policy_rebuild_cpu)
    else:
        manager_advance = manager_other = 0.0
    simple = ticks if arm in ("weighted_plan", "replan") else 0
    oracle = ticks if arm == "oracle" else 0
    sf_used, fallback = source.sf_used_ticks, source.fallback_ticks
    unaccounted = ticks - (sf_used + fallback + simple + oracle)
    return {
        "ticks": ticks,
        "success_ticks": source.success_ticks,
        "success_rate": source.success_ticks / ticks if ticks else 0.0,
        "simple_planner_ticks": simple, "oracle_ticks": oracle,
        "unaccounted_ticks": unaccounted,
        "policy_ticks_accounted": unaccounted == 0,
        "cpu_us_mean": sum(cpu_us) / len(cpu_us) if cpu_us else 0.0,
        "cpu_us_p95": _p95(cpu_us),
        "cpu_us_max": max(cpu_us) if cpu_us else 0.0,
        "budget": budget, "budget_nodes_max": source.budget_nodes_max,
        "budget_nodes_total": source.budget_nodes_total,
        "budget_over_ticks": source.budget_over_ticks,
        "budget_ok": source.budget_nodes_max <= budget,
        "budget_scope": SFC_BUDGET_SCOPE,
        "per_tick_work_measured": True,
        "off_tick_work_bounded": False,
        "unbounded_work": list(SFC_UNBOUNDED_WORK.get(arm, ())),
        "unmeasured_work": list(SFC_UNMEASURED_WORK.get(arm, ())),
        "prep_cpu_us": prep_cpu_us,
        "initial_policy_cpu_us": initial_policy_cpu,
        "oracle_build_cpu_us": oracle_build_cpu_us,
        "planner_path_cpu_us": path_cpu,
        "planner_dp_cpu_us": planner_dp_cpu,
        "planner_cpu_us": planner_cpu,
        "planner_path_nodes_total": planner_path_nodes_total,
        "planner_path_nodes_max_per_tick": source.planner_path_nodes_max,
        "planner_dp_nodes_total": source.planner_dp_nodes_total,
        "planner_dp_nodes_max_per_tick": source.planner_dp_nodes_max,
        "planner_nodes_total": planner_nodes_total,
        "planner_nodes_max_per_tick": source.planner_nodes_max_per_tick,
        "planner_path_calls": path_calls,
        "planner_dp_resolves": source.planner_dp_resolves,
        "sf_update_cpu_us": sf_update_cpu,
        "sf_update_nodes_total": sf_update_nodes_total,
        "sf_update_nodes_max_per_tick": sf_update_nodes_max,
        "sf_update_count": sf_update_count,
        "policy_rebuild_cpu_us": policy_rebuild_cpu,
        "policy_rebuild_nodes_total": policy_rebuild_nodes_total,
        "policy_rebuild_nodes_max_per_tick": policy_rebuild_nodes_max,
        "policy_rebuild_count": policy_rebuild_count,
        "local_policy_eval_cpu_us": source.local_policy_eval_cpu_us,
        "local_policy_work_max_per_tick": source.local_policy_work_max,
        "manager_feed_cpu_us": feed_cpu_us,
        "manager_advance_cpu_us": manager_advance,
        "manager_other_cpu_us": manager_other,
        "other_tick_cpu_us": max(0.0, act_cpu_us - path_cpu),
        "off_tick_unbounded_cpu_us": off_tick_cpu,
        "off_tick_unbounded_nodes": off_tick_nodes,
    }


def _lcsf_run_row(arm, env, task, split, index, seed, model, model_updates, model_cpu_us,
                  bundle, tables, oracle_layers, ticks, max_level, period, practice_pairs,
                  budget, cache_capacity, weight_capacity, extra=False, prep_cpu_us=0.0,
                  full_solve=None, oracle_build_cpu_us=0.0):
    manager = None
    feed_cpu_us = 0.0
    if arm == "lcsf":
        manager_cls = _SFCompareManager if extra else _SFManager
        manager = manager_cls("latent_sf", seed, cache_capacity=cache_capacity,
                              weight_capacity=weight_capacity, tick_budget=budget)
        if extra:
            feed_started = time.process_time_ns()
            _feed_manager(manager, env, split, index, practice_pairs)
            feed_cpu_us = (time.process_time_ns() - feed_started) / 1000.0
        else:
            _feed_manager(manager, env, split, index, practice_pairs)
    source = _LCSFSource(arm, manager, task, bundle, tables, oracle_layers, ticks,
                         max_level, period, instrumented=extra)
    agent = I0Agent(model, seed=seed, budget=budget)
    meter, path_meter = [], _PathMeter()
    cache = _TimedPlanCache(agent.predict, task.bits) if extra else None
    result = _needs_phase(agent, env, split, index, seed, meter, path_meter,
                          source=source, ticks=ticks, max_level=max_level, cache=cache)
    row = source.metrics()
    row.update({
        "arm": arm, "world": index, "seed": seed, "privileged": arm == "oracle",
        "ceiling": arm == "oracle", "alive": result["alive"],
        "failures": result["failures"], "refills": result["refills"],
        "unknown": result["unknown"], "deferred": result["deferred"],
        "experiences": 0 if arm == "oracle" else practice_pairs, "replays": 0,
        "model_updates": 0 if arm == "oracle" else model_updates,
        "model_cpu_us": model_cpu_us,
        "act_cpu_us": sum(meter) / 1000.0 if meter else 0.0,
        "cpu_us_max": max(meter) / 1000.0 if meter else 0.0,
    })
    if extra:
        row.update(_compare_extras(
            source, arm, ticks, meter, budget, prep_cpu_us, cache=cache,
            feed_cpu_us=feed_cpu_us, full_solve=full_solve,
            oracle_build_cpu_us=oracle_build_cpu_us, model_cpu_us=model_cpu_us))
    return row


def _lcsf_revalue_check(split, index, seed, practice_pairs):
    env, task, model, _, _ = _fit_lcsf_model(split, index, practice_pairs)
    manager = _SFManager("latent_sf", seed)
    _feed_manager(manager, env, split, index, practice_pairs)
    before = manager.bundle(task, max_level=1, weights=skill_sf_i0.W_BEFORE)
    consequence = manager.consequence_builds
    policy = manager.policy_builds
    after = manager.bundle(task, max_level=1, weights=skill_sf_i0.W_AFTER)
    return {
        "consequence_recomputed": manager.consequence_builds - consequence,
        "policy_recomputes": manager.policy_builds - policy,
        "same_tables": before.get("tables") is after.get("tables"),
        "same_cache": before.get("cache") is after.get("cache"),
        "policy_changed": bytes(before["policy"]) != bytes(after["policy"]),
    }


def _lcsf_cache_check(split, index, seed, practice_pairs):
    env, task, _, _, _ = _fit_lcsf_model(split, index, practice_pairs)
    tasks, other = [task], 1
    while len(tasks) < 4:
        candidate = needs_task(split, (index + other) % 30)
        other += 1
        if (candidate.start, candidate.bits) not in {(t.start, t.bits) for t in tasks}:
            tasks.append(candidate)
        if other > 40:
            break
    tasks_manager = _SFManager("latent_sf", seed, cache_capacity=2, weight_capacity=2)
    _feed_manager(tasks_manager, env, split, index, practice_pairs)
    for item in tasks:
        tasks_manager.bundle(item, max_level=1, weights=skill_sf_i0.W_BEFORE)
    weight_manager = _SFManager("latent_sf", seed, cache_capacity=2, weight_capacity=2)
    _feed_manager(weight_manager, env, split, index, practice_pairs)
    for weights in (skill_sf_i0.W_BEFORE, skill_sf_i0.W_AFTER, (0.5, 1.0, 2.0),
                    (1.0, 0.0, 0.0)):
        weight_manager.bundle(task, max_level=1, weights=weights)
    entry = next(iter(weight_manager._cache.values()))
    return {
        "task_max_entries": 2,
        "task_ok": len(tasks_manager._cache) <= 2,
        "task_entries": len(tasks_manager._cache),
        "task_evictions": tasks_manager.cache_evictions,
        "weight_ok": len(entry["policies"]) <= 2,
        "weight_policies": len(entry["policies"]),
        "weight_evictions": weight_manager.policy_evictions,
        "weight_consequence_builds": weight_manager.consequence_builds,
        "weight_policy_builds": weight_manager.policy_builds,
    }


def _lcsf_budget_check(split, index, seed, practice_pairs, budget=32, max_level=1,
                       limit=8000):
    env, task, _, _, _ = _fit_lcsf_model(split, index, practice_pairs)
    manager = _SFManager("latent_sf", seed, tick_budget=budget)
    _feed_manager(manager, env, split, index, practice_pairs)
    weights = tuple(SF_WEIGHTS[0][1])
    ticks = max_nodes = total = fallback = 0
    ready = decision_ok = False
    while ticks < limit:
        nodes = manager.advance(budget)
        max_nodes = max(max_nodes, nodes)
        total += nodes
        bundle = manager.bundle(task, max_level=max_level, weights=weights, budget=0)
        ticks += 1
        policy = bundle["policy"]
        last_state = (1 << BITS) * (max_level + 1) ** 2 - 1
        decision_ok = all(policy[s] in (0, 1) for s in (0, last_state))
        if not bundle.get("ready"):
            fallback += 1
        else:
            ready = True
            break
        if ticks > 20 and nodes == 0:
            break
    final = manager.bundle(task, max_level=max_level, weights=weights, budget=0)
    full_bundle = skill_sf_i0._model_bundle(manager._active_model().predict, task, max_level)
    full_solve = _diagnostic_solve_full(full_bundle)
    expected = skill_sf.gpi_policy(
        full_bundle["nexts"], full_solve["tables"], skill_sf.BASES, weights)
    equal_policy = (ready and bool(final.get("exact"))
                    and list(final.get("policy", [])) == list(expected))
    return {
        "budget": budget, "budget_ready": ready, "budget_ok": max_nodes <= budget,
        "budget_max_nodes": max_nodes, "budget_nodes": total, "budget_ticks": ticks,
        "budget_fallback_ticks": fallback, "decision_ok": decision_ok,
        "equal_policy": equal_policy,
    }


def _lcsf_progress_check(split, index, seed, practice_pairs, budget=32, max_level=1,
                         change_every=3, limit=8000):
    env, task, _, _, _ = _fit_lcsf_model(split, index, practice_pairs)
    manager = _SFManager("latent_sf", seed, tick_budget=budget, restart_limit=2,
                         settle_ticks=4)
    pairs = practice(split, index, practice_pairs)
    first_item, first_op = pairs[0]
    first_result = env.apply(first_item, first_op)
    for _ in range(12):
        manager.observe(first_item, first_op, first_result)
    manager.bundle(task, max_level=max_level, budget=0)
    fresh = [(it, op) for it, op in pairs if (it, op) != (first_item, first_op)]
    ticks = position = max_nodes = fallback = 0
    ready, approximate = False, False
    while ticks < limit:
        if ticks % change_every == 0 and position < len(fresh):
            item, op = fresh[position]
            position += 1
            manager.observe(item, op, env.apply(item, op))
        nodes = manager.advance(budget)
        max_nodes = max(max_nodes, nodes)
        bundle = manager.bundle(task, max_level=max_level, budget=0)
        ticks += 1
        if not bundle.get("ready"):
            fallback += 1
        else:
            ready, approximate = True, bool(bundle.get("approximate"))
            break
    return {
        "progress_ready": ready, "progress_terminated": ready and ticks < limit,
        "progress_ticks": ticks, "progress_max_nodes": max_nodes,
        "progress_budget_ok": max_nodes <= budget, "progress_fallback_ticks": fallback,
        "progress_restarts": manager.job_restarts,
        "progress_forced_finishes": manager.forced_finishes,
        "progress_knowledge_changes": manager.knowledge_changes,
        "progress_approximate": approximate,
        "progress_approximate_completions": manager.approximate_completions,
        "progress_restarts_bounded": manager.job_restarts <= 2,
    }


def _lcsf_summarize(rows, seeds):
    summary = []
    for arm in LCSF_ARMS:
        data = [row for row in rows if row["arm"] == arm]
        if not data:
            continue
        per_seed = {}
        for seed in seeds:
            runs = [row for row in data if row["seed"] == seed]
            if runs:
                per_seed[str(seed)] = {
                    key: sum(float(row[key]) for row in runs) / len(runs)
                    for key in LCSF_METRICS}
        entry = {"arm": arm, "runs": len(data), "privileged": arm == "oracle",
                 "per_seed": per_seed}
        entry.update({key: _median([p[key] for p in per_seed.values()])
                      for key in LCSF_METRICS})
        summary.append(entry)
    return summary


def _lcsf_world(split, index, seeds, practice_pairs, ticks, max_level, budget, period,
                cache_capacity, weight_capacity, arms, checks):
    env, task, model, model_updates, model_cpu_us = _fit_lcsf_model(
        split, index, practice_pairs)
    bundle = skill_sf_i0._model_bundle(model.predict, task, max_level)
    tables = _diagnostic_solve_full(bundle)["tables"]
    true_next, _ = skill_sf.model_transitions(env.apply, task)
    true_nexts, true_features = skill_sf.state_tables(true_next, task, max_level)
    oracle_layers = _lcsf_layers(true_nexts, true_features, ticks, period)
    world_rows = []
    for seed in seeds:
        for arm in arms:
            world_rows.append(_lcsf_run_row(
                arm, env, task, split, index, seed, model, model_updates,
                model_cpu_us, bundle, tables, oracle_layers, ticks, max_level, period,
                practice_pairs, budget, cache_capacity, weight_capacity))
    check_row = None
    if checks:
        seed = seeds[0]
        check_row = {
            "world": index, "seed": seed,
            **_lcsf_revalue_check(split, index, seed, practice_pairs),
            **_lcsf_cache_check(split, index, seed, practice_pairs),
            **_lcsf_budget_check(split, index, seed, practice_pairs, max_level=max_level),
            **_lcsf_progress_check(split, index, seed, practice_pairs, max_level=max_level),
        }
    return world_rows, check_row


def _lcsf_world_worker(args):
    return _lcsf_world(*args)


def evaluate_lcsf(split: str, worlds: int = 4, seeds=(0, 1), practice_pairs=LCSF_PRACTICE,
                  ticks=LCSF_TICKS, max_level=LCSF_MAX_LEVEL, budget=LCSF_BUDGET,
                  period=LCSF_PERIOD, cache_capacity=SF_CACHE_CAP,
                  weight_capacity=SF_WEIGHT_CAP, arms=LCSF_ARMS, checks=True,
                  commit: str = UNKNOWN, dirty: str = UNKNOWN, image: str = UNKNOWN,
                  workers: int = 1) -> dict:
    """Latent-cause context cache + resumable SF budget on a hidden-switch task family."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, arms = tuple(seeds), tuple(arms)
    if (worlds < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds)
            or not arms or any(arm not in LCSF_ARMS for arm in arms)
            or practice_pairs < 0 or ticks < 2 or max_level < 1 or budget < 1
            or period < 1 or cache_capacity < 1 or weight_capacity < 1
            or not isinstance(workers, int) or workers < 1):
        raise ValueError("invalid worlds, seeds, arms or lcsf settings")
    tasks = [
        (split, index, seeds, practice_pairs, ticks, max_level, budget, period,
         cache_capacity, weight_capacity, arms, checks)
        for index in range(worlds)]
    if workers == 1 or worlds == 1:
        results = [_lcsf_world_worker(args) for args in tasks]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers, worlds)) as pool:
            results = list(pool.map(_lcsf_world_worker, tasks))
    rows = [row for world_rows, _ in results for row in world_rows]
    check_rows = [check for _, check in results if check is not None]
    summary = _lcsf_summarize(rows, seeds)
    by = {row["arm"]: row for row in summary}
    calibration = {}
    oracle = by.get("oracle", {}).get("score")
    controls = [by[name]["score"] for name in ("weighted_plan", "replan") if name in by]
    if oracle is not None and controls:
        best = max(controls)
        calibration.update({
            "oracle": oracle, "best_control": best,
            "oracle_minus_best_control": oracle - best,
            "ceiling_separates_controls": oracle - best >= 0.2,
            "ceiling_saturated": oracle - best < 0.2, "floor": oracle <= 0.2,
            "oracle_below_one": oracle < 1.0})
        for arm in arms:
            if arm in by and arm != "oracle":
                gap = by[arm]["score"] - oracle
                calibration[f"{arm}_minus_oracle"] = gap
                calibration[f"inconclusive_{arm}_vs_oracle"] = abs(gap) < 0.2
    if "full_sf" in by and "local_sf" in by:
        gap = by["full_sf"]["score"] - by["local_sf"]["score"]
        calibration["full_minus_local"] = gap
        calibration["inconclusive_full_vs_local"] = abs(gap) < 0.2
        table = by["full_sf"].get("table_cells") or 0.0
        local = by["local_sf"].get("local_cells") or 0.0
        calibration["local_memory_ratio"] = local / table if table else None
        full_bytes = by["full_sf"].get("memory_bytes") or 0.0
        local_bytes = by["local_sf"].get("memory_bytes") or 0.0
        calibration["local_memory_bytes_ratio"] = (
            local_bytes / full_bytes if full_bytes else None)
    mechanism = {key: all(bool(row[key]) for row in check_rows) for key in (
        "decision_ok", "budget_ok", "equal_policy", "same_tables", "same_cache",
        "task_ok", "weight_ok", "progress_terminated", "progress_budget_ok",
        "progress_restarts_bounded")}
    mechanism["revalue_consequence_recomputed_max"] = max(
        (row["consequence_recomputed"] for row in check_rows), default=None)
    mechanism["cache_task_evictions_min"] = min(
        (row["task_evictions"] for row in check_rows), default=None)
    mechanism["cache_weight_evictions_min"] = min(
        (row["weight_evictions"] for row in check_rows), default=None)
    mechanism["progress_forced_finishes_min"] = min(
        (row["progress_forced_finishes"] for row in check_rows), default=None)
    return {
        "experiment": "lcsf", "split": split, "worlds": worlds, "seeds": list(seeds),
        "practice": practice_pairs, "ticks": ticks, "max_level": max_level,
        "budget": budget, "period": period, "switch_weights": {
            "before": list(skill_sf_i0.W_BEFORE), "after": list(skill_sf_i0.W_AFTER)},
        "cache_capacity": cache_capacity, "weight_capacity": weight_capacity,
        "workers": workers, "arms": list(arms), "privileged": ["oracle"], "replays": 0,
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "rows": rows, "summary": summary, "calibration": calibration,
        "checks": check_rows, "mechanism": mechanism,
    }


def _bootstrap_ci(values, draws=1000, seed=0):
    if not values:
        return [None, None]
    n = len(values)
    if n == 1 or max(values) == min(values):
        return [values[0], values[0]]
    rng = random.Random(seed)
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n
             for _ in range(draws)]
    means.sort()
    return [means[int(0.025 * (draws - 1))], means[int(0.975 * (draws - 1))]]


def _stats(values):
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None,
                "std": None, "ci95": [None, None]}
    mean = sum(values) / len(values)
    std = ((sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
           if len(values) > 1 else 0.0)
    return {"n": len(values), "mean": mean, "median": _median(values),
            "min": min(values), "max": max(values), "std": std,
            "ci95": _bootstrap_ci(values)}


def _sf_compare_uncertainty(rows, arms):
    per_arm = {}
    world_means = {}
    for arm in arms:
        arm_rows = [row for row in rows if row["arm"] == arm]
        worlds = sorted({row["world"] for row in arm_rows})
        per_world, means = [], []
        for world in worlds:
            values = [float(row["score"]) for row in arm_rows
                      if row["world"] == world]
            mean = sum(values) / len(values)
            means.append(mean)
            per_world.append({"world": world, "n": len(values), "mean": mean,
                              "min": min(values), "max": max(values)})
        world_means[arm] = {item["world"]: item["mean"] for item in per_world}
        all_scores = [float(row["score"]) for row in arm_rows]
        per_arm[arm] = {
            "arm": arm, "score": _stats(means),
            "row_min": min(all_scores) if all_scores else None,
            "row_max": max(all_scores) if all_scores else None,
            "per_world": per_world,
        }
    pairs = (("full_sf", "weighted_plan"), ("full_sf", "replan"),
             ("local_sf", "weighted_plan"), ("local_sf", "replan"),
             ("local_sf", "full_sf"), ("lcsf", "weighted_plan"),
             ("lcsf", "replan"), ("lcsf", "full_sf"), ("full_sf", "oracle"),
             ("local_sf", "oracle"), ("weighted_plan", "oracle"),
             ("replan", "oracle"), ("lcsf", "oracle"))
    differences = {}
    for left, right in pairs:
        if left not in world_means or right not in world_means:
            continue
        common = sorted(set(world_means[left]) & set(world_means[right]))
        diffs = [world_means[left][world] - world_means[right][world]
                 for world in common]
        entry = _stats(diffs)
        entry["practical_threshold"] = 0.2
        entry["inconclusive_below_0_2"] = (
            abs(entry["mean"]) < 0.2 if entry["mean"] is not None else None)
        entry["ci95_includes_zero"] = (
            entry["ci95"][0] <= 0.0 <= entry["ci95"][1]
            if entry["mean"] is not None else None)
        entry["per_world"] = [
            {"world": world,
             "difference": world_means[left][world] - world_means[right][world]}
            for world in common]
        differences[f"{left}_minus_{right}"] = entry
    return {"arms": per_arm, "differences": differences,
            "bootstrap": {"draws": 1000, "seed": 0,
                          "unit": "world mean over seeds",
                          "paired": "world-paired differences"}}


def _sfc_summarize(rows, seeds, arms):
    summary = []
    for arm in arms:
        data = [row for row in rows if row["arm"] == arm]
        if not data:
            continue
        per_seed = {}
        for seed in seeds:
            runs = [row for row in data if row["seed"] == seed]
            if runs:
                per_seed[str(seed)] = {
                    key: sum(float(row[key]) for row in runs) / len(runs)
                    for key in SFC_METRICS}
        entry = {"arm": arm, "runs": len(data), "privileged": arm == "oracle",
                 "ceiling": arm == "oracle", "per_seed": per_seed,
                 "budget_scope": SFC_BUDGET_SCOPE,
                 "per_tick_budget_ok": all(row["budget_ok"] for row in data),
                 "off_tick_work_bounded": False,
                 "unbounded_work": sorted({
                     item for row in data for item in row["unbounded_work"]}),
                 "unmeasured_work": sorted({
                     item for row in data for item in row["unmeasured_work"]})}
        entry.update({key: _median([p[key] for p in per_seed.values()])
                      for key in SFC_METRICS})
        summary.append(entry)
    return summary


def _sfc_calibration(summary, arms):
    by = {row["arm"]: row for row in summary}
    out = {}
    oracle = by.get("oracle", {}).get("score")
    if oracle is not None:
        out["oracle"] = oracle
        out["oracle_below_one"] = oracle < 1.0
        simples = [name for name in ("weighted_plan", "replan") if name in by]
        if simples:
            best_arm = max(simples, key=lambda name: by[name]["score"])
            best = by[best_arm]["score"]
            out["best_simple_control_arm"] = best_arm
            out["best_simple_control"] = best
            out["oracle_minus_best_simple_control"] = oracle - best
            out["ceiling_separates_controls"] = oracle - best >= 0.2
            out["ceiling_saturated"] = oracle - best < 0.2
        out["floor"] = oracle <= 0.2
        for arm in arms:
            if arm in by:
                gap = by[arm]["score"] - oracle
                out[f"{arm}_minus_oracle"] = gap
                out[f"{arm}_optimality_gap"] = oracle - by[arm]["score"]
                out[f"{arm}_optimality_ratio"] = (
                    by[arm]["score"] / oracle if oracle else None)
                out[f"inconclusive_{arm}_vs_oracle"] = abs(gap) < 0.2
        for left, right in (("full_sf", "local_sf"), ("full_sf", "weighted_plan"),
                            ("full_sf", "replan"), ("local_sf", "weighted_plan"),
                            ("local_sf", "replan"), ("lcsf", "weighted_plan"),
                            ("lcsf", "replan"), ("lcsf", "full_sf")):
            if left in by and right in by:
                gap = by[left]["score"] - by[right]["score"]
                out[f"{left}_minus_{right}"] = gap
                out[f"inconclusive_{left}_vs_{right}"] = abs(gap) < 0.2
        if "full_sf" in by and "best_simple_control" in out:
            gap = by["full_sf"]["score"] - out["best_simple_control"]
            out["full_sf_minus_best_simple"] = gap
            out["full_sf_benefit_ge_0_2"] = gap >= 0.2
            out["full_sf_remains_experimental"] = gap < 0.2
    if "full_sf" in by and "local_sf" in by:
        full_score, local_score = by["full_sf"]["score"], by["local_sf"]["score"]
        full_bytes = by["full_sf"].get("memory_bytes") or 0.0
        local_bytes = by["local_sf"].get("memory_bytes") or 0.0
        out["full_minus_local"] = full_score - local_score
        out["inconclusive_full_vs_local"] = abs(full_score - local_score) < 0.2
        out["local_memory_bytes_ratio"] = (
            local_bytes / full_bytes if full_bytes else None)
        out["local_quality_no_loss_lt_0_2"] = (full_score - local_score) < 0.2
        out["local_lighter_candidate"] = (
            (full_score - local_score) < 0.2 and full_bytes > 0
            and local_bytes <= 0.5 * full_bytes)
    return out


def _sfc_budget_accounting(rows, arms, budget):
    out = {}
    for arm in arms:
        data = [row for row in rows if row["arm"] == arm]
        if not data:
            continue
        out[arm] = {
            "budget": budget,
            "budget_scope": SFC_BUDGET_SCOPE,
            "per_tick_work_includes": [
                "planner_path_nodes", "replan_dp_nodes_on_change",
                "local_sf_work", "full_sf_policy_rebuild_nodes",
                "lcsf_sf_job_nodes"],
            "rows_over_budget": sum(1 for row in data if not row["budget_ok"]),
            "per_tick_work_max": max(row["budget_nodes_max"] for row in data),
            "per_tick_budget_ok": all(row["budget_ok"] for row in data),
            "off_tick_work_bounded": False,
            "off_tick_unbounded_work": sorted({
                item for row in data for item in row["unbounded_work"]}),
            "off_tick_cpu_us_median": _median([
                row["off_tick_unbounded_cpu_us"] for row in data]),
            "off_tick_nodes_median": _median([
                row["off_tick_unbounded_nodes"] for row in data]),
            "unmeasured_work": sorted({
                item for row in data for item in row["unmeasured_work"]}),
            "separated_cost_counters": {
                "planner_cpu_us_median": _median([
                    row["planner_cpu_us"] for row in data]),
                "sf_update_cpu_us_median": _median([
                    row["sf_update_cpu_us"] for row in data]),
                "policy_rebuild_cpu_us_median": _median([
                    row["policy_rebuild_cpu_us"] for row in data]),
                "planner_nodes_total_median": _median([
                    row["planner_nodes_total"] for row in data]),
                "sf_update_nodes_total_median": _median([
                    row["sf_update_nodes_total"] for row in data]),
                "policy_rebuild_nodes_total_median": _median([
                    row["policy_rebuild_nodes_total"] for row in data]),
            },
        }
    return out


def _sfc_mechanism(rows, arms, ticks, practice_pairs):
    def arm_rows(name):
        return [row for row in rows if row["arm"] == name]
    full, local, lcsf = arm_rows("full_sf"), arm_rows("local_sf"), arm_rows("lcsf")
    budget_fields = (
        "budget_scope", "per_tick_work_measured", "off_tick_work_bounded",
        "unbounded_work", "unmeasured_work", "budget_nodes_max",
        "budget_nodes_total", "budget_over_ticks", "budget_ok",
        "planner_cpu_us", "planner_nodes_total", "planner_nodes_max_per_tick",
        "sf_update_cpu_us", "sf_update_nodes_total",
        "sf_update_nodes_max_per_tick", "policy_rebuild_cpu_us",
        "policy_rebuild_nodes_total", "policy_rebuild_nodes_max_per_tick",
        "other_tick_cpu_us", "off_tick_unbounded_cpu_us",
        "off_tick_unbounded_nodes")
    mech = {
        "rows": len(rows),
        "policy_ticks_accounted": all(row["unaccounted_ticks"] == 0 for row in rows),
        "budget_accounting_present": all(
            all(key in row for key in budget_fields) for row in rows),
        "budget_columns_consistent": all(
            row["budget_ok"] == (row["budget_nodes_max"] <= row["budget"])
            for row in rows),
        "budget_ok": all(row["budget_ok"] for row in rows),
        "budget_nodes_max_le_budget": all(
            row["budget_nodes_max"] <= row["budget"] for row in rows),
        "budget_over_budget_arms": sorted({
            row["arm"] for row in rows if not row["budget_ok"]}),
        "budget_components_le_total": all(
            row["budget_nodes_max"] + 1e-9 >= max(
                row["planner_nodes_max_per_tick"],
                row["sf_update_nodes_max_per_tick"],
                row["policy_rebuild_nodes_max_per_tick"],
                row["local_policy_work_max_per_tick"]) for row in rows),
        "work_labels_present": all(
            row["budget_scope"] == SFC_BUDGET_SCOPE
            and row["per_tick_work_measured"] is True
            and row["off_tick_work_bounded"] is False
            and isinstance(row["unbounded_work"], list)
            and isinstance(row["unmeasured_work"], list) for row in rows),
        "unbounded_work_declared": all(bool(row["unbounded_work"]) for row in rows),
        "separated_cost_counters_present": all(all(
            key in row for key in (
                "planner_cpu_us", "sf_update_cpu_us", "policy_rebuild_cpu_us",
                "planner_nodes_total", "sf_update_nodes_total",
                "policy_rebuild_nodes_total")) for row in rows),
        "replays_zero": all(row["replays"] == 0 for row in rows),
        "privileged_only_oracle": all(
            row["privileged"] == (row["arm"] == "oracle") for row in rows),
        "oracle_experiences_zero": all(
            row["experiences"] == 0 for row in arm_rows("oracle")),
        "learned_experiences_equal": all(
            row["experiences"] == practice_pairs for row in rows
            if row["arm"] != "oracle"),
        "full_sf_uses_sf_all_ticks": bool(full) and all(
            row["sf_used_ticks"] == ticks and row["fallback_ticks"] == 0
            for row in full),
        "local_sf_uses_local_all_ticks": bool(local) and all(
            row["sf_used_ticks"] == ticks and row["fallback_ticks"] == 0
            for row in local),
        "lcsf_sf_plus_fallback_equals_ticks": bool(lcsf) and all(
            row["sf_used_ticks"] + row["fallback_ticks"] == ticks
            for row in lcsf),
        "planner_arms_not_sf": all(
            row["sf_used_ticks"] == 0 and row["fallback_ticks"] == 0
            for row in rows
            if row["arm"] in ("weighted_plan", "replan", "oracle")),
    }
    spread = 0.0
    for arm in arms:
        for world in {row["world"] for row in rows if row["arm"] == arm}:
            values = [row["score"] for row in rows
                      if row["arm"] == arm and row["world"] == world]
            if values:
                spread = max(spread, max(values) - min(values))
    mech["max_within_world_seed_score_spread"] = spread
    return mech


def _sf_compare_world(args):
    (split, index, seeds, practice_pairs, ticks, max_level, budget, period, arms) = args
    env, task, model, model_updates, model_cpu_us = _fit_lcsf_model(
        split, index, practice_pairs)
    bundle = skill_sf_i0._model_bundle(model.predict, task, max_level)
    bundle_prep_cpu_us = bundle["prep_cpu_us"]
    full_solve = _diagnostic_solve_full(bundle)
    tables = full_solve["tables"]
    started = time.process_time_ns()
    true_next, _ = skill_sf.model_transitions(env.apply, task)
    true_nexts, true_features = skill_sf.state_tables(true_next, task, max_level)
    oracle_layers = _lcsf_layers(true_nexts, true_features, ticks, period)
    oracle_build_cpu_us = (time.process_time_ns() - started) / 1000.0
    rows = []
    for seed in seeds:
        for arm in arms:
            row = _lcsf_run_row(
                arm, env, task, split, index, seed, model, model_updates, model_cpu_us,
                bundle, tables, oracle_layers, ticks, max_level, period,
                practice_pairs, budget, SF_CACHE_CAP, SF_WEIGHT_CAP, extra=True,
                prep_cpu_us=(0.0 if arm in ("weighted_plan", "lcsf", "oracle")
                             else bundle_prep_cpu_us),
                full_solve=full_solve,
                oracle_build_cpu_us=oracle_build_cpu_us if arm == "oracle" else 0.0)
            if arm == "full_sf":
                row["solve_cpu_us"] = full_solve["solve_cpu_us"]
                row["solve_nodes"] = full_solve["solve_nodes"]
            rows.append(row)
    return rows


def evaluate_sf_compare(split: str, worlds: int = SFC_DEFAULT_WORLDS,
                        seeds=SFC_DEFAULT_SEEDS, practice_pairs: int = SFC_PRACTICE,
                        ticks: int = SFC_TICKS, max_level: int = SFC_MAX_LEVEL,
                        budget: int = SFC_BUDGET, period: int = SFC_PERIOD,
                        arms=LCSF_ARMS, commit: str = UNKNOWN,
                        dirty: str = UNKNOWN, image: str = UNKNOWN,
                        workers: int = 1) -> dict:
    """Decisive full-SF vs local-SF vs strong-simple-planner comparison (val only)."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, arms = tuple(seeds), tuple(arms)
    if (worlds < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds)
            or not arms or any(arm not in LCSF_ARMS for arm in arms)
            or practice_pairs < 0 or ticks < 2 or max_level < 1 or budget < 1
            or period < 1 or not isinstance(workers, int) or workers < 1):
        raise ValueError("invalid worlds, seeds, arms or sf-compare settings")
    started = time.process_time()
    tasks = [
        (split, index, seeds, practice_pairs, ticks, max_level, budget, period, arms)
        for index in range(worlds)]
    if workers == 1 or worlds == 1:
        results = [_sf_compare_world(args) for args in tasks]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers, worlds)) as pool:
            results = list(pool.map(_sf_compare_world, tasks))
    rows = [row for world_rows in results for row in world_rows]
    summary = _sfc_summarize(rows, seeds, arms)
    return {
        "experiment": "sf_compare", "revision": 2, "split": split, "worlds": worlds,
        "seeds": list(seeds), "practice": practice_pairs, "ticks": ticks,
        "max_level": max_level, "budget": budget, "period": period,
        "switch_weights": {"before": list(skill_sf_i0.W_BEFORE),
                           "after": list(skill_sf_i0.W_AFTER)},
        "cache_capacity": SF_CACHE_CAP, "weight_capacity": SF_WEIGHT_CAP,
        "workers": workers, "arms": list(arms), "privileged": ["oracle"],
        "replays": 0, "cpu_s": time.process_time() - started,
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "rows": rows, "summary": summary,
        "uncertainty": _sf_compare_uncertainty(rows, arms),
        "calibration": _sfc_calibration(summary, arms),
        "budget_accounting": _sfc_budget_accounting(rows, arms, budget),
        "mechanism": _sfc_mechanism(rows, arms, ticks, practice_pairs),
    }


def evaluate(split: str, worlds: int = 4, sf_worlds: int = 2, seeds=(0, 1, 2),
             scenarios=SCENARIOS, agents=AGENTS, sf_arms=SF_ARMS, suite: str = "both",
             commit: str = UNKNOWN, dirty: str = UNKNOWN, image: str = UNKNOWN,
             period: int = LCSF_PERIOD, budget: int = LCSF_BUDGET,
             checks: bool = True, workers: int = 1) -> dict:
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    if suite not in ("both", "life", "sf", "integrated", "lcsf", "sf-compare"):
        raise ValueError("suite must be both, life, sf, integrated, lcsf or sf-compare")
    started = time.process_time()
    report = {"split": split, "worlds": worlds, "sf_worlds": sf_worlds,
              "seeds": list(seeds), "scenarios": list(scenarios), "agents": list(agents),
              "sf_arms": list(sf_arms), "suite": suite,
              "manifest": {"commit": commit, "dirty": dirty, "image": image,
                           "python": platform.python_version()}}
    if suite in ("both", "life"):
        report["life"] = evaluate_life(split, worlds, seeds, scenarios, agents)
    if suite in ("both", "sf"):
        report["sf"] = evaluate_sf(split, sf_worlds, seeds, sf_arms)
    if suite == "integrated":
        report["integrated"] = evaluate_integrated(
            split, worlds, seeds, commit=commit, dirty=dirty, image=image)
    if suite == "lcsf":
        report["lcsf"] = evaluate_lcsf(
            split, worlds, seeds, period=period, budget=budget, checks=checks,
            commit=commit, dirty=dirty, image=image, workers=workers)
    if suite == "sf-compare":
        report["sf_compare"] = evaluate_sf_compare(
            split, worlds, seeds, budget=budget, period=period, commit=commit,
            dirty=dirty, image=image, workers=workers)
    report["cpu_s"] = time.process_time() - started
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.skill_latent_life")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--sf-worlds", type=int, default=2)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--agents", default=",".join(AGENTS))
    parser.add_argument("--sf-agents", default=",".join(SF_ARMS))
    parser.add_argument(
        "--suite", choices=("both", "life", "sf", "integrated", "lcsf", "sf-compare"),
        default="both")
    parser.add_argument("--lcsf-period", type=int, default=LCSF_PERIOD)
    parser.add_argument("--lcsf-budget", type=int, default=LCSF_BUDGET)
    parser.add_argument("--lcsf-workers", type=int, default=1)
    parser.add_argument("--no-lcsf-checks", action="store_true")
    for flag in ("--commit", "--dirty", "--image"):
        parser.add_argument(flag, default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    try:
        args = parser.parse_args(argv)
        split_seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        scenarios = [part.strip() for part in args.scenarios.split(",") if part.strip()]
        agents = [part.strip() for part in args.agents.split(",") if part.strip()]
        sf_arms = [part.strip() for part in args.sf_agents.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, args.sf_worlds, split_seeds,
                          scenarios, agents, sf_arms, args.suite,
                          args.commit, args.dirty, args.image,
                          args.lcsf_period, args.lcsf_budget,
                          not args.no_lcsf_checks, args.lcsf_workers)
    except ValueError as error:
        print(f"lab.skill_latent_life: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
