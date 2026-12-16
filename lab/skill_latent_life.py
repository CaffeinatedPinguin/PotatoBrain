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
from lab.skill_i0 import I0Agent, TrueRules, _checkpoint, _observe, _reverse
from lab.skill_latent import (LatentCauseAgent, ReplayUniformAgent,
                              _accuracy, _hits, _lag, _memory)
from lab.skill_needs import TICKS as NEEDS_TICKS, needs_task
from lab.skill_noise import WindowAgent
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


class _SFManager:
    """Successor features stored per persistent context id (switch) or stale/refresh ablations.

    The cache key includes the persistent context id, task, representation, max level and
    reward weights; the model version is a cheap per-cause counter, not a rescan of results.
    Evicted latent contexts have their SF tables dropped in the same step (no orphans).
    """

    def __init__(self, arm: str, seed: int, latent_capacity: int = 4) -> None:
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
        self.arm, self._cache, self._stale, self._fresh = arm, {}, None, None
        self._last_key, self._versions = None, {}
        self.builds = self.reuses = self.switches = self.prunes = 0
        self.solve_cpu_us = 0.0

    def observe(self, item, op, result) -> None:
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

    def _build(self, model, task, max_level, weights, index):
        started = time.process_time()
        prepare = getattr(model, "prepare", None)
        if prepare is not None:
            prepare()
        bundle = skill_sf_i0._model_bundle(model.predict, task, max_level)
        solve = skill_sf_i0._solve_full(bundle)  # #134 resumable SF mechanism
        table = solve["tables"]
        policy = skill_sf.gpi_policy(bundle["nexts"], table, skill_sf.BASES, weights)
        cache = bundle["cache"]
        cache.owner = model  # restore per-context bound predict after save/resume
        self.builds += 1
        self.solve_cpu_us += (time.process_time() - started) * 1e6
        cells = sum(len(v) for v in table.values()) * skill_sf.FEATURES + len(bundle["nexts"])
        return {"cache": cache, "policy": policy, "cells": cells, "source_index": index}

    def bundle(self, task, max_level=SF_MAX_LEVEL, weights=None, representation=None):
        key, model, index, version = self._active()
        weights = tuple(SF_WEIGHTS[0][1] if weights is None else weights)
        representation = SF_REPRESENTATION if representation is None else representation
        task_key = (task.start, tuple(task.bits))
        cache_key = (key, task_key, representation, max_level, weights)
        if self.arm == "fresh_sf":
            if self._fresh is None:
                self._fresh = self._build(model, task, max_level, weights, index)
            return self._fresh
        if self.arm == "stale_sf":
            if self._stale is None:
                self._stale = self._build(model, task, max_level, weights, index)
            return self._stale
        if self.arm == "latent_sf":
            if self._last_key is not None and key != self._last_key:
                self.switches += 1
            self._last_key = key
            cached = self._cache.get(cache_key)
            if cached is not None and cached[0] == version:
                self.reuses += 1
                return cached[1]
            bundle = self._build(model, task, max_level, weights, index)
            self._cache[cache_key] = (version, bundle)
            return bundle
        if self.arm == "refresh_sf":
            if self._last_key is not None and key != self._last_key:
                self.switches += 1
            self._last_key = key
        return self._build(model, task, max_level, weights, index)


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
    clone.solve_cpu_us = 0.0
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


def evaluate(split: str, worlds: int = 4, sf_worlds: int = 2, seeds=(0, 1, 2),
             scenarios=SCENARIOS, agents=AGENTS, sf_arms=SF_ARMS, suite: str = "both",
             commit: str = UNKNOWN, dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    if suite not in ("both", "life", "sf", "integrated"):
        raise ValueError("suite must be both, life, sf or integrated")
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
    parser.add_argument("--suite", choices=("both", "life", "sf", "integrated"), default="both")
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
                          args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.skill_latent_life: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
