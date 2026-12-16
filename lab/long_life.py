"""LL1/LL2 long-life pilot: one I0 resident for many ticks on ``val`` (not citable).

One uninterrupted I0 stream alternates three worlds (A, changed B, detour) in fixed phases.
Checkpoints every N ticks measure retention of held-out tasks from earlier phases, interference
on the early observed pairs, further learning on a new held-out world against a fresh twin,
memory/state growth and per-tick CPU (mean/p99/max).  All variants share the first 32 practice
observations; ``idle`` then gets no new observations for the same number of ticks as ``context``
and ``overwrite`` (time vs experience control).  LL2 adds the existing ``LatentCauseAgent``
(bounded causes, no log) as variant ``latent``, thin one-factor controls
(``context_noverify``, ``context_noplan``, ``context_shared``), optional evaluator-only
diagnostics separating state facts, access, self-directed recovery, hard further learning
(budget 32) and stale-entry cleanup, separate ``persistent_bytes``/``planning_bytes`` memory
counters, and parallel independent worlds via ``--jobs``/``ProcessPoolExecutor``.  No
phase/world label reaches the agent; true-rules ceilings and diagnostics are evaluation-only
privileges.  ``test`` is refused.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, math, os, pickle, platform, random, sys, tempfile, time
from pathlib import Path
from lab import skill_options
from lab.env import SPLITS, derive_seed
from lab.skill import (OPS, Rule, World, composition_ops, composition_roles, composition_world,
                       detour_world, items, world)
from lab.skill_agents import _one_step
from lab.skill_eval import _median as _raw_median
from lab.skill_i0 import (CHANGED, DEPTH, I0Agent, NEW_LEARN, NEW_TASKS, TASK_ACTIONS, TASK_TICKS,
                          UNKNOWN, _checkpoint, _memory_stats, _new_model, _observe, _play_tasks,
                          _reverse, _set_env)
from lab.skill_i0r import _clean_stale
from lab.skill_latent import LatentCauseAgent
from lab.skill_save import (Resident, SaveError, TaskState, _canonical, _encode_state,
                            load_exact, save, state_hash)
from lab.skill_tasks import (Task, composition_open_tasks, composition_practice,
                             composition_tasks, detour_tasks, practice, shortest_path,
                             tasks)
from lab.skill_transfer import target_world

LEARN = 32
LL3_VARIANTS = ("context", "overwrite")
LL3_TICKS, LL3_PHASE_TICKS = 400, 400
LL3_LIFE_TASKS, LL3_HELD_TASKS = 4, 4
LL3_LIFE_DEPTH, LL3_COMPOSITION_DEPTH = 6, 8
LL3_TARGET_BUDGET = 64
LL3_CAL_BUDGETS = (8, 16, 24, 32, 48, 64)
LL3_CAL_LOW, LL3_CAL_HIGH = 0.2, 0.8
LL3_EXTRA_PRACTICE, LL3_OPTION_BUDGET, LL3_LARGE_BUDGET = 64, 16, 256
LL3_ARMS = ("main", "yoked", "fresh_zero", "diverse", "repeat", "coverage")
TICKS = 10000
CHECKPOINT = 1000
PHASE_TICKS = 1000
CHECK_TASKS = 4
LIFE_TASKS = 12
FURTHER_CHANGED = 4
HARD_CHANGED, HARD_LEARN, HARD_TASKS, HARD_BUDGET = 8, 96, 4, 32
LEARN_STEPS = (0, 16, 32, 64, 96)
PROBE_PAIRS, RECOVERY_PAIRS, RECOVERY_ROUNDS = 32, 8, 4
RECOVERY_FAMILY = "B"
SCHEDULE = ("A", "B", "detour", "A", "B", "detour", "A", "B", "detour", "A")
VARIANTS = ("context", "overwrite", "idle")
AVAILABLE_VARIANTS = VARIANTS + ("latent", "context_noverify", "context_noplan",
                                 "context_shared")
MODEL_NAMES = {"context": "i0_context", "overwrite": "i0_overwrite", "idle": "i0_context"}
FAMILIES = ("A", "B", "detour")


class _LatentModel(LatentCauseAgent):
    """Thin adapter exposing existing latent causes as models/current to I0Agent/probes."""
    def __init__(self, seed=0, **kwargs):
        super().__init__(seed, **kwargs)
        self._append_cause()  # one empty cause: same state as after the first observation

    @property
    def models(self):
        return [cause.model for cause in self.causes]

    @property
    def current(self):
        return self.active

    @current.setter
    def current(self, index):
        if index is None:
            return
        if not 0 <= index < len(self.causes):
            raise ValueError("bad latent cause index")
        self.active = index

    def prepare(self):
        for cause in self.causes:
            cause.model.prepare()


class _NoVerifyAgent(I0Agent):
    """I0 without prediction verification/invalidation (planning/context unchanged)."""
    def _predictions_changed(self):
        return False


class _NoPlanAgent(I0Agent):
    """I0 with the existing one-step predictor instead of Thinker search planning."""
    def decide(self, item, goal):
        self.last_path, self.last_nodes = "noplan", 0
        self.last_path_nodes = {}
        self.last_verify_nodes = self.last_verify_ns = self._tick_nodes = 0
        if item == goal:
            return None
        actor = type("_Actor", (), {"predict": self.predict, "rng": self.rng})()
        return _one_step(actor, item, goal)


def _median(values):
    values = [value for value in values if value is not None]
    return _raw_median(values) if values else None


def _make_plan(split, index, check_tasks, new_learn, new_tasks, extra=False,
               shared=False):
    envs = {"A": world(split, index), "B": target_world(split, index, CHANGED),
            "detour": detour_world(split, index, DEPTH)}
    life, held, revs = {}, {}, {}
    for family, env in envs.items():
        if family == "detour":
            pool = detour_tasks(split, index, DEPTH, LIFE_TASKS + check_tasks)
        else:
            pool = tasks(split, index, DEPTH, LIFE_TASKS + check_tasks, env=env)
        if len(pool) > check_tasks:
            life[family], held[family] = pool[:-check_tasks], pool[-check_tasks:]
        else:
            life[family], held[family] = pool, pool
        revs[family] = _reverse(env)
    env_f = target_world(split, index, FURTHER_CHANGED)
    plan = {"envs": envs, "life": life, "held": held, "revs": revs,
            "pairs_a": practice(split, index, LEARN),
            "further": {
                "env": env_f, "rev": _reverse(env_f),
                "pairs": practice(split, index, LEARN + new_learn)[LEARN:],
                "tasks": tasks(split, index, DEPTH, new_tasks, env=env_f)}}
    if extra:
        probes = practice(split, index, LEARN + HARD_LEARN + PROBE_PAIRS)[
            LEARN + HARD_LEARN:]
        env_h = target_world(split, index, HARD_CHANGED)
        plan.update({
            "probes": probes,
            "recovery": practice(split, index, RECOVERY_PAIRS),
            "hard": {"env": env_h, "rev": _reverse(env_h),
                     "pairs": practice(split, index, LEARN + HARD_LEARN)[LEARN:],
                     "tasks": tasks(split, index, DEPTH, HARD_TASKS, env=env_h),
                     "probes": probes}})
    if shared:
        pool = [(item, op) for item in items() for op in range(OPS)]
        streams = {}
        for family in FAMILIES:
            order = list(pool)
            random.Random(derive_seed("ll2-shared-stream", split, index,
                                      family)).shuffle(order)
            streams[family] = order
        plan["shared"] = streams
    return plan


def _fresh_model(variant, env, seed):
    if variant == "latent":
        return _LatentModel(seed)
    name = "i0_overwrite" if variant == "overwrite" else "i0_context"
    return _new_model(name, env, seed).model


def _wrap_agent(variant, model, seed):
    if variant == "context_noverify":
        return _NoVerifyAgent(model, seed)
    if variant == "context_noplan":
        return _NoPlanAgent(model, seed)
    return I0Agent(model, seed)


def _make_agent(variant, env, seed):
    return _wrap_agent(variant, _fresh_model(variant, env, seed), seed)


def _new_runner(split, index, seed, variant):
    env = world(split, index)
    resident = Resident(_make_agent(variant, env, seed), env)
    resident.ll_state = {"tick": 0, "phase": None, "task_seq": 0,
                         "tasks_started": 0, "tasks_solved": 0}
    return resident


def _finish_task(resident):
    """Count and end the current task exactly once (goal reached before reset)."""
    task_state = resident.task
    if task_state is None:
        return
    if task_state.item == task_state.goal:
        resident.ll_state["tasks_solved"] += 1
    resident.agent.end_task()
    resident.task = None


def _tick(resident, plan, learn, phase_ticks=PHASE_TICKS, tracker=None, shared=False):
    state, agent, tick = resident.ll_state, resident.agent, resident.ll_state["tick"]
    if tick < LEARN:
        item, op = plan["pairs_a"][tick]
        result = plan["envs"]["A"].apply(item, op)
        agent.stats["lived"] += 1
        _observe(agent, item, op, result)
        if tracker is not None:
            tracker.setdefault("A", {})[(item, op)] = result
        state["tick"] = tick + 1
        return op
    phase = (tick - LEARN) // phase_ticks
    family = SCHEDULE[phase % len(SCHEDULE)]
    if state["phase"] != phase:
        _finish_task(resident)
        env = plan["envs"][family]
        resident.env = env
        _set_env(agent, env)
        state["phase"] = phase
    task_state = resident.task
    if (task_state is None or task_state.age >= TASK_TICKS
            or task_state.item == task_state.goal):
        _finish_task(resident)
        pool = plan["life"][family]
        chosen = pool[state["task_seq"] % len(pool)]
        state["task_seq"] += 1
        state["tasks_started"] += 1
        agent.start_task()
        task_state = TaskState(state["task_seq"] - 1, chosen.start, chosen.goal, 0,
                               state["tasks_started"], 0)
        resident.task = task_state
    op = agent.decide(task_state.item, task_state.goal)
    if op is not None:
        result = resident.env.apply(task_state.item, op)
        agent.stats["lived"] += 1
        if learn and not shared:
            _observe(agent, task_state.item, op, result)
            if tracker is not None:
                tracker.setdefault(family, {})[(task_state.item, op)] = result
        task_state.item, task_state.actions = result, task_state.actions + 1
    if shared and learn:
        env = plan["envs"][family]
        stream = plan["shared"][family]
        s_item, s_op = stream[(tick - LEARN) % len(stream)]
        s_result = env.apply(s_item, s_op)
        _observe(agent, s_item, s_op, s_result)
        if tracker is not None:
            tracker.setdefault(family, {})[(s_item, s_op)] = s_result
    task_state.age += 1
    state["tick"] = tick + 1
    return op


def _pair_acc(agent, pairs, env):
    snap = copy.deepcopy(agent)
    model = snap.model
    prepare = getattr(model, "prepare", None)
    if prepare is not None:
        prepare()
    return sum(int(model.predict(item, op) == env.apply(item, op))
               for item, op in pairs) / len(pairs)


def _state_bytes(resident):
    try:
        return len(_canonical(_encode_state(resident)))
    except SaveError:
        return len(pickle.dumps(resident.agent.model))


def _memory_info(agent):
    model = getattr(agent, "model", None)
    if hasattr(model, "causes"):
        causes = list(model.causes)
        observations = sum(sum(len(v) for v in getattr(cause.model, "_results", {}).values())
                           for cause in causes)
        return {"contexts": len(causes), "observations": observations, "rules": 0,
                "log": 0, "causes": len(causes), "switches": model.switches,
                "creates": model.creates, "evictions": model.evictions,
                "rejected": model.rejected}
    return _memory_stats(agent)


def _model_bytes(model):
    try:
        return len(pickle.dumps(model))
    except Exception:
        return None


def _planning_bytes(agent):
    state = {"thinker": getattr(agent, "thinker", None),
             "last_path": getattr(agent, "last_path", None),
             "last_nodes": getattr(agent, "last_nodes", 0),
             "last_path_nodes": getattr(agent, "last_path_nodes", {}),
             "last_verify_nodes": getattr(agent, "last_verify_nodes", 0),
             "last_verify_ns": getattr(agent, "last_verify_ns", 0),
             "tick_nodes": getattr(agent, "_tick_nodes", 0)}
    try:
        return len(pickle.dumps(state))
    except Exception:
        return None


def _prepare(model):
    prepare = getattr(model, "prepare", None)
    if prepare is not None:
        prepare()


def _models(model):
    return list(model.models) if hasattr(model, "models") else [model]


def _accuracy(model, pairs, env):
    if not pairs:
        return None
    return sum(int(model.predict(item, op) == env.apply(item, op))
               for item, op in pairs) / len(pairs)


def _facts_in_state(model, pairs, env):
    if not pairs:
        return None, None
    tables = [(getattr(target, "_results", {}))
              for target in _models(model)]
    stored = wrong = 0
    for item, op in pairs:
        truth = env.apply(item, op)
        values = [table.get(op, {}).get(item) for table in tables
                  if item in table.get(op, {})]
        if truth in values:
            stored += 1
        if any(value != truth for value in values):
            wrong += 1
    return stored / len(pairs), wrong / len(pairs)


def _counts(model):
    if hasattr(model, "causes"):
        return {"contexts": len(model.causes), "switches": model.switches,
                "creates": model.creates, "evictions": model.evictions,
                "rejected": model.rejected}
    return {"contexts": len(model.models) if hasattr(model, "models") else 1}


def _state_access(agent, plan, history):
    model = agent.model
    probes = plan.get("probes") or []
    observed = {family: list(history.get(family, {})) for family in FAMILIES}
    facts = {family: (_facts_in_state(model, observed[family], plan["envs"][family])
                      if observed[family] else (None, None))
             for family in FAMILIES}
    original = getattr(model, "current", None)
    _prepare(model)
    active = {family: _accuracy(model, observed[family], plan["envs"][family])
              for family in FAMILIES}
    probe_active = {family: _accuracy(model, probes, plan["envs"][family])
                    for family in FAMILIES}
    best = {family: {"observed": (None, None), "probe": (None, None)}
            for family in FAMILIES}
    if hasattr(model, "models"):
        for index in range(len(model.models)):
            model.current = index
            for family in FAMILIES:
                env = plan["envs"][family]
                for key, pairs in (("observed", observed[family]), ("probe", probes)):
                    value = _accuracy(model, pairs, env)
                    current = best[family][key][0]
                    if value is not None and (current is None or value > current):
                        best[family][key] = (value, index)
        model.current = original
    else:
        for family in FAMILIES:
            best[family]["observed"] = (active[family], 0)
            best[family]["probe"] = (probe_active[family], 0)
    out = {}
    for family in FAMILIES:
        stored, wrong = facts[family]
        best_obs, best_index = best[family]["observed"]
        best_probe, probe_index = best[family]["probe"]
        out[family] = {
            "observed_pairs": len(observed[family]),
            "facts_in_state": stored, "facts_wrong": wrong,
            "active_predict": active[family], "best_stored_predict": best_obs,
            "best_stored_index": best_index,
            "access_gap": (None if best_obs is None or active[family] is None
                           else best_obs - active[family]),
            "probe_active": probe_active[family], "probe_best": best_probe,
            "probe_best_index": probe_index,
            "probe_access_gap": (None if best_probe is None
                                 or probe_active[family] is None
                                 else best_probe - probe_active[family]),
            "models": len(_models(model))}
    return out


def _recovery_probe(agent, plan, families=FAMILIES):
    pairs, probes = plan.get("recovery") or [], plan.get("probes") or []
    out = {}
    for family in families:
        env = plan["envs"][family]
        snap = copy.deepcopy(agent.model)
        before = _counts(snap)
        curve = []
        if probes:
            _prepare(snap)
            curve.append(_accuracy(snap, probes, env))
        else:
            curve.append(None)
        for _ in range(RECOVERY_ROUNDS):
            for item, op in pairs:
                snap.observe(item, op, env.apply(item, op))
            _prepare(snap)
            curve.append(_accuracy(snap, probes, env) if probes else None)
        after = _counts(snap)
        out[family] = {"probe_before": curve[0], "probe_after": curve[-1],
                       "curve": curve, "counts_before": before, "counts_after": after}
    return out


def _hard_learning_probe(agent_model, variant, seed, plan):
    hard = plan["hard"]
    env, pairs, probes, tasks, rev = (hard["env"], hard["pairs"], hard["probes"],
                                      hard["tasks"], hard["rev"])
    fresh = _make_agent(variant, env, seed).model
    practice_model = copy.deepcopy(fresh)
    for item, op in plan["pairs_a"]:
        practice_model.observe(item, op, plan["envs"]["A"].apply(item, op))
    bases = {"fresh": fresh, "practice_only": practice_model,
             "after_life": copy.deepcopy(agent_model)}
    histories = {}
    for name, base in bases.items():
        working, previous = copy.deepcopy(base), 0
        task_curve, unseen_curve = [], []
        for step in LEARN_STEPS:
            for item, op in pairs[previous:step]:
                working.observe(item, op, env.apply(item, op))
            previous = step
            _prepare(working)
            unseen_curve.append(_accuracy(working, probes, env))
            runner = _wrap_agent(variant, working, seed)
            task_curve.append(_play_tasks(runner, env, tasks, rev, False, None)
                              ["solved_rate"])
        histories[name] = {
            "tasks": task_curve, "unseen": unseen_curve,
            "time_to_half": next((step for step, rate in zip(LEARN_STEPS, task_curve)
                                  if rate is not None and rate >= 0.5), None),
            "time_to_80_unseen": next((step for step, rate in zip(LEARN_STEPS,
                                                                  unseen_curve)
                                       if rate is not None and rate >= 0.8), None)}
    ceiling = _play_tasks(_new_model("ceiling", env, 0), env, tasks, rev, False,
                          None)["solved_rate"]
    index = LEARN_STEPS.index(HARD_BUDGET)
    at_budget = {name: {"tasks": histories[name]["tasks"][index],
                        "unseen": histories[name]["unseen"][index]}
                 for name in histories}
    return {"changed": HARD_CHANGED, "depth": DEPTH, "steps": list(LEARN_STEPS),
            "task_count": len(tasks), "histories": histories,
            "budget": HARD_BUDGET, "at_budget": at_budget,
            "ceiling": {"tasks": ceiling, "privileged": True}, "privileged": True}


def _rate_model(model, variant, seed, env, tasks, rev):
    _prepare(model)
    return _play_tasks(_wrap_agent(variant, model, seed), env, tasks, rev,
                       False, None)["solved_rate"]


def _cleanup_probe(agent_model, variant, seed, plan):
    further = plan["further"]
    env, pairs, tasks, rev = (further["env"], further["pairs"],
                              further["tasks"], further["rev"])
    fresh = _make_agent(variant, env, seed).model
    for item, op in pairs:
        fresh.observe(item, op, env.apply(item, op))
    practice = _make_agent(variant, env, seed).model
    for item, op in plan["pairs_a"]:
        practice.observe(item, op, plan["envs"]["A"].apply(item, op))
    for item, op in pairs:
        practice.observe(item, op, env.apply(item, op))
    raw = copy.deepcopy(agent_model)
    for item, op in pairs:
        raw.observe(item, op, env.apply(item, op))
    facts, _ = _facts_in_state(raw, pairs, env)
    _prepare(raw)
    active_exact = _accuracy(raw, pairs, env)
    cleaned_after, removed_after = _clean_stale(I0Agent(raw, seed), env)
    cleaned_before, removed_before = _clean_stale(
        I0Agent(agent_model, seed), env)
    before_model = copy.deepcopy(cleaned_before.model)
    for item, op in pairs:
        before_model.observe(item, op, env.apply(item, op))
    return {
        "fresh": _rate_model(fresh, variant, seed, env, tasks, rev),
        "practice_only": _rate_model(practice, variant, seed, env, tasks, rev),
        "after_life": _rate_model(raw, variant, seed, env, tasks, rev),
        "clean_after": _rate_model(cleaned_after.model, variant, seed, env, tasks, rev),
        "clean_before": _rate_model(before_model, variant, seed, env, tasks, rev),
        "removed_after": removed_after, "removed_before": removed_before,
        "new_facts_in_state": facts, "new_active_exact": active_exact,
        "tasks": len(tasks), "pairs": len(pairs), "privileged": True}


def _diagnose(agent, plan, variant, seed, history):
    return {
        "state_access": _state_access(agent, plan, history),
        "recovery": _recovery_probe(agent, plan, families=(RECOVERY_FAMILY,)),
        "hard_learning": _hard_learning_probe(agent.model, variant, seed, plan),
        "cleanup": _cleanup_probe(agent.model, variant, seed, plan),
        "history_sizes": {family: len(history.get(family, {})) for family in FAMILIES},
        "privileged": True}


def _cpu_stats(values):
    if not values:
        return {"mean_us": 0.0, "p99_us": 0.0, "max_us": 0.0, "ticks": 0}
    ordered = sorted(values)
    p99 = ordered[max(0, math.ceil(0.99 * len(ordered)) - 1)]
    return {"mean_us": sum(values) / len(values) / 1000.0,
            "p99_us": p99 / 1000.0, "max_us": max(values) / 1000.0,
            "ticks": len(values)}


def _further_eval(agent, variant, seed, further):
    env, pairs, task_list = further["env"], further["pairs"], further["tasks"]
    fresh = _make_agent(variant, env, seed)
    after = I0Agent(copy.deepcopy(agent.model), seed)
    for model in (fresh, after):
        for item, op in pairs:
            model.observe(item, op, env.apply(item, op))
    if not task_list:
        return {"tasks": 0, "fresh": None, "after": None, "delta": None,
                "new_experiences": len(pairs)}
    rates = [_play_tasks(model, env, task_list, further["rev"], False, None)["solved_rate"]
             for model in (fresh, after)]
    return {"tasks": len(task_list), "fresh": rates[0], "after": rates[1],
            "delta": rates[1] - rates[0], "new_experiences": len(pairs)}


def _stored_context_diagnostic(agent, plan):
    """Privileged evaluator-only read of every stored context; never resident input."""
    model = getattr(agent, "model", None)
    if not hasattr(model, "models"):
        return None
    snap = copy.deepcopy(agent)
    pairs, env_a = plan["pairs_a"], plan["envs"]["A"]
    best = None
    for index in range(len(snap.model.models)):
        snap.model.current = index
        prepare = getattr(snap.model, "prepare", None)
        if prepare is not None:
            prepare()
        accuracy = sum(int(snap.model.predict(item, op) == env_a.apply(item, op))
                       for item, op in pairs) / len(pairs)
        if best is None or accuracy > best[0]:
            best = accuracy, index
    accuracy, index = best
    snapshot = copy.deepcopy(agent)
    snapshot.model.current = index
    retention = _checkpoint(snapshot, env_a, plan["held"]["A"], plan["revs"]["A"])
    return {"best_context": index, "old_pair_accuracy": accuracy,
            "retention_A": retention, "privileged": True}


def _checkpoint_eval(resident, plan, tick, variant, seed, interval_ns, check_tasks,
                     phase_ticks):
    agent = resident.agent
    phases = 0 if tick <= LEARN else (tick - LEARN + phase_ticks - 1) // phase_ticks
    seen = []
    for number in range(phases):
        family = SCHEDULE[number % len(SCHEDULE)]
        if family not in seen:
            seen.append(family)
    retention = {family: _checkpoint(agent, plan["envs"][family], plan["held"][family],
                                     plan["revs"][family]) for family in seen}
    memory = _memory_info(agent)
    model = getattr(agent, "model", None)
    return {
        "tick": tick,
        "retention": retention,
        "seen_families": seen,
        "interference": {"old_pair_accuracy":
                         _pair_acc(agent, plan["pairs_a"], plan["envs"]["A"])},
        "retrieval_diagnostic": _stored_context_diagnostic(agent, plan),
        "further": _further_eval(agent, variant, seed, plan["further"]),
        "memory": {**memory, "state_bytes": _state_bytes(resident),
                   "persistent_bytes": _model_bytes(model),
                   "planning_bytes": _planning_bytes(agent),
                   "model_bytes": _model_bytes(model),
                   "state_encoding": "pickle" if hasattr(model, "causes") else "json"},
        "cpu_interval": _cpu_stats(interval_ns),
        "experiences": agent.stats["delivered"],
        "updates": agent.stats["updates"]}


def _ceiling_world(plan, index, check_tasks):
    families = {}
    for family in FAMILIES:
        if plan["held"][family]:
            agent = _new_model("ceiling", plan["envs"][family], 0)
            families[family] = _play_tasks(agent, plan["envs"][family], plan["held"][family],
                                           plan["revs"][family], False, None)["solved_rate"]
    further = plan["further"]
    rate = None
    if further["tasks"]:
        agent = _new_model("ceiling", further["env"], 0)
        rate = _play_tasks(agent, further["env"], further["tasks"], further["rev"],
                           False, None)["solved_rate"]
    return {"world": index, "families": families, "further": rate, "privileged": True}


def _summarize(rows, variants, ticks):
    summary = []
    for name in variants:
        data = [row for row in rows if row["variant"] == name]
        if not data:
            continue
        curve_ticks = sorted({entry["tick"] for row in data for entry in row["curves"]})
        curves = {}
        for tick in curve_ticks:
            entries = [next(e for e in row["curves"] if e["tick"] == tick) for row in data]
            curves[str(tick)] = {
                "retention": {family: _median([e["retention"].get(family)
                                               for e in entries])
                              for family in FAMILIES},
                "old_pair_accuracy": _median([e["interference"]["old_pair_accuracy"]
                                              for e in entries]),
                "stored_old_pair_accuracy": _median([
                    (e["retrieval_diagnostic"] or {}).get("old_pair_accuracy")
                    for e in entries]),
                "stored_retention_A": _median([
                    (e["retrieval_diagnostic"] or {}).get("retention_A")
                    for e in entries]),
                "further_fresh": _median([e["further"]["fresh"] for e in entries]),
                "further_after": _median([e["further"]["after"] for e in entries]),
                "further_delta": _median([e["further"]["delta"] for e in entries]),
                "contexts": _median([e["memory"]["contexts"] for e in entries]),
                "observations": _median([e["memory"]["observations"] for e in entries]),
                "log": _median([e["memory"]["log"] for e in entries]),
                "state_bytes": _median([e["memory"]["state_bytes"] for e in entries]),
                "model_bytes": _median([e["memory"].get("model_bytes")
                                        for e in entries]),
                "persistent_bytes": _median([e["memory"].get("persistent_bytes")
                                             for e in entries]),
                "planning_bytes": _median([e["memory"].get("planning_bytes")
                                           for e in entries]),
                "cpu_mean_us": _median([e["cpu_interval"]["mean_us"] for e in entries]),
                "cpu_p99_us": _median([e["cpu_interval"]["p99_us"] for e in entries]),
                "cpu_max_us": _median([e["cpu_interval"]["max_us"] for e in entries]),
                "experiences": _median([e["experiences"] for e in entries]),
                "updates": _median([e["updates"] for e in entries])}
        final = curves.get(str(ticks), {})
        summary.append({
            "variant": name, "runs": len(data),
            "experiences": _median([row["experiences"] for row in data]),
            "new_experiences": _median([row["new_experiences"] for row in data]),
            "updates": _median([row["updates"] for row in data]),
            "replays": 0,
            "cpu_us_mean": _median([row["cpu_us_mean"] for row in data]),
            "cpu_us_p99": _median([row["cpu_us_p99"] for row in data]),
            "cpu_us_max": _median([row["cpu_us_max"] for row in data]),
            "final": final, "curves": curves})
    return summary


def _evaluate_indices(split, indices, seeds, variants, ticks, checkpoint,
                      phase_ticks, new_learn, new_tasks, check_tasks, diagnostics,
                      shared, commit, dirty, image):
    rows, ceilings = [], []
    need_shared = shared or any(name.endswith("_shared") for name in variants)
    for index in indices:
        plan = _make_plan(split, index, check_tasks, new_learn, new_tasks,
                          extra=diagnostics, shared=need_shared)
        ceilings.append(_ceiling_world(plan, index, check_tasks))
        for seed in seeds:
            for name in variants:
                resident = _new_runner(split, index, seed, name)
                tracker = {family: {} for family in FAMILIES} if diagnostics else None
                learn, interval, all_ns, curves = name != "idle", [], [], []
                use_shared = shared or name.endswith("_shared")
                verify_nodes = 0
                for tick in range(ticks + 1):
                    if tick % checkpoint == 0 or tick == ticks:
                        curves.append(_checkpoint_eval(
                            resident, plan, tick, name, seed, interval, check_tasks,
                            phase_ticks))
                        interval = []
                    if tick == ticks:
                        break
                    started = time.process_time_ns()
                    _tick(resident, plan, learn, phase_ticks, tracker=tracker,
                          shared=use_shared)
                    elapsed = time.process_time_ns() - started
                    verify_nodes += int(getattr(resident.agent,
                                                "last_verify_nodes", 0) or 0)
                    interval.append(elapsed)
                    all_ns.append(elapsed)
                _finish_task(resident)
                agent = resident.agent
                cpu = _cpu_stats(all_ns)
                initial = min(LEARN, ticks)
                row = {
                    "world": index, "seed": seed, "variant": name, "ticks": ticks,
                    "initial_experiences": initial,
                    "experiences": agent.stats["delivered"],
                    "new_experiences": agent.stats["delivered"] - initial,
                    "updates": agent.stats["updates"], "replays": 0,
                    "lived": agent.stats["lived"],
                    "predictions": agent.stats["predictions"],
                    "verify_nodes": verify_nodes,
                    "tasks_started": resident.ll_state["tasks_started"],
                    "tasks_solved": resident.ll_state["tasks_solved"],
                    "invalidations": getattr(agent, "invalidations", 0),
                    "invalidation_causes": dict(getattr(agent, "invalidation_causes", {})),
                    "cpu_us_mean": cpu["mean_us"], "cpu_us_p99": cpu["p99_us"],
                    "cpu_us_max": cpu["max_us"], "cpu_total_ms": sum(all_ns) / 1e6,
                    "curves": curves, "privileged": False}
                if diagnostics:
                    row["diagnostics"] = _diagnose(agent, plan, name, seed, tracker)
                rows.append(row)
    return rows, ceilings


def _evaluate_job(args):
    return _evaluate_indices(*args)


def evaluate(split, worlds=1, seeds=(0, 1, 2), variants=VARIANTS, ticks=TICKS,
             checkpoint=CHECKPOINT, phase_ticks=PHASE_TICKS, new_learn=NEW_LEARN,
             new_tasks=NEW_TASKS, check_tasks=CHECK_TASKS, commit=UNKNOWN,
             dirty=UNKNOWN, image=UNKNOWN, diagnostics=False, world_ids=None,
             shared=False, jobs=1):
    if split != "val":
        raise ValueError("only val is allowed; train and test are refused")
    seeds, variants = tuple(seeds), tuple(variants)
    indices = (list(range(worlds)) if world_ids is None else list(world_ids))
    if (worlds < 1 or not indices or any(not isinstance(index, int) or index < 0
                                         for index in indices)
            or not seeds or any(not isinstance(seed, int) for seed in seeds)
            or not variants or any(name not in AVAILABLE_VARIANTS for name in variants)
            or ticks < 1 or checkpoint < 1 or phase_ticks < 1 or check_tasks < 1
            or new_learn < 0 or new_tasks < 0 or not isinstance(jobs, int) or jobs < 1):
        raise ValueError("invalid dimensions, seeds or variants")
    args = (split, seeds, variants, ticks, checkpoint, phase_ticks, new_learn,
            new_tasks, check_tasks, diagnostics, shared, commit, dirty, image)
    if jobs > 1 and len(indices) > 1:
        from concurrent.futures import ProcessPoolExecutor
        work = [(args[0], [index], *args[1:]) for index in indices]
        with ProcessPoolExecutor(max_workers=min(jobs, len(indices))) as pool:
            parts = list(pool.map(_evaluate_job, work))
        rows = [row for part in parts for row in part[0]]
        ceilings = [ceiling for part in parts for ceiling in part[1]]
    else:
        rows, ceilings = _evaluate_indices(args[0], indices, *args[1:])
    return {
        "split": split, "worlds": len(indices), "seeds": list(seeds),
        "variants": list(variants), "ticks": ticks, "checkpoint": checkpoint,
        "phase_ticks": phase_ticks, "learn": LEARN, "depth": DEPTH,
        "task_ticks": TASK_TICKS, "check_tasks": check_tasks,
        "further_changed": FURTHER_CHANGED, "new_learn": new_learn,
        "new_tasks": new_tasks, "schedule": list(SCHEDULE), "families": list(FAMILIES),
        "diagnostics_enabled": bool(diagnostics), "shared_stream": bool(
            shared or any(name.endswith("_shared") for name in variants)),
        "hard_changed": HARD_CHANGED, "hard_learn": HARD_LEARN,
        "hard_tasks": HARD_TASKS, "hard_budget": HARD_BUDGET,
        "learn_steps": list(LEARN_STEPS),
        "probe_pairs": PROBE_PAIRS, "recovery_pairs": RECOVERY_PAIRS,
        "recovery_rounds": RECOVERY_ROUNDS, "jobs": jobs,
        "privileged": ["ceiling_true_rules", "per_context_retrieval_diagnostic"],
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "ceiling": ceilings, "rows": rows,
        "summary": _summarize(rows, variants, ticks)}


def continuity(split="val", index=0, seed=0, variant="context", ticks=TICKS,
               checkpoint=CHECKPOINT, phase_ticks=PHASE_TICKS, new_learn=NEW_LEARN,
               new_tasks=NEW_TASKS, check_tasks=CHECK_TASKS):
    if split != "val":
        raise ValueError("only val is allowed; train and test are refused")
    if variant not in VARIANTS or ticks < 1 or checkpoint < 1 or phase_ticks < 1:
        raise ValueError("unknown variant or non-positive tick/checkpoint")
    plan = _make_plan(split, index, check_tasks, new_learn, new_tasks)
    learn = variant != "idle"
    resident = _new_runner(split, index, seed, variant)
    mid = ticks // 2
    for _ in range(mid):
        _tick(resident, plan, learn, phase_ticks)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "resident.json"
        save(path, resident)
        restored = load_exact(path)
        saved_equal = state_hash(resident) == state_hash(restored)
        mid_hash = state_hash(resident)
        action_mismatches = hash_mismatches = compared = points = 0
        for _ in range(ticks - mid):
            left = _tick(resident, plan, learn, phase_ticks)
            right = _tick(restored, plan, learn, phase_ticks)
            compared += 1
            action_mismatches += int(left != right)
            now = resident.ll_state["tick"]
            if now % checkpoint == 0 or now == ticks:
                points += 1
                hash_mismatches += int(state_hash(resident) != state_hash(restored))
    return {"split": split, "world": index, "seed": seed, "variant": variant,
            "ticks": ticks, "mid_tick": mid, "compared_ticks": compared,
            "hash_points": points, "save_hash_equal": saved_equal,
            "action_mismatches": action_mismatches,
            "state_hash_mismatches": hash_mismatches, "state_hash_mid": mid_hash}


def _changed_composition_world(split, index):
    """Partial target change: one gadget's restore op targets its spare bit, not its detour."""
    env = composition_world(split, index)
    roles, ops = composition_roles(split, index), composition_ops(split, index)
    rules = list(env.rules)
    old = rules[ops[3]]
    rules[ops[3]] = Rule(old.condition, old.value, roles[0][3])
    return World(tuple(rules))


def _ll3_target_tasks(split, index, env, count):
    """Target life tasks: composition-world two-gadget open tasks (disjoint from held depth-8)."""
    return composition_open_tasks(split, index, 6, count)


def _ll3_held_tasks(split, index, env, life_tasks, depth, count=LL3_HELD_TASKS):
    if depth == 8:
        pools = composition_tasks(split, index, 8, count)
    elif depth == 6:
        pools = composition_open_tasks(split, index, 6, count)
    else:
        pools = tasks(split, index, depth, count * 4 + len(life_tasks), env=env)
    life = {(task.start, task.goal) for task in life_tasks}
    found, seen = [], set()
    for task in pools:
        key = (task.start, task.goal)
        if key not in life and key not in seen:
            found.append(task)
            seen.add(key)
        if len(found) >= count:
            break
    return found[:count]


def _agent_rate(agent, env, task_list, reverse):
    if not task_list:
        return None
    return _play_tasks(copy.deepcopy(agent), env, task_list, reverse, False, None)["solved_rate"]


def _acquire_target_budget(agent, env, task_pool, budget):
    """Autonomous main arm: resident acts on target life tasks until budget observations."""
    observations, trajectories = [], []
    prefix_snapshot = None
    half = budget // 2
    if budget <= 0 or half == 0:
        prefix_snapshot = copy.deepcopy(agent)
    solved = ticks = actions = plays = 0
    max_plays = max(len(task_pool) * 64, budget * 4)
    while len(observations) < budget and task_pool and plays < max_plays:
        task = task_pool[plays % len(task_pool)]
        plays += 1
        agent.start_task()
        item, ops, used_actions, used_ticks = task.start, [], 0, 0
        task_solved = item == task.goal
        while (not task_solved and len(observations) < budget
               and used_actions < TASK_ACTIONS and used_ticks < TASK_TICKS):
            op = agent.decide(item, task.goal)
            if op is not None:
                result = env.apply(item, op)
                if hasattr(agent, "stats"):
                    agent.stats["lived"] += 1
                _observe(agent, item, op, result)
                observations.append((item, op, result))
                ops.append(op)
                item, used_actions = result, used_actions + 1
                if prefix_snapshot is None and len(observations) == half:
                    prefix_snapshot = copy.deepcopy(agent)
            used_ticks += 1
            task_solved = item == task.goal
        agent.end_task()
        if task_solved:
            trajectories.append((task.start, tuple(ops), item))
            solved += 1
        ticks += used_ticks
        actions += used_actions
        if prefix_snapshot is None and len(observations) >= half:
            prefix_snapshot = copy.deepcopy(agent)
    if prefix_snapshot is None:
        prefix_snapshot = copy.deepcopy(agent)
    return {"observations": observations, "trajectories": trajectories,
            "prefix": prefix_snapshot, "solved": solved, "ticks": ticks,
            "actions": actions}


def _fit_stream(pairs, budget):
    pairs = list(pairs)
    if not pairs or budget <= 0:
        return []
    if len(pairs) >= budget:
        return pairs[:budget]
    return [pairs[index % len(pairs)] for index in range(budget)]


def _delivered_arm(variant, env, seed, pairs, observations, budget, held, reverse):
    """Diagnostic delivered-observation control; identical budget for every arm."""
    agent = _make_agent(variant, env, seed)
    half = budget // 2
    prefix_snapshot = copy.deepcopy(agent) if half == 0 else None
    triples = []
    if observations is not None:
        sequence = observations[:budget]
        for position, triple in enumerate(sequence):
            item, op, result = triple
            if position == half and prefix_snapshot is None:
                prefix_snapshot = copy.deepcopy(agent)
            if hasattr(agent, "stats"):
                agent.stats["lived"] += 1
            _observe(agent, item, op, result)
            triples.append((item, op, result))
    else:
        sequence = _fit_stream(pairs, budget)
        for position, (item, op) in enumerate(sequence):
            if position == half and prefix_snapshot is None:
                prefix_snapshot = copy.deepcopy(agent)
            result = env.apply(item, op)
            if hasattr(agent, "stats"):
                agent.stats["lived"] += 1
            _observe(agent, item, op, result)
            triples.append((item, op, result))
    if prefix_snapshot is None:
        prefix_snapshot = copy.deepcopy(agent)
    return {"agent": agent, "final_rate": _agent_rate(agent, env, held, reverse),
            "half_rate": _agent_rate(prefix_snapshot, env, held, reverse),
            "pairs": [(item, op) for item, op, _ in triples],
            "observations": triples}


def _path_pairs(env, task_list):
    pairs, seen = [], set()
    for task in task_list:
        path = shortest_path(env, task.start, task.goal)
        item = task.start
        for op in path or []:
            pair = (item, op)
            if pair not in seen:
                seen.add(pair)
                pairs.append(pair)
            item = env.apply(item, op)
    return pairs


class _OptionPredict:
    """Thin predictor adapter for existing plan_with_options (uses resident model)."""
    def __init__(self, model, ops=OPS):
        self.model, self.ops = model, ops

    def predict(self, item, op):
        return self.model.predict(item, op)


class _SharedOptionModel:
    """Thin resident adapter for skill_options._verify_reachable (shared model/experiences)."""
    def __init__(self, agent, ops=OPS):
        self.agent, self.ops = agent, ops

    def predict(self, item, op):
        return self.agent.model.predict(item, op)

    def observe(self, item, op, result):
        if hasattr(self.agent, "stats"):
            self.agent.stats["lived"] += 1
        _observe(self.agent, item, op, result)


def _option_rate(model, env, task_list, options, budget=LL3_OPTION_BUDGET):
    if not task_list:
        return None
    snap = copy.deepcopy(model)
    _prepare(snap)
    predictor = _OptionPredict(snap)
    solved = 0
    for task in task_list:
        path, _ = skill_options.plan_with_options(predictor, task.start, task.goal, options, budget)
        if path is None:
            continue
        item = task.start
        for op in path:
            item = env.apply(item, op)
        solved += int(item == task.goal)
    return solved / len(task_list)


def _changed_composition_tasks(split, index, count):
    changed = _changed_composition_world(split, index)
    ops = composition_ops(split, index)
    full = tuple(ops[:4]) + tuple(ops[4:8])
    found, seen = [], set()
    for base in composition_tasks(split, index, LL3_COMPOSITION_DEPTH, max(count, 4)):
        item = base.start
        for op in full:
            item = changed.apply(item, op)
        path = shortest_path(changed, base.start, item)
        if ((base.start, item) not in seen and path
                and len(path) == LL3_COMPOSITION_DEPTH):
            found.append(Task(base.start, item, LL3_COMPOSITION_DEPTH))
            seen.add((base.start, item))
        if len(found) >= count:
            break
    if len(found) < count:
        for task in tasks(split, index, LL3_COMPOSITION_DEPTH, count, env=changed):
            if (task.start, task.goal) not in seen:
                found.append(task)
                seen.add((task.start, task.goal))
            if len(found) >= count:
                break
    return changed, found[:count]


def _selective_option_probe(agent, variant, seed, split, index, trajectories):
    padded = []
    for start, ops, end in trajectories:
        for tail in (0, 1):
            padded.append((tuple(start) + (tail,) * (16 - len(start)), ops,
                           tuple(end) + (tail,) * (16 - len(end))))
    options, _ = skill_options.learn_options(tuple(padded), 2, 2)
    changed_env, changed_tasks = _changed_composition_tasks(split, index, LL3_HELD_TASKS)
    out = {"options_before": len(options), "options_after": 0,
           "invalidations": 0, "relearned": 0, "kept": 0,
           "selective_experiences": 0, "selective_updates": 0,
           "selective_pairs": 0, "changed_tasks": len(changed_tasks),
           "stale_rate": None, "stale_after_rate": None, "updated_rate": None,
           "changed_rule_diff": 1, "privileged": False}
    if not options or not changed_tasks or not padded:
        return out
    start = padded[0][0]
    out["stale_rate"] = _option_rate(agent.model, changed_env, changed_tasks, options)
    working = copy.deepcopy(agent)
    updated, stats, _ = skill_options._verify_reachable(
        changed_env, _SharedOptionModel(working), options, start)
    pairs = stats.pop("pairs", set())
    out.update({
        "options_after": len(updated),
        "invalidations": stats["invalidations"], "relearned": stats["relearned"],
        "kept": len(options) - stats["invalidations"],
        "selective_experiences": stats["experiences"],
        "selective_updates": stats["updates"], "selective_pairs": len(pairs),
        "stale_after_rate": _option_rate(working.model, changed_env, changed_tasks, options),
        "updated_rate": _option_rate(working.model, changed_env, changed_tasks, updated)})
    return out


def _ll3_probes(agent, variant, seed, split, index, env, held, reverse, observations,
                life_pairs):
    model = agent.model
    active = copy.deepcopy(model)
    _prepare(active)
    active_rate = _rate_model(copy.deepcopy(active), variant, seed, env, held, reverse)
    path_pairs = _path_pairs(env, held)
    old_stored, old_wrong = _facts_in_state(active, life_pairs, env)
    observed = list({(item, op): (item, op) for item, op, _ in observations}.values())
    new_stored, new_wrong = _facts_in_state(active, observed, env)
    path_pred = _accuracy(active, path_pairs, env) if path_pairs else None
    stored_path, wrong_path = _facts_in_state(active, path_pairs, env)
    cleaned, removed = _clean_stale(copy.deepcopy(agent), env)
    clean_rate = _rate_model(cleaned.model, variant, seed, env, held, reverse)
    noplan = _NoPlanAgent(copy.deepcopy(active), seed)
    no_plan_rate = _agent_rate(noplan, env, held, reverse)
    large = I0Agent(copy.deepcopy(active), seed, budget=LL3_LARGE_BUDGET)
    large_rate = _agent_rate(large, env, held, reverse)
    contexts = getattr(model, "models", None)
    active_pred = _accuracy(active, path_pairs, env) if path_pairs else None
    best_pred = best_task = best_idx = best_task_idx = None
    if contexts is not None:
        for position in range(len(contexts)):
            snap = copy.deepcopy(model)
            snap.current = position
            _prepare(snap)
            value = _accuracy(snap, path_pairs, env) if path_pairs else None
            if value is not None and (best_pred is None or value > best_pred):
                best_pred, best_idx = value, position
            rate = _rate_model(snap, variant, seed, env, held, reverse)
            if rate is not None and (best_task is None or rate > best_task):
                best_task, best_task_idx = rate, position
        context_count = len(contexts)
    else:
        context_count, best_pred, best_task, best_idx, best_task_idx = (
            1, active_pred, active_rate, 0, 0)
    observed_pairs = {(item, op) for item, op, _ in observations}
    coverage = (len(set(path_pairs) & observed_pairs) / len(path_pairs) if path_pairs else None)
    extra = copy.deepcopy(agent)
    practice_pairs = composition_practice(split, index, LL3_EXTRA_PRACTICE)
    for item, op in practice_pairs:
        result = env.apply(item, op)
        if hasattr(extra, "stats"):
            extra.stats["lived"] += 1
        _observe(extra, item, op, result)
    extra_rate = _rate_model(extra.model, variant, seed, env, held, reverse)
    gap = (lambda a, b: None if a is None or b is None else b - a)
    return {
        "privileged": True,
        "facts_old_stored": old_stored, "facts_old_wrong": old_wrong,
        "facts_new_stored": new_stored, "facts_new_wrong": new_wrong,
        "removed_stale": removed, "clean_rate": clean_rate,
        "active_rate": active_rate, "contexts": context_count,
        "active_path_pred": active_pred, "best_stored_path_pred": best_pred,
        "best_context_index": best_idx, "access_gap": gap(active_pred, best_pred),
        "best_context_task_rate": best_task, "best_context_index_task": best_task_idx,
        "task_gap": gap(active_rate, best_task),
        "path_prediction": path_pred, "no_plan_rate": no_plan_rate,
        "large_budget_rate": large_rate,
        "target_experiences": len(observations), "observed_target_pairs": len(observed_pairs),
        "path_pairs": len(path_pairs), "observed_path_coverage": coverage,
        "stored_path_coverage": stored_path, "stored_path_wrong": wrong_path,
        "extra_practice_pairs": len(practice_pairs), "extra_practice_rate": extra_rate,
        "distribution_lift": gap(active_rate, extra_rate)}


def _ll3_median(values):
    values = [value for value in values if isinstance(value, (int, float))
              and not isinstance(value, bool) and value is not None]
    return _raw_median(values) if values else None


def _ll3_cal_stat(values):
    values = [value for value in values if isinstance(value, (int, float))
              and not isinstance(value, bool) and value is not None]
    return sum(values) / len(values) if values else None


def _ll3_hash(observations):
    return hashlib.sha256(json.dumps(
        [[list(item), op, list(result)] for item, op, result in observations]
    ).encode("utf-8")).hexdigest()


def _ll3_row(index, seed, variant, arm, agent, pairs, life_exp, target_exp, held,
             path_keys, final_rate, half_rate, cpu_ns, work_ticks, held_depth,
             target_solved=0, target_ticks=0, probes=None, selective=None,
             privileged=False, state_bytes=None, observations=None):
    pair_set = set(pairs)
    coverage = (len(path_keys & pair_set) / len(path_keys) if path_keys else None)
    gain = (final_rate - half_rate if final_rate is not None and half_rate is not None
            else None)
    cpu_total = cpu_ns / 1000.0
    return {
        "world": index, "seed": seed, "variant": variant, "arm": arm,
        "source": "own" if arm == "main" else ("none" if arm == "fresh_zero"
                                                else "delivered"),
        "delivered": arm in ("yoked", "diverse", "repeat", "coverage"),
        "diagnostic": arm != "main",
        "privileged": bool(privileged),
        "held_depth": held_depth, "held_tasks": len(held),
        "life_experiences": life_exp, "target_experiences": target_exp,
        "target_distinct_pairs": len(pair_set),
        "experiences": agent.stats.get("delivered", 0),
        "updates": agent.stats.get("updates", 0),
        "lived": agent.stats.get("lived", 0),
        "predictions": agent.stats.get("predictions", 0), "replays": 0,
        "half_rate": half_rate, "final_rate": final_rate, "experience_gain": gain,
        "path_pairs": len(path_keys), "observed_path_coverage": coverage,
        "target_life_solved": target_solved, "target_ticks": target_ticks,
        "sequence_hash": _ll3_hash(observations) if observations is not None else None,
        "probes": probes, "selective": selective,
        "cpu_us_total": cpu_total,
        "cpu_us_mean": cpu_total / max(1, work_ticks),
        "persistent_bytes": _model_bytes(agent.model),
        "planning_bytes": _planning_bytes(agent),
        "state_bytes": (state_bytes if state_bytes is not None
                        else _model_bytes(agent.model)),
        "memory": _memory_info(agent),
    }


def _evaluate_ll3_world(payload):
    split, index, seeds, variants, life_ticks, phase_ticks, held_depth, target_budget = payload
    env = composition_world(split, index)
    life_tasks = _ll3_target_tasks(split, index, env, LL3_LIFE_TASKS)
    held = _ll3_held_tasks(split, index, env, life_tasks, held_depth, LL3_HELD_TASKS)
    reverse = _reverse(env)
    path_pairs = _path_pairs(env, held)
    path_keys = set(path_pairs)
    ceiling = _new_model("ceiling", env, 0)
    ceiling_out = {"world": index, "tasks": len(held),
                   "rate": _agent_rate(ceiling, env, held, reverse), "privileged": True}
    plan = _make_plan(split, index, 1, 8, 1)
    life_pairs = list(plan["pairs_a"])
    diverse_stream = composition_practice(split, index, target_budget)
    repeat_base = composition_practice(split, index, 4)
    coverage_stream = path_pairs or diverse_stream
    rows = []
    for seed in seeds:
        for name in variants:
            started = time.process_time_ns()
            runner = _new_runner(split, index, seed, name)
            for _ in range(life_ticks):
                _tick(runner, plan, True, phase_ticks)
            _finish_task(runner)
            agent = runner.agent
            acquired = _acquire_target_budget(agent, env, life_tasks, target_budget)
            observations = acquired["observations"]
            main_final = _agent_rate(agent, env, held, reverse)
            main_half = _agent_rate(acquired["prefix"], env, held, reverse)
            probes = _ll3_probes(agent, name, seed, split, index, env, held, reverse,
                                 observations, life_pairs)
            selective = _selective_option_probe(agent, name, seed, split, index,
                                                acquired["trajectories"])
            elapsed_ns = time.process_time_ns() - started
            try:
                state_bytes = _state_bytes(runner)
            except SaveError:
                state_bytes = _model_bytes(agent.model)
            main_pairs = [(item, op) for item, op, _ in observations]
            rows.append(_ll3_row(
                index, seed, name, "main", agent, main_pairs,
                agent.stats["delivered"] - len(observations), len(observations), held,
                path_keys, main_final, main_half, elapsed_ns,
                life_ticks + acquired["ticks"], held_depth,
                target_solved=acquired["solved"], target_ticks=acquired["ticks"],
                probes=probes, selective=selective, state_bytes=state_bytes,
                observations=observations))
            yoked_started = time.process_time_ns()
            yoked = _delivered_arm(name, env, seed, None, observations, len(observations),
                                   held, reverse)
            yoked_ns = time.process_time_ns() - yoked_started
            yoked_row = _ll3_row(
                index, seed, name, "yoked", yoked["agent"], yoked["pairs"], 0,
                len(observations), held, path_keys, yoked["final_rate"],
                yoked["half_rate"], yoked_ns, max(1, len(observations)), held_depth,
                observations=yoked["observations"])
            rows.append(yoked_row)
            zero_agent = _make_agent(name, env, seed)
            zero_rate = _agent_rate(zero_agent, env, held, reverse)
            rows.append(_ll3_row(
                index, seed, name, "fresh_zero", zero_agent, [], 0, 0, held, path_keys,
                zero_rate, None, 0.0, 1, held_depth))
            for arm, stream in (("diverse", diverse_stream),
                                ("repeat", repeat_base),
                                ("coverage", coverage_stream)):
                arm_started = time.process_time_ns()
                result = _delivered_arm(name, env, seed, stream, None, target_budget,
                                        held, reverse)
                arm_ns = time.process_time_ns() - arm_started
                rows.append(_ll3_row(
                    index, seed, name, arm, result["agent"], result["pairs"], 0,
                    target_budget, held, path_keys, result["final_rate"],
                    result["half_rate"], arm_ns, target_budget, held_depth,
                    privileged=(arm == "coverage"),
                    observations=result["observations"]))
    return rows, ceiling_out


def _calibrate_world(payload):
    split, index, seed, budgets = payload
    env = composition_world(split, index)
    held = composition_tasks(split, index, LL3_COMPOSITION_DEPTH, LL3_HELD_TASKS)
    reverse = _reverse(env)
    out = {}
    for budget in budgets:
        agent = _make_agent("context", env, seed)
        stream = composition_practice(split, index, budget)
        for item, op in _fit_stream(stream, budget):
            if hasattr(agent, "stats"):
                agent.stats["lived"] += 1
            _observe(agent, item, op, env.apply(item, op))
        out[str(budget)] = {"budget": budget,
                            "rate": _agent_rate(agent, env, held, reverse)}
    return {"world": index, "budgets": out}


def calibrate_ll3(split="train", worlds=8, seed=0, budgets=LL3_CAL_BUDGETS, jobs=1):
    """Registered train calibration: choose first target experience budget with fresh median in [0.2, 0.8]."""
    if split != "train":
        raise ValueError("calibration runs only on train; val and test are refused")
    budgets = tuple(budgets)
    if (worlds < 1 or not isinstance(seed, int) or not budgets
            or any(not isinstance(budget, int) or budget < 1 for budget in budgets)
            or not isinstance(jobs, int) or jobs < 1):
        raise ValueError("invalid calibration settings")
    payloads = [(split, index, seed, budgets) for index in range(worlds)]
    if jobs > 1 and len(payloads) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(jobs, len(payloads))) as pool:
            rows = list(pool.map(_calibrate_world, payloads))
    else:
        rows = [_calibrate_world(payload) for payload in payloads]
    means = {}
    for budget in budgets:
        means[str(budget)] = _ll3_cal_stat(
            [row["budgets"][str(budget)]["rate"] for row in rows])
    selected, calibrated = None, False
    for budget in budgets:
        value = means[str(budget)]
        if value is not None and LL3_CAL_LOW <= value <= LL3_CAL_HIGH:
            selected, calibrated = budget, True
            break
    if selected is None:
        selected = min(budgets, key=lambda budget: abs(
            (means[str(budget)] if means[str(budget)] is not None else 0.0) - 0.5))
    return {
        "experiment": "ll3-calibration", "split": split, "worlds": worlds, "seed": seed,
        "budgets": list(budgets), "statistic": "mean",
        "criterion": {
            "low": LL3_CAL_LOW, "high": LL3_CAL_HIGH,
            "rule": "first target budget in registered order whose mean fresh-context held-depth-8 rate over train worlds is in [0.2, 0.8]; else closest to 0.5 and calibrated=false"},
        "means": means, "selected_budget": selected, "calibrated": calibrated,
        "rows": rows,
    }


def _ll3_summary(rows, variants):
    summary = []
    keys = ("life_experiences", "target_experiences", "target_distinct_pairs",
            "experiences", "updates", "lived", "replays", "predictions",
            "target_life_solved", "half_rate", "final_rate", "experience_gain",
            "path_pairs", "observed_path_coverage", "cpu_us_total", "cpu_us_mean",
            "persistent_bytes", "planning_bytes", "state_bytes")
    for name in variants:
        for arm in LL3_ARMS:
            data = [row for row in rows if row["variant"] == name and row["arm"] == arm]
            if not data:
                continue
            entry = {"variant": name, "arm": arm, "runs": len(data),
                     "source": data[0]["source"], "delivered": data[0]["delivered"],
                     "privileged": any(row["privileged"] for row in data)}
            for key in keys:
                entry[key] = _ll3_median([row.get(key) for row in data])
            if arm == "main":
                for section in ("probes", "selective"):
                    section_keys = sorted({key for row in data for key in row[section]})
                    entry[section] = {
                        key: _ll3_median([row[section].get(key) for row in data])
                        for key in section_keys}
            summary.append(entry)
    return summary


def evaluate_ll3(split="val", worlds=4, seeds=(0,), variants=LL3_VARIANTS,
                 life_ticks=LL3_TICKS, phase_ticks=LL3_PHASE_TICKS,
                 held_depth=LL3_COMPOSITION_DEPTH, target_budget=LL3_TARGET_BUDGET,
                 jobs=1, calibration=None, commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    """LL3 r2: calibrated target family, self-acquired main and equal-budget controls."""
    if split != "val":
        raise ValueError("only val is allowed; train and test are refused")
    seeds, variants = tuple(seeds), tuple(variants)
    if (worlds < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds)
            or not variants or any(name not in LL3_VARIANTS for name in variants)
            or life_ticks < 1 or phase_ticks < 1 or held_depth < 1 or target_budget < 1
            or not isinstance(jobs, int) or jobs < 1):
        raise ValueError("invalid worlds, seeds, variants, depths, budget or ticks")
    payloads = [(split, index, seeds, variants, life_ticks, phase_ticks,
                 held_depth, target_budget) for index in range(worlds)]
    if jobs > 1 and len(payloads) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(jobs, len(payloads))) as pool:
            parts = list(pool.map(_evaluate_ll3_world, payloads))
    else:
        parts = [_evaluate_ll3_world(payload) for payload in payloads]
    rows = [row for part in parts for row in part[0]]
    ceilings = [part[1] for part in parts]
    return {
        "experiment": "ll3", "split": split, "worlds": worlds, "seeds": list(seeds),
        "variants": list(variants), "arms": list(LL3_ARMS),
        "life_ticks": life_ticks, "phase_ticks": phase_ticks,
        "target_life_tasks": LL3_LIFE_TASKS, "held_tasks": LL3_HELD_TASKS,
        "life_depth": LL3_LIFE_DEPTH, "held_depth": held_depth,
        "target_budget": target_budget, "extra_practice": LL3_EXTRA_PRACTICE,
        "option_budget": LL3_OPTION_BUDGET, "large_budget": LL3_LARGE_BUDGET,
        "jobs": jobs, "target_family": "composition_world",
        "calibration": calibration,
        "privileged": ["ceiling_true_rules",
                       "probes_cleanup_extra_practice_best_context",
                       "coverage_control_true_path_pairs"],
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "ceilings": ceilings, "rows": rows, "summary": _ll3_summary(rows, variants)}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.long_life")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--variants", default=None)
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--life-ticks", type=int, default=None)
    parser.add_argument("--checkpoint", type=int, default=CHECKPOINT)
    parser.add_argument("--phase-ticks", type=int, default=None)
    parser.add_argument("--new-learn", type=int, default=NEW_LEARN)
    parser.add_argument("--new-tasks", type=int, default=NEW_TASKS)
    parser.add_argument("--check-tasks", type=int, default=CHECK_TASKS)
    parser.add_argument("--ll3", action="store_true")
    parser.add_argument("--ll3-calibrate", action="store_true")
    parser.add_argument("--held-depth", type=int, default=None)
    parser.add_argument("--target-budget", type=int, default=None)
    parser.add_argument("--continuity", action="store_true")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    for flag in ("--commit", "--dirty", "--image"):
        parser.add_argument(flag, default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    args = parser.parse_args(argv)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        default_variants = LL3_VARIANTS if args.ll3 else VARIANTS
        variants = [part.strip() for part in (args.variants or ",".join(default_variants)).split(",")
                    if part.strip()]
        if args.ll3_calibrate:
            report = calibrate_ll3(args.split, args.worlds, seeds[0] if seeds else 0,
                                   jobs=args.jobs)
        elif args.ll3:
            life_ticks = args.life_ticks if args.life_ticks is not None else LL3_TICKS
            phase_ticks = args.phase_ticks if args.phase_ticks is not None else LL3_PHASE_TICKS
            held_depth = args.held_depth if args.held_depth is not None else LL3_COMPOSITION_DEPTH
            budget = args.target_budget if args.target_budget is not None else LL3_TARGET_BUDGET
            report = evaluate_ll3(args.split, args.worlds, seeds, variants, life_ticks,
                                  phase_ticks, held_depth=held_depth, target_budget=budget,
                                  jobs=args.jobs, commit=args.commit, dirty=args.dirty,
                                  image=args.image)
        else:
            phase_ticks = args.phase_ticks if args.phase_ticks is not None else PHASE_TICKS
            report = evaluate(args.split, args.worlds, seeds, variants, args.ticks,
                              args.checkpoint, phase_ticks, args.new_learn,
                              args.new_tasks, args.check_tasks, args.commit, args.dirty,
                              args.image, diagnostics=args.diagnostics, jobs=args.jobs)
            if args.continuity:
                variant = "context" if "context" in variants else variants[0]
                report["continuity"] = continuity(
                    args.split, 0, seeds[0] if seeds else 0, variant, args.ticks,
                    args.checkpoint, phase_ticks, args.new_learn, args.new_tasks,
                    args.check_tasks)
    except ValueError as error:
        print(f"lab.long_life: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
