"""I1 one-resident uninterrupted-life harness: val pilot for stages 1-3.

One ``Resident`` object holds both existing components for one uninterrupted
life: ``skill_i0.I0Agent`` around ``TrackedContext``/``ModelAgent``/``TrueRules``
or ``RandomI0`` for transition knowledge and skill A, and the existing
``e5a_voi`` agents for information choice (skill B).  Stages 4-6 are registered
in ``docs/experiments/i1-protocol.md`` and not run here.  Variants share stream,
worlds, seeds, task/episode budgets and counters; only the resident component
composition or prior life differs.  ``ceiling`` is a marked evaluation-only
oracle.  ``test`` is refused.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import platform
import random
import resource
import sys
import time
from pathlib import Path

from lab import e5a_voi, skill_i0
from lab.env import SPLITS
from lab.e5a_voi import (AlwaysAgent, CheapestOnceAgent, LearnedVoiAgent, ModelVoiAgent,
                         NeverAgent, PrivilegedVoiAgent, ScriptedVoiAgent, ThresholdAgent)
from lab.i1_env import (A_ASSESS, A_TASKS, B_ASSESS, B_EPISODES, C_TASKS, CHANGED, DEPTH,
                        HELDOUT, KNOWLEDGE, VOI_ACTIONS, CompositeSession,
                        EpisodeSlice, InteractionSession, a_tasks, composite_success,
                        composite_tasks, heldout_pairs, interaction_success,
                        interaction_tasks, knowledge_stream, new_problem_tasks,
                        new_problem_world, world)
from lab.skill import OPS, practice_items
from lab.skill_agents import ModelAgent
from lab.skill_belief import BeliefAgent, TrackedContext
from lab.skill_eval import _median
from lab.skill_i0 import (I0Agent, RandomI0, TrueRules, _checkpoint, _distances,
                          _exact, _memory_stats, _observe, _play_task, _reverse)
from lab.skill_latent import LatentCauseAgent
from lab.skill_transfer import target_tasks

VARIANTS = ("resident", "overwrite", "scratch", "no_voi", "always", "threshold",
            "cheapest_once", "scripted", "random", "ceiling")
VARIANTS_I1B = ("delivered", "self", "random", "ceiling")
I1C_LEARNERS = ("base", "base_voi", "base_voi_latent", "base_voi_latent_consequence",
                "belief", "current")
VARIANTS_I1C = I1C_LEARNERS + ("random", "ceiling")
VARIANTS_I1R = ("self", "explore", "gap_voi")
I1C_COMPONENTS = {
    "base": (),
    "base_voi": ("voi",),
    "base_voi_latent": ("voi", "latent_cause"),
    "base_voi_latent_consequence": ("voi", "latent_cause", "consequence"),
    "belief": ("voi", "belief"),
    "current": ("context", "voi"),
    "random": (),
    "ceiling": (),
}
C_FAMILIES = ("conjunction", "interaction")
COMPONENT_NAMES = ("context", "belief", "voi", "consequence", "sf", "latent_cause",
                   "discovered_skills")
DEFAULT_COMPONENTS = ("context", "voi")
RESERVED_COMPONENTS = ("sf", "discovered_skills")
UNKNOWN = "unknown"
STAT_KEYS = ("lived", "delivered", "updates", "predictions", "own")
VOI_BLOCK = 5
CHANGE_PROBES = 48
CHANGE_TASKS = 8
CHANGE_TARGET = 0.8
NEW_LEARN = 64
NEW_TASKS = 4
NEW_CHUNKS = (16, 32, 64)
NEW_TARGET = 0.5


class RandomVoi:
    """Uniform random valid VOI action; floor control with no model."""
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def reset(self):
        pass

    def act(self, observation):
        return self.rng.randrange(len(e5a_voi.ACTIONS))

    def observe(self, reward, done):
        pass

    def memory_size(self):
        return 0


class FrozenVoi:
    """Assessment wrapper: acts with a fixed agent state, never updates memory."""
    def __init__(self, agent):
        self._agent = agent

    def reset(self):
        self._agent.reset()

    def act(self, observation):
        return self._agent.act(observation)

    def observe(self, reward, done):
        pass

    def memory_size(self):
        return self._agent.memory_size() if hasattr(self._agent, "memory_size") else 0

    def __getattr__(self, name):
        return getattr(self._agent, name)


def resolve_components(components=None):
    """Ablation interface: enable/disable named components; reserved ones are not attached yet."""
    chosen = set(DEFAULT_COMPONENTS if components is None else components)
    unknown = chosen - set(COMPONENT_NAMES)
    if unknown:
        raise ValueError(f"unknown components: {', '.join(sorted(unknown))}")
    memory = sorted(chosen & {"context", "belief", "latent_cause"})
    if len(memory) > 1:
        raise ValueError(f"choose one memory component: {', '.join(memory)}")
    if "consequence" in chosen and "voi" not in chosen:
        raise ValueError("consequence requires voi")
    pending = sorted(chosen & set(RESERVED_COMPONENTS))
    if pending:
        raise ValueError(f"components registered but not attached in this round: "
                         f"{', '.join(pending)}")
    return frozenset(chosen)


def _transition_agent(name: str, env, seed: int, components=None):
    active = resolve_components(components)
    if name == "random":
        return RandomI0(seed)
    if name == "ceiling":
        return I0Agent(TrueRules(env), seed)
    if name == "overwrite":
        return I0Agent(ModelAgent(seed), seed)
    if "latent_cause" in active:
        model = LatentCauseAgent(seed)
    elif "belief" in active:
        model = BeliefAgent(seed)
    elif "context" in active:
        model = TrackedContext(seed)
    else:
        model = ModelAgent(seed)
    return I0Agent(model, seed)


def _voi_agent(name: str, seed: int, components=None):
    active = resolve_components(components)
    if name in ("resident", "overwrite", "scratch", "delivered", "self", "integrated",
                "diagnostic_model", "minimal", "with_sf", "with_skills", "minimal_extra",
                "no_gap_voi", "current") + I1D_ABLATIONS + I1C_LEARNERS:
        if "voi" not in active:
            return NeverAgent()
        return ModelVoiAgent(seed) if "consequence" in active else LearnedVoiAgent(seed)
    if name == "no_voi":
        return NeverAgent()
    if name == "always":
        return AlwaysAgent()
    if name == "threshold":
        return ThresholdAgent()
    if name == "cheapest_once":
        return CheapestOnceAgent()
    if name == "scripted":
        return ScriptedVoiAgent()
    if name == "random":
        return RandomVoi(seed)
    if name == "ceiling":
        return PrivilegedVoiAgent()
    raise ValueError(f"unknown variant {name!r}")


def _active_model(model):
    if model is None:
        return None
    if hasattr(model, "causes"):
        if not model.causes:
            return None
        model = model.causes[model.active].model
    while hasattr(model, "models"):
        model = model.models[model.current]
    return model


def _op_observations(model, op):
    active = _active_model(model)
    return len(getattr(active, "_results", {}).get(op, {})) if active is not None else 0


class SelfAcquirer:
    """Active observer sharing the world model's exact transition observations (no copy)."""
    def __init__(self, seed: int = 0, transition=None):
        self.rng = random.Random(seed)
        self.transition = transition

    def _model(self):
        if self.transition is None:
            return None
        return getattr(self.transition, "model", self.transition)

    def known(self, state):
        model = self._model()
        if model is None:
            return {}
        out = {}
        for op in range(OPS):
            result = _model_exact(model, state, op)
            if result is not None:
                out[op] = result
        return out

    def choose(self, state):
        known = self.known(state)
        untried = [op for op in range(OPS) if op not in known]
        if untried:
            return self.rng.choice(untried)
        model = self._model()
        best, best_score = [], -1
        for op in range(OPS):
            result = known[op]
            score = sum(1 for other in range(OPS)
                        if _model_exact(model, result, other) is None)
            if score > best_score:
                best, best_score = [op], score
            elif score == best_score:
                best.append(op)
        return self.rng.choice(best)

    def observe(self, state, op, result):
        """The shared world model already stores the transition; nothing is duplicated."""
        pass


class RandomExplorer:
    """Simple exploration floor: uniform random operation, no memory."""
    def __init__(self, seed: int = 0, transition=None):
        self.rng = random.Random(seed)
        self.transition = transition

    def choose(self, state):
        return self.rng.randrange(OPS)

    def observe(self, state, op, result):
        pass


class GapVoiAcquirer(SelfAcquirer):
    """Knowledge-gap-directed acquisition scoring missing transitions with e5a_voi VOI."""
    def _gain(self, state, op):
        model = self._model()
        q = 1.0 if _op_observations(model, op) == 0 else 0.75
        return e5a_voi._voi_gain(0.5, 0, q, 1.0)

    def _gap_score(self, state):
        model = self._model()
        return sum(self._gain(state, op) for op in range(OPS)
                   if _model_exact(model, state, op) is None)

    def choose(self, state):
        model = self._model()
        known = self.known(state)
        untried = [op for op in range(OPS) if op not in known]
        if untried:
            if model is None:
                return self.rng.choice(untried)
            gains = [(self._gain(state, op), op) for op in untried]
            best = max(gain for gain, _ in gains)
            tied = [op for gain, op in gains if abs(gain - best) <= 1e-9]
            return self.rng.choice(tied)
        scored = [(self._gap_score(known[op]), op) for op in range(OPS)]
        best = max(score for score, _ in scored)
        tied = [op for score, op in scored if abs(score - best) <= 1e-9]
        return self.rng.choice(tied)


def _active_component(model):
    if model is None:
        return None
    if hasattr(model, "causes"):
        return model.causes[model.active].model if model.causes else None
    if hasattr(model, "models"):
        return model.models[model.current] if model.models else None
    return model


def _other_components(model):
    if model is None:
        return []
    if hasattr(model, "causes"):
        return [cause.model for i, cause in enumerate(model.causes) if i != model.active]
    if hasattr(model, "models"):
        return [member for i, member in enumerate(model.models) if i != model.current]
    return []


def _raw_predict(agent, item, op):
    model = getattr(agent, "model", agent)
    member = _active_component(model)
    return None if member is None else member.predict(item, op)


class _PredictAdapter:
    """Adapter exposing the active model's raw predict to existing option planning."""
    def __init__(self, agent):
        self.agent = agent
        self.ops = OPS

    def predict(self, item, op):
        return _raw_predict(self.agent, item, op)


def _task_snapshot(agent, env, task):
    from lab.skill_tasks import shortest_path
    path = shortest_path(env, task.start, task.goal)
    if path is None:
        return {"path": 0, "active_ok": True, "other_context_ok": False,
                "alternative_path_known": True, "missing": 0, "wrong": 0}
    item, missing, wrong = task.start, 0, 0
    for op in path:
        truth = env.apply(item, op)
        predicted = _raw_predict(agent, item, op)
        if predicted != truth:
            if predicted is None:
                missing += 1
            else:
                wrong += 1
        item = truth
    active_ok = missing == 0 and wrong == 0
    other_ok = False
    alternative = active_ok
    if not active_ok:
        model = getattr(agent, "model", agent)
        for member in _other_components(model):
            node, ok = task.start, True
            for op in path:
                truth = env.apply(node, op)
                if member.predict(node, op) != truth:
                    ok = False
                    break
                node = truth
            if ok:
                other_ok = True
                break
        from lab.skill_options import plan_with_options
        alt_path, _ = plan_with_options(_PredictAdapter(agent), task.start, task.goal,
                                        (), limit=64)
        alternative = alt_path is not None
    return {"path": len(path), "active_ok": active_ok, "other_context_ok": other_ok,
            "alternative_path_known": alternative, "missing": missing, "wrong": wrong}


def _sequence_reaches_goal(agent, start, ops, goal):
    item = start
    for op in ops:
        predicted = _raw_predict(agent, item, op)
        if predicted is None:
            return False
        item = predicted
    return item == goal


def _classify_attempt(attempt):
    """Evaluator diagnosis label (a heuristic, not a causal proof)."""
    if attempt.get("solved"):
        return "success"
    snapshot = attempt.get("knowledge") or {}
    if not snapshot.get("active_ok", True):
        if snapshot.get("other_context_ok"):
            return "wrong_context"
        if not snapshot.get("alternative_path_known", False):
            return "no_knowledge" if snapshot.get("missing", 0) else "wrong_hypothesis"
    if attempt.get("action_budget_hit") or (attempt.get("actions", 0) > 0
                                           and attempt.get("tick_budget_hit")):
        return "budget_limited"
    if attempt.get("actions", 0) == 0:
        return "no_plan"
    if attempt.get("prediction_mismatch", 0) > 0:
        return "wrong_plan_execution"
    if attempt.get("model_reaches_goal"):
        return "wrong_plan_execution"
    return "no_plan"


class SkillI0Agent(I0Agent):
    """I0 planner with learned options, one shared node budget per tick and selective skills."""
    def __init__(self, model, seed=0, budget=skill_i0.BUDGET):
        super().__init__(model, seed, budget)
        self.ops = OPS
        self._budget_limit = budget
        self.skills = ()
        self.skill_path = ()
        self.skill_expected = ()
        self.skill_uses = 0
        self.skill_plan_decisions = 0
        self.fallback_decisions = 0
        self.skill_plan_nodes = 0
        self.thinker_nodes = 0
        self.used_nodes_total = 0
        self.last_used_nodes = 0
        self.max_tick_nodes = 0
        self.skill_invalidations = 0
        self.skill_relearned = 0
        self._last_skill_stats = {}

    def learn_skills(self, trajectories, env=None, start=None):
        from lab.skill_options import learn_options
        options, stats = learn_options(trajectories, min_support=1)
        def signature(option):
            return (option.ops, option.initiation, option.effect)

        merged = {signature(option): option for option in self.skills}
        added = 0
        for option in options:
            key = signature(option)
            old = merged.get(key)
            if old is None:
                merged[key] = option
                added += 1
            elif option.support > old.support:
                merged[key] = option
        self.skills = tuple(merged.values())
        invalidation = {"invalidations": 0, "relearned": 0, "experiences": 0,
                        "updates": 0, "tests": 0, "before": len(self.skills),
                        "after": len(self.skills), "kept": len(self.skills)}
        if env is not None and self.skills:
            from lab.skill_options import reverify_options
            before = len(self.skills)
            updated, inv = reverify_options(env, self.model, self.skills)
            self.skills = updated
            self.skill_invalidations += inv["invalidations"]
            self.skill_relearned += inv["relearned"]
            invalidation = {"invalidations": inv["invalidations"],
                            "relearned": inv["relearned"],
                            "experiences": inv["experiences"],
                            "updates": inv["updates"], "tests": inv["tests"],
                            "before": before, "after": len(updated),
                            "kept": before - inv["invalidations"]}
            self.stats["lived"] = self.stats.get("lived", 0) + inv["experiences"]
            self.stats["own"] = self.stats.get("own", 0) + inv["experiences"]
            self.stats["updates"] = self.stats.get("updates", 0) + inv["updates"]
        self.skill_path = ()
        self.skill_expected = ()
        self._last_skill_stats = {
            "trajectories": len(trajectories), "library": len(self.skills),
            "memory_ops": sum(len(option.ops) for option in self.skills),
            "added": added, "invalidation": invalidation,
            "uses": self.skill_uses, "skill_plan_decisions": self.skill_plan_decisions,
            "fallback_decisions": self.fallback_decisions,
            "used_nodes_total": self.used_nodes_total,
            "max_tick_nodes": self.max_tick_nodes,
            "skill_invalidations": self.skill_invalidations,
            "skill_relearned": self.skill_relearned,
            "learned_candidates": stats.get("candidates", 0)}
        return self._last_skill_stats

    def start_task(self):
        super().start_task()
        self.skill_path = ()
        self.skill_expected = ()

    def _follow_skill(self, item, goal, limit):
        skill_nodes = 0
        if self.skill_path and self.skill_expected and item == self.skill_expected[0]:
            op = self.skill_path[0]
            expected = self.predict(item, op)
            if expected is not None:
                self.skill_path, self.skill_expected = self.skill_path[1:], self.skill_expected[1:]
                self.skill_uses += 1
                self.skill_plan_decisions += 1
                self.last_path, self.last_nodes = "direct", 0
                return op, 0
        self.skill_path = ()
        self.skill_expected = ()
        if not self.skills:
            return None, 0
        from lab.skill_options import BUDGET as OPTION_BUDGET, plan_with_options
        option_limit = min(limit, OPTION_BUDGET)
        path, nodes = plan_with_options(self, item, goal, self.skills,
                                        limit=option_limit)
        skill_nodes = max(0, min(int(nodes), option_limit))
        self.skill_plan_nodes += skill_nodes
        if not path:
            return None, skill_nodes
        states, node = [], item
        for op in path:
            nxt = self.predict(node, op)
            if nxt is None:
                states = []
                break
            states.append(node)
            node = nxt
        if not states or node != goal:
            return None, skill_nodes
        self.skill_path, self.skill_expected = tuple(path), tuple(states)
        op = self.skill_path[0]
        self.skill_path, self.skill_expected = self.skill_path[1:], self.skill_expected[1:]
        self.skill_uses += 1
        self.skill_plan_decisions += 1
        self.last_path, self.last_nodes = "direct", 0
        return op, skill_nodes

    def decide(self, item, goal):
        limit = self._budget_limit
        op, skill_nodes = self._follow_skill(item, goal, limit)
        if op is not None:
            used = skill_nodes
            self.used_nodes_total += used
            self.last_used_nodes = used
            self.max_tick_nodes = max(self.max_tick_nodes, used)
            self.last_nodes = used
            self._tick_nodes = used
            return op
        if self.thinker is None:
            self.start_task()
        remaining = max(0, limit - skill_nodes)
        saved = self.budget
        self.budget = remaining
        try:
            op = super().decide(item, goal)
        finally:
            self.budget = saved
        thinker_nodes = int(getattr(self, "_tick_nodes", 0))
        thinker_nodes = max(thinker_nodes, int(getattr(self, "last_nodes", 0)))
        thinker_nodes = min(thinker_nodes, remaining)
        self.thinker_nodes += thinker_nodes
        used = skill_nodes + thinker_nodes
        self.fallback_decisions += 1
        self.used_nodes_total += used
        self.last_used_nodes = used
        self.max_tick_nodes = max(self.max_tick_nodes, used)
        self.last_nodes = used
        return op


class MappingLearner:
    """Public-reward learner over four candidate mappings (inferred, flip) -> object."""
    HYPOTHESES = ("inferred", "xor_flip", "const0", "const1")

    def __init__(self):
        self.correct = {name: 0 for name in self.HYPOTHESES}
        self.total = {name: 0 for name in self.HYPOTHESES}

    @staticmethod
    def predict(hypothesis, inferred, flip):
        inferred = 0 if inferred is None else int(bool(inferred))
        flip = int(bool(flip))
        if hypothesis == "inferred":
            return inferred
        if hypothesis == "xor_flip":
            return inferred ^ flip
        if hypothesis == "const0":
            return 0
        if hypothesis == "const1":
            return 1
        raise ValueError(f"unknown hypothesis {hypothesis!r}")

    def best(self):
        return max(self.HYPOTHESES,
                   key=lambda name: (self.correct[name], -self.HYPOTHESES.index(name)))

    def choose(self, inferred, flip):
        if inferred is None:
            return 0
        return self.predict(self.best(), inferred, flip)

    def observe(self, inferred, flip, chosen, reward):
        if inferred is None:
            return
        required = int(chosen) if int(reward) else 1 - int(chosen)
        for name in self.HYPOTHESES:
            self.total[name] += 1
            self.correct[name] += int(self.predict(name, inferred, flip) == required)

    def snapshot(self):
        return {"best": self.best(),
                "correct": dict(self.correct), "total": dict(self.total)}


def _make_acquirer(kind: str, seed: int, transition):
    if kind == "explore":
        return RandomExplorer(seed, transition)
    if kind == "gap_voi":
        return GapVoiAcquirer(seed, transition)
    return SelfAcquirer(seed, transition)


class Resident:
    """One resident object: both persistent components carried through life stages."""
    def __init__(self, name: str, env, seed: int, components=None):
        self.name = name
        self.env = env
        self.seed = seed
        self.components = resolve_components(components)
        self.transition = _transition_agent(name, env, seed, self.components)
        self.voi = _voi_agent(name, seed, self.components)
        self.acquirer = SelfAcquirer(seed, self.transition)
        self.stages: list[str] = []


def _counts(agent):
    stats = getattr(agent, "stats", {})
    return {key: int(stats.get(key, 0)) for key in STAT_KEYS}


def _delta(before, after):
    return {key: after[key] - before[key] for key in STAT_KEYS}


def _replays(agent):
    return int(getattr(getattr(agent, "model", None), "replays", 0))


def _model_exact(model, item, op):
    if model is not None and hasattr(model, "causes"):
        if not model.causes:
            return None
        active = model.causes[model.active].model
        return getattr(active, "_results", {}).get(op, {}).get(item)
    return _exact(model, item, op) if model is not None else None


def _observe_source(agent, item, op, result, source: str):
    """Observe one transition and count own vs delivered at the source."""
    model = getattr(agent, "model", None)
    before = _model_exact(model, item, op)
    context = getattr(model, "current", None)
    cause = (getattr(model, "active", None), len(getattr(model, "causes", ())))
    agent.observe(item, op, result)
    stats = getattr(agent, "stats", None)
    if stats is not None:
        stats[source] = stats.get(source, 0) + 1
        after = _model_exact(model, item, op)
        new_cause = (getattr(model, "active", None), len(getattr(model, "causes", ())))
        if after != before or (context is not None
                               and getattr(model, "current", None) != context) \
                or (cause[1] and new_cause != cause):
            stats["updates"] += 1


def _self_acquire(resident: Resident, env, count: int, start_item, meter,
                  observations=None, acquirer=None, agent=None):
    """Self-directed knowledge acquisition through the resident's observer component."""
    agent = resident.transition if agent is None else agent
    acquirer = resident.acquirer if acquirer is None else acquirer
    state = start_item
    for _ in range(count):
        started = time.process_time_ns()
        choice = acquirer.choose(state)
        result = env.apply(state, choice)
        if hasattr(agent, "stats"):
            agent.stats["lived"] += 1
        acquirer.observe(state, choice, result)
        _observe_source(agent, state, choice, result, "own")
        if observations is not None:
            observations.append((state, choice, result))
        state = result
        meter.append(time.process_time_ns() - started)


def _stage1(resident: Resident, env, stream, heldout, learn: bool = True,
            start_item=None, source=None, cpu_samples=None):
    """Deliver or self-acquire knowledge observations; report counters and held-out accuracy."""
    agent = resident.transition
    before, replay0, meter = _counts(agent), _replays(agent), []
    if learn and start_item is not None:
        _self_acquire(resident, env, len(stream), start_item, meter)
    elif learn:
        for item, op in stream:
            started = time.process_time_ns()
            result = env.apply(item, op)
            if hasattr(agent, "stats"):
                agent.stats["lived"] += 1
            if source is None:
                _observe(agent, item, op, result)
            else:
                _observe_source(agent, item, op, result, source)
            meter.append(time.process_time_ns() - started)
    hits = 0
    for item, op in heldout:
        started = time.process_time_ns()
        predicted = agent.predict(item, op)
        meter.append(time.process_time_ns() - started)
        hits += int(predicted == env.apply(item, op))
    out = _delta(before, _counts(agent))
    out.update({
        "held_pairs": len(heldout),
        "acquired_hits": hits,
        "knowledge_accuracy": hits / len(heldout) if heldout else None,
        "replays": _replays(agent) - replay0,
        "cpu_us": sum(meter) / 1000.0,
    })
    if cpu_samples is not None:
        cpu_samples.extend(value / 1000.0 for value in meter)
    resident.stages.append("stage1")
    return out


def _play_task_source(agent, env, task, reverse, learn, meter, source,
                      observations=None, attempts=None):
    agent.start_task()
    item, dist = task.start, _distances(reverse, task.goal)
    actions = ticks = experiences = 0
    first_drop = None
    solved = item == task.goal
    attempt = None
    if attempts is not None:
        attempt = {"start": task.start, "goal": task.goal, "ops": [], "states": [task.start],
                   "knowledge": _task_snapshot(agent, env, task),
                   "prediction_mismatch": 0}
    while not solved and actions < skill_i0.TASK_ACTIONS and ticks < skill_i0.TASK_TICKS:
        started = time.process_time_ns()
        op = agent.decide(item, task.goal)
        if op is not None:
            prediction = _raw_predict(agent, item, op) if attempt is not None else None
            result = env.apply(item, op)
            if attempt is not None:
                attempt["ops"].append(op)
                attempt["states"].append(result)
                attempt["prediction_mismatch"] += int(prediction != result)
            stats = getattr(agent, "stats", None)
            if meter is not None and stats is not None:
                stats["lived"] += 1
            if learn:
                _observe_source(agent, item, op, result, source)
                if observations is not None:
                    observations.append((item, op, result))
                experiences += 1
            if first_drop is None and dist.get(result, 99) < dist.get(item, 99):
                first_drop = ticks + 1
            item, actions = result, actions + 1
        if meter is not None:
            meter.append(time.process_time_ns() - started)
        ticks += 1
        solved = item == task.goal
    end = getattr(agent, "end_task", None)
    if end is not None:
        end()
    if attempt is not None:
        attempt.update({
            "solved": solved, "ticks": ticks, "actions": actions,
            "action_budget_hit": actions >= skill_i0.TASK_ACTIONS,
            "tick_budget_hit": ticks >= skill_i0.TASK_TICKS,
            "model_reaches_goal": _sequence_reaches_goal(agent, task.start,
                                                         attempt["ops"], task.goal)})
        attempt["cause"] = _classify_attempt(attempt)
        attempts.append(attempt)
    return {"solved": solved, "ticks": ticks, "actions": actions,
            "experiences": experiences, "first_drop": first_drop}


def _stage2(resident: Resident, env, task_list, reverse, source=None, cpu_samples=None,
            diagnosis=None, trajectories=None):
    agent = resident.transition
    before, replay0, meter = _counts(agent), _replays(agent), []
    solved = experiences = ticks = actions = 0
    for task in task_list:
        local = None
        attempts = diagnosis
        if attempts is None and trajectories is not None:
            local = attempts = []
        if source is None:
            one = _play_task(agent, env, task, reverse, True, meter)
        else:
            one = _play_task_source(agent, env, task, reverse, True, meter, source,
                                    attempts=attempts)
        if trajectories is not None:
            record = (diagnosis[-1] if diagnosis is not None
                      else (local[-1] if local else None))
            if one["solved"] and record is not None and len(record["ops"]) >= 2:
                trajectories.append((task.start, tuple(record["ops"]),
                                     record["states"][-1]))
        solved += int(one["solved"])
        experiences += one["experiences"]
        ticks += one["ticks"]
        actions += one["actions"]
    out = _delta(before, _counts(agent))
    out.update({
        "tasks": len(task_list),
        "solved": solved,
        "solved_rate": solved / len(task_list) if task_list else None,
        "experiences": experiences,
        "ticks": ticks,
        "actions": actions,
        "replays": _replays(agent) - replay0,
        "cpu_us": sum(meter) / 1000.0,
    })
    if diagnosis is not None:
        out["attempts"] = diagnosis
    if cpu_samples is not None:
        cpu_samples.extend(value / 1000.0 for value in meter)
    resident.stages.append("stage2")
    return out


def _run_voi(agent, env, split: str, episodes: int, block: int = VOI_BLOCK,
             cpu_samples=None):
    """Run existing VOI agents on one episode slice; count ticks/updates per episode."""
    total_ticks = total_updates = timeouts = 0
    success = net = info_cost = probes = unnecessary = 0.0
    act_ns = train_ns = memory = 0
    records = []
    for position in range(episodes):
        episode = env.episode(split, position)
        session = episode.begin()
        if getattr(agent, "scripted", False):
            agent.set_reliabilities(episode.reliabilities)
        if getattr(agent, "privileged", False):
            agent.set_episode(episode)
        agent.reset()
        start_updates, start_train = getattr(agent, "updates", 0), getattr(agent, "train_ns", 0)
        belief, ticks = e5a_voi.PRIOR, 0
        probes_ep = cost_ep = unnec_ep = 0
        chosen, reward, done, peak = None, 0, False, 0
        while not done:
            observation = session.observation()
            started = time.process_time_ns()
            action = agent.act(observation)
            took = time.process_time_ns() - started
            act_ns += took
            if cpu_samples is not None:
                cpu_samples.append(took / 1000.0)
            if action < e5a_voi.CHOOSE:
                obj, prop = divmod(action, e5a_voi.P)
                q = episode.reliabilities[prop]
                if e5a_voi._voi_gain(belief, obj, q, episode.costs[prop]) <= 1e-9:
                    unnec_ep += 1
                result = episode.signals[action]
                belief = e5a_voi._update_belief(belief, obj, q, result)
                probes_ep += 1
                cost_ep += episode.costs[prop]
            else:
                chosen = action - e5a_voi.CHOOSE
            reward, done = session.step(action)
            agent.observe(reward, done)
            ticks += 1
            if hasattr(agent, "memory_size"):
                peak = max(peak, int(agent.memory_size()))
        success_ep = int(chosen == episode.hidden)
        updates = getattr(agent, "updates", 0) - start_updates
        trained = getattr(agent, "train_ns", 0) - start_train
        train_ns += trained
        if cpu_samples is not None and trained:
            cpu_samples.append(trained / 1000.0)
        timeout = int(chosen is None)
        total_ticks += ticks
        total_updates += updates
        timeouts += timeout
        success += success_ep
        net += reward
        info_cost += cost_ep
        probes += probes_ep
        unnecessary += unnec_ep
        memory += peak
        records.append({"success": success_ep, "net": reward, "info_cost": cost_ep,
                        "probes": probes_ep, "unnecessary": unnec_ep, "ticks": ticks,
                        "updates": updates, "timeout": timeout})
    curve = []
    for start in range(0, len(records), block):
        chunk = records[start:start + block]
        count = len(chunk)
        curve.append({"episodes": count,
                      "success": sum(r["success"] for r in chunk) / count,
                      "probes": sum(r["probes"] for r in chunk) / count,
                      "updates": sum(r["updates"] for r in chunk)})
    early = curve[0] if curve else None
    late = curve[-1] if curve else None
    return {
        "episodes": episodes,
        "success": success / episodes if episodes else None,
        "net": net / episodes if episodes else None,
        "info_cost": info_cost / episodes if episodes else None,
        "probes": probes / episodes if episodes else None,
        "unnecessary_probes": unnecessary / episodes if episodes else None,
        "ticks_mean": total_ticks / episodes if episodes else None,
        "experiences": total_ticks, "lived": total_ticks, "delivered": total_ticks,
        "updates": total_updates, "replays": int(getattr(agent, "replays", 0)),
        "cpu_us": (act_ns + train_ns) / 1000.0,
        "act_cpu_us": act_ns / 1000.0,
        "train_cpu_us": train_ns / 1000.0,
        "timeouts": timeouts,
        "memory_size": memory / episodes if episodes else 0.0,
        "curve": curve,
        "curve_early_success": early["success"] if early else None,
        "curve_late_success": late["success"] if late else None,
        "curve_early_updates": early["updates"] if early else None,
        "curve_late_updates": late["updates"] if late else None,
    }


def _stage3(resident: Resident, life_env, assess_env, split: str,
            episodes: int, assess_episodes: int, cpu_samples=None):
    voi = resident.voi
    result = _run_voi(voi, life_env, split, episodes, cpu_samples=cpu_samples)
    after = _run_voi(FrozenVoi(copy.deepcopy(voi)), assess_env, split, assess_episodes)
    fresh = _run_voi(FrozenVoi(_voi_agent(resident.name, resident.seed,
                                          resident.components)),
                     assess_env, split, assess_episodes)
    result.update({
        "assess_episodes": assess_episodes,
        "assess_success_fresh": fresh["success"],
        "assess_success_after": after["success"],
        "assess_net_fresh": fresh["net"],
        "assess_net_after": after["net"],
    })
    resident.stages.append("stage3")
    return result


def _memory(resident: Resident):
    stats = dict(_memory_stats(resident.transition))
    counts = getattr(resident.voi, "counts", None)
    return {
        "transition": stats,
        "voi": {
            "counts": (sum(int(n) for _, n in counts)
                       if isinstance(counts, (list, tuple)) else 0),
            "memory_size": (int(resident.voi.memory_size())
                            if hasattr(resident.voi, "memory_size") else 0),
        },
    }


def _peak_rss_kib():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value // 1024 if sys.platform == "darwin" else value)


def _run_stages(resident, env, index, split, stream, heldout, life_tasks,
                assess_tasks, reverse, life_b, assess_b):
    s1 = _stage1(resident, env, stream, heldout, learn=(resident.name != "scratch"))
    s2 = _stage2(resident, env, life_tasks, reverse)
    s2["assess_tasks"] = len(assess_tasks)
    s2["assess_after"] = _checkpoint(resident.transition, env, assess_tasks, reverse)
    s2["assess_after_hits"] = int(round(s2["assess_after"] * len(assess_tasks)))
    s2["assess_fresh"] = _checkpoint(
        _transition_agent(resident.name, env, resident.seed), env, assess_tasks, reverse)
    s2["assess_fresh_hits"] = int(round(s2["assess_fresh"] * len(assess_tasks)))
    s3 = _stage3(resident, life_b, assess_b, split, B_EPISODES, B_ASSESS)
    return {
        "variant": resident.name, "world": index, "seed": resident.seed,
        "scripted": resident.name == "scripted",
        "privileged": resident.name == "ceiling",
        "stages_run": list(resident.stages),
        "stage1": s1, "stage2": s2, "stage3": s3,
        "memory": _memory(resident),
        "cpu_us": s1["cpu_us"] + s2["cpu_us"] + s3["cpu_us"],
        "replays": s1["replays"] + s2["replays"] + s3["replays"],
    }


def _note_transition(agent_a, item, op, result, learn):
    stats = getattr(agent_a, "stats", None) if agent_a is not None else None
    if stats is not None:
        stats["lived"] += 1
    if agent_a is not None and learn:
        _observe_source(agent_a, item, op, result, "own")
    elif stats is not None:
        stats["own"] = stats.get("own", 0) + 1


def _c_episode(task, family, agent_a, voi_agent, choice_mode, plan_mode, learn=True,
               cpu_samples=None, mapping_learner=None, diagnose=False, attempts=None):
    """Run one composite/interaction C episode with acquired components or a named control."""
    session = CompositeSession(task) if family == "conjunction" else InteractionSession(task)
    env, start = task.world, task.transition.start
    item = start
    if voi_agent is not None:
        if getattr(voi_agent, "scripted", False):
            voi_agent.set_reliabilities(task.episode.reliabilities)
        if getattr(voi_agent, "privileged", False):
            voi_agent.set_episode(task.episode)
        reset = getattr(voi_agent, "reset", None)
        if reset is not None:
            reset()
    before = _counts(agent_a) if agent_a is not None else {k: 0 for k in STAT_KEYS}
    replay0 = _replays(agent_a) if agent_a is not None else 0
    meter, ticks, actions, transitions, voi_ticks, nodes = [], 0, 0, 0, 0, 0
    inferred = mapped = hypothesis = flip = None
    last_reward = 0
    feedback_observed, feedback_reward = False, None
    knowledge = (_task_snapshot(agent_a, task.world, task.transition)
                 if diagnose and agent_a is not None else None)
    plan_transitions = plan_steps = prediction_mismatch = 0
    goal_reached = False
    coupled = family == "interaction" and plan_mode == "target"

    def timed_step(action):
        nonlocal ticks, actions, voi_ticks, last_reward
        started = time.process_time_ns()
        last_reward, done = session.step(action)
        meter.append(time.process_time_ns() - started)
        ticks += 1
        actions += 1
        voi_ticks += int(0 <= action < VOI_ACTIONS)
        return done

    def run_voi_probes(commit):
        nonlocal inferred
        while not session._voi_done and not session._done and voi_ticks < task.ticks:
            observation = session.observation()
            started = time.process_time_ns()
            action = voi_agent.act(observation[1])
            meter.append(time.process_time_ns() - started)
            if not commit and action >= e5a_voi.CHOOSE:
                inferred = action - e5a_voi.CHOOSE
                break
            if timed_step(action):
                break

    if coupled:
        if choice_mode == "fixed0":
            inferred = 0
        elif choice_mode in ("voi", "oracle"):
            run_voi_probes(commit=False)
    elif choice_mode == "fixed0":
        timed_step(e5a_voi.CHOOSE)
    elif choice_mode in ("voi", "oracle"):
        run_voi_probes(commit=True)

    if plan_mode != "none" and not session._done:
        goal = task.transition.goal
        start_task = getattr(agent_a, "start_task", None)
        if start_task is not None:
            start_task()
        steps = 0
        while (not session._done and item != goal
               and transitions < skill_i0.TASK_ACTIONS
               and steps < skill_i0.TASK_TICKS):
            started = time.process_time_ns()
            op = agent_a.decide(item, goal)
            nodes += int(getattr(agent_a, "last_nodes", 0))
            if op is not None:
                prediction = _raw_predict(agent_a, item, op) if diagnose else None
                result = env.apply(item, op)
                if diagnose:
                    prediction_mismatch += int(prediction != result)
                _note_transition(agent_a, item, op, result, learn)
                timed_step(VOI_ACTIONS + op)
                item = result
                transitions += 1
                plan_transitions += 1
            meter.append(time.process_time_ns() - started)
            steps += 1
        plan_steps = steps
        goal_reached = item == goal
        end_task = getattr(agent_a, "end_task", None)
        if end_task is not None:
            end_task()
        if coupled and not session._done and item == goal and inferred is not None:
            started = time.process_time_ns()
            post_op = task.post_op
            result = env.apply(item, post_op)
            _note_transition(agent_a, item, post_op, result, learn)
            timed_step(VOI_ACTIONS + post_op)
            item = result
            transitions += 1
            meter.append(time.process_time_ns() - started)
            flip = int(item != goal)
            hypothesis = mapping_learner.best() if mapping_learner is not None else "delivered"
            mapped = (mapping_learner.choose(inferred, flip)
                      if mapping_learner is not None else inferred ^ flip)
            timed_step(e5a_voi.CHOOSE + mapped)
            if mapping_learner is not None and item == task.target():
                mapping_learner.observe(inferred, flip, mapped, last_reward)
                feedback_observed, feedback_reward = True, int(last_reward)

    success = (composite_success(task, session) if family == "conjunction"
               else interaction_success(task, session))
    if agent_a is not None:
        delta = _delta(before, _counts(agent_a))
        replays = _replays(agent_a) - replay0
    else:
        delta = {key: 0 for key in STAT_KEYS}
        replays = 0
    if cpu_samples is not None:
        cpu_samples.extend(value / 1000.0 for value in meter)
    unfinished = not session._done
    row = {
        "success": int(success), "hidden": task.episode.hidden,
        "flip": task.flip() if family == "interaction" else None,
        "finished": int(session._done), "abandoned": int(unfinished and session._ticks < task.ticks),
        "timeout": int(unfinished and session._ticks >= task.ticks),
        "ticks": ticks, "actions": actions, "transitions": transitions,
        "voi_ticks": voi_ticks, "predictions": delta["predictions"],
        "updates": delta["updates"], "lived": delta["lived"],
        "own": delta["own"], "delivered": delta["delivered"],
        "replays": replays, "nodes": nodes, "inferred": inferred,
        "mapped": mapped, "reward": last_reward,
        "cpu_us": sum(meter) / 1000.0,
    }
    if diagnose and attempts is not None:
        if family == "interaction":
            required = task.required_object(task.episode.hidden)
            target = task.target()
        else:
            required, target = task.episode.hidden, task.transition.goal
        chosen = session._chosen
        choice_correct = bool(chosen is not None and chosen == required)
        hypothesis_correct = None
        if mapping_learner is not None and hypothesis is not None and inferred is not None:
            if flip is not None:
                hypothesis_correct = bool(
                    MappingLearner.predict(hypothesis, inferred, flip) == required)
        reached = bool(session._item == target)
        if success:
            cause = "success"
        elif not goal_reached:
            if plan_transitions >= skill_i0.TASK_ACTIONS:
                cause = "budget_limited"
            elif prediction_mismatch > 0:
                cause = "wrong_hypothesis"
            else:
                cause = "no_plan"
        elif hypothesis_correct is False:
            cause = "wrong_hypothesis"
        elif (family == "interaction" and inferred is not None
              and inferred != task.episode.hidden):
            cause = "wrong_inference"
        elif not reached or not choice_correct:
            cause = "wrong_plan_execution"
        else:
            cause = "wrong_plan_execution"
        snapshot = knowledge or {}
        attempt = {
            "hidden": task.episode.hidden, "flip": row["flip"],
            "inferred": inferred, "mapped": mapped, "hypothesis": hypothesis,
            "hypothesis_correct": hypothesis_correct, "required": required,
            "chosen": chosen, "choice_correct": choice_correct,
            "plan_reached": bool(goal_reached), "plan_transitions": plan_transitions,
            "plan_steps": plan_steps, "plan_nodes": nodes,
            "prediction_mismatch": prediction_mismatch,
            "knowledge_ok": bool(snapshot.get("active_ok", True)),
            "knowledge_missing": int(snapshot.get("missing", 0)),
            "knowledge_wrong": int(snapshot.get("wrong", 0)),
            "alternative_path_known": bool(snapshot.get("alternative_path_known", False)),
            "feedback_observed": bool(feedback_observed),
            "feedback_reward": feedback_reward,
            "target_reached": reached, "success": int(success),
            "finished": int(session._done), "cause": cause}
        row["diagnostic"] = attempt
        attempts.append(attempt)
    return row


def _summarize_c(results):
    m = len(results)
    def mean(key, subset=None):
        rows = results if subset is None else subset
        return sum(row[key] for row in rows) / len(rows) if rows else None
    h0 = [row for row in results if row["hidden"] == 0]
    h1 = [row for row in results if row["hidden"] == 1]
    f0 = [row for row in results if row["flip"] == 0]
    f1 = [row for row in results if row["flip"] == 1]
    has_flip = any(row["flip"] is not None for row in results)
    return {
        "tasks": m, "solved": sum(row["success"] for row in results),
        "success": sum(row["success"] for row in results) / m if m else None,
        "hidden0_tasks": len(h0), "hidden1_tasks": len(h1),
        "hidden0_success": mean("success", h0), "hidden1_success": mean("success", h1),
        "flip0_tasks": len(f0) if has_flip else None,
        "flip1_tasks": len(f1) if has_flip else None,
        "flip0_success": mean("success", f0) if has_flip else None,
        "flip1_success": mean("success", f1) if has_flip else None,
        "finished": sum(row["finished"] for row in results),
        "abandoned": sum(row["abandoned"] for row in results),
        "timeouts": sum(row["timeout"] for row in results),
        "ticks": sum(row["ticks"] for row in results),
        "actions": sum(row["actions"] for row in results),
        "transitions": sum(row["transitions"] for row in results),
        "voi_ticks": sum(row["voi_ticks"] for row in results),
        "predictions": sum(row["predictions"] for row in results),
        "updates": sum(row["updates"] for row in results),
        "lived": sum(row["lived"] for row in results),
        "own": sum(row["own"] for row in results),
        "delivered": sum(row["delivered"] for row in results),
        "replays": sum(row["replays"] for row in results),
        "nodes": sum(row["nodes"] for row in results),
        "cpu_us": sum(row["cpu_us"] for row in results),
    }


def _stage4_policies(resident: Resident, env, seed: int):
    """Resident plus fresh per-family controls from the same post-life learned state."""
    fresh_scratch = _transition_agent("resident", env, seed, resident.components)
    return {
        "resident": {"a": resident.transition, "voi": resident.voi,
                     "choice": "voi", "plan": "target"},
        "a_only": {"a": copy.deepcopy(resident.transition), "voi": None,
                   "choice": "fixed0", "plan": "goal_only"},
        "b_only": {"a": None, "voi": copy.deepcopy(resident.voi),
                   "choice": "voi", "plan": "none"},
        "both_independent": {"a": copy.deepcopy(resident.transition),
                             "voi": copy.deepcopy(resident.voi),
                             "choice": "voi", "plan": "goal_only"},
        "scratch": {"a": fresh_scratch, "voi": copy.deepcopy(resident.voi),
                    "choice": "voi", "plan": "target"},
        "ceiling": {"a": I0Agent(TrueRules(env), seed), "voi": PrivilegedVoiAgent(),
                    "choice": "oracle", "plan": "target"},
    }


def _stage4(resident: Resident, env, split: str, index: int, seed: int,
            cpu_samples=None):
    """Evaluate disjoint C-conjunction and C-interaction families in a frozen post-life probe."""
    jump = A_TASKS + A_ASSESS
    pools = {
        "conjunction": composite_tasks(split, index, C_TASKS, offset=jump),
        "interaction": interaction_tasks(split, index, C_TASKS, offset=jump + C_TASKS),
    }
    out = {}
    for family in C_FAMILIES:
        policies = _stage4_policies(resident, env, seed)
        policies_out = {}
        for name, policy in policies.items():
            results = [
                _c_episode(task, family, policy["a"], policy["voi"],
                           policy["choice"], policy["plan"], learn=False,
                           cpu_samples=(cpu_samples if name == "resident" else None))
                for task in pools[family]
            ]
            policies_out[name] = _summarize_c(results)
        out[family] = {
            "tasks": len(pools[family]),
            "resident": policies_out.pop("resident"),
            "controls": policies_out,
        }
    resident.stages.append("stage4")
    return out


def _stage4_r2(resident: Resident, env, split: str, index: int, seed: int,
               cpu_samples=None, diagnose=False, fresh_builder=None):
    """Interaction C: delivered-rule demo, self-discovered mapping and fresh-learning controls."""
    jump = A_TASKS + A_ASSESS
    tasks = interaction_tasks(split, index, C_TASKS, offset=jump + C_TASKS)

    def fresh():
        if fresh_builder is not None:
            return fresh_builder(env)
        return (_transition_agent("resident", env, seed, resident.components),
                _voi_agent("resident", seed, resident.components))

    a1, v1 = fresh()
    a2, v2 = fresh()
    policies = {
        "resident_delivered": {
            "a": copy.deepcopy(resident.transition), "voi": copy.deepcopy(resident.voi),
            "choice": "voi", "plan": "target", "learn": False, "mapping": False},
        "resident_discover": {
            "a": copy.deepcopy(resident.transition), "voi": copy.deepcopy(resident.voi),
            "choice": "voi", "plan": "target", "learn": False, "mapping": True},
        "both_independent": {
            "a": copy.deepcopy(resident.transition), "voi": copy.deepcopy(resident.voi),
            "choice": "voi", "plan": "goal_only", "learn": False, "mapping": False},
        "fresh_learning_delivered": {
            "a": a1, "voi": v1, "choice": "voi", "plan": "target",
            "learn": True, "mapping": False},
        "fresh_learning_discover": {
            "a": a2, "voi": v2, "choice": "voi", "plan": "target",
            "learn": True, "mapping": True},
        "ceiling": {
            "a": I0Agent(TrueRules(env), seed), "voi": PrivilegedVoiAgent(),
            "choice": "oracle", "plan": "target", "learn": False, "mapping": False},
    }
    if fresh_builder is not None:
        policies["resident_learning_discover"] = {
            "a": copy.deepcopy(resident.transition), "voi": copy.deepcopy(resident.voi),
            "choice": "voi", "plan": "target", "learn": True, "mapping": True}
    if diagnose:
        policies["diagnostic_correct_model"] = {
            "a": I0Agent(TrueRules(env), seed), "voi": copy.deepcopy(resident.voi),
            "choice": "voi", "plan": "target", "learn": False, "mapping": True,
            "diagnostic": True}
    out = {}
    for name, policy in policies.items():
        learner = MappingLearner() if policy["mapping"] else None
        attempts = [] if diagnose else None
        results = [
            _c_episode(task, "interaction", policy["a"], policy["voi"],
                       policy["choice"], policy["plan"], learn=policy["learn"],
                       cpu_samples=(cpu_samples if name == "resident_discover" else None),
                       mapping_learner=learner, diagnose=diagnose, attempts=attempts)
            for task in tasks
        ]
        summary = _summarize_c(results)
        if learner is not None:
            summary["mapping"] = learner.snapshot()
        if policy.get("diagnostic"):
            summary["diagnostic"] = True
            summary["privileged"] = True
        if attempts is not None:
            summary["attempts"] = attempts
        out[name] = summary
    resident.stages.append("stage4_r2")
    return {"tasks": len(tasks), "policies": out}


def _percentile(values, q):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def _cpu_distribution(samples):
    if not samples:
        return {"n": 0, "mean": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {"n": len(samples), "mean": sum(samples) / len(samples),
            "p95": _percentile(samples, 0.95), "p99": _percentile(samples, 0.99),
            "max": max(samples)}


def _probe_accuracy(agent, env, pairs, meter):
    if not pairs:
        return None
    hits = 0
    for item, op in pairs:
        started = time.process_time_ns()
        prediction = agent.predict(item, op)
        meter.append(time.process_time_ns() - started)
        hits += int(prediction == env.apply(item, op))
    return hits / len(pairs)


def _fresh_name(name):
    if name in ("random", "ceiling"):
        return name
    return "resident"


def _observation_hash(observations):
    """Ordered SHA-256 of an observation stream, to check matched fresh/control streams."""
    digest = hashlib.sha256()
    for item, op, result in observations:
        digest.update(repr((tuple(item), int(op), tuple(result))).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _stage5(resident: Resident, env, split: str, index: int, seed: int, probes,
            cpu_samples=None, diagnosis=None, trajectories=None,
            fresh_builder=None, post_tasks=None, extra_meta=None):
    """Partial rule change: self-chosen changed-world tasks, probes and fresh control."""
    agent = resident.transition
    changed = env.changed
    if isinstance(getattr(agent, "model", None), TrueRules):
        agent.model.env = changed
    changed_set = {pair for pair in probes
                   if env.rules.apply(*pair) != changed.apply(*pair)}
    changed_pairs = [pair for pair in probes if pair in changed_set]
    unchanged_pairs = [pair for pair in probes if pair not in changed_set]
    tasks = target_tasks(split, index, CHANGED, DEPTH, CHANGE_TASKS)
    reverse = _reverse(changed)
    before, replay0, meter = _counts(agent), _replays(agent), []
    observations, curve = [], []
    start_lived = before["lived"]

    def checkpoint(task_index, solved):
        unchanged = _probe_accuracy(agent, changed, unchanged_pairs, meter)
        altered = _probe_accuracy(agent, changed, changed_pairs, meter)
        entry = {"task": task_index, "experiences": _counts(agent)["lived"] - start_lived,
                 "unchanged_accuracy": unchanged, "changed_accuracy": altered,
                 "solved": solved}
        curve.append(entry)
        return entry

    checkpoint(-1, 0)
    solved = experiences = ticks = actions = 0
    for position, task in enumerate(tasks):
        local = None
        attempts = diagnosis
        if attempts is None and trajectories is not None:
            local = attempts = []
        one = _play_task_source(agent, changed, task, reverse, True, meter, "own",
                                observations=observations, attempts=attempts)
        if trajectories is not None:
            record = (diagnosis[-1] if diagnosis is not None
                      else (local[-1] if local else None))
            if one["solved"] and record is not None and len(record["ops"]) >= 2:
                trajectories.append((task.start, tuple(record["ops"]),
                                     record["states"][-1]))
        solved += int(one["solved"])
        experiences += one["experiences"]
        ticks += one["ticks"]
        actions += one["actions"]
        checkpoint(position, solved)
    experiences_before = experiences
    ticks_before = ticks
    actions_before = actions
    solved_before = solved
    unchanged_before = curve[-1]["unchanged_accuracy"]
    changed_before = curve[-1]["changed_accuracy"]
    counts_before = _counts(agent)
    cpu_before = sum(meter) / 1000.0
    task_observations = list(observations)
    extra_observations = []
    matched = matched_received = post_result = None
    if post_tasks is not None:
        result = post_tasks(agent, changed, tasks)
        if isinstance(result, dict):
            post_result = result
            extra_observations = list(result.get("observations", []))
            matched = result.get("matched")
            matched_received = list(result.get("matched_received", []))
        else:
            extra_observations = list(result or [])
        observations.extend(extra_observations)
        experiences += len(extra_observations)
        actions += len(extra_observations)
        ticks += len(extra_observations)
    counts_after = _counts(agent)
    verification_experiences = len(extra_observations)
    verification_actions = len(extra_observations)
    verification_ticks = len(extra_observations)
    verification_cpu_us = (float(post_result.get("verification_cpu_us", 0.0))
                           if post_result is not None else 0.0)
    verification_own = counts_after["own"] - counts_before["own"]
    verification_updates = counts_after["updates"] - counts_before["updates"]
    verification_predictions = (counts_after["predictions"]
                                - counts_before["predictions"])
    verification_lived = counts_after["lived"] - counts_before["lived"]
    recovery_before = next((entry["experiences"] for entry in curve
                            if entry["changed_accuracy"] is not None
                            and entry["changed_accuracy"] >= CHANGE_TARGET), None)
    if post_tasks is not None:
        after_entry = checkpoint(len(tasks), solved)
        after_entry["verification"] = True
        after_entry["unchanged_accuracy_before_verification"] = unchanged_before
        after_entry["changed_accuracy_before_verification"] = changed_before
    recovery = next((entry["experiences"] for entry in curve
                     if entry["changed_accuracy"] is not None
                     and entry["changed_accuracy"] >= CHANGE_TARGET), None)
    after_unchanged = curve[-1]["unchanged_accuracy"]
    after_changed = curve[-1]["changed_accuracy"]
    fresh = (fresh_builder(changed) if fresh_builder is not None
             else _transition_agent(_fresh_name(resident.name), changed, seed,
                                    resident.components))
    fresh_task_received = []
    for item, op, result in task_observations:
        _observe_source(fresh, item, op, result, "own")
        fresh_task_received.append((item, op, result))
    fresh_counts_before = _counts(fresh)
    if post_tasks is not None:
        fresh_unchanged_before = _probe_accuracy(fresh, changed, unchanged_pairs, [])
        fresh_changed_before = _probe_accuracy(fresh, changed, changed_pairs, [])
    fresh_extra_received = []
    fresh_verify_started = time.process_time_ns()
    for item, op, result in extra_observations:
        _observe_source(fresh, item, op, result, "own")
        fresh_extra_received.append((item, op, result))
    fresh_verification_cpu_us = (time.process_time_ns()
                                 - fresh_verify_started) / 1000.0
    fresh_unchanged_after = _probe_accuracy(fresh, changed, unchanged_pairs, [])
    fresh_changed_after = _probe_accuracy(fresh, changed, changed_pairs, [])
    if post_tasks is None:
        fresh_unchanged_before, fresh_changed_before = (fresh_unchanged_after,
                                                        fresh_changed_after)
    fresh_counts = _counts(fresh)
    task_hash = _observation_hash(task_observations)
    verification_hash = _observation_hash(extra_observations)
    observed_hash = _observation_hash(observations)
    fresh_task_hash = _observation_hash(fresh_task_received)
    fresh_extra_hash = _observation_hash(fresh_extra_received)
    fresh_hash = _observation_hash(fresh_task_received + fresh_extra_received)
    if (observed_hash != fresh_hash or task_hash != fresh_task_hash
            or verification_hash != fresh_extra_hash):
        raise RuntimeError("fresh stage5 observation stream differs from experienced")
    final_counts = _counts(agent)
    checkpoint_before = {
        "task": len(tasks), "experiences": experiences_before,
        "actions": actions_before, "ticks": ticks_before,
        "observations": counts_before["own"] - before["own"],
        "updates": counts_before["updates"] - before["updates"],
        "unchanged_accuracy": unchanged_before, "changed_accuracy": changed_before,
        "solved": solved_before}
    checkpoint_after = {
        "task": len(tasks), "experiences": experiences, "actions": actions,
        "ticks": ticks, "observations": final_counts["own"] - before["own"],
        "updates": final_counts["updates"] - before["updates"],
        "unchanged_accuracy": after_unchanged, "changed_accuracy": after_changed,
        "solved": solved}
    fresh_checkpoint_before = {
        "task": len(tasks), "experiences": len(task_observations),
        "actions": actions_before, "ticks": ticks_before,
        "observations": fresh_counts_before["own"],
        "updates": fresh_counts_before["updates"],
        "unchanged_accuracy": fresh_unchanged_before,
        "changed_accuracy": fresh_changed_before, "solved": None}
    fresh_checkpoint_after = {
        "task": len(tasks), "experiences": len(observations), "actions": actions,
        "ticks": ticks, "observations": fresh_counts["own"],
        "updates": fresh_counts["updates"],
        "unchanged_accuracy": fresh_unchanged_after,
        "changed_accuracy": fresh_changed_after, "solved": None}
    out = _delta(before, final_counts)
    matched_info = None
    if post_result is not None and matched is not None:
        matched_observed_hash = _observation_hash(extra_observations)
        matched_received_hash = _observation_hash(matched_received)
        matches = matched_observed_hash == matched_received_hash
        if not matches:
            raise RuntimeError("matched extra control stream differs from verification")
        matched_info = {
            "mode": "extra_experiences_without_skills",
            "skills_library": len(getattr(matched.transition, "skills", ())),
            "verification_experiences": verification_experiences,
            "verification_actions": verification_actions,
            "verification_ticks": verification_ticks,
            "verification_observations": post_result.get(
                "matched_delta", {}).get("own", 0),
            "verification_updates": post_result.get(
                "matched_delta", {}).get("updates", 0),
            "verification_cpu_us": float(post_result.get("matched_cpu_us", 0.0)),
            "own": post_result.get("matched_delta", {}).get("own", 0),
            "updates": post_result.get("matched_delta", {}).get("updates", 0),
            "lived": post_result.get("matched_delta", {}).get("lived", 0),
            "predictions": post_result.get("matched_delta", {}).get("predictions", 0),
            "unchanged_accuracy_before_verification": unchanged_before,
            "changed_accuracy_before_verification": changed_before,
            "unchanged_accuracy_after_verification": _probe_accuracy(
                matched.transition, changed, unchanged_pairs, []),
            "changed_accuracy_after_verification": _probe_accuracy(
                matched.transition, changed, changed_pairs, []),
            "observation_hash_experienced": matched_observed_hash,
            "observation_hash_matched": matched_received_hash,
            "observation_hash_match": matches,
            "stream_hash_match": bool(post_result.get("stream_hash_match", matches)),
        }
    out.update({
        "probes": len(probes), "unchanged_pairs": len(unchanged_pairs),
        "changed_pairs": len(changed_pairs), "tasks": len(tasks), "solved": solved,
        "solved_rate": solved / len(tasks) if tasks else None,
        "experiences": experiences, "ticks": ticks, "actions": actions,
        "experiences_before_verification": experiences_before,
        "actions_before_verification": actions_before,
        "ticks_before_verification": ticks_before,
        "observations_before_verification": counts_before["own"],
        "observations_after_verification": final_counts["own"],
        "updates_before_verification": counts_before["updates"],
        "updates_after_verification": final_counts["updates"],
        "solved_before_verification": solved_before,
        "budget_experiences": CHANGE_TASKS * skill_i0.TASK_ACTIONS,
        "verification_experiences": verification_experiences,
        "verification_actions": verification_actions,
        "verification_ticks": verification_ticks,
        "verification_observations": verification_own,
        "verification_updates": verification_updates,
        "verification_predictions": verification_predictions,
        "verification_own": verification_own,
        "verification_lived": verification_lived,
        "verification_cpu_us": verification_cpu_us,
        "cpu_us_before_verification": cpu_before,
        "target": CHANGE_TARGET,
        "unchanged_accuracy": after_unchanged,
        "changed_accuracy": after_changed,
        "unchanged_accuracy_before_verification": unchanged_before,
        "changed_accuracy_before_verification": changed_before,
        "unchanged_accuracy_after_verification": after_unchanged,
        "changed_accuracy_after_verification": after_changed,
        "recovery_experiences_before_verification": recovery_before,
        "recovery_experiences": recovery, "curve": curve,
        "checkpoint_before": checkpoint_before, "checkpoint_after": checkpoint_after,
        "fresh_checkpoint_before": fresh_checkpoint_before,
        "fresh_checkpoint_after": fresh_checkpoint_after,
        "fresh_experiences": len(observations),
        "fresh_experiences_before_verification": len(task_observations),
        "fresh_experiences_after_verification": len(observations),
        "fresh_actions_before_verification": actions_before,
        "fresh_actions_after_verification": actions,
        "fresh_ticks_before_verification": ticks_before,
        "fresh_ticks_after_verification": ticks,
        "fresh_observations_before_verification": fresh_counts_before["own"],
        "fresh_observations_after_verification": fresh_counts["own"],
        "fresh_own": fresh_counts["own"],
        "fresh_updates_before_verification": fresh_counts_before["updates"],
        "fresh_updates_after_verification": fresh_counts["updates"],
        "fresh_updates_count": fresh_counts["updates"],
        "fresh_unchanged_accuracy": fresh_unchanged_after,
        "fresh_changed_accuracy": fresh_changed_after,
        "fresh_unchanged_accuracy_before_verification": fresh_unchanged_before,
        "fresh_changed_accuracy_before_verification": fresh_changed_before,
        "fresh_unchanged_accuracy_after_verification": fresh_unchanged_after,
        "fresh_changed_accuracy_after_verification": fresh_changed_after,
        "fresh_updates": fresh_counts["updates"],
        "fresh_verification_cpu_us": fresh_verification_cpu_us,
        "task_stream_hash": task_hash,
        "verification_stream_hash": verification_hash,
        "full_stream_hash": observed_hash,
        "fresh_task_stream_hash": fresh_task_hash,
        "fresh_verification_stream_hash": fresh_extra_hash,
        "observation_hash_experienced": observed_hash,
        "observation_hash_fresh": fresh_hash,
        "observation_hash_match": observed_hash == fresh_hash,
        "replays": _replays(agent) - replay0,
        "cpu_us": sum(meter) / 1000.0 + verification_cpu_us,
    })
    if matched_info is not None:
        out["matched_extra_control"] = matched_info
    if diagnosis is not None:
        out["attempts"] = diagnosis
    if cpu_samples is not None:
        cpu_samples.extend(value / 1000.0 for value in meter)
    resident.stages.append("stage5")
    return out


def _frozen_rate(agent, env, task_list, reverse):
    if not task_list:
        return None
    snapshot = copy.deepcopy(agent)
    solved = 0
    for task in task_list:
        solved += int(_play_task(snapshot, env, task, reverse, False, None)["solved"])
    return solved / len(task_list)


def _diagnose_tasks(agent, env, task_list, reverse):
    snapshot = copy.deepcopy(agent)
    attempts = []
    for task in task_list:
        _play_task_source(snapshot, env, task, reverse, False, None, None,
                          attempts=attempts)
    return attempts


def _stage6(resident: Resident, env, split: str, index: int, seed: int,
            old_probes, old_changed, cpu_samples=None, acquisition="self",
            diagnose=False, fresh_builder=None, extra_control=None):
    """New detour world: self-chosen new experiences, after-life vs fresh and controls."""
    detour = new_problem_world(split, index)
    tasks = new_problem_tasks(split, index, NEW_TASKS)
    reverse = _reverse(detour)
    agent = resident.transition
    if isinstance(getattr(agent, "model", None), TrueRules):
        agent.model.env = detour
    before, replay0, meter = _counts(agent), _replays(agent), []
    control = (getattr(extra_control, "transition", extra_control)
               if extra_control is not None else None)
    control_before = _counts(control) if control is not None else None
    control_received = []
    observations, curve = [], []
    diagnosis = None
    acquirer = _make_acquirer(acquisition, seed, agent)
    state = tasks[0].start if tasks else sorted(practice_items(split, index))[0]
    after_rate = fresh_rate = None
    fresh_stream = []
    while len(observations) < NEW_CHUNKS[-1]:
        started = time.process_time_ns()
        choice = acquirer.choose(state)
        result = detour.apply(state, choice)
        if hasattr(agent, "stats"):
            agent.stats["lived"] += 1
        acquirer.observe(state, choice, result)
        _observe_source(agent, state, choice, result, "own")
        observations.append((state, choice, result))
        if control is not None:
            if hasattr(control, "stats"):
                control.stats["lived"] += 1
            _observe_source(control, state, choice, result, "own")
            control_received.append((state, choice, result))
        state = result
        meter.append(time.process_time_ns() - started)
        if len(observations) in NEW_CHUNKS:
            after_rate = _frozen_rate(agent, detour, tasks, reverse)
            fresh = (fresh_builder(detour) if fresh_builder is not None
                     else _transition_agent(_fresh_name(resident.name), detour, seed,
                                            resident.components))
            fresh_stream = []
            for item, op, outcome in observations:
                _observe_source(fresh, item, op, outcome, "own")
                fresh_stream.append((item, op, outcome))
            fresh_rate = _frozen_rate(fresh, detour, tasks, reverse)
            curve.append({"experiences": len(observations), "after_rate": after_rate,
                          "fresh_rate": fresh_rate,
                          "after_solved": int(round((after_rate or 0.0) * len(tasks))),
                          "fresh_solved": int(round((fresh_rate or 0.0) * len(tasks)))})
            if diagnose and len(observations) == NEW_CHUNKS[-1]:
                diagnosis = {"after": _diagnose_tasks(agent, detour, tasks, reverse),
                             "fresh": _diagnose_tasks(fresh, detour, tasks, reverse)}
    scratch = (fresh_builder(detour) if fresh_builder is not None
               else _transition_agent("resident", detour, seed, resident.components))
    scratch_rate = _frozen_rate(scratch, detour, tasks, reverse)
    ceiling_rate = _frozen_rate(I0Agent(TrueRules(detour), seed), detour, tasks, reverse)
    old_changed_set = set(old_changed)
    old_unchanged = [pair for pair in old_probes if pair not in old_changed_set]
    if resident.name == "ceiling":
        old_u = old_c = None
    else:
        old_u = _probe_accuracy(agent, env.changed, old_unchanged, meter)
        old_c = _probe_accuracy(agent, env.changed, old_changed, meter)

    def reached(entry, key):
        return entry[key] is not None and entry[key] >= NEW_TARGET

    counted = _counts(agent)
    fresh_counts = _counts(fresh)
    observed_hash = _observation_hash(observations)
    fresh_hash = _observation_hash(fresh_stream)
    if observed_hash != fresh_hash:
        raise RuntimeError("fresh stage6 observation stream differs from experienced")
    out = _delta(before, counted)
    out.update({
        "experiences": counted["lived"] - before["lived"],
        "new_experiences": NEW_LEARN, "tasks": len(tasks),
        "after_solved_rate": after_rate, "fresh_solved_rate": fresh_rate,
        "scratch_solved_rate": scratch_rate, "ceiling_solved_rate": ceiling_rate,
        "after_solved": int(round((after_rate or 0.0) * len(tasks))),
        "fresh_solved": int(round((fresh_rate or 0.0) * len(tasks))),
        "fresh_experiences": len(observations), "fresh_own": fresh_counts["own"],
        "fresh_updates_count": fresh_counts["updates"],
        "fresh_predictions": fresh_counts["predictions"],
        "observation_hash_experienced": observed_hash,
        "observation_hash_fresh": fresh_hash,
        "observation_hash_match": observed_hash == fresh_hash,
        "gain_after_minus_fresh": (after_rate - fresh_rate
                                   if after_rate is not None and fresh_rate is not None
                                   else None),
        "target": NEW_TARGET,
        "after_recovery_experiences": next(
            (entry["experiences"] for entry in curve if reached(entry, "after_rate")), None),
        "fresh_recovery_experiences": next(
            (entry["experiences"] for entry in curve if reached(entry, "fresh_rate")), None),
        "old_unchanged_accuracy": old_u, "old_changed_accuracy": old_c,
        "curve": curve, "replays": _replays(agent) - replay0,
        "cpu_us": sum(meter) / 1000.0,
    })
    if control is not None:
        control_after = _counts(control)
        control_delta = {key: control_after[key] - control_before[key]
                         for key in STAT_KEYS}
        control_hash = _observation_hash(control_received)
        if observed_hash != control_hash:
            raise RuntimeError("matched extra control stage6 stream differs")
        control_rate = _frozen_rate(control, detour, tasks, reverse)
        out["matched_control"] = {
            "mode": "extra_experiences_without_skills",
            "skills_library": len(getattr(control, "skills", ())),
            "experiences": len(control_received), "actions": len(control_received),
            "ticks": len(control_received), "own": control_delta["own"],
            "updates": control_delta["updates"], "lived": control_delta["lived"],
            "predictions": control_delta["predictions"],
            "solved_rate": control_rate,
            "solved": int(round((control_rate or 0.0) * len(tasks))),
            "observation_hash_experienced": observed_hash,
            "observation_hash_control": control_hash,
            "observation_hash_match": observed_hash == control_hash,
        }
    if diagnosis is not None:
        out["diagnosis"] = diagnosis
    if cpu_samples is not None:
        cpu_samples.extend(value / 1000.0 for value in meter)
    resident.stages.append("stage6")
    return out


def _memory_i1c(resident: Resident):
    memory = _memory(resident)
    model = getattr(resident.transition, "model", None)
    latent = {}
    if hasattr(model, "causes"):
        latent = {"causes": len(model.causes), "active": model.active,
                  "switches": model.switches, "creates": model.creates,
                  "rejected": model.rejected, "pending": len(model.pending)}
    if hasattr(model, "beliefs"):
        latent["beliefs"] = len(model.beliefs)
    memory["latent"] = latent
    return memory


def _continuity(resident: Resident, env, probes, tasks, reverse, detour_env):
    """Save/restore the whole resident and compare continuation of the restored copy."""
    started = time.process_time_ns()
    data = pickle.dumps(resident)
    save_ns = time.process_time_ns() - started
    started = time.process_time_ns()
    restored = pickle.loads(data)
    restore_ns = time.process_time_ns() - started
    left, right = copy.deepcopy(resident), restored
    matches = sum(left.transition.predict(item, op) == right.transition.predict(item, op)
                  for item, op in probes)
    observation = (-1, 0) + tuple(env.voi.costs)
    try:
        voi_match = left.voi.act(observation) == right.voi.act(observation)
    except RuntimeError:
        voi_match = (getattr(left.voi, "_hidden", None)
                     == getattr(right.voi, "_hidden", None))
    task_equal = True
    if tasks:
        first = tasks[0]
        a = _play_task(left.transition, detour_env, first, reverse, False, None)
        b = _play_task(right.transition, detour_env, first, reverse, False, None)
        task_equal = ((a["solved"], a["ticks"], a["actions"])
                      == (b["solved"], b["ticks"], b["actions"]))
    return {"ok": bool(matches == len(probes) and voi_match and task_equal),
            "probe_matches": matches, "probes": len(probes), "voi_match": voi_match,
            "task_equal": task_equal, "state_bytes": len(data),
            "save_us": save_ns / 1000.0, "restore_us": restore_ns / 1000.0}


def evaluate_i1c(split: str, worlds: int = 5, seeds=(0, 1, 2), variants=VARIANTS_I1C,
                 commit: str = UNKNOWN, dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    """Self-directed continuation stages 1-6 with stepwise component ablations."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, variants = tuple(seeds), tuple(variants)
    if (worlds < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds)
            or not variants or any(name not in VARIANTS_I1C for name in variants)):
        raise ValueError("worlds must be positive, seeds integers and variants known")
    started_cpu = time.process_time()
    rows = []
    for index in range(worlds):
        env = world(split, index)
        stream = knowledge_stream(split, index, KNOWLEDGE)
        heldout = heldout_pairs(split, index, HELDOUT)
        pool = a_tasks(split, index, A_TASKS + A_ASSESS, env.rules)
        life_tasks, assess_tasks = pool[:A_TASKS], pool[A_TASKS:A_TASKS + A_ASSESS]
        reverse = _reverse(env.rules)
        base_voi, stride = e5a_voi.E5aVoi("standard"), B_EPISODES + B_ASSESS
        life_b = EpisodeSlice(base_voi, index * stride)
        assess_b = EpisodeSlice(base_voi, index * stride + B_EPISODES)
        pool_items = sorted(practice_items(split, index))
        probes = heldout_pairs(split, index, CHANGE_PROBES)
        changed_probes = [pair for pair in probes
                          if env.rules.apply(*pair) != env.changed.apply(*pair)]
        detour_env = new_problem_world(split, index)
        detour_tasks = new_problem_tasks(split, index, NEW_TASKS)
        detour_reverse = _reverse(detour_env)
        for seed in seeds:
            for name in variants:
                components = I1C_COMPONENTS[name]
                resident = Resident(name, env, seed, components)
                samples = []
                start_item = pool_items[seed % len(pool_items)]
                s1 = _stage1(resident, env, stream, heldout, learn=True,
                             start_item=start_item, source="delivered", cpu_samples=samples)
                s2 = _stage2(resident, env, life_tasks, reverse, source="own",
                             cpu_samples=samples)
                s2["assess_tasks"] = len(assess_tasks)
                s2["assess_after"] = _checkpoint(resident.transition, env,
                                                  assess_tasks, reverse)
                s2["assess_after_hits"] = int(round(s2["assess_after"] * len(assess_tasks)))
                s2["assess_fresh"] = _checkpoint(
                    _transition_agent(_fresh_name(name), env, seed, components),
                    env, assess_tasks, reverse)
                s2["assess_fresh_hits"] = int(round(s2["assess_fresh"] * len(assess_tasks)))
                s3 = _stage3(resident, life_b, assess_b, split, B_EPISODES, B_ASSESS,
                             cpu_samples=samples)
                stage4 = _stage4(resident, env, split, index, seed, cpu_samples=samples)
                s4_replays = sum(f["resident"]["replays"] for f in stage4.values())
                s4_cpu = sum(f["resident"]["cpu_us"] for f in stage4.values())
                s5 = _stage5(resident, env, split, index, seed, probes,
                             cpu_samples=samples)
                s6 = _stage6(resident, env, split, index, seed, probes, changed_probes,
                             cpu_samples=samples)
                continuity = _continuity(resident, env, probes,
                                         detour_tasks, detour_reverse, detour_env)
                cpu = _cpu_distribution(samples)
                rows.append({
                    "variant": name, "world": index, "seed": seed,
                    "scripted": False, "privileged": name == "ceiling",
                    "components": sorted(resident.components),
                    "stages_run": list(resident.stages),
                    "stage1": s1, "stage2": s2, "stage3": s3, "stage4": stage4,
                    "stage5": s5, "stage6": s6,
                    "memory": _memory_i1c(resident),
                    "cpu_us": s1["cpu_us"] + s2["cpu_us"] + s3["cpu_us"]
                              + s4_cpu + s5["cpu_us"] + s6["cpu_us"],
                    "cpu_samples": cpu["n"], "cpu_us_mean": cpu["mean"],
                    "cpu_us_p95": cpu["p95"], "cpu_us_p99": cpu["p99"],
                    "cpu_us_max": cpu["max"],
                    "state_bytes": continuity["state_bytes"],
                    "continuity": continuity,
                    "replays": s1["replays"] + s2["replays"] + s3["replays"]
                               + s4_replays + s5["replays"] + s6["replays"],
                })
    summary = []
    for name in variants:
        for seed in seeds:
            group = [row for row in rows
                     if row["variant"] == name and row["seed"] == seed]
            entry = {"variant": name, "seed": seed, "runs": len(group),
                     "privileged": name == "ceiling",
                     "components": sorted(I1C_COMPONENTS[name])}
            for stage in ("stage1", "stage2", "stage3", "stage4", "stage5", "stage6"):
                entry[stage] = _tree_median([row[stage] for row in group])
            for key in ("cpu_us", "cpu_samples", "cpu_us_mean", "cpu_us_p95",
                        "cpu_us_p99", "cpu_us_max", "state_bytes", "replays"):
                entry[key] = _median(row[key] for row in group)
            entry["continuity_ok"] = all(row["continuity"]["ok"] for row in group)
            entry["memory"] = {
                "transition": {key: _median(row["memory"]["transition"][key]
                                            for row in group)
                               for key in sorted(group[0]["memory"]["transition"])},
                "voi": {key: _median(row["memory"]["voi"][key] for row in group)
                        for key in sorted(group[0]["memory"]["voi"])},
            }
            summary.append(entry)
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "variants": list(variants), "components": {
            name: list(I1C_COMPONENTS[name]) for name in variants},
        "privileged": ["ceiling"], "scripted": [],
        "stages": ["stage1", "stage2", "stage3", "stage4", "stage5", "stage6"],
        "settings": {"knowledge": KNOWLEDGE, "heldout": HELDOUT,
                     "a_tasks": A_TASKS, "a_assess": A_ASSESS, "depth": DEPTH,
                     "b_episodes": B_EPISODES, "b_assess": B_ASSESS,
                     "voi_block": VOI_BLOCK, "task_actions": skill_i0.TASK_ACTIONS,
                     "task_ticks": skill_i0.TASK_TICKS, "c_tasks": C_TASKS,
                     "change_probes": CHANGE_PROBES, "change_tasks": CHANGE_TASKS,
                     "change_target": CHANGE_TARGET, "new_learn": NEW_LEARN,
                     "new_tasks": NEW_TASKS, "new_chunks": list(NEW_CHUNKS),
                     "new_target": NEW_TARGET},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started_cpu,
        "peak_rss_kib": _peak_rss_kib(),
        "rows": rows, "summary": summary,
    }


def evaluate_i1r(split: str, worlds: int = 3, seeds=(0, 1, 2), variants=VARIANTS_I1R,
                 commit: str = UNKNOWN, dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    """R2 continuation: self-discovered C interaction, fresh-learning control, gap VOI and stages 5-6."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, variants = tuple(seeds), tuple(variants)
    if (worlds < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds)
            or not variants or any(name not in VARIANTS_I1R for name in variants)):
        raise ValueError("worlds must be positive, seeds integers and variants known")
    started_cpu = time.process_time()
    rows = []
    for index in range(worlds):
        env = world(split, index)
        stream = knowledge_stream(split, index, KNOWLEDGE)
        heldout = heldout_pairs(split, index, HELDOUT)
        pool = a_tasks(split, index, A_TASKS + A_ASSESS, env.rules)
        life_tasks, assess_tasks = pool[:A_TASKS], pool[A_TASKS:A_TASKS + A_ASSESS]
        reverse = _reverse(env.rules)
        base_voi, stride = e5a_voi.E5aVoi("standard"), B_EPISODES + B_ASSESS
        life_b = EpisodeSlice(base_voi, index * stride)
        assess_b = EpisodeSlice(base_voi, index * stride + B_EPISODES)
        pool_items = sorted(practice_items(split, index))
        probes = heldout_pairs(split, index, CHANGE_PROBES)
        changed_probes = [pair for pair in probes
                          if env.rules.apply(*pair) != env.changed.apply(*pair)]
        detour_env = new_problem_world(split, index)
        detour_tasks = new_problem_tasks(split, index, NEW_TASKS)
        detour_reverse = _reverse(detour_env)
        for seed in seeds:
            for name in variants:
                resident = Resident("current", env, seed, DEFAULT_COMPONENTS)
                resident.acquirer = _make_acquirer(name, seed, resident.transition)
                samples = []
                start_item = pool_items[seed % len(pool_items)]
                s1 = _stage1(resident, env, stream, heldout, learn=True,
                             start_item=start_item, source="delivered", cpu_samples=samples)
                s2 = _stage2(resident, env, life_tasks, reverse, source="own",
                             cpu_samples=samples)
                s2["assess_tasks"] = len(assess_tasks)
                s2["assess_after"] = _checkpoint(resident.transition, env,
                                                  assess_tasks, reverse)
                s2["assess_after_hits"] = int(round(s2["assess_after"] * len(assess_tasks)))
                s2["assess_fresh"] = _checkpoint(
                    _transition_agent("resident", env, seed, resident.components),
                    env, assess_tasks, reverse)
                s2["assess_fresh_hits"] = int(round(s2["assess_fresh"] * len(assess_tasks)))
                s3 = _stage3(resident, life_b, assess_b, split, B_EPISODES, B_ASSESS,
                             cpu_samples=samples)
                s4 = _stage4_r2(resident, env, split, index, seed, cpu_samples=samples)
                s4_cpu = s4["policies"]["resident_discover"]["cpu_us"]
                s5 = _stage5(resident, env, split, index, seed, probes, cpu_samples=samples)
                s6 = _stage6(resident, env, split, index, seed, probes, changed_probes,
                             cpu_samples=samples, acquisition=name)
                continuity = _continuity(resident, env, probes, detour_tasks,
                                         detour_reverse, detour_env)
                cpu = _cpu_distribution(samples)
                rows.append({
                    "variant": name, "acquisition": name, "world": index, "seed": seed,
                    "privileged": False, "components": sorted(resident.components),
                    "stages_run": list(resident.stages),
                    "stage1": s1, "stage2": s2, "stage3": s3, "stage4_r2": s4,
                    "stage5": s5, "stage6": s6,
                    "memory": _memory_i1c(resident),
                    "cpu_us": (s1["cpu_us"] + s2["cpu_us"] + s3["cpu_us"] + s4_cpu
                               + s5["cpu_us"] + s6["cpu_us"]),
                    "cpu_samples": cpu["n"], "cpu_us_mean": cpu["mean"],
                    "cpu_us_p95": cpu["p95"], "cpu_us_p99": cpu["p99"],
                    "cpu_us_max": cpu["max"],
                    "state_bytes": continuity["state_bytes"],
                    "continuity": continuity,
                    "replays": s1["replays"] + s2["replays"] + s3["replays"]
                               + s5["replays"] + s6["replays"],
                })
    summary = []
    for name in variants:
        for seed in seeds:
            group = [row for row in rows
                     if row["variant"] == name and row["seed"] == seed]
            entry = {"variant": name, "seed": seed, "runs": len(group),
                     "acquisition": name, "components": sorted(DEFAULT_COMPONENTS)}
            for stage in ("stage1", "stage2", "stage3", "stage5", "stage6"):
                entry[stage] = _tree_median([row[stage] for row in group])
            for key in ("cpu_us", "cpu_samples", "cpu_us_mean", "cpu_us_p95",
                        "cpu_us_p99", "cpu_us_max", "state_bytes", "replays"):
                entry[key] = _median(row[key] for row in group)
            entry["continuity_ok"] = all(row["continuity"]["ok"] for row in group)
            summary.append(entry)
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "variants": list(variants), "components": sorted(DEFAULT_COMPONENTS),
        "privileged": [], "scripted": [],
        "stages": ["stage1", "stage2", "stage3", "stage4_r2", "stage5", "stage6"],
        "settings": {"knowledge": KNOWLEDGE, "heldout": HELDOUT,
                     "a_tasks": A_TASKS, "a_assess": A_ASSESS, "depth": DEPTH,
                     "b_episodes": B_EPISODES, "b_assess": B_ASSESS,
                     "voi_block": VOI_BLOCK, "task_actions": skill_i0.TASK_ACTIONS,
                     "task_ticks": skill_i0.TASK_TICKS, "c_tasks": C_TASKS,
                     "change_probes": CHANGE_PROBES, "change_tasks": CHANGE_TASKS,
                     "change_target": CHANGE_TARGET, "new_learn": NEW_LEARN,
                     "new_tasks": NEW_TASKS, "new_chunks": list(NEW_CHUNKS),
                     "new_target": NEW_TARGET},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started_cpu, "peak_rss_kib": _peak_rss_kib(),
        "rows": rows, "summary": summary,
    }


def _tree_median(values):
    present = [value for value in values if value is not None]
    if not present:
        return None
    if all(isinstance(value, bool) for value in present):
        return _median(int(value) for value in present)
    if all(isinstance(value, (int, float)) for value in present):
        return _median(present)
    if all(isinstance(value, dict) for value in present):
        keys = sorted({key for value in present for key in value})
        return {key: _tree_median([value.get(key) for value in present])
                for key in keys}
    return None


def evaluate_i1b(split: str, worlds: int = 10, seeds=(0, 1, 2), variants=VARIANTS_I1B,
                 components=None, commit: str = UNKNOWN, dirty: str = UNKNOWN,
                 image: str = UNKNOWN) -> dict:
    """New I1b run: self-acquired vs delivered control plus C-conjunction/interaction."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    active = resolve_components(components)
    seeds, variants = tuple(seeds), tuple(variants)
    if (worlds < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds)
            or not variants or any(name not in VARIANTS_I1B for name in variants)):
        raise ValueError("worlds must be positive, seeds integers and variants known")
    started = time.process_time()
    rows = []
    for index in range(worlds):
        env = world(split, index)
        stream = knowledge_stream(split, index, KNOWLEDGE)
        heldout = heldout_pairs(split, index, HELDOUT)
        pool = a_tasks(split, index, A_TASKS + A_ASSESS, env.rules)
        life_tasks, assess_tasks = pool[:A_TASKS], pool[A_TASKS:A_TASKS + A_ASSESS]
        reverse = _reverse(env.rules)
        base_voi, stride = e5a_voi.E5aVoi("standard"), B_EPISODES + B_ASSESS
        life_b = EpisodeSlice(base_voi, index * stride)
        assess_b = EpisodeSlice(base_voi, index * stride + B_EPISODES)
        pool_items = sorted(practice_items(split, index))
        for seed in seeds:
            for name in variants:
                resident = Resident(name, env, seed, active)
                start_item = (pool_items[seed % len(pool_items)] if name == "self" else None)
                s1 = _stage1(resident, env, stream, heldout, learn=True,
                             start_item=start_item, source="delivered")
                s2 = _stage2(resident, env, life_tasks, reverse, source="own")
                s2["assess_tasks"] = len(assess_tasks)
                s2["assess_after"] = _checkpoint(resident.transition, env,
                                                  assess_tasks, reverse)
                s2["assess_after_hits"] = int(round(s2["assess_after"]
                                                     * len(assess_tasks)))
                s2["assess_fresh"] = _checkpoint(
                    _transition_agent(resident.name, env, resident.seed, active),
                    env, assess_tasks, reverse)
                s2["assess_fresh_hits"] = int(round(s2["assess_fresh"]
                                                     * len(assess_tasks)))
                s3 = _stage3(resident, life_b, assess_b, split, B_EPISODES, B_ASSESS)
                stage4 = (_stage4(resident, env, split, index, seed)
                          if name in ("delivered", "self") else None)
                stage4_cpu = (sum(f["resident"]["cpu_us"] for f in stage4.values())
                              if stage4 else 0.0)
                stage4_replays = (sum(f["resident"]["replays"] for f in stage4.values())
                                  if stage4 else 0)
                rows.append({
                    "variant": name, "world": index, "seed": seed,
                    "scripted": name == "scripted", "privileged": name == "ceiling",
                    "components": sorted(active),
                    "stages_run": list(resident.stages),
                    "stage1": s1, "stage2": s2, "stage3": s3, "stage4": stage4,
                    "memory": _memory(resident),
                    "cpu_us": s1["cpu_us"] + s2["cpu_us"] + s3["cpu_us"] + stage4_cpu,
                    "replays": s1["replays"] + s2["replays"] + s3["replays"]
                                + stage4_replays,
                })
    summary = []
    for name in variants:
        for seed in seeds:
            group = [row for row in rows if row["variant"] == name and row["seed"] == seed]
            entry = {"variant": name, "seed": seed, "runs": len(group),
                     "scripted": name == "scripted", "privileged": name == "ceiling",
                     "components": sorted(active)}
            for stage_key in ("stage1", "stage2", "stage3"):
                keys = sorted({key for row in group for key in row[stage_key]
                               if isinstance(row[stage_key].get(key), (int, float, bool))})
                entry[stage_key] = {}
                for key in keys:
                    values = [row[stage_key].get(key) for row in group]
                    if all(value is None or isinstance(value, (int, float, bool))
                           for value in values):
                        entry[stage_key][key] = _median(
                            value for value in values if value is not None)
            entry["memory"] = {
                "transition": {key: _median(row["memory"]["transition"][key]
                                            for row in group)
                               for key in sorted(group[0]["memory"]["transition"])},
                "voi": {key: _median(row["memory"]["voi"][key] for row in group)
                        for key in sorted(group[0]["memory"]["voi"])},
            }
            entry["cpu_us"] = _median(row["cpu_us"] for row in group)
            entry["replays"] = _median(row["replays"] for row in group)
            if name in ("delivered", "self"):
                entry["stage4"] = {}
                for family in C_FAMILIES:
                    entry["stage4"][family] = {"resident": {}, "controls": {}}
                    for policy in group[0]["stage4"][family]["controls"]:
                        keys = sorted(group[0]["stage4"][family]["controls"][policy])
                        entry["stage4"][family]["controls"][policy] = {
                            key: _median(
                                row["stage4"][family]["controls"][policy][key]
                                for row in group
                                if row["stage4"][family]["controls"][policy][key] is not None)
                            if any(row["stage4"][family]["controls"][policy][key] is not None
                                   for row in group) else None
                            for key in keys}
                    keys = sorted(group[0]["stage4"][family]["resident"])
                    entry["stage4"][family]["resident"] = {
                        key: _median(
                            row["stage4"][family]["resident"][key]
                            for row in group
                            if row["stage4"][family]["resident"][key] is not None)
                        if any(row["stage4"][family]["resident"][key] is not None
                               for row in group) else None
                        for key in keys}
            else:
                entry["stage4"] = None
            summary.append(entry)
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "variants": list(variants), "components": sorted(active),
        "privileged": ["ceiling"], "scripted": ["scripted"],
        "stages": ["stage1", "stage2", "stage3", "stage4"],
        "settings": {"knowledge": KNOWLEDGE, "heldout": HELDOUT,
                     "a_tasks": A_TASKS, "a_assess": A_ASSESS, "depth": DEPTH,
                     "b_episodes": B_EPISODES, "b_assess": B_ASSESS,
                     "voi_block": VOI_BLOCK, "task_actions": skill_i0.TASK_ACTIONS,
                     "task_ticks": skill_i0.TASK_TICKS, "c_tasks": C_TASKS},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started, "peak_rss_kib": _peak_rss_kib(),
        "rows": rows, "summary": summary,
    }


def evaluate(split: str, worlds: int = 10, seeds=(0, 1, 2), variants=VARIANTS,
             commit: str = UNKNOWN, dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, variants = tuple(seeds), tuple(variants)
    if (worlds < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds)
            or not variants or any(name not in VARIANTS for name in variants)):
        raise ValueError("worlds must be positive, seeds integers and variants known")
    started = time.process_time()
    rows = []
    for index in range(worlds):
        env = world(split, index)
        stream = knowledge_stream(split, index, KNOWLEDGE)
        heldout = heldout_pairs(split, index, HELDOUT)
        pool = a_tasks(split, index, A_TASKS + A_ASSESS, env.rules)
        life_tasks, assess_tasks = pool[:A_TASKS], pool[A_TASKS:A_TASKS + A_ASSESS]
        reverse = _reverse(env.rules)
        base_voi, stride = e5a_voi.E5aVoi("standard"), B_EPISODES + B_ASSESS
        life_b = EpisodeSlice(base_voi, index * stride)
        assess_b = EpisodeSlice(base_voi, index * stride + B_EPISODES)
        for seed in seeds:
            for name in variants:
                resident = Resident(name, env, seed)
                rows.append(_run_stages(resident, env, index, split, stream, heldout,
                                        life_tasks, assess_tasks, reverse, life_b, assess_b))
    summary = []
    for name in variants:
        for seed in seeds:
            group = [row for row in rows
                     if row["variant"] == name and row["seed"] == seed]
            entry = {"variant": name, "seed": seed, "runs": len(group),
                     "scripted": name == "scripted", "privileged": name == "ceiling"}

            def median(field):
                values = []
                for row in group:
                    value = row
                    for part in field.split("."):
                        value = value.get(part) if isinstance(value, dict) else None
                    if value is not None:
                        values.append(value)
                return _median(values)

            for stage_key in ("stage1", "stage2", "stage3"):
                keys = sorted({key for row in group for key in row[stage_key]})
                entry[stage_key] = {}
                for key in keys:
                    values = [row[stage_key].get(key) for row in group]
                    if all(value is None or isinstance(value, (int, float, bool))
                           for value in values):
                        entry[stage_key][key] = median(f"{stage_key}.{key}")
            entry["memory"] = {
                "transition": {key: median(f"memory.transition.{key}")
                               for key in sorted({k for row in group
                                                  for k in row["memory"]["transition"]})},
                "voi": {key: median(f"memory.voi.{key}")
                        for key in sorted({k for row in group
                                           for k in row["memory"]["voi"]})},
            }
            entry["cpu_us"] = median("cpu_us")
            entry["replays"] = median("replays")
            summary.append(entry)
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "variants": list(variants), "privileged": ["ceiling"], "scripted": ["scripted"],
        "stages": ["stage1", "stage2", "stage3"],
        "settings": {"knowledge": KNOWLEDGE, "heldout": HELDOUT,
                     "a_tasks": A_TASKS, "a_assess": A_ASSESS, "depth": DEPTH,
                     "b_episodes": B_EPISODES, "b_assess": B_ASSESS,
                     "voi_block": VOI_BLOCK, "task_actions": skill_i0.TASK_ACTIONS,
                     "task_ticks": skill_i0.TASK_TICKS},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started, "peak_rss_kib": _peak_rss_kib(),
        "rows": rows, "summary": summary,
    }


def _f(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _world_rows(report, variant, seed):
    return sorted((row for row in report["rows"]
                   if row["variant"] == variant and row["seed"] == seed),
                  key=lambda row: row["world"])


def _world_counts(report, variant, seed):
    rows = _world_rows(report, variant, seed)
    life = ",".join(f"{r['stage2']['solved']}/{r['stage2']['tasks']}" for r in rows)
    after = ",".join(f"{r['stage2']['assess_after_hits']}/{r['stage2']['assess_tasks']}"
                     for r in rows)
    bsucc = ",".join(f"{r['stage3']['success']:.2f}" for r in rows)
    return life, after, bsucc


def _curve_string(report, variant, seed):
    rows = _world_rows(report, variant, seed)
    blocks = max((len(r["stage3"]["curve"]) for r in rows), default=0)
    values = []
    for index in range(blocks):
        block = [r["stage3"]["curve"][index]["success"] for r in rows
                 if index < len(r["stage3"]["curve"])]
        values.append(_f(_median(block), 2))
    return "->".join(values)


def render_report(report: dict) -> str:
    """Small deterministic renderer from the report JSON (tables for the doc)."""
    lines = [
        f"split={report['split']} worlds={report['worlds']} "
        f"seeds={report['seeds']} variants={report['variants']}",
        "| variant | seed | k_acc | k_lived | k_del | k_upd | k_pred | k_rep | "
        "A_solved | A_after | A_fresh | A_exp | A_upd | A_pred | A_rep | A_cpu_us |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        k, a = row["stage1"], row["stage2"]
        lines.append(
            f"| {row['variant']} | {row['seed']} | {_f(k['knowledge_accuracy'])} | "
            f"{k['lived']:.0f} | {k['delivered']:.0f} | {k['updates']:.0f} | "
            f"{k['predictions']:.0f} | {k['replays']:.0f} | {_f(a['solved_rate'])} | "
            f"{_f(a['assess_after'])} | {_f(a['assess_fresh'])} | "
            f"{a['experiences']:.0f} | {a['updates']:.0f} | {a['predictions']:.0f} | "
            f"{a['replays']:.0f} | {a['cpu_us']:.1f} |")
    lines += [
        "",
        "| variant | seed | B_success | B_net | B_cost | B_probes | B_unnec | "
        "B_exp | B_upd | B_timeouts | B_after | B_fresh | B_early | B_late | B_curve | B_cpu_us |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        b = row["stage3"]
        lines.append(
            f"| {row['variant']} | {row['seed']} | {_f(b['success'])} | {_f(b['net'], 2)} | "
            f"{_f(b['info_cost'], 2)} | {b['probes']:.2f} | {b['unnecessary_probes']:.2f} | "
            f"{b['experiences']:.0f} | {b['updates']:.0f} | {b['timeouts']:.0f} | "
            f"{_f(b['assess_success_after'])} | {_f(b['assess_success_fresh'])} | "
            f"{_f(b['curve_early_success'])} | {_f(b['curve_late_success'])} | "
            f"{_curve_string(report, row['variant'], row['seed'])} | {b['cpu_us']:.1f} |")
    lines += [
        "",
        "| variant | seed | cpu_us | replays | contexts | obs | rules | log | "
        "voi_counts | voi_memory |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        m = row["memory"]
        t, v = m["transition"], m["voi"]
        lines.append(
            f"| {row['variant']} | {row['seed']} | {row['cpu_us']:.1f} | "
            f"{row['replays']:.0f} | {t['contexts']:.1f} | {t['observations']:.1f} | "
            f"{t['rules']:.1f} | {t['log']:.1f} | {v['counts']:.0f} | "
            f"{v['memory_size']:.1f} |")
    lines += [
        "",
        "Per-world lists (world order): A life solved/tasks, A held-out after hits/tasks, "
        "B life success.",
        "",
        "| variant | seed | A_life_worlds | A_after_worlds | B_success_worlds |",
        "|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        life, after, bsucc = _world_counts(report, row["variant"], row["seed"])
        lines.append(f"| {row['variant']} | {row['seed']} | {life} | {after} | {bsucc} |")
    return "\n".join(lines)


def render_report_i1b(report: dict) -> str:
    """Deterministic tables for the I1b self-acquisition and C-composition report."""
    lines = [
        f"split={report['split']} worlds={report['worlds']} "
        f"seeds={report['seeds']} variants={report['variants']} "
        f"components={report['components']}",
        "| variant | seed | k_acc | k_own | k_del | k_upd | k_pred | A_solved | "
        "A_after | A_fresh | A_exp | A_upd | A_pred | B_succ | B_after | B_fresh | "
        "B_exp | B_upd | B_timeouts | cpu_us |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        k, a, b = row["stage1"], row["stage2"], row["stage3"]
        lines.append(
            f"| {row['variant']} | {row['seed']} | {_f(k['knowledge_accuracy'])} | "
            f"{k.get('own', 0):.0f} | {k['delivered']:.0f} | {k['updates']:.0f} | "
            f"{k['predictions']:.0f} | {_f(a['solved_rate'])} | {_f(a['assess_after'])} | "
            f"{_f(a['assess_fresh'])} | {a['experiences']:.0f} | {a['updates']:.0f} | "
            f"{a['predictions']:.0f} | {_f(b['success'])} | "
            f"{_f(b['assess_success_after'])} | {_f(b['assess_success_fresh'])} | "
            f"{b['experiences']:.0f} | {b['updates']:.0f} | {b['timeouts']:.0f} | "
            f"{row['cpu_us']:.1f} |")
    lines += [
        "",
        "| variant | seed | family | policy | tasks | success | h0 | h1 | f0 | f1 | "
        "fin | aband | timeouts | trans | own | del | ticks | pred | upd | nodes | cpu_us |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        if not row.get("stage4"):
            continue
        for family in C_FAMILIES:
            block = row["stage4"][family]
            entries = [("resident", block["resident"])] + [
                (name, block["controls"][name]) for name in sorted(block["controls"])]
            for policy, value in entries:
                lines.append(
                    f"| {row['variant']} | {row['seed']} | {family} | {policy} | "
                    f"{value['tasks']:.0f} | {_f(value['success'])} | "
                    f"{_f(value['hidden0_success'], 2)} | {_f(value['hidden1_success'], 2)} | "
                    f"{_f(value['flip0_success'], 2)} | {_f(value['flip1_success'], 2)} | "
                    f"{value['finished']:.0f} | {value['abandoned']:.0f} | "
                    f"{value['timeouts']:.0f} | {value['transitions']:.0f} | "
                    f"{value['own']:.0f} | {value['delivered']:.0f} | "
                    f"{value['ticks']:.0f} | {value['predictions']:.0f} | "
                    f"{value['updates']:.0f} | {value['nodes']:.0f} | "
                    f"{value['cpu_us']:.1f} |")
    lines += [
        "",
        "| variant | seed | cpu_us | replays | contexts | obs | rules | log | "
        "voi_counts | voi_memory |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        m = row["memory"]
        t, v = m["transition"], m["voi"]
        lines.append(
            f"| {row['variant']} | {row['seed']} | {row['cpu_us']:.1f} | "
            f"{row['replays']:.0f} | {t['contexts']:.1f} | {t['observations']:.1f} | "
            f"{t['rules']:.1f} | {t['log']:.1f} | {v['counts']:.0f} | "
            f"{v['memory_size']:.1f} |")
    return "\n".join(lines)


def _span(values, digits=2):
    values = [float(value) for value in values if value is not None]
    if not values:
        return "n/a"
    if len(values) == 1 or abs(max(values) - min(values)) < 10 ** (-digits - 6):
        return f"{values[0]:.{digits}f}"
    return f"{min(values):.{digits}f}..{max(values):.{digits}f}"


def _int_or_na(value, digits=0):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _seed_values(report, variant, seed, stage, key):
    values = []
    for row in report["rows"]:
        if row["variant"] != variant or row["seed"] != seed:
            continue
        value = row[stage].get(key) if isinstance(row[stage], dict) else None
        values.append(value)
    return values


def render_report_i1c(report: dict) -> str:
    """Deterministic tables from the I1c continuation JSON (no manual numbers)."""
    lines = [
        f"split={report['split']} worlds={report['worlds']} "
        f"seeds={report['seeds']} variants={report['variants']}",
        "| variant | seed | k_acc | k_own | k_del | A_solved | A_after | A_fresh | "
        "B_succ | B_after | B_fresh | s4_int_res | s4_int_both | s4_ceiling |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        k, a, b, s4 = row["stage1"], row["stage2"], row["stage3"], row["stage4"]
        inter = s4["interaction"]["resident"]
        lines.append(
            f"| {row['variant']} | {row['seed']} | {_f(k['knowledge_accuracy'])} | "
            f"{k.get('own', 0):.0f} | {k['delivered']:.0f} | {_f(a['solved_rate'])} | "
            f"{_f(a['assess_after'])} | {_f(a['assess_fresh'])} | {_f(b['success'])} | "
            f"{_f(b['assess_success_after'])} | {_f(b['assess_success_fresh'])} | "
            f"{_f(inter['success'])} | "
            f"{_f(s4['interaction']['controls']['both_independent']['success'])} | "
            f"{_f(s4['interaction']['controls']['ceiling']['success'])} |")
    lines += [
        "",
        "| variant | seed | ch_unchanged | ch_changed | ch_rec_exp | ch_exp | "
        "ch_fresh_unch | ch_fresh_chg | det_after | det_fresh | det_scratch | det_ceil | "
        "det_after_rec | det_fresh_rec | old_unch | old_chg |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        s5, s6 = row["stage5"], row["stage6"]
        lines.append(
            f"| {row['variant']} | {row['seed']} | {_f(s5['unchanged_accuracy'])} | "
            f"{_f(s5['changed_accuracy'])} | "
            f"{_int_or_na(s5['recovery_experiences'])} | {s5['experiences']:.0f} | "
            f"{_f(s5['fresh_unchanged_accuracy'])} | "
            f"{_f(s5['fresh_changed_accuracy'])} | {_f(s6['after_solved_rate'])} | "
            f"{_f(s6['fresh_solved_rate'])} | {_f(s6['scratch_solved_rate'])} | "
            f"{_f(s6['ceiling_solved_rate'])} | "
            f"{_int_or_na(s6['after_recovery_experiences'])} | "
            f"{_int_or_na(s6['fresh_recovery_experiences'])} | "
            f"{_f(s6['old_unchanged_accuracy'])} | "
            f"{_f(s6['old_changed_accuracy'])} |")
    lines += [
        "",
        "| variant | seed | cpu_us_total | cpu_mean | cpu_p95 | cpu_p99 | cpu_max | "
        "cpu_n | state_bytes | save_us | restore_us | continuity | replays | "
        "contexts | obs | log | voi_counts | voi_mem | latent_causes |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        continued = "yes" if row["continuity_ok"] else "NO"
        mem = row["memory"]
        t, v = mem["transition"], mem["voi"]
        latent_values = []
        for raw in report["rows"]:
            if raw["variant"] == row["variant"] and raw["seed"] == row["seed"]:
                extra = raw["memory"].get("latent", {})
                latent_values.append(extra.get("causes", extra.get("beliefs", 0)))
        lines.append(
            f"| {row['variant']} | {row['seed']} | {row['cpu_us']:.1f} | "
            f"{row['cpu_us_mean']:.2f} | {row['cpu_us_p95']:.2f} | "
            f"{row['cpu_us_p99']:.2f} | {row['cpu_us_max']:.2f} | "
            f"{row['cpu_samples']:.0f} | {row['state_bytes']:.0f} | "
            f"{_median(raw['continuity']['save_us'] for raw in report['rows'] if raw['variant'] == row['variant'] and raw['seed'] == row['seed']):.1f} | "
            f"{_median(raw['continuity']['restore_us'] for raw in report['rows'] if raw['variant'] == row['variant'] and raw['seed'] == row['seed']):.1f} | "
            f"{continued} | {row['replays']:.0f} | {t['contexts']:.1f} | "
            f"{t['observations']:.1f} | {t['log']:.1f} | {v['counts']:.0f} | "
            f"{v['memory_size']:.1f} | "
            f"{_median(latent_values) if latent_values else 0:.1f} |")
    lines += [
        "",
        "Per-world ranges (min..max over worlds for each variant/seed; stage 5 recovery "
        "experiences budget is " + str(report["settings"]["change_tasks"]
                                       * report["settings"]["task_actions"]) + "; "
        "stage 6 new experiences " + str(report["settings"]["new_learn"]) + ").",
        "",
        "| variant | seed | ch_changed_acc | ch_rec_exp | det_after | det_gain | "
        "det_after_rec | det_fresh_rec | old_chg |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        variant, seed = row["variant"], row["seed"]
        lines.append(
            f"| {variant} | {seed} | "
            f"{_span(_seed_values(report, variant, seed, 'stage5', 'changed_accuracy'), 3)} | "
            f"{_span(_seed_values(report, variant, seed, 'stage5', 'recovery_experiences'))} | "
            f"{_span(_seed_values(report, variant, seed, 'stage6', 'after_solved_rate'), 3)} | "
            f"{_span(_seed_values(report, variant, seed, 'stage6', 'gain_after_minus_fresh'), 3)} | "
            f"{_span(_seed_values(report, variant, seed, 'stage6', 'after_recovery_experiences'))} | "
            f"{_span(_seed_values(report, variant, seed, 'stage6', 'fresh_recovery_experiences'))} | "
            f"{_span(_seed_values(report, variant, seed, 'stage6', 'old_changed_accuracy'), 3)} |")
    lines += [
        "",
        "Cumulative marginal table: each ladder component row vs the previous ladder "
        "component (same seed, medians over worlds; negative means fewer experiences needed).",
        "",
        "| variant | seed | d_ch_rec_exp | d_det_after_rec | det_gain | d_det_gain |",
        "|---|---|---|---|---|---|",
    ]
    ladder = ("base", "base_voi", "base_voi_latent", "base_voi_latent_consequence")
    cells = {(row["variant"], row["seed"]): row for row in report["summary"]}
    for name in ladder:
        if not any(row["variant"] == name for row in report["summary"]):
            continue
        previous = ladder[ladder.index(name) - 1] if ladder.index(name) else None
        for seed in report["seeds"]:
            current = cells.get((name, seed))
            if current is None:
                continue
            prior = cells.get((previous, seed)) if previous else None
            def delta(stage, key):
                value = current[stage].get(key)
                if value is None or prior is None:
                    return "n/a"
                old = prior[stage].get(key)
                if old is None:
                    return "n/a"
                return f"{value - old:.3f}"
            gain = current["stage6"].get("gain_after_minus_fresh")
            d_gain = delta("stage6", "gain_after_minus_fresh")
            lines.append(
                f"| {name} | {seed} | {delta('stage5', 'recovery_experiences')} | "
                f"{delta('stage6', 'after_recovery_experiences')} | "
                f"{_f(gain)} | {d_gain} |")
    return "\n".join(lines)


def _mode(values):
    values = [value for value in values if value is not None]
    if not values:
        return "n/a"
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return max(counts, key=lambda value: (counts[value], str(value)))


def render_report_i1r(report: dict) -> str:
    """Deterministic compact tables for the R2 continuation JSON."""
    lines = [
        f"split={report['split']} worlds={report['worlds']} seeds={report['seeds']} "
        f"variants={report['variants']}",
        "| variant | seed | k_acc | A_sol | A_after | B_succ | ch_unch | ch_chg | "
        "ch_rec | det_after | det_fresh | det_after_rec | cpu_us | state_bytes | cont |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for variant in report["variants"]:
        for seed in report["seeds"]:
            rows = [row for row in report["rows"]
                    if row["variant"] == variant and row["seed"] == seed]
            lines.append(
                f"| {variant} | {seed} | "
                f"{_f(_median(row['stage1']['knowledge_accuracy'] for row in rows))} | "
                f"{_f(_median(row['stage2']['solved_rate'] for row in rows))} | "
                f"{_f(_median(row['stage2']['assess_after'] for row in rows))} | "
                f"{_f(_median(row['stage3']['success'] for row in rows))} | "
                f"{_f(_median(row['stage5']['unchanged_accuracy'] for row in rows))} | "
                f"{_f(_median(row['stage5']['changed_accuracy'] for row in rows))} | "
                f"{_int_or_na(_median(row['stage5']['recovery_experiences'] for row in rows if row['stage5']['recovery_experiences'] is not None) if any(row['stage5']['recovery_experiences'] is not None for row in rows) else None)} | "
                f"{_f(_median(row['stage6']['after_solved_rate'] for row in rows))} | "
                f"{_f(_median(row['stage6']['fresh_solved_rate'] for row in rows))} | "
                f"{_int_or_na(_median(row['stage6']['after_recovery_experiences'] for row in rows if row['stage6']['after_recovery_experiences'] is not None) if any(row['stage6']['after_recovery_experiences'] is not None for row in rows) else None)} | "
                f"{_median(row['cpu_us'] for row in rows):.1f} | "
                f"{_median(row['state_bytes'] for row in rows):.0f} | "
                f"{'yes' if all(row['continuity']['ok'] for row in rows) else 'NO'} |")
    lines += [
        "",
        "| variant | seed | policy | succ | h0 | h1 | f0 | f1 | upd | own | best_mapping |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    policies = ("resident_delivered", "resident_discover", "both_independent",
                "fresh_learning_delivered", "fresh_learning_discover", "ceiling")
    for variant in report["variants"]:
        for seed in report["seeds"]:
            rows = [row for row in report["rows"]
                    if row["variant"] == variant and row["seed"] == seed]
            for policy in policies:
                cells = [row["stage4_r2"]["policies"][policy] for row in rows]
                best = _mode(cell.get("mapping", {}).get("best")
                             for cell in cells if "mapping" in cell)
                best = best if any("mapping" in cell for cell in cells) else "-"
                lines.append(
                    f"| {variant} | {seed} | {policy} | "
                    f"{_f(_median(cell['success'] for cell in cells))} | "
                    f"{_f(_median(cell['hidden0_success'] for cell in cells))} | "
                    f"{_f(_median(cell['hidden1_success'] for cell in cells))} | "
                    f"{_f(_median(cell['flip0_success'] for cell in cells if cell['flip0_success'] is not None) if any(cell['flip0_success'] is not None for cell in cells) else None)} | "
                    f"{_f(_median(cell['flip1_success'] for cell in cells if cell['flip1_success'] is not None) if any(cell['flip1_success'] is not None for cell in cells) else None)} | "
                    f"{_median(cell['updates'] for cell in cells):.0f} | "
                    f"{_median(cell['own'] for cell in cells):.0f} | {best} |")
    return "\n".join(lines)


I1D_ABLATIONS = ("no_sf", "no_skills", "no_gap_voi")
I1D_VARIANTS = ("integrated", "current") + I1D_ABLATIONS + ("diagnostic_model", "ceiling")
DIAGNOSTIC_CAUSES = ("success", "no_knowledge", "wrong_context", "wrong_hypothesis",
                     "no_plan", "wrong_plan_execution", "budget_limited",
                     "wrong_inference")


def _i1d_resident(name: str, env, seed: int):
    if name in ("integrated",) + I1D_ABLATIONS:
        from lab.skill_latent_life import LatentModel, _SFManager
        model = LatentModel(seed, capacity=4)
        transition = SkillI0Agent(model, seed)
        resident = Resident.__new__(Resident)
        resident.name, resident.env, resident.seed = name, env, seed
        resident.components = resolve_components(("voi", "latent_cause"))
        resident.transition, resident.voi = transition, LearnedVoiAgent(seed)
        resident.acquirer = (SelfAcquirer(seed, transition) if name == "no_gap_voi"
                             else GapVoiAcquirer(seed, transition))
        resident.stages = []
        resident.use_sf = name != "no_sf"
        resident.use_skills = name != "no_skills"
        resident.sf = None
        if resident.use_sf:
            resident.sf = _SFManager("latent_sf", seed, latent_capacity=4)
            resident.sf.agent = model
        resident.skill_trajectories = []
        return resident
    if name == "current":
        return Resident("current", env, seed, I1C_COMPONENTS["current"])
    if name == "diagnostic_model":
        resident = Resident("resident", env, seed, ("voi",))
        resident.name = name
        resident.transition = I0Agent(TrueRules(env), seed)
        resident.voi = LearnedVoiAgent(seed)
        resident.acquirer = SelfAcquirer(seed, resident.transition)
        return resident
    if name == "ceiling":
        return Resident("ceiling", env, seed, I1C_COMPONENTS["ceiling"])
    raise ValueError(f"unknown i1d variant {name!r}")


I1E_AGENTS = ("minimal", "with_sf", "with_skills", "minimal_extra", "no_gap_voi",
              "current")
I1E_VARIANTS = I1E_AGENTS + ("diagnostic_model", "ceiling")


def _i1e_resident(name: str, env, seed: int, fresh: bool = False):
    """I1e architecture builder; ``fresh`` starts the same architecture without prior knowledge."""
    if name in I1E_AGENTS:
        if name == "current":
            from lab.skill_belief import TrackedContext
            model = TrackedContext(seed)
            transition = I0Agent(model, seed)
            voi, acquirer = LearnedVoiAgent(seed), None
            components = resolve_components(I1C_COMPONENTS["current"])
            resident = Resident.__new__(Resident)
            resident.name, resident.env, resident.seed = name, env, seed
            resident.components = components
            resident.transition, resident.voi = transition, voi
            resident.acquirer = SelfAcquirer(seed, transition)
            resident.stages = []
            resident.use_sf = resident.use_skills = False
            resident.sf = None
            resident.skill_trajectories = []
        else:
            from lab.skill_latent_life import LatentModel, _SFManager
            model = LatentModel(seed, capacity=4)
            use_skills = name == "with_skills"
            transition = SkillI0Agent(model, seed) if use_skills else I0Agent(model, seed)
            resident = Resident.__new__(Resident)
            resident.name, resident.env, resident.seed = name, env, seed
            resident.components = resolve_components(("voi", "latent_cause"))
            resident.transition, resident.voi = transition, LearnedVoiAgent(seed)
            resident.acquirer = (SelfAcquirer(seed, transition) if name == "no_gap_voi"
                                 else GapVoiAcquirer(seed, transition))
            resident.stages = []
            resident.use_sf = name == "with_sf"
            resident.use_skills = use_skills
            resident.sf = None
            if resident.use_sf:
                resident.sf = _SFManager("latent_sf", seed, latent_capacity=4,
                                         tick_budget=skill_i0.BUDGET)
                resident.sf.agent = model
            resident.skill_trajectories = []
        resident.composite = True
        return resident
    if name == "diagnostic_model":
        resident = Resident("resident", env, seed, ("voi",))
        resident.name = name
        resident.transition = I0Agent(TrueRules(env), seed)
        resident.voi = LearnedVoiAgent(seed)
        resident.acquirer = SelfAcquirer(seed, resident.transition)
        resident.use_sf = resident.use_skills = False
        resident.sf = None
        resident.skill_trajectories = []
        resident.composite = False
        return resident
    if name == "ceiling":
        resident = Resident("ceiling", env, seed, I1C_COMPONENTS["ceiling"])
        resident.use_sf = resident.use_skills = False
        resident.sf = None
        resident.skill_trajectories = []
        resident.composite = False
        return resident
    raise ValueError(f"unknown i1e variant {name!r}")


def _i1e_signature(resident) -> dict:
    transition = resident.transition
    model = getattr(transition, "model", None)
    sf = getattr(resident, "sf", None)
    return {
        "model": type(model).__name__, "transition": type(transition).__name__,
        "voi": type(resident.voi).__name__,
        "acquirer": type(resident.acquirer).__name__,
        "transition_budget": getattr(transition, "budget", None),
        "use_sf": bool(getattr(resident, "use_sf", False)),
        "use_skills": bool(getattr(resident, "use_skills", False)),
        "sf_tick_budget": getattr(sf, "tick_budget", None),
        "components": sorted(resident.components),
    }


def _i1e_fresh_transition(name: str, env, seed: int):
    return _i1e_resident(name, env, seed, fresh=True).transition


def _i1e_fresh_pair(name: str, env, seed: int):
    fresh = _i1e_resident(name, env, seed, fresh=True)
    return fresh.transition, fresh.voi


def _i1e_options(resident) -> list:
    options = []
    if getattr(resident, "use_sf", False):
        options.append("sf_known_features")
    if getattr(resident, "use_skills", False):
        options.append("selective_skills")
    if isinstance(resident.acquirer, GapVoiAcquirer):
        options.append("gap_voi")
    return options


class _SFNeedSource:
    """Need choice from an existing SF policy, with existing plan fallback and decision counts."""
    def __init__(self, policy, max_level, manager=None, task=None, weights=None):
        self.policy, self.max_level = policy, max_level
        self.manager, self.task, self.weights = manager, task, weights
        self.sf_decisions = self.fallback_decisions = 0
        self.last_revalue_ns = 0
        self.sf_nodes_total = self.sf_nodes_max = self.combined_nodes_max = 0
        self.ready_seen = False
        self.last_bundle = None

    def choose(self, agent, task, item, levels, pre_levels, lengths, paths, rng, turn,
               tick, path_nodes=0):
        from lab import skill_sf
        from lab.skill_needs import select_need
        self.last_revalue_ns = 0
        policy = self.policy
        if self.manager is not None:
            remaining = max(0, getattr(agent, "budget", skill_i0.BUDGET) - path_nodes)
            nodes = self.manager.advance(remaining)
            self.sf_nodes_total += nodes
            self.sf_nodes_max = max(self.sf_nodes_max, nodes)
            self.combined_nodes_max = max(self.combined_nodes_max, path_nodes + nodes)
            bundle = self.manager.bundle(self.task, max_level=self.max_level,
                                         weights=self.weights, budget=0)
            self.last_bundle = bundle
            ready = bool(bundle.get("ready")) and not bundle.get("fallback")
            if ready:
                self.ready_seen = True
                policy = bundle["policy"]
            else:
                policy = None
        if policy is not None:
            count = self.max_level + 1
            state = (skill_sf._code(item) * count * count
                     + pre_levels[0] * count + pre_levels[1])
            if 0 <= state < len(policy):
                self.sf_decisions += 1
                return int(policy[state])
        self.fallback_decisions += 1
        return select_need("plan", levels, lengths, rng, turn)


def _sf_stage(resident, world_env, split, index, seed, cpu_samples=None, budgeted=False):
    from lab import skill_sf
    from lab.skill_i0 import _needs_phase
    from lab.skill_needs import TICKS as NEEDS_TICKS, needs_task
    sf = getattr(resident, "sf", None)
    started = time.process_time_ns()
    weights = (0.5, 1.0, 2.0)
    policy = None
    bundle = {"policy": None, "cells": 0, "source_index": None}
    task = needs_task(split, index)
    version = 0
    if sf is not None:
        sf._prune()
        if not budgeted:
            bundle = sf.bundle(task, weights=weights)
            policy = bundle["policy"]
        model = sf.agent
        version = (model.causes[model.active].version
                   if hasattr(model, "causes") and model.causes else 0)
    manager = sf if budgeted and sf is not None else None
    source = _SFNeedSource(policy, skill_sf.PILOT_MAX_LEVEL, manager=manager, task=task,
                           weights=weights)
    meter = []
    out = _needs_phase(resident.transition, world_env, split, index, seed, meter,
                       source=source, ticks=NEEDS_TICKS,
                       max_level=skill_sf.PILOT_MAX_LEVEL)
    elapsed = (time.process_time_ns() - started) / 1000.0
    if cpu_samples is not None:
        cpu_samples.append(elapsed)
    if budgeted and sf is not None:
        bundle = source.last_bundle or bundle
        policy_ready = source.ready_seen
    else:
        policy_ready = policy is not None
    return {"score": out["alive"], "alive": out["alive"],
            "failures": out["failures"], "refills": out["refills"],
            "unknown": out["unknown"], "policy_ready": policy_ready,
            "sf_decisions": source.sf_decisions,
            "fallback_decisions": source.fallback_decisions,
            "builds": sf.builds if sf is not None else 0,
            "reuses": sf.reuses if sf is not None else 0,
            "switches": sf.switches if sf is not None else 0,
            "prunes": sf.prunes if sf is not None else 0,
            "cached": len(sf._cache) if sf is not None else 0,
            "cells": bundle.get("cells", 0), "source_index": bundle.get("source_index"),
            "version": version, "cpu_us": elapsed,
            "tick_budget": sf.tick_budget if sf is not None else None,
            "sf_nodes_total": source.sf_nodes_total,
            "sf_nodes_max": source.sf_nodes_max,
            "combined_nodes_max": source.combined_nodes_max,
            "fallback_requests": sf.fallback_requests if sf is not None else 0,
            "advance_nodes": sf.advance_nodes if sf is not None else 0,
            "diagnostic_sync_calls": sf.diagnostic_sync_calls if sf is not None else 0,
            "approximate": bool(bundle.get("approximate", False))}


class _SkillVerifyAdapter:
    """Observation-only adapter for public skill_options.selective_update (own real actions)."""
    def __init__(self, agent, observations=None):
        self.agent, self.ops, self.observations = agent, OPS, observations

    def predict(self, item, op):
        return self.agent.predict(item, op)

    def observe(self, item, op, result):
        stats = getattr(self.agent, "stats", None)
        if stats is not None:
            stats["lived"] += 1
        _observe_source(self.agent, item, op, result, "own")
        if self.observations is not None:
            self.observations.append((item, op, result))


def _verify_reachable_skills(agent, env, start, observations=None):
    """Verify stored skills through public selective_update from a real reachable state."""
    from lab.skill_options import selective_update
    skills = tuple(getattr(agent, "skills", ()))
    if not skills or start is None:
        return {"invalidations": 0, "relearned": 0, "kept": len(skills),
                "before": len(skills), "after": len(skills), "experiences": 0,
                "updates": 0, "tests": 0, "travel_steps": 0, "test_steps": 0,
                "skipped_unreachable": 0, "mode": "selective_update", "current": start}
    before_stats = getattr(agent, "stats", {})
    before = {key: int(before_stats.get(key, 0))
              for key in ("lived", "own", "updates")}
    updated, stats, current = selective_update(
        env, _SkillVerifyAdapter(agent, observations), skills, start, ops=OPS)
    agent.skills = tuple(updated)
    agent.skill_invalidations += stats["invalidations"]
    agent.skill_relearned += stats["relearned"]
    after = getattr(agent, "stats", {})
    delta = {key: int(after.get(key, 0)) - before[key] for key in before}
    return {"invalidations": stats["invalidations"], "relearned": stats["relearned"],
            "kept": len(skills) - stats["invalidations"], "before": len(skills),
            "after": len(updated), "experiences": delta["own"],
            "updates": delta["updates"], "tests": stats["tests"],
            "selective_experiences": stats["experiences"],
            "selective_updates": stats["updates"],
            "travel_steps": stats["travel_steps"], "test_steps": stats["test_steps"],
            "skipped_unreachable": stats["skipped_unreachable"],
            "mode": "selective_update", "current": current}


def _learn_skills_stage(resident, cpu_samples=None, env=None, start=None, observations=None):
    agent = resident.transition
    if not hasattr(agent, "learn_skills"):
        return None
    if not getattr(resident, "use_skills", True):
        return {"trajectories": len(getattr(resident, "skill_trajectories", [])),
                "library": 0, "memory_ops": 0, "added": 0,
                "invalidation": {"invalidations": 0, "relearned": 0, "kept": 0,
                                 "before": 0, "after": 0, "experiences": 0,
                                 "updates": 0, "tests": 0},
                "uses": 0, "skill_plan_decisions": 0, "fallback_decisions": 0,
                "used_nodes_total": 0, "max_tick_nodes": 0,
                "skill_invalidations": 0, "skill_relearned": 0, "cpu_us": 0.0}
    started = time.process_time_ns()
    trajectories = getattr(resident, "skill_trajectories", [])
    if env is not None and start is not None:
        stats = agent.learn_skills(trajectories, env=None)
        if getattr(agent, "skills", ()):
            inv = _verify_reachable_skills(agent, env, start, observations=observations)
            stats["invalidation"] = inv
            stats["skill_invalidations"] = agent.skill_invalidations
            stats["skill_relearned"] = agent.skill_relearned
    else:
        stats = agent.learn_skills(trajectories, env=env)
    elapsed = (time.process_time_ns() - started) / 1000.0
    if cpu_samples is not None:
        cpu_samples.append(elapsed)
    out = dict(stats)
    out["uses"] = agent.skill_uses
    out["skill_plan_decisions"] = agent.skill_plan_decisions
    out["fallback_decisions"] = agent.fallback_decisions
    out["used_nodes_total"] = agent.used_nodes_total
    out["max_tick_nodes"] = agent.max_tick_nodes
    out["skill_invalidations"] = agent.skill_invalidations
    out["skill_relearned"] = agent.skill_relearned
    out["cpu_us"] = elapsed
    return out


def _i1d_world(split: str, index: int, seeds, variants, suite="i1d"):
    i1e = suite == "i1e"
    env = world(split, index)
    stream = knowledge_stream(split, index, KNOWLEDGE)
    heldout = heldout_pairs(split, index, HELDOUT)
    pool = a_tasks(split, index, A_TASKS + A_ASSESS, env.rules)
    life_tasks, assess_tasks = pool[:A_TASKS], pool[A_TASKS:A_TASKS + A_ASSESS]
    reverse = _reverse(env.rules)
    base_voi, stride = e5a_voi.E5aVoi("standard"), B_EPISODES + B_ASSESS
    life_b = EpisodeSlice(base_voi, index * stride)
    assess_b = EpisodeSlice(base_voi, index * stride + B_EPISODES)
    pool_items = sorted(practice_items(split, index))
    probes = heldout_pairs(split, index, CHANGE_PROBES)
    changed_probes = [pair for pair in probes
                      if env.rules.apply(*pair) != env.changed.apply(*pair)]
    detour_env = new_problem_world(split, index)
    detour_tasks = new_problem_tasks(split, index, NEW_TASKS)
    detour_reverse = _reverse(detour_env)
    rows = []
    ordered_variants = (tuple(v for v in I1E_VARIANTS if v in variants)
                        if i1e else tuple(variants))
    if i1e and "minimal_extra" in variants and "with_skills" not in variants:
        raise ValueError("minimal_extra requires with_skills in the same evaluation")
    for seed in seeds:
        variant_stream_cache = {}
        compared_streams = {}
        stage6_streams = {}
        for name in ordered_variants:
            resident = (_i1e_resident(name, env, seed) if i1e
                        else _i1d_resident(name, env, seed))
            components = resident.components
            composite = (getattr(resident, "composite", False) if i1e
                         else name in ("integrated",) + I1D_ABLATIONS)
            use_sf = getattr(resident, "use_sf", False)
            use_skills = getattr(resident, "use_skills", False)
            fresh_transition = (None if not i1e else
                                (lambda w_env, n=name, s=seed:
                                 _i1e_fresh_transition(n, w_env, s)))
            fresh_pair = (None if not i1e else
                          (lambda w_env, n=name, s=seed:
                           _i1e_fresh_pair(n, w_env, s)))
            samples = []
            start_item = pool_items[seed % len(pool_items)]
            s1 = _stage1(resident, env, stream, heldout, learn=True,
                         start_item=start_item, source="delivered", cpu_samples=samples)
            sf = {}
            sf["initial"] = _sf_stage(resident, env.rules, split, index, seed, samples,
                                      budgeted=i1e)
            sf["initial_reuse"] = _sf_stage(resident, env.rules, split, index, seed,
                                            samples, budgeted=i1e)
            trajectories = resident.skill_trajectories if use_skills else None
            s2_diag = []
            s2 = _stage2(resident, env, life_tasks, reverse, source="own",
                         cpu_samples=samples, diagnosis=s2_diag, trajectories=trajectories)
            s2["assess_tasks"] = len(assess_tasks)
            s2["assess_after"] = _checkpoint(resident.transition, env, assess_tasks, reverse)
            s2["assess_after_hits"] = int(round(s2["assess_after"] * len(assess_tasks)))
            fresh_assess = (fresh_transition(env) if i1e
                            else _transition_agent(_fresh_name(name), env, seed,
                                                   components))
            s2["assess_fresh"] = _checkpoint(fresh_assess, env, assess_tasks, reverse)
            s2["assess_fresh_hits"] = int(round(s2["assess_fresh"] * len(assess_tasks)))
            skills_log = []
            if composite:
                if not i1e or use_skills:
                    skills_log.append(_learn_skills_stage(resident, samples))
            s3 = _stage3(resident, life_b, assess_b, split, B_EPISODES, B_ASSESS,
                         cpu_samples=samples)
            s4 = _stage4_r2(resident, env, split, index, seed, cpu_samples=samples,
                            diagnose=True, fresh_builder=(fresh_pair if i1e else None))
            s4_cpu = s4["policies"]["resident_discover"]["cpu_us"]
            s5_diag = []
            post_tasks = None
            extra_control = {}
            saved_skills = None
            disabled_skills = False
            if i1e and composite and use_skills:
                saved_skills = tuple(getattr(resident.transition, "skills", ()))
                resident.transition.skills = ()
                disabled_skills = True
            if i1e and composite and use_skills:
                def post_tasks(agent, changed, tasks, _log=skills_log,
                               _control=extra_control, _saved=saved_skills):
                    if _saved is not None:
                        resident.transition.skills = _saved
                    matched = copy.deepcopy(resident)
                    if hasattr(matched.transition, "skills"):
                        matched.transition.skills = ()
                    matched.use_skills = False
                    extra = []
                    skill_stats = _learn_skills_stage(
                        resident, samples, env=changed,
                        start=(tasks[0].start if tasks else None),
                        observations=extra)
                    _log.append(skill_stats)
                    _control["verification_stream"] = list(extra)
                    matched_before = _counts(matched.transition)
                    matched_started = time.process_time_ns()
                    matched_received = []
                    for item, op, result in extra:
                        if hasattr(matched.transition, "stats"):
                            matched.transition.stats["lived"] += 1
                        _observe_source(matched.transition, item, op, result, "own")
                        matched_received.append((item, op, result))
                    matched_cpu_us = (time.process_time_ns()
                                      - matched_started) / 1000.0
                    matched_after = _counts(matched.transition)
                    matched_delta = {key: matched_after[key] - matched_before[key]
                                     for key in STAT_KEYS}
                    _control["matched"] = matched
                    return {"observations": extra, "matched": matched,
                            "matched_received": matched_received,
                            "matched_delta": matched_delta,
                            "verification_cpu_us": float(skill_stats.get("cpu_us", 0.0)),
                            "matched_cpu_us": matched_cpu_us,
                            "stream_hash_match": (
                                _observation_hash(extra)
                                == _observation_hash(matched_received))}
            elif i1e and name == "minimal_extra":
                def post_tasks(agent, changed, tasks):
                    cached = variant_stream_cache.get("with_skills")
                    if cached is None:
                        raise RuntimeError("minimal_extra requires with_skills")
                    stream = list(cached["verification_stream"])
                    received = []
                    started = time.process_time_ns()
                    for item, op, result in stream:
                        if hasattr(agent, "stats"):
                            agent.stats["lived"] += 1
                        _observe_source(agent, item, op, result, "own")
                        received.append((item, op, result))
                    cpu_us = (time.process_time_ns() - started) / 1000.0
                    if cpu_us:
                        samples.append(cpu_us)
                    if _observation_hash(stream) != _observation_hash(received):
                        raise RuntimeError("minimal_extra verification stream mismatch")
                    return {"observations": stream, "received": received,
                            "verification_cpu_us": cpu_us,
                            "stream_hash_match": True}
            try:
                s5 = _stage5(resident, env, split, index, seed, probes,
                             cpu_samples=samples, diagnosis=s5_diag,
                             trajectories=trajectories,
                             fresh_builder=(fresh_transition if i1e else None),
                             post_tasks=post_tasks)
            finally:
                if disabled_skills:
                    resident.transition.skills = saved_skills
            fresh_verification_cpu = s5.get("fresh_verification_cpu_us", 0.0)
            control_verification_cpu = (
                (s5.get("matched_extra_control") or {}).get("verification_cpu_us", 0.0))
            for extra_cpu in (fresh_verification_cpu, control_verification_cpu):
                if extra_cpu:
                    samples.append(extra_cpu)
            if i1e and name == "with_skills":
                variant_stream_cache["with_skills"] = {
                    "verification_stream": list(
                        extra_control.get("verification_stream", [])),
                    "task_stream_hash": s5["task_stream_hash"],
                    "verification_stream_hash": s5["verification_stream_hash"],
                    "full_stream_hash": s5["full_stream_hash"]}
            if i1e and name in ("minimal", "with_sf", "with_skills", "minimal_extra"):
                compared = {
                    "task_hash": s5["task_stream_hash"],
                    "verification_hash": s5["verification_stream_hash"],
                    "full_hash": s5["full_stream_hash"],
                    "actions_before": s5["actions_before_verification"],
                    "ticks_before": s5["ticks_before_verification"],
                    "experiences_before": s5["experiences_before_verification"],
                    "actions_after": s5["actions"],
                    "ticks_after": s5["ticks"],
                    "experiences_after": s5["experiences"]}
                if name == "minimal":
                    compared_streams["minimal"] = compared
                else:
                    base = compared_streams.get("minimal")
                    if base is not None and (
                            compared["task_hash"] != base["task_hash"]
                            or compared["actions_before"] != base["actions_before"]
                            or compared["ticks_before"] != base["ticks_before"]
                            or compared["experiences_before"] != base["experiences_before"]):
                        raise RuntimeError(
                            "compared variant stage5 pre-verification stream/budget differs")
                    if name in ("with_skills", "minimal_extra"):
                        if name == "with_skills":
                            compared_streams["with_skills"] = compared
                        else:
                            other = compared_streams.get("with_skills")
                            if other is not None and (
                                    compared["verification_hash"]
                                    != other["verification_hash"]
                                    or compared["full_hash"] != other["full_hash"]
                                    or compared["actions_after"] != other["actions_after"]
                                    or compared["ticks_after"] != other["ticks_after"]
                                    or compared["experiences_after"]
                                    != other["experiences_after"]):
                                raise RuntimeError(
                                    "minimal_extra stream/budget differs from with_skills")
            if composite and not i1e:
                skills_log.append(_learn_skills_stage(
                    resident, samples, env=(env.changed if use_skills else None),
                    start=(target_tasks(split, index, CHANGED, DEPTH,
                                        CHANGE_TASKS)[0].start if use_skills else None)))
            sf["changed"] = _sf_stage(resident, env.changed, split, index, seed, samples,
                                      budgeted=i1e)
            if i1e:
                acquisition = ("gap_voi" if name in ("minimal", "with_sf", "with_skills",
                                                      "minimal_extra")
                               else "self")
            else:
                acquisition = ("gap_voi" if name in ("integrated", "no_sf", "no_skills")
                               else "self")
            s6 = _stage6(resident, env, split, index, seed, probes, changed_probes,
                         cpu_samples=samples, acquisition=acquisition, diagnose=True,
                         fresh_builder=(fresh_transition if i1e else None),
                         extra_control=(extra_control.get("matched") if i1e else None))
            if i1e and name in ("minimal", "with_sf", "with_skills", "minimal_extra"):
                stream_group = ("with_verification" if name in ("with_skills", "minimal_extra")
                                else "without_verification")
                earlier = stage6_streams.get(stream_group)
                if earlier is not None and earlier != s6["observation_hash_experienced"]:
                    raise RuntimeError("compared variant stage6 observation stream differs")
                stage6_streams[stream_group] = s6["observation_hash_experienced"]
            sf["detour"] = _sf_stage(resident, detour_env, split, index, seed, samples,
                                     budgeted=i1e)
            continuity = _continuity(resident, env, probes, detour_tasks,
                                     detour_reverse, detour_env)
            cpu = _cpu_distribution(samples)
            sf_cpu = sum(stage["cpu_us"] for stage in sf.values() if stage is not None)
            memory = _memory_i1c(resident)
            sf_obj = getattr(resident, "sf", None)
            memory["sf"] = ({"builds": sf_obj.builds, "reuses": sf_obj.reuses,
                             "switches": sf_obj.switches, "prunes": sf_obj.prunes,
                             "cached": len(sf_obj._cache)}
                            if ((composite or i1e) and sf_obj is not None) else None)
            skills_obj = getattr(resident.transition, "skills", None)
            memory["skills"] = ({"library": len(skills_obj),
                                 "uses": resident.transition.skill_uses}
                                if (composite and skills_obj is not None) else None)
            if i1e:
                extra = _i1e_options(resident)
            else:
                extra = []
                if composite:
                    if use_sf:
                        extra.append("sf_known_features")
                    if use_skills:
                        extra.append("selective_skills")
                    if name != "no_gap_voi":
                        extra.append("gap_voi")
            skills_row = None
            if composite and skills_obj is not None:
                skills_row = {
                    "log": skills_log, "library": len(skills_obj),
                    "uses": resident.transition.skill_uses,
                    "used_nodes_total": resident.transition.used_nodes_total,
                    "max_tick_nodes": resident.transition.max_tick_nodes,
                    "skill_plan_decisions": resident.transition.skill_plan_decisions,
                    "fallback_decisions": resident.transition.fallback_decisions,
                    "skill_invalidations": resident.transition.skill_invalidations,
                    "skill_relearned": resident.transition.skill_relearned}
            agents = I1E_AGENTS if i1e else ("integrated", "current") + I1D_ABLATIONS
            row = {
                "variant": name, "world": index, "seed": seed,
                "diagnostic": name == "diagnostic_model",
                "privileged": name in ("ceiling", "diagnostic_model"),
                "agent": name in agents,
                "components": sorted(components) + extra,
                "stages_run": list(resident.stages),
                "stage1": s1, "stage2": s2, "stage3": s3, "stage4_r2": s4,
                "stage5": s5, "stage6": s6, "sf": sf,
                "skills": skills_row,
                "memory": memory,
                "verification_cpu_us": s5.get("verification_cpu_us", 0.0),
                "verification_fresh_cpu_us": fresh_verification_cpu,
                "verification_control_cpu_us": control_verification_cpu,
                "verification_cpu_total": (s5.get("verification_cpu_us", 0.0)
                                           + fresh_verification_cpu
                                           + control_verification_cpu),
                "cpu_us": (s1["cpu_us"] + s2["cpu_us"] + s3["cpu_us"] + s4_cpu
                           + s5["cpu_us"] + s6["cpu_us"] + sf_cpu
                           + fresh_verification_cpu + control_verification_cpu),
                "cpu_samples": cpu["n"], "cpu_us_mean": cpu["mean"],
                "cpu_us_p95": cpu["p95"], "cpu_us_p99": cpu["p99"],
                "cpu_us_max": cpu["max"],
                "state_bytes": continuity["state_bytes"],
                "continuity": continuity,
                "replays": s1["replays"] + s2["replays"] + s3["replays"]
                           + s4["policies"]["resident_discover"]["replays"]
                           + s5["replays"] + s6["replays"],
            }
            if i1e:
                fresh_probe = _i1e_resident(name, env, seed, fresh=True)
                row["architecture"] = _i1e_signature(resident)
                row["fresh_architecture"] = _i1e_signature(fresh_probe)
                row["options"] = extra
            rows.append(row)
    return rows


def _strip_attempts(value):
    if isinstance(value, dict):
        return {key: _strip_attempts(item) for key, item in value.items()
                if key not in ("attempts", "diagnosis")}
    return value


def evaluate_i1d(split: str, worlds: int = 5, seeds=(0, 1, 2), variants=I1D_VARIANTS,
                 workers: int = 1, commit: str = UNKNOWN, dirty: str = UNKNOWN,
                 image: str = UNKNOWN) -> dict:
    """Integrated resident (latent cause + per-cause SF + gap VOI + skills) and diagnosis."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, variants = tuple(seeds), tuple(variants)
    if (worlds < 1 or workers < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)
            or not variants or any(name not in I1D_VARIANTS for name in variants)):
        raise ValueError("worlds/workers positive, seeds integers and variants known")
    started_cpu = time.process_time()
    if workers > 1 and worlds > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers, worlds)) as pool:
            futures = [pool.submit(_i1d_world, split, index, seeds, variants)
                       for index in range(worlds)]
            rows = [row for future in futures for row in future.result()]
    else:
        rows = [row for index in range(worlds)
                for row in _i1d_world(split, index, seeds, variants)]
    summary = []
    for name in variants:
        for seed in seeds:
            group = [row for row in rows
                     if row["variant"] == name and row["seed"] == seed]
            entry = {"variant": name, "seed": seed, "runs": len(group),
                     "diagnostic": name == "diagnostic_model",
                     "privileged": name in ("ceiling", "diagnostic_model"),
                     "agent": name in ("integrated", "current"),
                     "components": group[0]["components"]}
            for stage in ("stage1", "stage2", "stage3", "stage5", "stage6"):
                entry[stage] = _tree_median([row[stage] for row in group])
            policies = {}
            for policy in group[0]["stage4_r2"]["policies"]:
                policies[policy] = _tree_median([
                    _strip_attempts(row["stage4_r2"]["policies"][policy])
                    for row in group])
            entry["stage4_r2"] = {"tasks": group[0]["stage4_r2"]["tasks"],
                                  "policies": policies}
            entry["sf"] = _tree_median([row["sf"] for row in group
                                        if row["sf"]])
            entry["skills"] = _tree_median([row["skills"] for row in group
                                            if row["skills"]])
            for key in ("cpu_us", "cpu_samples", "cpu_us_mean", "cpu_us_p95",
                        "cpu_us_p99", "cpu_us_max", "state_bytes", "replays"):
                entry[key] = _median(row[key] for row in group)
            entry["continuity_ok"] = all(row["continuity"]["ok"] for row in group)
            entry["memory"] = {
                "transition": {key: _median(row["memory"]["transition"][key]
                                            for row in group)
                               for key in sorted(group[0]["memory"]["transition"])},
                "voi": {key: _median(row["memory"]["voi"][key] for row in group)
                        for key in sorted(group[0]["memory"]["voi"])},
            }
            summary.append(entry)
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "variants": list(variants),
        "diagnostic": ["diagnostic_model"], "privileged": ["ceiling", "diagnostic_model"],
        "agents": ["integrated", "current"],
        "workers": workers,
        "stages": ["stage1", "stage2", "stage3", "stage4_r2", "stage5", "stage6",
                   "sf", "skills"],
        "settings": {"knowledge": KNOWLEDGE, "heldout": HELDOUT,
                     "a_tasks": A_TASKS, "a_assess": A_ASSESS, "depth": DEPTH,
                     "b_episodes": B_EPISODES, "b_assess": B_ASSESS,
                     "voi_block": VOI_BLOCK, "task_actions": skill_i0.TASK_ACTIONS,
                     "task_ticks": skill_i0.TASK_TICKS, "c_tasks": C_TASKS,
                     "change_probes": CHANGE_PROBES, "change_tasks": CHANGE_TASKS,
                     "change_target": CHANGE_TARGET, "new_learn": NEW_LEARN,
                     "new_tasks": NEW_TASKS, "new_chunks": list(NEW_CHUNKS),
                     "new_target": NEW_TARGET,
                     "sf_max_level": __import__("lab.skill_sf", fromlist=["PILOT_MAX_LEVEL"]).PILOT_MAX_LEVEL},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started_cpu, "peak_rss_kib": _peak_rss_kib(),
        "rows": rows, "summary": summary,
    }


def evaluate_i1e(split: str, worlds: int = 5, seeds=(0, 1, 2), variants=I1E_VARIANTS,
                 workers: int = 1, commit: str = UNKNOWN, dirty: str = UNKNOWN,
                 image: str = UNKNOWN) -> dict:
    """I1e: same-architecture fresh vs experienced, budgeted SF, reachable skills, ablations."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, variants = tuple(seeds), tuple(variants)
    if (worlds < 1 or workers < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)
            or not variants or any(name not in I1E_VARIANTS for name in variants)):
        raise ValueError("worlds/workers positive, seeds integers and variants known")
    started_cpu = time.process_time()
    if workers > 1 and worlds > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers, worlds)) as pool:
            futures = [pool.submit(_i1d_world, split, index, seeds, variants, "i1e")
                       for index in range(worlds)]
            rows = [row for future in futures for row in future.result()]
    else:
        rows = [row for index in range(worlds)
                for row in _i1d_world(split, index, seeds, variants, "i1e")]
    summary = []
    for name in variants:
        for seed in seeds:
            group = [row for row in rows
                     if row["variant"] == name and row["seed"] == seed]
            entry = {"variant": name, "seed": seed, "runs": len(group),
                     "diagnostic": name == "diagnostic_model",
                     "privileged": name in ("ceiling", "diagnostic_model"),
                     "agent": name in I1E_AGENTS,
                     "components": group[0]["components"],
                     "options": group[0]["options"],
                     "architecture": group[0]["architecture"],
                     "fresh_architecture": group[0]["fresh_architecture"]}
            for stage in ("stage1", "stage2", "stage3", "stage5", "stage6"):
                entry[stage] = _tree_median([row[stage] for row in group])
            policies = {}
            for policy in group[0]["stage4_r2"]["policies"]:
                policies[policy] = _tree_median([
                    _strip_attempts(row["stage4_r2"]["policies"][policy])
                    for row in group])
            entry["stage4_r2"] = {"tasks": group[0]["stage4_r2"]["tasks"],
                                  "policies": policies}
            entry["sf"] = _tree_median([row["sf"] for row in group if row["sf"]])
            entry["skills"] = _tree_median([row["skills"] for row in group
                                            if row["skills"]])
            for key in ("cpu_us", "cpu_samples", "cpu_us_mean", "cpu_us_p95",
                        "cpu_us_p99", "cpu_us_max", "state_bytes", "replays"):
                entry[key] = _median(row[key] for row in group)
            entry["continuity_ok"] = all(row["continuity"]["ok"] for row in group)
            entry["memory"] = {
                "transition": {key: _median(row["memory"]["transition"][key]
                                            for row in group)
                               for key in sorted(group[0]["memory"]["transition"])},
                "voi": {key: _median(row["memory"]["voi"][key] for row in group)
                        for key in sorted(group[0]["memory"]["voi"])},
            }
            summary.append(entry)
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "variants": list(variants), "agents": list(I1E_AGENTS),
        "diagnostic": ["diagnostic_model"], "privileged": ["ceiling", "diagnostic_model"],
        "workers": workers,
        "stages": ["stage1", "stage2", "stage3", "stage4_r2", "stage5", "stage6",
                   "sf", "skills"],
        "settings": {"knowledge": KNOWLEDGE, "heldout": HELDOUT,
                     "a_tasks": A_TASKS, "a_assess": A_ASSESS, "depth": DEPTH,
                     "b_episodes": B_EPISODES, "b_assess": B_ASSESS,
                     "voi_block": VOI_BLOCK, "task_actions": skill_i0.TASK_ACTIONS,
                     "task_ticks": skill_i0.TASK_TICKS, "c_tasks": C_TASKS,
                     "change_probes": CHANGE_PROBES, "change_tasks": CHANGE_TASKS,
                     "change_target": CHANGE_TARGET, "new_learn": NEW_LEARN,
                     "new_tasks": NEW_TASKS, "new_chunks": list(NEW_CHUNKS),
                     "new_target": NEW_TARGET,
                     "transition_budget": skill_i0.BUDGET,
                     "sf_tick_budget": skill_i0.BUDGET,
                     "sf_max_level": __import__("lab.skill_sf", fromlist=["PILOT_MAX_LEVEL"]).PILOT_MAX_LEVEL},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started_cpu, "peak_rss_kib": _peak_rss_kib(),
        "rows": rows, "summary": summary,
    }


def _cause_counts(attempts):
    counts = {cause: 0 for cause in DIAGNOSTIC_CAUSES}
    for attempt in attempts:
        cause = attempt.get("cause")
        if cause in counts:
            counts[cause] += 1
    return counts


def _cause_text(attempts):
    counts = _cause_counts(attempts)
    return ",".join(f"{name}:{counts[name]}" for name in DIAGNOSTIC_CAUSES
                    if counts[name]) or "-"


def render_report_i1d(report: dict) -> str:
    lines = [f"split={report['split']} worlds={report['worlds']} "
             f"seeds={report['seeds']} variants={report['variants']}"]
    def md(cells):
        return "| " + " | ".join(str(cell) for cell in cells) + " |"
    cols = ["variant", "seed", "k_acc", "A_after", "B_succ", "int_res", "int_disc",
            "int_fresh", "int_diag", "int_ceil", "ch_unch", "ch_chg", "ch_rec",
            "det_after", "det_fresh", "det_after_rec", "sf_init", "sf_chg", "sf_det",
            "sk_lib", "sk_uses", "cpu_us", "state_bytes", "cont"]
    lines += ["", md(cols), md(["---"] * len(cols))]
    for row in report["summary"]:
        k, a, b = row["stage1"], row["stage2"], row["stage3"]
        s4 = row["stage4_r2"]["policies"]
        s5, s6 = row["stage5"], row["stage6"]
        sf = row.get("sf") or {}
        sk = row.get("skills") or {}
        sf_i = sf.get("initial") or {}
        sf_c = sf.get("changed") or {}
        sf_d = sf.get("detour") or {}
        cont = "yes" if row["continuity_ok"] else "NO"
        lines.append(md([
            row["variant"], row["seed"], _f(k["knowledge_accuracy"]),
            _f(a["assess_after"]), _f(b["success"]),
            _f(s4["resident_delivered"]["success"]),
            _f(s4["resident_discover"]["success"]),
            _f(s4["fresh_learning_discover"]["success"]),
            _f(s4["diagnostic_correct_model"]["success"]),
            _f(s4["ceiling"]["success"]),
            _f(s5["unchanged_accuracy"]), _f(s5["changed_accuracy"]),
            _int_or_na(s5["recovery_experiences"]), _f(s6["after_solved_rate"]),
            _f(s6["fresh_solved_rate"]),
            _int_or_na(s6["after_recovery_experiences"]),
            _f(sf_i.get("score")), _f(sf_c.get("score")), _f(sf_d.get("score")),
            _int_or_na(sk.get("library", 0)), _int_or_na(sk.get("uses", 0)),
            f"{row['cpu_us']:.1f}", f"{row['state_bytes']:.0f}", cont]))
    lines += ["", "Correct composition hypothesis -> plan -> execution -> result "
              "(interaction C attempts over worlds).",
              md(["variant", "seed", "policy", "final_best", "final_hyp_correct",
                  "attempts", "hyp_true", "plan_ok", "exec_ok", "success",
                  "failure_causes"]),
              md(["---"] * 11)]
    want = ("resident_discover", "fresh_learning_discover", "diagnostic_correct_model")
    for variant in report["variants"]:
        for seed in report["seeds"]:
            group = [row for row in report["rows"]
                     if row["variant"] == variant and row["seed"] == seed]
            for policy in want:
                cells = [row["stage4_r2"]["policies"][policy] for row in group]
                attempts = [attempt for cell in cells for attempt in cell.get("attempts", [])]
                best = _mode(cell.get("mapping", {}).get("best") for cell in cells)
                lines.append(md([
                    variant, seed, policy, best, "yes" if best == "xor_flip" else "no",
                    len(attempts),
                    sum(bool(attempt.get("hypothesis_correct")) for attempt in attempts),
                    sum(attempt["plan_reached"] for attempt in attempts),
                    sum(attempt["target_reached"] for attempt in attempts),
                    sum(attempt["success"] for attempt in attempts),
                    _cause_text([attempt for attempt in attempts
                                 if not attempt["success"]])]))
    lines += ["", "Failure causes per attempt by stage (diagnostic labels, counts over worlds).",
              md(["variant", "seed", "source", "attempts", "alt_known"]
                 + list(DIAGNOSTIC_CAUSES)),
              md(["---"] * (5 + len(DIAGNOSTIC_CAUSES)))]
    for variant in report["variants"]:
        for seed in report["seeds"]:
            group = [row for row in report["rows"]
                     if row["variant"] == variant and row["seed"] == seed]
            sources = {
                "stage2": [a for row in group for a in row["stage2"].get("attempts", [])],
                "stage5": [a for row in group for a in row["stage5"].get("attempts", [])],
                "stage6_after": [a for row in group
                                 for a in row["stage6"].get("diagnosis", {})
                                 .get("after", [])],
                "stage6_fresh": [a for row in group
                                 for a in row["stage6"].get("diagnosis", {})
                                 .get("fresh", [])],
            }
            for source, rows in sources.items():
                counts = _cause_counts(rows)
                alt_known = sum(
                    1 for attempt in rows
                    if not (attempt.get("knowledge") or {}).get("active_ok", True)
                    and (attempt.get("knowledge") or {}).get("alternative_path_known"))
                lines.append(md([variant, seed, source, len(rows), alt_known] + [
                    counts[cause] for cause in DIAGNOSTIC_CAUSES]))
    lines += ["", "Interaction C policies (medians over worlds).",
              md(["variant", "seed", "policy", "success", "h0", "h1", "f0", "f1",
                  "best_mapping", "diagnostic"]),
              md(["---"] * 10)]
    policies = ("resident_delivered", "resident_discover", "both_independent",
                "fresh_learning_delivered", "fresh_learning_discover",
                "diagnostic_correct_model", "ceiling")
    for variant in report["variants"]:
        for seed in report["seeds"]:
            group = [row for row in report["rows"]
                     if row["variant"] == variant and row["seed"] == seed]
            for policy in policies:
                cells = [row["stage4_r2"]["policies"][policy] for row in group
                         if policy in row["stage4_r2"]["policies"]]
                best = _mode(cell.get("mapping", {}).get("best")
                             for cell in cells if "mapping" in cell)
                best = best if any("mapping" in cell for cell in cells) else "-"
                lines.append(md([
                    variant, seed, policy,
                    _f(_median(cell["success"] for cell in cells)),
                    _f(_median(cell["hidden0_success"] for cell in cells)),
                    _f(_median(cell["hidden1_success"] for cell in cells)),
                    _f(_median(cell["flip0_success"] for cell in cells
                               if cell["flip0_success"] is not None)
                       if any(cell["flip0_success"] is not None for cell in cells)
                       else None),
                    _f(_median(cell["flip1_success"] for cell in cells
                               if cell["flip1_success"] is not None)
                       if any(cell["flip1_success"] is not None for cell in cells)
                       else None),
                    best, "yes" if cells and cells[0].get("diagnostic") else "no"]))
    lines += ["", "Shared-memory integration: per-cause SF tables, SF decisions and skills.",
              md(["variant", "seed", "sf_builds", "sf_reuses", "sf_switches",
                  "sf_prunes", "sf_cached", "sf_cells", "sf_i", "sf_c", "sf_d",
                  "sf_dec_i", "fb_dec_i", "sf_dec_c", "fb_dec_c", "sf_dec_d",
                  "fb_dec_d", "initial_reuse_ok", "skill_lib", "skill_ops",
                  "skill_uses", "skill_nodes", "max_tick", "skill_dec",
                  "i0_fallback", "skill_inv", "skill_rel"]),
              md(["---"] * 27)]
    for variant in report["variants"]:
        for seed in report["seeds"]:
            group = [row for row in report["rows"]
                     if row["variant"] == variant and row["seed"] == seed
                     and row["sf"]]
            if not group:
                continue
            def med_sf(path):
                values = []
                for row in group:
                    value = row["sf"]
                    for part in path.split("."):
                        value = value.get(part) if isinstance(value, dict) else None
                    if value is not None:
                        values.append(value)
                return _median(values) if values else None
            skill_rows = [row for row in group if row["skills"]]
            skill_lib = _median(row["skills"]["library"] for row in skill_rows) if skill_rows else 0
            skill_ops = _median(row["skills"]["log"][-1]["memory_ops"]
                                if row["skills"]["log"] else 0
                                for row in skill_rows) if skill_rows else 0
            reuse_ok = (
                "n/a" if not all(row["sf"]["initial"].get("builds", 0) for row in group)
                else "yes" if all(row["sf"]["initial_reuse"]["builds"]
                                  == row["sf"]["initial"]["builds"]
                                  and row["sf"]["initial_reuse"]["reuses"]
                                  > row["sf"]["initial"]["reuses"]
                                  and row["sf"]["initial_reuse"]["score"]
                                  == row["sf"]["initial"]["score"] for row in group)
                else "NO")
            lines.append(md([
                variant, seed, med_sf("detour.builds"), med_sf("detour.reuses"),
                med_sf("detour.switches"), med_sf("detour.prunes"),
                med_sf("detour.cached"), med_sf("detour.cells"),
                _f(med_sf("initial.score")), _f(med_sf("changed.score")),
                _f(med_sf("detour.score")),
                _int_or_na(med_sf("initial.sf_decisions")),
                _int_or_na(med_sf("initial.fallback_decisions")),
                _int_or_na(med_sf("changed.sf_decisions")),
                _int_or_na(med_sf("changed.fallback_decisions")),
                _int_or_na(med_sf("detour.sf_decisions")),
                _int_or_na(med_sf("detour.fallback_decisions")), reuse_ok,
                _int_or_na(skill_lib), _int_or_na(skill_ops),
                _int_or_na(_median(row["skills"]["uses"] for row in skill_rows)
                           if skill_rows else 0),
                _int_or_na(_median(row["skills"]["used_nodes_total"] for row in skill_rows)
                           if skill_rows else 0),
                _int_or_na(_median(row["skills"]["max_tick_nodes"] for row in skill_rows)
                           if skill_rows else 0),
                _int_or_na(_median(row["skills"]["skill_plan_decisions"]
                                   for row in skill_rows) if skill_rows else 0),
                _int_or_na(_median(row["skills"]["fallback_decisions"]
                                   for row in skill_rows) if skill_rows else 0),
                _int_or_na(_median(row["skills"]["skill_invalidations"]
                                   for row in skill_rows) if skill_rows else 0),
                _int_or_na(_median(row["skills"]["skill_relearned"]
                                   for row in skill_rows) if skill_rows else 0)]))
    lines += ["", "Per-world ranges (min..max over worlds; no statistical interval is claimed).",
              md(["variant", "seed", "ch_chg", "det_after", "det_fresh",
                  "det_after_rec", "sf_chg", "sf_det"]),
              md(["---"] * 8)]
    for variant in report["variants"]:
        for seed in report["seeds"]:
            group = [row for row in report["rows"]
                     if row["variant"] == variant and row["seed"] == seed]
            lines.append(md([
                variant, seed,
                _span([row["stage5"]["changed_accuracy"] for row in group], 3),
                _span([row["stage6"]["after_solved_rate"] for row in group], 3),
                _span([row["stage6"]["fresh_solved_rate"] for row in group], 3),
                _span([row["stage6"]["after_recovery_experiences"] for row in group]),
                _span([row["sf"]["changed"]["score"] for row in group
                       if row["sf"].get("changed")], 3),
                _span([row["sf"]["detour"]["score"] for row in group
                       if row["sf"].get("detour")], 3)]))
    lines += ["", "Cost, state and memory (medians over worlds; shared host, not citable).",
              md(["variant", "seed", "cpu_us_total", "cpu_mean", "cpu_p95",
                  "cpu_p99", "cpu_max", "cpu_n", "state_bytes", "cont", "replays",
                  "contexts", "obs", "latent_causes", "voi_counts", "voi_mem"]),
              md(["---"] * 16)]
    for row in report["summary"]:
        mem = row["memory"]
        t, v = mem["transition"], mem["voi"]
        raw = [item for item in report["rows"]
               if item["variant"] == row["variant"] and item["seed"] == row["seed"]]
        causes = _median(item["memory"].get("latent", {}).get("causes", 0)
                         for item in raw)
        lines.append(md([
            row["variant"], row["seed"], f"{row['cpu_us']:.1f}",
            f"{row['cpu_us_mean']:.2f}", f"{row['cpu_us_p95']:.2f}",
            f"{row['cpu_us_p99']:.2f}", f"{row['cpu_us_max']:.2f}",
            f"{row['cpu_samples']:.0f}", f"{row['state_bytes']:.0f}",
            "yes" if row["continuity_ok"] else "NO", f"{row['replays']:.0f}",
            f"{t['contexts']:.1f}", f"{t['observations']:.1f}",
            f"{causes:.1f}", f"{v['counts']:.0f}", f"{v['memory_size']:.1f}"]))
    return "\n".join(lines)


def render_report_i1e(report: dict) -> str:
    """Deterministic tables for the I1e fresh-vs-experienced, budgeted-SF and diagnosis run."""
    def md(cells):
        return "| " + " | ".join(str(cell) for cell in cells) + " |"
    lines = [f"split={report['split']} worlds={report['worlds']} "
             f"seeds={report['seeds']} variants={report['variants']}"]
    lines += ["", "Effectiveness and fresh vs experienced (medians over worlds).",
              md(["variant", "seed", "k_acc", "A_after", "B_succ", "int_exp",
                  "int_fresh", "int_diag", "int_ceil", "ch_unch", "ch_chg", "ch_rec",
                  "det_after", "det_fresh", "det_after_rec", "sf_ready", "sf_dec_i",
                  "fb_dec_i", "sk_lib", "sk_uses", "sk_ver_exp", "cpu_us", "state_bytes",
                  "cont"]),
              md(["---"] * 24)]
    for row in report["summary"]:
        k, a, b = row["stage1"], row["stage2"], row["stage3"]
        pol = row["stage4_r2"]["policies"]
        int_exp = pol.get("resident_learning_discover", pol.get("resident_discover", {}))
        s5, s6 = row["stage5"], row["stage6"]
        sf_i = (row["sf"].get("initial") or {})
        sk = row.get("skills") or {}
        lines.append(md([
            row["variant"], row["seed"], _f(k["knowledge_accuracy"]),
            _f(a["assess_after"]), _f(b["success"]), _f(int_exp.get("success")),
            _f(pol.get("fresh_learning_discover", {}).get("success")),
            _f(pol.get("diagnostic_correct_model", {}).get("success")),
            _f(pol.get("ceiling", {}).get("success")),
            _f(s5["unchanged_accuracy"]), _f(s5["changed_accuracy"]),
            _int_or_na(s5["recovery_experiences"]), _f(s6["after_solved_rate"]),
            _f(s6["fresh_solved_rate"]),
            _int_or_na(s6["after_recovery_experiences"]),
            "yes" if sf_i.get("policy_ready") else "no",
            _int_or_na(sf_i.get("sf_decisions")),
            _int_or_na(sf_i.get("fallback_decisions")),
            _int_or_na(sk.get("library")), _int_or_na(sk.get("uses")),
            _int_or_na(s5.get("verification_experiences")),
            f"{row['cpu_us']:.1f}", f"{row['state_bytes']:.0f}",
            "yes" if row["continuity_ok"] else "NO"]))
    lines += ["", "Correct composition hypothesis -> knowledge -> plan -> feedback -> result "
              "(interaction C attempts over worlds).",
              md(["variant", "seed", "policy", "final_best", "hyp_correct", "attempts",
                  "knowledge_ok", "plan_ok", "feedback_obs", "hyp_true", "success",
                  "failure_causes"]),
              md(["---"] * 12)]
    want = ("resident_discover", "resident_learning_discover", "fresh_learning_discover",
            "diagnostic_correct_model", "ceiling")
    for variant in report["variants"]:
        for seed in report["seeds"]:
            group = [row for row in report["rows"]
                     if row["variant"] == variant and row["seed"] == seed]
            for policy in want:
                if policy not in group[0]["stage4_r2"]["policies"]:
                    continue
                cells = [row["stage4_r2"]["policies"][policy] for row in group]
                attempts = [attempt for cell in cells
                            for attempt in cell.get("attempts", [])]
                best = _mode(cell.get("mapping", {}).get("best") for cell in cells)
                lines.append(md([
                    variant, seed, policy, best, "yes" if best == "xor_flip" else "no",
                    len(attempts),
                    sum(bool(a.get("knowledge_ok")) for a in attempts),
                    sum(bool(a.get("plan_reached")) for a in attempts),
                    sum(bool(a.get("feedback_observed")) for a in attempts),
                    sum(bool(a.get("hypothesis_correct")) for a in attempts),
                    sum(a.get("success", 0) for a in attempts),
                    _cause_text([a for a in attempts if not a.get("success")])]))
    lines += ["", "Per-world ranges (min..max over worlds; no statistical interval claimed; "
              "differences < 0.2 are inconclusive).",
              md(["variant", "seed", "int_exp", "int_fresh", "int_diag", "ch_chg",
                  "det_after", "det_fresh", "det_after_rec", "sk_ver_exp"]),
              md(["---"] * 10)]
    for variant in report["variants"]:
        for seed in report["seeds"]:
            group = [row for row in report["rows"]
                     if row["variant"] == variant and row["seed"] == seed]
            def policy_succ(key):
                vals = []
                for row in group:
                    pol = row["stage4_r2"]["policies"]
                    cell = pol.get(key, pol.get("resident_discover", {}))
                    if cell.get("success") is not None:
                        vals.append(cell["success"])
                return vals
            lines.append(md([
                variant, seed, _span(policy_succ("resident_learning_discover"), 3),
                _span(policy_succ("fresh_learning_discover"), 3),
                _span(policy_succ("diagnostic_correct_model"), 3),
                _span([row["stage5"]["changed_accuracy"] for row in group], 3),
                _span([row["stage6"]["after_solved_rate"] for row in group], 3),
                _span([row["stage6"]["fresh_solved_rate"] for row in group], 3),
                _span([row["stage6"]["after_recovery_experiences"] for row in group]),
                _span([row["stage5"].get("verification_experiences", 0) for row in group])]))
    lines += ["", "Verification before/after checkpoint accounting (medians over worlds; "
              "matched streams hash-checked per world; checkpoints measured at the same "
              "stage-5 positions for experienced and fresh).",
              md(["variant", "seed", "chg_before", "chg_after", "fresh5_before",
                  "fresh5_after", "exp_before", "exp_after", "act_before", "act_after",
                  "tick_before", "tick_after", "obs_before", "obs_after", "upd_before",
                  "upd_after", "ver_exp", "ver_act", "ver_tick",
                  "rec_before", "rec_after", "hash5_match", "hash6_match",
                  "matched_stream5", "matched_stream6"]),
              md(["---"] * 25)]
    for row in report["summary"]:
        variant, seed = row["variant"], row["seed"]
        group = [item for item in report["rows"]
                 if item["variant"] == variant and item["seed"] == seed]
        s5 = row["stage5"]
        matched_rows = [item for item in group
                        if item["stage5"].get("matched_extra_control")]
        matched_stream5 = (
            "n/a" if not matched_rows else
            "yes" if all(item["stage5"]["matched_extra_control"]
                         .get("observation_hash_match") for item in matched_rows)
            else "NO")
        matched_stream6 = (
            "n/a" if not any(item["stage6"].get("matched_control") for item in group)
            else "yes" if all(item["stage6"].get("matched_control", {})
                              .get("observation_hash_match")
                              for item in group if item["stage6"].get("matched_control"))
            else "NO")
        lines.append(md([
            variant, seed,
            _f(s5.get("changed_accuracy_before_verification")),
            _f(s5.get("changed_accuracy_after_verification")),
            _f(s5.get("fresh_changed_accuracy_before_verification")),
            _f(s5.get("fresh_changed_accuracy_after_verification")),
            _int_or_na(s5.get("experiences_before_verification")),
            _int_or_na(s5.get("experiences")),
            _int_or_na(s5.get("actions_before_verification")),
            _int_or_na(s5.get("actions")),
            _int_or_na(s5.get("ticks_before_verification")),
            _int_or_na(s5.get("ticks")),
            _int_or_na(s5.get("observations_before_verification")),
            _int_or_na(s5.get("observations_after_verification")),
            _int_or_na(s5.get("updates_before_verification")),
            _int_or_na(s5.get("updates_after_verification")),
            _int_or_na(s5.get("verification_experiences")),
            _int_or_na(s5.get("verification_actions")),
            _int_or_na(s5.get("verification_ticks")),
            _int_or_na(s5.get("recovery_experiences_before_verification")),
            _int_or_na(s5.get("recovery_experiences")),
            "yes" if all(item["stage5"].get("observation_hash_match")
                         for item in group) else "NO",
            "yes" if all(item["stage6"].get("observation_hash_match")
                         for item in group) else "NO",
            matched_stream5, matched_stream6]))
    lines += ["", "Verification counters and CPU costs (medians over worlds; all "
              "verification actions/ticks/observations/updates included).",
              md(["variant", "seed", "ver_obs", "ver_upd", "ver_act", "ver_tick",
                  "ver_exp", "ver_cpu_us", "fresh_ver_cpu_us", "control_ver_cpu_us",
                  "cpu_before_ver", "cpu_total"]),
              md(["---"] * 12)]
    for row in report["summary"]:
        s5 = row["stage5"]
        mc5 = s5.get("matched_extra_control") or {}
        lines.append(md([
            row["variant"], row["seed"],
            _int_or_na(s5.get("verification_observations")),
            _int_or_na(s5.get("verification_updates")),
            _int_or_na(s5.get("verification_actions")),
            _int_or_na(s5.get("verification_ticks")),
            _int_or_na(s5.get("verification_experiences")),
            _f(s5.get("verification_cpu_us")),
            _f(s5.get("fresh_verification_cpu_us")),
            _f(mc5.get("verification_cpu_us", 0.0) if mc5 else 0.0),
            _f(s5.get("cpu_us_before_verification")),
            _f(s5.get("cpu_us"))]))
    lines += ["", "Matched extra-experience control without skills (medians over worlds; "
              "minimal_extra is the minimal+identical-verification-observations control, "
              "with_skills rows carry the inline no-skills copy).",
              md(["variant", "seed", "ver_exp", "matched_own", "matched_upd",
                  "matched_skills", "matched_chg_before", "matched_chg_after",
                  "matched_det_after", "det_after", "fresh_det_after", "matched_own6",
                  "matched_upd6", "stream5_match", "stream6_match"]),
              md(["---"] * 15)]
    for row in report["summary"]:
        variant, seed = row["variant"], row["seed"]
        group = [item for item in report["rows"]
                 if item["variant"] == variant and item["seed"] == seed]
        mc5 = row["stage5"].get("matched_extra_control") or {}
        mc6 = row["stage6"].get("matched_control") or {}
        matched5 = [item["stage5"].get("matched_extra_control")
                    for item in group if item["stage5"].get("matched_extra_control")]
        matched6 = [item["stage6"]["matched_control"] for item in group
                    if item.get("stage6", {}).get("matched_control")]
        if variant == "minimal_extra":
            skills = row.get("skills") or {}
            matched_own = row["stage5"].get("verification_own")
            matched_upd = row["stage5"].get("verification_updates")
            matched_skills = skills.get("library", 0)
            matched_before = row["stage5"].get(
                "changed_accuracy_before_verification")
            matched_after = row["stage5"].get("changed_accuracy_after_verification")
            matched_det = row["stage6"].get("after_solved_rate")
            matched_own6 = row["stage6"].get("own")
            matched_upd6 = row["stage6"].get("updates")
            stream5 = "yes" if all(item["stage5"].get("observation_hash_match")
                                   for item in group) else "NO"
            stream6 = "yes" if all(item["stage6"].get("observation_hash_match")
                                   for item in group) else "NO"
        else:
            matched_own = mc5.get("own")
            matched_upd = mc5.get("updates")
            matched_skills = mc5.get("skills_library")
            matched_before = mc5.get("changed_accuracy_before_verification")
            matched_after = mc5.get("changed_accuracy_after_verification")
            matched_det = mc6.get("solved_rate")
            matched_own6 = mc6.get("own")
            matched_upd6 = mc6.get("updates")
            stream5 = ("n/a" if not matched5 else
                       ("yes" if all(item.get("stream_hash_match")
                                     for item in matched5) else "NO"))
            stream6 = ("n/a" if not matched6 else
                       ("yes" if all(item.get("observation_hash_match")
                                     for item in matched6) else "NO"))
        lines.append(md([
            variant, seed,
            _int_or_na(row["stage5"].get("verification_experiences")),
            _int_or_na(matched_own), _int_or_na(matched_upd),
            _int_or_na(matched_skills), _f(matched_before), _f(matched_after),
            _f(matched_det), _f(row["stage6"].get("after_solved_rate")),
            _f(row["stage6"].get("fresh_solved_rate")),
            _int_or_na(matched_own6), _int_or_na(matched_upd6),
            stream5, stream6]))
    compared = [name for name in ("minimal", "with_sf", "with_skills", "minimal_extra")
                if name in report["variants"]]
    lines += ["", "Compared variants: identical observation order and budgets "
              "(hash check per world).",
              md(["seed", "world", "task_match", "control_full_match", "base_stage6_match",
                  "control_stage6_match", "task_hash", "verification_hash", "full_hash",
                  "stage6_hash", "act_before", "tick_before", "exp_before", "act_after",
                  "tick_after", "exp_after"]),
              md(["---"] * 16)]
    for seed in report["seeds"]:
        worlds = sorted({item["world"] for item in report["rows"]
                         if item["seed"] == seed})
        for world in worlds:
            selected = {name: next((item for item in report["rows"]
                                    if item["variant"] == name and item["seed"] == seed
                                    and item["world"] == world), None)
                        for name in compared}
            selected = {name: item for name, item in selected.items() if item is not None}
            if not selected:
                continue
            base = selected.get("minimal")
            control = selected.get("with_skills")
            control_extra = selected.get("minimal_extra")
            base_ws = selected.get("with_sf")
            task_ok = len({item["stage5"]["task_stream_hash"]
                           for item in selected.values()}) <= 1
            control_full_ok = (
                control is not None and control_extra is not None
                and control["stage5"]["full_stream_hash"]
                == control_extra["stage5"]["full_stream_hash"]
                and control["stage5"]["verification_stream_hash"]
                == control_extra["stage5"]["verification_stream_hash"])
            base_stage6_ok = (
                base is None or base_ws is None
                or base["stage6"]["observation_hash_experienced"]
                == base_ws["stage6"]["observation_hash_experienced"])
            control_stage6_ok = (
                control is None or control_extra is None
                or control["stage6"]["observation_hash_experienced"]
                == control_extra["stage6"]["observation_hash_experienced"])
            reference = control or base or next(iter(selected.values()))
            s5 = reference["stage5"]
            lines.append(md([
                seed, world, "yes" if task_ok else "NO",
                "n/a" if control is None else ("yes" if control_full_ok else "NO"),
                "yes" if base_stage6_ok else "NO",
                "n/a" if control is None else ("yes" if control_stage6_ok else "NO"),
                s5["task_stream_hash"][:12],
                s5["verification_stream_hash"][:12],
                s5["full_stream_hash"][:12],
                reference["stage6"]["observation_hash_experienced"][:12],
                s5["actions_before_verification"], s5["ticks_before_verification"],
                s5["experiences_before_verification"], s5["actions"],
                s5["ticks"], s5["experiences"]]))
    lines += ["", "Experiences, updates and replays per stage (medians over worlds; skill "
              "verification experiences are included in stage5 and matched fresh totals).",
              md(["variant", "seed", "s1_own", "s2_own", "s2_upd", "s3_exp", "s5_exp",
                  "s5_own", "s5_upd", "s5_ver", "fresh5_exp", "fresh5_own", "fresh5_upd",
                  "s6_own", "s6_upd", "fresh6_exp", "fresh6_own", "fresh6_upd", "replays"]),
              md(["---"] * 19)]
    for row in report["summary"]:
        s1, s2, s3, s5, s6 = (row["stage1"], row["stage2"], row["stage3"],
                              row["stage5"], row["stage6"])
        lines.append(md([
            row["variant"], row["seed"], _int_or_na(s1.get("own")),
            _int_or_na(s2.get("own")), _int_or_na(s2.get("updates")),
            _int_or_na(s3.get("experiences")), _int_or_na(s5.get("experiences")),
            _int_or_na(s5.get("own")), _int_or_na(s5.get("updates")),
            _int_or_na(s5.get("verification_experiences")),
            _int_or_na(s5.get("fresh_experiences")), _int_or_na(s5.get("fresh_own")),
            _int_or_na(s5.get("fresh_updates_count")),
            _int_or_na(s6.get("own")), _int_or_na(s6.get("updates")),
            _int_or_na(s6.get("fresh_experiences")), _int_or_na(s6.get("fresh_own")),
            _int_or_na(s6.get("fresh_updates_count")), f"{row['replays']:.0f}"]))
    lines += ["", "Budgeted SF and reachable selective_update skills (medians over worlds).",
              md(["variant", "seed", "sf_builds_i", "sf_reuses_i", "sf_ready_i",
                  "sf_dec_i", "fb_dec_i", "sf_dec_c", "fb_dec_c", "sf_dec_d", "fb_dec_d",
                  "tick_budget", "sf_nodes_max", "combined_max", "sync_calls",
                  "sk_lib", "sk_uses", "sk_inv", "sk_rel", "sk_ver_exp", "sk_ver_tests",
                  "sk_skipped"]),
              md(["---"] * 23)]
    for variant in report["variants"]:
        for seed in report["seeds"]:
            group = [row for row in report["rows"]
                     if row["variant"] == variant and row["seed"] == seed]
            def med_sf(path):
                values = []
                for row in group:
                    value = row["sf"]
                    for part in path.split("."):
                        value = value.get(part) if isinstance(value, dict) else None
                    if value is not None:
                        values.append(value)
                return _median(values) if values else None
            def med_log(field):
                values = []
                for row in group:
                    log = (row.get("skills") or {}).get("log") or []
                    entries = [e.get("invalidation", {}) for e in log
                               if isinstance(e, dict)
                               and e.get("invalidation", {}).get("mode")
                               == "selective_update"]
                    if entries:
                        values.append(entries[-1].get(field, 0))
                return _median(values) if values else None
            skill_rows = [row["skills"] for row in group if row.get("skills")]
            lines.append(md([
                variant, seed, _int_or_na(med_sf("initial.builds")),
                _int_or_na(med_sf("initial.reuses")),
                "yes" if med_sf("initial.policy_ready") else "no",
                _int_or_na(med_sf("initial.sf_decisions")),
                _int_or_na(med_sf("initial.fallback_decisions")),
                _int_or_na(med_sf("changed.sf_decisions")),
                _int_or_na(med_sf("changed.fallback_decisions")),
                _int_or_na(med_sf("detour.sf_decisions")),
                _int_or_na(med_sf("detour.fallback_decisions")),
                _int_or_na(med_sf("initial.tick_budget")),
                _int_or_na(med_sf("initial.sf_nodes_max")),
                _int_or_na(med_sf("initial.combined_nodes_max")),
                _int_or_na(med_sf("initial.diagnostic_sync_calls")),
                _int_or_na(_median(row["library"] for row in skill_rows) if skill_rows else 0),
                _int_or_na(_median(row["uses"] for row in skill_rows) if skill_rows else 0),
                _int_or_na(med_log("invalidations")),
                _int_or_na(med_log("relearned")),
                _span([row["stage5"].get("verification_experiences", 0) for row in group]),
                _int_or_na(med_log("tests")),
                _int_or_na(med_log("skipped_unreachable"))]))
    lines += ["", "Effective summary (medians over seeds).",
              md(["variant", "int_exp", "int_fresh", "int_diag", "ch_chg", "det_after",
                  "det_fresh", "sf_dec_i", "fb_dec_i", "sk_ver_exp"]),
              md(["---"] * 10)]
    for variant in report["variants"]:
        rows = [row for row in report["summary"] if row["variant"] == variant]
        if not rows:
            continue
        def seed_med(fn):
            values = [fn(row) for row in rows]
            values = [v for v in values if v is not None]
            return _median(values) if values else None
        lines.append(md([
            variant,
            _f(seed_med(lambda row: row["stage4_r2"]["policies"].get(
                "resident_learning_discover", row["stage4_r2"]["policies"].get(
                    "resident_discover", {})).get("success"))),
            _f(seed_med(lambda row: row["stage4_r2"]["policies"].get(
                "fresh_learning_discover", {}).get("success"))),
            _f(seed_med(lambda row: row["stage4_r2"]["policies"].get(
                "diagnostic_correct_model", {}).get("success"))),
            _f(seed_med(lambda row: row["stage5"]["changed_accuracy"])),
            _f(seed_med(lambda row: row["stage6"]["after_solved_rate"])),
            _f(seed_med(lambda row: row["stage6"]["fresh_solved_rate"])),
            _int_or_na(seed_med(lambda row: (row["sf"].get("initial") or {}).get(
                "sf_decisions"))),
            _int_or_na(seed_med(lambda row: (row["sf"].get("initial") or {}).get(
                "fallback_decisions"))),
            _int_or_na(seed_med(lambda row: row["stage5"].get(
                "verification_experiences"))) ]))
    lines += ["", "Cost, state and memory (medians over worlds; shared host, not citable).",
              md(["variant", "seed", "cpu_us_total", "cpu_mean", "cpu_p95", "cpu_p99",
                  "cpu_max", "cpu_n", "state_bytes", "cont", "contexts", "obs",
                  "latent_causes", "voi_counts", "voi_mem"]),
              md(["---"] * 15)]
    for row in report["summary"]:
        mem = row["memory"]
        t, v = mem["transition"], mem["voi"]
        raw = [item for item in report["rows"]
               if item["variant"] == row["variant"] and item["seed"] == row["seed"]]
        causes = _median(item["memory"].get("latent", {}).get("causes", 0)
                         for item in raw)
        lines.append(md([
            row["variant"], row["seed"], f"{row['cpu_us']:.1f}",
            f"{row['cpu_us_mean']:.2f}", f"{row['cpu_us_p95']:.2f}",
            f"{row['cpu_us_p99']:.2f}", f"{row['cpu_us_max']:.2f}",
            f"{row['cpu_samples']:.0f}", f"{row['state_bytes']:.0f}",
            "yes" if row["continuity_ok"] else "NO", f"{t['contexts']:.1f}",
            f"{t['observations']:.1f}", f"{causes:.1f}", f"{v['counts']:.0f}",
            f"{v['memory_size']:.1f}"]))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.i1_life", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--variants", default=None)
    parser.add_argument("--suite", choices=("i1", "i1b", "i1c", "i1r", "i1d", "i1e"),
                        default="i1")
    parser.add_argument("--jobs", type=int, default=1,
                        help="parallel world workers for i1d/i1e (default 1)")
    parser.add_argument("--components", default=None,
                        help="comma list for i1b ablation interface")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    default_variants = {"i1": VARIANTS, "i1b": VARIANTS_I1B, "i1c": VARIANTS_I1C,
                        "i1r": VARIANTS_I1R, "i1d": I1D_VARIANTS,
                        "i1e": I1E_VARIANTS}
    variants = (args.variants if args.variants is not None
                else ",".join(default_variants[args.suite]))
    components = (None if args.components is None
                  else [part.strip() for part in args.components.split(",") if part.strip()])
    try:
        names = [part.strip() for part in variants.split(",") if part.strip()]
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        if args.suite == "i1b":
            report = evaluate_i1b(args.split, args.worlds, seeds, names, components,
                                  args.commit, args.dirty, args.image)
        elif args.suite == "i1c":
            report = evaluate_i1c(args.split, args.worlds, seeds, names,
                                  args.commit, args.dirty, args.image)
        elif args.suite == "i1r":
            report = evaluate_i1r(args.split, args.worlds, seeds, names,
                                  args.commit, args.dirty, args.image)
        elif args.suite == "i1d":
            report = evaluate_i1d(args.split, args.worlds, seeds, names,
                                  args.jobs, args.commit, args.dirty, args.image)
        elif args.suite == "i1e":
            report = evaluate_i1e(args.split, args.worlds, seeds, names,
                                  args.jobs, args.commit, args.dirty, args.image)
        else:
            report = evaluate(args.split, args.worlds, seeds, names,
                              args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.i1_life: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
