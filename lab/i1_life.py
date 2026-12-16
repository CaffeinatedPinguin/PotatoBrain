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
import json
import platform
import random
import resource
import sys
import time
from pathlib import Path

from lab import e5a_voi, skill_i0
from lab.env import SPLITS
from lab.e5a_voi import (AlwaysAgent, CheapestOnceAgent, LearnedVoiAgent, NeverAgent,
                         PrivilegedVoiAgent, ScriptedVoiAgent, ThresholdAgent)
from lab.i1_env import (A_ASSESS, A_TASKS, B_ASSESS, B_EPISODES, C_TASKS, DEPTH,
                        HELDOUT, KNOWLEDGE, VOI_ACTIONS, CompositeSession,
                        EpisodeSlice, InteractionSession, a_tasks, composite_success,
                        composite_tasks, heldout_pairs, interaction_success,
                        interaction_tasks, knowledge_stream, world)
from lab.skill import OPS, practice_items
from lab.skill_agents import ModelAgent
from lab.skill_belief import TrackedContext
from lab.skill_eval import _median
from lab.skill_i0 import (I0Agent, RandomI0, TrueRules, _checkpoint, _distances,
                          _exact, _memory_stats, _observe, _play_task, _reverse)

VARIANTS = ("resident", "overwrite", "scratch", "no_voi", "always", "threshold",
            "cheapest_once", "scripted", "random", "ceiling")
VARIANTS_I1B = ("delivered", "self", "random", "ceiling")
C_FAMILIES = ("conjunction", "interaction")
COMPONENT_NAMES = ("context", "voi", "sf", "latent_cause", "discovered_skills")
DEFAULT_COMPONENTS = ("context", "voi")
RESERVED_COMPONENTS = ("sf", "latent_cause", "discovered_skills")
UNKNOWN = "unknown"
STAT_KEYS = ("lived", "delivered", "updates", "predictions", "own")
VOI_BLOCK = 5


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
    model = TrackedContext(seed) if "context" in active else ModelAgent(seed)
    return I0Agent(model, seed)


def _voi_agent(name: str, seed: int, components=None):
    active = resolve_components(components)
    if name in ("resident", "overwrite", "scratch", "delivered", "self"):
        return LearnedVoiAgent(seed) if "voi" in active else NeverAgent()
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


class SelfAcquirer:
    """Active transition observer choosing actions from its own observed transitions only."""
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.memory: dict = {}

    def choose(self, state):
        known = self.memory.get(state, {})
        untried = [op for op in range(OPS) if op not in known]
        if untried:
            return self.rng.choice(untried)
        best, best_score = [], -1
        for op in range(OPS):
            result = known[op]
            score = sum(1 for other in range(OPS)
                        if other not in self.memory.get(result, {}))
            if score > best_score:
                best, best_score = [op], score
            elif score == best_score:
                best.append(op)
        return self.rng.choice(best)

    def observe(self, state, op, result):
        self.memory.setdefault(state, {})[op] = result


class Resident:
    """One resident object: both persistent components carried through life stages."""
    def __init__(self, name: str, env, seed: int, components=None):
        self.name = name
        self.env = env
        self.seed = seed
        self.components = resolve_components(components)
        self.transition = _transition_agent(name, env, seed, self.components)
        self.voi = _voi_agent(name, seed, self.components)
        self.acquirer = SelfAcquirer(seed)
        self.stages: list[str] = []


def _counts(agent):
    stats = getattr(agent, "stats", {})
    return {key: int(stats.get(key, 0)) for key in STAT_KEYS}


def _delta(before, after):
    return {key: after[key] - before[key] for key in STAT_KEYS}


def _replays(agent):
    return int(getattr(getattr(agent, "model", None), "replays", 0))


def _observe_source(agent, item, op, result, source: str):
    """Observe one transition and count own vs delivered at the source."""
    model = getattr(agent, "model", None)
    before = _exact(model, item, op) if model is not None else None
    context = getattr(model, "current", None)
    agent.observe(item, op, result)
    stats = getattr(agent, "stats", None)
    if stats is not None:
        stats[source] = stats.get(source, 0) + 1
        after = _exact(model, item, op) if model is not None else None
        if after != before or (context is not None
                               and getattr(model, "current", None) != context):
            stats["updates"] += 1


def _self_acquire(resident: Resident, env, count: int, start_item, meter):
    """Self-directed knowledge acquisition through the resident's observer component."""
    agent = resident.transition
    acquirer = resident.acquirer
    state = start_item
    for _ in range(count):
        started = time.process_time_ns()
        choice = acquirer.choose(state)
        result = env.apply(state, choice)
        if hasattr(agent, "stats"):
            agent.stats["lived"] += 1
        acquirer.observe(state, choice, result)
        _observe_source(agent, state, choice, result, "own")
        state = result
        meter.append(time.process_time_ns() - started)


def _stage1(resident: Resident, env, stream, heldout, learn: bool = True,
            start_item=None, source=None):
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
    resident.stages.append("stage1")
    return out


def _play_task_source(agent, env, task, reverse, learn, meter, source):
    agent.start_task()
    item, dist = task.start, _distances(reverse, task.goal)
    actions = ticks = experiences = 0
    first_drop = None
    solved = item == task.goal
    while not solved and actions < skill_i0.TASK_ACTIONS and ticks < skill_i0.TASK_TICKS:
        started = time.process_time_ns()
        op = agent.decide(item, task.goal)
        if op is not None:
            result = env.apply(item, op)
            stats = getattr(agent, "stats", None)
            if meter is not None and stats is not None:
                stats["lived"] += 1
            if learn:
                _observe_source(agent, item, op, result, source)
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
    return {"solved": solved, "ticks": ticks, "actions": actions,
            "experiences": experiences, "first_drop": first_drop}


def _stage2(resident: Resident, env, task_list, reverse, source=None):
    agent = resident.transition
    before, replay0, meter = _counts(agent), _replays(agent), []
    solved = experiences = ticks = actions = 0
    for task in task_list:
        one = (_play_task(agent, env, task, reverse, True, meter)
               if source is None
               else _play_task_source(agent, env, task, reverse, True, meter, source))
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
    resident.stages.append("stage2")
    return out


def _run_voi(agent, env, split: str, episodes: int, block: int = VOI_BLOCK):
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
            act_ns += time.process_time_ns() - started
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
        train_ns += getattr(agent, "train_ns", 0) - start_train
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
            episodes: int, assess_episodes: int):
    voi = resident.voi
    result = _run_voi(voi, life_env, split, episodes)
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


def _c_episode(task, family, agent_a, voi_agent, choice_mode, plan_mode, learn=True):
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
    inferred = None
    coupled = family == "interaction" and plan_mode == "target"

    def timed_step(action):
        nonlocal ticks, actions, voi_ticks
        started = time.process_time_ns()
        _, done = session.step(action)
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
                result = env.apply(item, op)
                _note_transition(agent_a, item, op, result, learn)
                timed_step(VOI_ACTIONS + op)
                item = result
                transitions += 1
            meter.append(time.process_time_ns() - started)
            steps += 1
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
            mapped = inferred ^ int(item != goal)
            timed_step(e5a_voi.CHOOSE + mapped)

    success = (composite_success(task, session) if family == "conjunction"
               else interaction_success(task, session))
    if agent_a is not None:
        delta = _delta(before, _counts(agent_a))
        replays = _replays(agent_a) - replay0
    else:
        delta = {key: 0 for key in STAT_KEYS}
        replays = 0
    unfinished = not session._done
    return {
        "success": int(success), "hidden": task.episode.hidden,
        "flip": task.flip() if family == "interaction" else None,
        "finished": int(session._done), "abandoned": int(unfinished and session._ticks < task.ticks),
        "timeout": int(unfinished and session._ticks >= task.ticks),
        "ticks": ticks, "actions": actions, "transitions": transitions,
        "voi_ticks": voi_ticks, "predictions": delta["predictions"],
        "updates": delta["updates"], "lived": delta["lived"],
        "own": delta["own"], "delivered": delta["delivered"],
        "replays": replays, "nodes": nodes,
        "cpu_us": sum(meter) / 1000.0,
    }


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


def _stage4(resident: Resident, env, split: str, index: int, seed: int):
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
                           policy["choice"], policy["plan"], learn=False)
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.i1_life", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--variants", default=None)
    parser.add_argument("--suite", choices=("i1", "i1b"), default="i1")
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
    variants = (args.variants if args.variants is not None
                else ",".join(VARIANTS if args.suite == "i1" else VARIANTS_I1B))
    components = (None if args.components is None
                  else [part.strip() for part in args.components.split(",") if part.strip()])
    try:
        names = [part.strip() for part in variants.split(",") if part.strip()]
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        if args.suite == "i1b":
            report = evaluate_i1b(args.split, args.worlds, seeds, names, components,
                                  args.commit, args.dirty, args.image)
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
