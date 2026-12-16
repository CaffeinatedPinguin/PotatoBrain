"""Causal screening: own interventions separate observationally equivalent structures.

Two small binary structural causal model families share one passive distribution:
``pair`` has observed ``x, y`` and hypotheses ``x -> y``, ``y -> x`` and a latent
common cause; ``chain`` has observed ``x, m, y`` and hypotheses ``x -> m -> y``,
``y -> m -> x`` and the fork ``m -> x, m -> y``. Only interventions ``do(variable=value)``
can distinguish the hypotheses. Agents see observations and task reward only;
the marked ceiling knows the hidden graph. ``test`` is refused.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import platform
import random
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from lab import e5a_voi
from lab.env import SPLITS, derive_seed

STOP_THRESHOLD, BUDGET = 0.9, 12
OBSERVE = 0
CARRY = 0.5
PARTIAL_BLOCK = 10
WORLD_KEYS = ("explanation", "counterfactual", "interventions", "cost")
VARIANTS = {
    "pair": {"variables": ("x", "y"), "costs": {"x": 1, "y": 2}},
    "chain": {"variables": ("x", "m", "y"), "costs": {"x": 1, "m": 2, "y": 3}},
    "partial": {"variables": ("x", "m", "y"), "costs": {"x": 1, "m": 2, "y": 3}},
}


@dataclass(frozen=True)
class Hypothesis:
    name: str
    roots: tuple
    edges: tuple  # ((child, parent, edge_noise_or_None), ...) in topological order


def _hypothesis(name, roots, parents):
    remaining, order, assigned = dict(parents), [], set(roots)
    while remaining:
        for child in list(remaining):
            parent, edge_noise = remaining[child]
            if parent in assigned:
                order.append((child, parent, edge_noise))
                assigned.add(child)
                del remaining[child]
    return Hypothesis(name, tuple(roots), tuple(order))


# Edge noise `None` means the public noise probability; 0.0 is deterministic.
# In `common`, c->x is deterministic and c->y uses public noise so the passive
# joint P(x=y)=1-noise matches x->y and y->x exactly (documented schema).
_HYPS = {
    "pair": (
        _hypothesis("x_to_y", ("x",), {"y": ("x", None)}),
        _hypothesis("y_to_x", ("y",), {"x": ("y", None)}),
        _hypothesis("common", ("c",), {"x": ("c", 0.0), "y": ("c", None)}),
    ),
    "chain": (
        _hypothesis("forward", ("x",), {"m": ("x", None), "y": ("m", None)}),
        _hypothesis("reverse", ("y",), {"m": ("y", None), "x": ("m", None)}),
        _hypothesis("fork", ("m",), {"x": ("m", None), "y": ("m", None)}),
    ),
}
# The `partial` variant uses the chain hypotheses but switches between forward
# (problem 1) and fork (problem 2, sharing the m->y edge) in blocks.
_HYPS["partial"] = _HYPS["chain"]
AGENT_NAMES = ("causal", "correlational", "random", "voi", "memory", "memory_voi",
               "ceiling")


def _check_split(split):
    if split not in SPLITS or split == "test":
        raise ValueError("split must be train or val; test is refused")


def _check_variant(variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant!r}")
    return VARIANTS[variant]["variables"], VARIANTS[variant]["costs"]


def _hypotheses(variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant!r}")
    return _HYPS[variant]


def _decode_action(action, variant):
    variables, _ = _check_variant(variant)
    if not isinstance(action, int) or isinstance(action, bool):
        raise ValueError("action must be an integer")
    base = 1 + 2 * len(variables)
    if action == OBSERVE:
        return "observe", None, None
    if 1 <= action < base:
        index, value = divmod(action - 1, 2)
        return "intervene", variables[index], value
    if base <= action < base + len(_HYPS[variant]):
        return "answer", action - base, None
    raise ValueError(f"unknown action: {action}")


def _intervention_action(variant, variable_index, value):
    return 1 + 2 * variable_index + value


@functools.lru_cache(maxsize=8192)
def _likelihood(hyp, action, observation, variant, noise):
    variables, _ = _check_variant(variant)
    observed = dict(zip(variables, observation))
    var, val = action if action is not None else (None, None)
    total = 0.0
    for mask in range(1 << len(hyp.roots)):
        assign, prior, ok = {}, 1.0, True
        for bit, root in enumerate(hyp.roots):
            value = (mask >> bit) & 1
            if var == root:
                if value != val:
                    ok = False
                    break
            else:
                prior *= 0.5
            if root in observed and observed[root] != value:
                ok = False
                break
            assign[root] = value
        if not ok:
            continue
        if var is not None and var not in hyp.roots:
            if var in observed and observed[var] != val:
                continue
            assign[var] = val
        prob = prior
        for child, parent, edge_noise in hyp.edges:
            if child == var:
                assign[child] = val
                continue
            edge_noise = noise if edge_noise is None else edge_noise
            parent_value = assign.get(parent)
            if parent_value is None or child not in observed:
                raise ValueError("unsupported hypothesis graph")
            child_value = observed[child]
            factor = (1.0 - edge_noise) if child_value == parent_value else edge_noise
            if factor == 0.0:
                ok = False
                break
            prob *= factor
            assign[child] = child_value
        if ok:
            total += prob
    return total


def _sample(hyp, variables, action, noise, rng):
    var, val = action if action is not None else (None, None)
    roots = {root: int(rng.random() < 0.5) for root in hyp.roots}
    bits = {child: int(rng.random() < (noise if edge_noise is None else edge_noise))
            for child, _, edge_noise in hyp.edges}
    assign = dict(roots)
    if var in assign:
        assign[var] = val
    for child, parent, _ in hyp.edges:
        assign[child] = val if child == var else assign[parent] ^ bits[child]
    return tuple(assign[variable] for variable in variables)


def _counterfactual(hyp, context, var, new_value, target, variant, noise):
    """Abduction-action-prediction within ``hyp`` (deterministic structural noise bits)."""
    variables, _ = _check_variant(variant)
    observed = dict(zip(variables, context))
    root_values, noise_bits = None, None
    for mask in range(1 << len(hyp.roots)):
        roots, assign, ok = {}, {}, True
        for bit, root in enumerate(hyp.roots):
            value = (mask >> bit) & 1
            roots[root] = assign[root] = value
            if root in observed and observed[root] != value:
                ok = False
                break
        if not ok:
            continue
        bits = {}
        for child, parent, edge_noise in hyp.edges:
            if child not in observed:
                ok = False
                break
            prob = noise if edge_noise is None else edge_noise
            bit_value = assign[parent] ^ observed[child]
            if prob == 0.0 and bit_value:
                ok = False
                break
            if prob == 1.0 and not bit_value:
                ok = False
                break
            bits[child] = bit_value
            assign[child] = observed[child]
        if ok:
            root_values, noise_bits = roots, bits
            break
    if root_values is None:
        raise ValueError("counterfactual context inconsistent with hypothesis")
    assign = dict(root_values)
    if var in assign:
        assign[var] = new_value
    for child, parent, _ in hyp.edges:
        assign[child] = new_value if child == var else assign[parent] ^ noise_bits[child]
    return assign[target]


@dataclass(frozen=True)
class Episode:
    seed: int
    hypothesis: Hypothesis
    hypothesis_index: int
    variant: str
    noise: float
    query: tuple


class CausalWorld:
    def __init__(self, variant="pair", noise=0.1):
        self.variables, self.costs = _check_variant(variant)
        if not isinstance(noise, (int, float)) or isinstance(noise, bool) or not 0.0 <= noise < 0.5:
            raise ValueError("noise must be in [0, 0.5)")
        self.variant, self.noise = variant, float(noise)
        self.hypotheses = _HYPS[variant]

    def episode(self, split, index):
        if split not in SPLITS:
            raise ValueError(f"unknown split: {split!r}")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError("episode index must be a non-negative integer")
        seed = derive_seed("skill-causal", self.variant, split, index)
        if self.variant == "partial":
            index_hyp = 0 if (index // PARTIAL_BLOCK) % 2 == 0 else 2
        else:
            index_hyp = index % len(self.hypotheses)
        hyp = self.hypotheses[index_hyp]
        context_rng = random.Random(derive_seed(seed, "context"))
        context = _sample(hyp, self.variables, None, self.noise, context_rng)
        choice_rng = random.Random(derive_seed(seed, "query-choice"))
        variable_index = choice_rng.randrange(len(self.variables))
        others = [i for i in range(len(self.variables)) if i != variable_index]
        target_index = choice_rng.choice(others)
        do_var, target = self.variables[variable_index], self.variables[target_index]
        query = (context, do_var, 1 - context[variable_index], target)
        return Episode(seed, hyp, index_hyp, self.variant, self.noise, query)

    def counterfactual(self, episode, context, do_var, new_value, target):
        return _counterfactual(episode.hypothesis, context, do_var, new_value, target,
                               self.variant, self.noise)


class Session:
    def __init__(self, episode):
        self._episode = episode
        self._variables, self._costs = _check_variant(episode.variant)
        self._rng = random.Random(derive_seed(episode.seed, "session"))
        self._observation = self._draw(None)
        self._done = False
        self.interventions = self.passive = self.cost = self.ticks = 0
        self.answer = None

    def _draw(self, action):
        return _sample(self._episode.hypothesis, self._variables, action,
                       self._episode.noise, self._rng)

    def observation(self):
        return self._observation

    def step(self, action):
        if self._done:
            raise RuntimeError("the episode is already finished")
        kind, var, value = _decode_action(action, self._episode.variant)
        self.ticks += 1
        if kind == "answer":
            self._done, self.answer = True, var
            return int(var == self._episode.hypothesis_index), True
        if kind == "observe":
            self.passive += 1
            self._observation = self._draw(None)
            return 0, False
        self.interventions += 1
        self.cost += self._costs[var]
        self._observation = self._draw((var, value))
        return 0, False


class _BaseAgent:
    learning = False
    simple = False

    def __init__(self, seed=0, variant="pair", noise=0.1):
        self.variables, self.costs = _check_variant(variant)
        if not isinstance(noise, (int, float)) or isinstance(noise, bool) or not 0.0 <= noise < 0.5:
            raise ValueError("noise must be in [0, 0.5)")
        self.variant, self.noise = variant, float(noise)
        self.hypotheses = _HYPS[variant]
        self._random = random.Random(seed)
        self.experiences = self.updates = self.train_ns = 0
        self.last_reward = 0
        self.reset()

    def reset(self):
        count = len(self.hypotheses)
        self.posterior = [1.0 / count] * count
        self._pending = None
        self._interactions = 0
        self._tie = list(range(count))
        self._random.shuffle(self._tie)

    def memory_size(self):
        return len(self.posterior) + (1 if self._pending is not None else 0) + 1

    def best_hypothesis(self):
        best = max(self.posterior)
        for index in self._tie:
            if self.posterior[index] >= best - 1e-12:
                return index
        return 0

    def _sync(self, observation):
        self.experiences += 1
        pending, self._pending = self._pending, None
        if pending is None or pending[0] == "observe":
            return
        started = time.process_time_ns()
        _, var, value = pending
        action = (var, value)
        weights = [weight * _likelihood(hyp, action, observation, self.variant, self.noise)
                   for hyp, weight in zip(self.hypotheses, self.posterior)]
        total = sum(weights)
        if total > 0.0:
            updated = [weight / total for weight in weights]
            if max(abs(a - b) for a, b in zip(updated, self.posterior)) > 1e-12:
                self.updates += 1
            self.posterior = updated
        self.train_ns += time.process_time_ns() - started

    def _force_answer(self):
        return max(self.posterior) >= STOP_THRESHOLD or self._interactions >= BUDGET

    def _expected_gain(self, action_code):
        """Expected reduction in 0-1 explanation loss after one intervention."""
        _, var, value = _decode_action(action_code, self.variant)
        action = (var, value)
        variables = self.variables
        expected = 0.0
        for mask in range(1 << len(variables)):
            observation = tuple((mask >> bit) & 1 for bit in range(len(variables)))
            best = 0.0
            for hyp, weight in zip(self.hypotheses, self.posterior):
                candidate = weight * _likelihood(hyp, action, observation, self.variant, self.noise)
                if candidate > best:
                    best = candidate
            expected += best
        return expected - max(self.posterior)

    def _choose_action(self):
        raise NotImplementedError

    def act(self, observation):
        self._sync(observation)
        base = 1 + 2 * len(self.variables)
        action = None if self._force_answer() else self._choose_action()
        if action is None:
            return base + self.best_hypothesis()
        self._pending = _decode_action(action, self.variant)
        self._interactions += 1
        return action

    def observe(self, reward, done):
        self.last_reward = reward

    def counterfactual(self, query):
        context, do_var, new_value, target = query
        hyp = self.hypotheses[self.best_hypothesis()]
        return _counterfactual(hyp, context, do_var, new_value, target,
                               self.variant, self.noise)


class CausalAgent(_BaseAgent):
    """Bayesian structure learner; picks the intervention with largest expected accuracy gain."""

    learning = True

    def _choose_action(self):
        best, candidates = None, []
        for action in self._actions():
            gain = self._expected_gain(action)
            if best is None or gain > best + 1e-9:
                best, candidates = gain, [action]
            elif abs(gain - best) <= 1e-9:
                candidates.append(action)
        if best is None or best <= 1e-9:
            return None
        return self._random.choice(candidates)

    def _actions(self):
        return [_intervention_action(self.variant, index, value)
                for index in range(len(self.variables)) for value in (0, 1)]


class VoiCausalAgent(CausalAgent):
    """Strong VOI control: e5a_voi's net VOI rule (payoff * gain - cost)."""

    def _choose_action(self):
        best_value, candidates = None, []
        for action in self._actions():
            _, var, _ = _decode_action(action, self.variant)
            value = e5a_voi.PAYOFF * self._expected_gain(action) - self.costs[var]
            if best_value is None or value > best_value + 1e-9:
                best_value, candidates = value, [action]
            elif abs(value - best_value) <= 1e-9:
                candidates.append(action)
        if best_value is None or best_value <= 1e-9:
            return None
        return self._random.choice(candidates)


class _PersistentCausal:
    """Carries the structure posterior across problems, mixed with a uniform
    prior so the carried model is checked rather than blindly trusted."""
    persistent = True

    def reset(self):
        previous = list(getattr(self, "posterior", ()))
        super().reset()
        if previous:
            count, uniform = len(previous), 1.0 / len(previous)
            self.posterior = [CARRY * weight + (1.0 - CARRY) * uniform
                              for weight in previous]


class MemoryCausalAgent(_PersistentCausal, CausalAgent):
    """Persistent structural learner with expected-accuracy-gain interventions."""

    def __init__(self, seed=0, variant="pair", noise=0.1):
        super().__init__(seed, variant, noise)


class MemoryVoiCausalAgent(_PersistentCausal, VoiCausalAgent):
    """One choice rule: net VOI over the carried structure memory and public costs."""

    def __init__(self, seed=0, variant="pair", noise=0.1):
        super().__init__(seed, variant, noise)


class RandomInterventionAgent(CausalAgent):
    """Random intervention control with the same learner and stopping rule."""

    simple = True

    def _choose_action(self):
        return self._random.choice(self._actions())


class CorrelationalAgent(_BaseAgent):
    """Passive observer control: never intervenes; uniform posterior at the end."""

    simple = True
    correlational = True

    def _choose_action(self):
        return OBSERVE


class PrivilegedCausalAgent(_BaseAgent):
    """Marked evaluation-only ceiling: knows the hidden structure."""

    privileged = True
    simple = True

    def __init__(self, seed=0, variant="pair", noise=0.1):
        self._truth = None
        super().__init__(seed, variant, noise)

    def set_episode(self, episode):
        self._truth = episode.hypothesis_index

    def best_hypothesis(self):
        if self._truth is None:
            raise RuntimeError("episode not set")
        return self._truth

    def act(self, observation):
        self._sync(observation)
        if self._truth is None:
            raise RuntimeError("episode not set")
        return 1 + 2 * len(self.variables) + self._truth


AGENT_FACTORIES = {
    "causal": lambda seed, variant, noise: CausalAgent(seed, variant, noise),
    "correlational": lambda seed, variant, noise: CorrelationalAgent(seed, variant, noise),
    "random": lambda seed, variant, noise: RandomInterventionAgent(seed, variant, noise),
    "voi": lambda seed, variant, noise: VoiCausalAgent(seed, variant, noise),
    "memory": lambda seed, variant, noise: MemoryCausalAgent(seed, variant, noise),
    "memory_voi": lambda seed, variant, noise: MemoryVoiCausalAgent(seed, variant, noise),
    "ceiling": lambda seed, variant, noise: PrivilegedCausalAgent(seed, variant, noise),
}


@dataclass(frozen=True)
class CausalResult:
    explanation: float
    counterfactual: float
    interventions: float
    cost: float
    passive: float
    experiences: float
    updates: float
    ticks: float
    cpu_us_per_act: float
    train_cpu_us: float
    memory_size: float
    trace_sha256: str
    timeouts: int
    worlds: tuple


def evaluate_agent(world, agent, split, episodes):
    _check_split(split)
    if episodes < 1:
        raise ValueError("episodes must be positive")
    trace = hashlib.sha256(split.encode("ascii"))
    wins = cf_wins = inter_sum = cost_sum = passive_sum = ticks_sum = 0
    exp_sum = upd_sum = cpu_ns = train_ns = memory_sum = timeouts = 0
    worlds = []
    for index in range(episodes):
        episode = world.episode(split, index)
        agent.reset()
        if getattr(agent, "privileged", False):
            agent.set_episode(episode)
        session = Session(episode)
        obs = session.observation()
        trace.update(b"episode" + struct.pack("<Q", index))
        start_exp, start_upd, start_train = (agent.experiences, agent.updates, agent.train_ns)
        answer, done, ticks, peak = None, False, 0, 0
        for _ in range(BUDGET + 2):
            if done:
                break
            started = time.process_time_ns()
            action = agent.act(obs)
            cpu_ns += time.process_time_ns() - started
            reward, done = session.step(action)
            agent.observe(reward, done)
            ticks += 1
            peak = max(peak, int(agent.memory_size()))
            fmt = "<" + "i" * (len(obs) + 2)
            trace.update(struct.pack(fmt, *obs, action, reward))
            if done:
                answer = action - (1 + 2 * len(world.variables))
                break
            obs = session.observation()
        if answer is None:
            timeouts += 1
            explanation_correct = 0
        else:
            explanation_correct = int(answer == episode.hypothesis_index)
        context, do_var, new_value, target = episode.query
        cf_truth = world.counterfactual(episode, context, do_var, new_value, target)
        cf_correct = int(agent.counterfactual(episode.query) == cf_truth)
        wins += explanation_correct
        cf_wins += cf_correct
        inter_sum += session.interventions
        cost_sum += session.cost
        passive_sum += session.passive
        ticks_sum += ticks
        exp_sum += agent.experiences - start_exp
        upd_sum += agent.updates - start_upd
        train_ns += agent.train_ns - start_train
        memory_sum += peak
        worlds.append((explanation_correct, cf_correct, session.interventions, session.cost))
    return CausalResult(
        wins / episodes, cf_wins / episodes, inter_sum / episodes, cost_sum / episodes,
        passive_sum / episodes, exp_sum / episodes, upd_sum / episodes, ticks_sum / episodes,
        cpu_ns / max(ticks_sum, 1) / 1000.0, train_ns / episodes / 1000.0,
        memory_sum / episodes, trace.hexdigest(), timeouts, tuple(worlds))


def partial_summary(worlds, block=PARTIAL_BLOCK):
    """Means over problem-1 (even blocks) and partially changed problem-2 blocks."""
    groups = {"base": [], "changed": []}
    for index, world in enumerate(worlds):
        key = "base" if (index // block) % 2 == 0 else "changed"
        groups[key].append(world)
    def means(chunk):
        if not chunk:
            return {key: 0.0 for key in ("explanation", "counterfactual",
                                         "interventions", "cost")}
        return {key: sum(w[offset] for w in chunk) / len(chunk)
                for offset, key in enumerate(WORLD_KEYS)}
    return {"block": block, "base_episodes": len(groups["base"]),
            "changed_episodes": len(groups["changed"]),
            "base": means(groups["base"]), "changed": means(groups["changed"])}


def run(world, agents, split, episodes, seeds, block=None):
    _check_split(split)
    agents, seeds = tuple(agents), tuple(seeds)
    if episodes < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("episodes and integer seeds must be provided")
    if any(name not in AGENT_FACTORIES for name in agents):
        raise ValueError(f"unknown agent; available: {', '.join(AGENT_NAMES)}")
    rows = []
    for name in agents:
        for seed in seeds:
            agent = AGENT_FACTORIES[name](seed, world.variant, world.noise)
            result = evaluate_agent(world, agent, split, episodes)
            chunk = episodes if block is None else block
            curve = []
            for start in range(0, episodes, chunk):
                part = result.worlds[start:start + chunk]
                entry = {"episodes": len(part)}
                for offset, key in enumerate(WORLD_KEYS):
                    entry[key] = sum(row[offset] for row in part) / len(part)
                curve.append(entry)
            rows.append({
                "variant": world.variant, "noise": world.noise, "agent": name, "seed": seed,
                "episodes": episodes, "explanation_accuracy": result.explanation,
                "counterfactual_accuracy": result.counterfactual,
                "interventions": result.interventions, "cost": result.cost,
                "passive": result.passive, "ticks": result.ticks,
                "experiences": result.experiences, "replays": 0.0,
                "updates": result.updates, "cpu_us_per_act": result.cpu_us_per_act,
                "train_cpu_us": result.train_cpu_us, "memory_size": result.memory_size,
                "timeouts": result.timeouts, "trace_sha256": result.trace_sha256,
                "persistent": bool(getattr(agent, "persistent", False)),
                "partial": (partial_summary(result.worlds)
                            if world.variant == "partial" else None),
                "worlds": result.worlds, "curve": curve,
            })
    return rows


def medians(rows):
    keys = ("explanation_accuracy", "counterfactual_accuracy", "interventions", "cost",
            "passive", "ticks", "experiences", "replays", "updates", "cpu_us_per_act",
            "train_cpu_us", "memory_size", "timeouts")
    groups = {}
    for row in rows:
        groups.setdefault((row["variant"], row["noise"], row["agent"]), []).append(row)
    out = []
    for (variant, noise, name), group in groups.items():
        entry = {"variant": variant, "noise": noise, "agent": name, "seeds": len(group)}
        for key in keys:
            entry[key] = e5a_voi._median(row[key] for row in group)
        out.append(entry)
    return out


def spread(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["variant"], row["noise"], row["agent"]), []).append(row)
    out = []
    for (variant, noise, name), group in groups.items():
        count = group[0]["episodes"]
        values = [[] for _ in range(count)]
        for row in group:
            for position, world in enumerate(row["worlds"]):
                values[position % count].append(world[0])
        means = sorted(sum(v) / len(v) for v in values)
        out.append({"variant": variant, "noise": noise, "agent": name, "worlds": count,
                    "lo": means[0], "med": e5a_voi._median(means), "hi": means[-1],
                    "any": sum(m > 0 for m in means) / count,
                    "all": sum(m == 1 for m in means) / count})
    return out


def paired(rows, samples=1000, seed=0):
    out = {}
    for key in ("explanation_accuracy", "counterfactual_accuracy"):
        offset = 0 if key == "explanation_accuracy" else 1
        rng = random.Random(seed)
        for variant in dict.fromkeys(row["variant"] for row in rows):
            for noise in dict.fromkeys(row["noise"] for row in rows
                                       if row["variant"] == variant):
                def vector(name):
                    group = [row for row in rows if row["variant"] == variant
                             and row["noise"] == noise and row["agent"] == name]
                    if not group:
                        return None
                    count = group[0]["episodes"]
                    values = [[] for _ in range(count)]
                    for row in group:
                        for position, world in enumerate(row["worlds"]):
                            values[position % count].append(world[offset])
                    return [sum(v) / len(v) for v in values]
                first = vector("causal")
                if first is None:
                    continue
                for control in ("correlational", "random", "voi"):
                    second = vector(control)
                    if second is None:
                        continue
                    diffs = [a - b for a, b in zip(first, second)]
                    mean = sum(diffs) / len(diffs)
                    boot = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs)
                                  / len(diffs) for _ in range(samples))
                    out[f"{key}/{variant}/{noise}/causal-{control}"] = {
                        "mean": mean, "lo": boot[int(0.025 * samples)],
                        "hi": boot[int(0.975 * samples)], "worlds": len(diffs)}
    return out


def evaluate(split, episodes=120, seeds=(0, 1, 2), agents=AGENT_NAMES,
             variants=("pair", "chain"), noises=(0.0, 0.1, 0.25), commit="unknown",
             dirty="unknown", image="unknown"):
    _check_split(split)
    agents, seeds = tuple(agents), tuple(seeds)
    variants = (variants,) if isinstance(variants, str) else tuple(variants)
    noises = (noises,) if isinstance(noises, (int, float)) else tuple(noises)
    if episodes < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("episodes and integer seeds must be provided")
    if not agents or any(name not in AGENT_FACTORIES for name in agents):
        raise ValueError(f"unknown agent; available: {', '.join(AGENT_NAMES)}")
    if not variants or any(name not in VARIANTS for name in variants):
        raise ValueError(f"unknown variant; available: {', '.join(VARIANTS)}")
    if not noises or any(not isinstance(noise, (int, float)) or isinstance(noise, bool)
                         or not 0.0 <= noise < 0.5 for noise in noises):
        raise ValueError("noises must be probabilities in [0, 0.5)")
    rows = []
    for variant in variants:
        for noise in noises:
            world = CausalWorld(variant, noise)
            rows.extend(run(world, agents, split, episodes, seeds, block=20))
    return {
        "split": split, "episodes": episodes, "seeds": list(seeds), "agents": list(agents),
        "variants": list(variants), "noises": list(noises), "variants_config": VARIANTS,
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "medians": medians(rows), "spread": spread(rows), "paired": paired(rows), "rows": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.skill_causal", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--agents", default=",".join(AGENT_NAMES))
    parser.add_argument("--variants", default="pair,chain")
    parser.add_argument("--noises", default="0,0.1,0.25")
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--dirty", default="unknown")
    parser.add_argument("--image", default="unknown")
    parser.add_argument("--out", required=True, help="output JSON report")
    args = parser.parse_args(argv)
    try:
        report = evaluate(
            args.split, args.episodes,
            [int(part) for part in args.seeds.split(",") if part.strip()],
            [name.strip() for name in args.agents.split(",") if name.strip()],
            [name.strip() for name in args.variants.split(",") if name.strip()],
            [float(part) for part in args.noises.split(",") if part.strip()],
            args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.skill_causal: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
