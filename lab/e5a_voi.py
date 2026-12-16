"""E5a4: general value-of-information choice over material properties.

Two candidate objects share a hidden good object; each episode needs the good one
chosen.  Property channels p=0..3 are visible with public costs; probing (obj, p)
returns a hidden bit that is correct with reliability q_p (q=0.5 is pure noise),
so channels have different information utility.  Probing costs payoff units.
Agents see observations (last action/result, public costs) and net reward only;
the learned VOI agent estimates q_p from its own episode outcomes, while the
marked scripted agent is given true q_p and the marked ceiling knows the hidden
object.  `test` is refused.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import platform
import random
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from .env import SPLITS, derive_seed

P, OBJECTS, PAYOFF, PRIOR = 4, 2, 20, 0.70
BONUS = 0.50
PROBES = OBJECTS * P
CHOOSE = PROBES
ACTIONS = tuple(range(PROBES + 2))
MAX_ACTIONS = PROBES + 1
OBSERVATION_SIZE = 2 + P
VARIANTS = {
    "standard": ((1, 1, 4, 1), (0.50, 0.90, 0.95, 0.50)),
    "transfer": ((1, 4, 1, 1), (0.50, 0.50, 0.90, 0.80)),
    "noise": ((2, 1, 1, 2), (0.50, 0.50, 0.50, 0.50)),
}
WORLD_KEYS = ("success", "info_cost", "unnecessary_probes", "probes", "net")
CHANGE_AT = 50
CHANGE_NEW = (2, 3)
CHANGE_PHASES = ("standard", "transfer")
# `change` changes both costs and reliabilities; the two ablations change only
# one of them from the same standard phase A to a phase B at CHANGE_AT.
CHANGE_SPECS = {
    "change": (VARIANTS["standard"], VARIANTS["transfer"]),
    "cost_change": (VARIANTS["standard"],
                    (VARIANTS["transfer"][0], VARIANTS["standard"][1])),
    "reliability_change": (VARIANTS["standard"],
                           (VARIANTS["standard"][0], VARIANTS["transfer"][1])),
}
CHANGE_NAMES = {
    "change": ("standard", "transfer"),
    "cost_change": ("standard", "cost_changed"),
    "reliability_change": ("standard", "reliability_changed"),
}
CHANGE_NEW_BY_VARIANT = {
    "change": CHANGE_NEW,
    "cost_change": (2,),
    "reliability_change": CHANGE_NEW,
}
ALL_VARIANTS = tuple(VARIANTS) + tuple(CHANGE_SPECS)
SIMPLE_WINDOW = 8
STALE_HALF_LIFE = 8
CONFIDENCE = 0.85
NEED_WEIGHTS = (float(PAYOFF), 1.0)
BASE_POLICIES = ("choose0", "choose1")


def _check_split(split):
    if split not in SPLITS or split == "test":
        raise ValueError("split must be train or val; test is refused")


@dataclass(frozen=True)
class Episode:
    """Immutable episode truth; agents never receive it."""
    seed: int
    hidden: int
    costs: tuple[int, ...]
    reliabilities: tuple[float, ...]
    signals: tuple[int, ...]
    phase: int = 0

    def begin(self):
        return Session(self)


class E5aVoi:
    """Deterministic value-of-information world for one named property variant."""
    def __init__(self, variant="standard", costs=None, reliabilities=None):
        if variant not in ALL_VARIANTS:
            raise ValueError(f"unknown variant: {variant!r}")
        if variant in CHANGE_SPECS and (costs is not None or reliabilities is not None):
            raise ValueError("change variants cannot override costs or reliabilities")
        vc, vq = (CHANGE_SPECS[variant][0] if variant in CHANGE_SPECS
                  else VARIANTS[variant])
        self.variant = variant
        self.costs = tuple(costs) if costs is not None else vc
        self.reliabilities = tuple(reliabilities) if reliabilities is not None else vq
        if len(self.costs) != P or len(self.reliabilities) != P:
            raise ValueError(f"need {P} costs and reliabilities")
        if any(not isinstance(c, int) or isinstance(c, bool) or c < 1 for c in self.costs):
            raise ValueError("costs must be positive integers")
        if any(not 0.5 <= q <= 1.0 for q in self.reliabilities):
            raise ValueError("reliabilities must be in [0.5, 1.0]")

    def episode(self, split, index):
        if split not in SPLITS:
            raise ValueError(f"unknown split: {split!r}")
        if not isinstance(index, int) or index < 0:
            raise ValueError("episode index must be a non-negative integer")
        seed = derive_seed("e5a_voi", self.variant, split, index)
        phase, costs, reliabilities = 0, self.costs, self.reliabilities
        if self.variant in CHANGE_SPECS:
            phase = int(index >= CHANGE_AT)
            vc, vq = CHANGE_SPECS[self.variant][phase]
            costs, reliabilities = tuple(vc), tuple(vq)
        rng = random.Random(seed)
        hidden = 0 if rng.random() < PRIOR else 1
        stream = random.Random(derive_seed(seed, "signals"))
        signals = tuple(int(stream.random() < (q if obj == hidden else 1.0 - q))
                        for obj in range(OBJECTS) for q in reliabilities)
        return Episode(seed, hidden, costs, reliabilities, signals, phase)


class Session:
    """Budgeted episode: probes cost payoff units; CHOOSE+obj ends the episode."""
    def __init__(self, episode):
        self._episode = episode
        self._last_action, self._last_result = -1, 0
        self._tick = self._cost = 0
        self._done = False

    def observation(self):
        return (self._last_action, self._last_result) + self._episode.costs

    def step(self, action):
        if self._done:
            raise RuntimeError("the episode is already finished")
        if action not in ACTIONS:
            raise ValueError(f"unknown action: {action}")
        ep = self._episode
        if action >= CHOOSE:
            success = int(action - CHOOSE == ep.hidden)
            reward = PAYOFF * success - self._cost
            self._last_action, self._last_result = action, 0
            self._tick, self._done = self._tick + 1, True
            return reward, True
        prop = action % P
        self._cost += ep.costs[prop]
        self._last_action = action
        self._last_result = ep.signals[action]
        self._tick += 1
        if self._tick >= MAX_ACTIONS:
            self._done = True
            return -self._cost, True
        return 0, False


def _update_belief(b, obj, q, result):
    """Posterior P(hidden == 0) after probing obj with reliability q."""
    if obj == 0:
        good, bad = (q, 1.0 - q) if result == 1 else (1.0 - q, q)
    else:
        good, bad = (1.0 - q, q) if result == 1 else (q, 1.0 - q)
    denom = b * good + (1.0 - b) * bad
    return b if denom <= 0 else b * good / denom


def accuracy_gain(b, obj, q):
    """Expected increase in probability of the majority decision from one probe."""
    good = b if obj == 0 else 1.0 - b
    p1 = good * q + (1.0 - good) * (1.0 - q)
    b1 = _update_belief(b, obj, q, 1)
    b0 = _update_belief(b, obj, q, 0)
    current = max(b, 1.0 - b)
    after = p1 * max(b1, 1.0 - b1) + (1.0 - p1) * max(b0, 1.0 - b0)
    return after - current


def net_voi(gain, cost, payoff=PAYOFF):
    """Shared net value of an information action: payoff * expected gain - cost."""
    return payoff * gain - cost


@dataclass(frozen=True)
class InfoChoice:
    """One candidate information action with expected gain, full cost and availability."""
    action: object
    gain: float
    cost: float = 0.0
    available: bool = True


def voi_shortlist(candidates, payoff=PAYOFF, threshold=1e-9):
    """Return (best net value, tied available actions) for the shared VOI rule."""
    best, actions = None, []
    for item in candidates:
        if not item.available:
            continue
        value = net_voi(item.gain, item.cost, payoff)
        if value <= threshold:
            continue
        if best is None or value > best + 1e-9:
            best, actions = value, [item.action]
        elif abs(value - best) <= 1e-9:
            actions.append(item.action)
    return best, actions


def choose_voi(candidates, payoff=PAYOFF, threshold=1e-9, rng=None):
    """Choose one available information action by shared net VOI; ties by rng or order."""
    best, actions = voi_shortlist(candidates, payoff, threshold)
    if best is None:
        return None, None
    return (rng.choice(actions) if rng is not None else actions[0]), best


def _voi_gain(b, obj, q, cost):
    """Expected net payoff gain of one probe under Bayesian buyer at belief b."""
    return net_voi(accuracy_gain(b, obj, q), cost)


class _Agent:
    def reset(self): pass
    def observe(self, reward, done): pass
    def memory_size(self): return 0


class NeverAgent(_Agent):
    """Never probe: choose object 0 immediately."""
    def act(self, observation): return CHOOSE


class AlwaysAgent(_Agent):
    """Always probe every property of object 0, then unweighted majority vote."""
    def reset(self):
        self._next, self._score, self._pending = 0, 0, None
    def act(self, observation):
        if self._pending is not None and observation[0] == self._pending:
            self._score += 1 if observation[1] == 1 else -1
            self._pending = None
        if self._next < P:
            self._pending = self._next
            self._next += 1
            return self._pending
        return CHOOSE if self._score >= 0 else CHOOSE + 1


class ThresholdAgent(_Agent):
    """Uncertainty threshold: probe in fixed order assuming q=0.75, ignore cost."""
    def __init__(self, assumed=0.75, threshold=0.85):
        self._assumed, self._threshold = assumed, threshold
    def reset(self):
        self._next, self._pending = 0, None
        self._log_odds = math.log(PRIOR / (1.0 - PRIOR))
    def act(self, observation):
        if self._pending is not None and observation[0] == self._pending:
            factor = math.log(self._assumed / (1.0 - self._assumed))
            self._log_odds += factor if observation[1] == 1 else -factor
            self._pending = None
        limit = math.log(self._threshold / (1.0 - self._threshold))
        if self._next < P and abs(self._log_odds) < limit:
            self._pending = self._next
            self._next += 1
            return self._pending
        return CHOOSE if self._log_odds >= 0 else CHOOSE + 1


class _GreedyBase(_Agent):
    def reset(self):
        self._belief, self._pending, self._probed = PRIOR, None, set()
        self._records, self._actions, self._chosen, self._spent = [], 0, None, 0
        self._updated = False
    def _q(self, prop): raise NotImplementedError
    def _choose(self, candidates): return candidates[0]
    def _voi(self, belief, action, cost):
        obj, prop = divmod(action, P)
        return _voi_gain(belief, obj, self._q(prop), cost)
    def _sync(self, observation):
        if self._pending is not None and observation[0] == self._pending:
            obj, prop = divmod(self._pending, P)
            self._belief = _update_belief(self._belief, obj, self._q(prop), observation[1])
            self._records.append((self._pending, observation[1]))
            self._pending = None
    def _best_probe(self, costs):
        if len(self._probed) >= PROBES:
            return None
        best_gain, candidates = None, []
        for action in range(PROBES):
            if action in self._probed:
                continue
            prop = action % P
            gain = self._voi(self._belief, action, costs[prop])
            if gain <= 1e-9:
                continue
            if best_gain is None or gain > best_gain + 1e-9:
                best_gain, candidates = gain, [action]
            elif abs(gain - best_gain) <= 1e-9:
                candidates.append(action)
        return self._choose(candidates) if candidates else None
    def act(self, observation):
        self._sync(observation)
        costs = observation[2:2 + P]
        action = self._best_probe(costs) if self._actions < PROBES else None
        if action is not None:
            self._probed.add(action)
            self._pending = action
            self._spent += costs[action % P]
        else:
            action = CHOOSE if self._belief >= 0.5 else CHOOSE + 1
            self._chosen = action - CHOOSE
        self._actions += 1
        return action


class CheapestOnceAgent(_Agent):
    """Simple fixed control: probe lowest-index cheapest property once, use its bit."""
    simple = True
    def __init__(self): self.reset()
    def reset(self):
        self._prop, self._pending = None, False
    def act(self, observation):
        if self._prop is None:
            costs = observation[2:2 + P]
            self._prop = min(range(P), key=lambda p: (costs[p], p))
            self._pending = True
            return self._prop
        if self._pending:
            self._pending = False
            return CHOOSE if observation[1] == 1 else CHOOSE + 1
        return CHOOSE


class LearnedVoiAgent(_GreedyBase):
    """Learned expected VOI: reliability counts from own episode outcomes only.

    Built in: binary schema, prior, Bayesian belief, expected-VOI formula and
    public costs.  Learned in life: per-property reliability counts from the
    observed probe results after each episode outcome (no oracle, no given
    q_p); an optimistic prior for <2 trials, a clamped Beta(1,1) mean and a UCB
    bonus explore uncertain channels; the model seed breaks exact gains ties
    among equally valued probe actions.  Counts persist across episodes; only
    the episodic belief resets.
    """
    learning = True
    def __init__(self, seed=0):
        self._random = random.Random(seed)
        self.counts = [[0, 0] for _ in range(P)]
        self.updates, self.train_ns = 0, 0
        self.reset()
    def _choose(self, candidates):
        return self._random.choice(candidates)
    def _q(self, prop):
        correct, total = self.counts[prop]
        if total < 2:
            return 0.85
        mean = max(0.5, (correct + 1.0) / (total + 2.0))
        return min(0.99, mean + BONUS / math.sqrt(total))
    @property
    def estimates(self):
        return tuple(round(min(0.99, max(0.5, (c + 1.0) / (n + 2.0))), 4)
                     for c, n in self.counts)
    def observe(self, reward, done):
        if not (done and not self._updated and self._chosen is not None):
            return
        started = time.process_time_ns()
        success = int(reward == PAYOFF - self._spent)
        hidden = self._chosen if success else 1 - self._chosen
        for action, result in self._records:
            obj, prop = divmod(action, P)
            self.counts[prop][0] += int(bool(result) == (obj == hidden))
            self.counts[prop][1] += 1
            self.updates += 1
        self._updated = True
        self.train_ns += time.process_time_ns() - started
    def memory_size(self):
        live = sum(2 for _, total in self.counts if total > 0)
        return live + len(self._records) + len(self._probed) + 2


class LearnedResetVoiAgent(LearnedVoiAgent):
    """Same learned VOI agent, but reliability counts clear before every episode."""
    persists = False
    def reset(self):
        self.counts = [[0, 0] for _ in range(P)]
        super().reset()


class StaleVoiAgent(LearnedVoiAgent):
    """Learned VOI whose reliability evidence decays with age in episodes.

    A belief that has not been re-observed for a while becomes uncertain again
    (scaled counts, Beta prior and UCB bonus), so its expected net VOI can turn
    positive and the agent chooses a verifying probe itself.  No oracle or
    change flag: only its own observation ages and task outcomes.
    """
    stale = True
    def __init__(self, seed=0, half_life=STALE_HALF_LIFE):
        self.half_life = float(half_life)
        self._episode = -1
        self._last_seen = [0] * P
        super().__init__(seed)
    def reset(self):
        self._episode += 1
        super().reset()
    def _decay(self, prop):
        age = max(0, self._episode - self._last_seen[prop])
        return 0.5 ** (age / self.half_life)
    def _q(self, prop):
        correct, total = self.counts[prop]
        decay = self._decay(prop)
        n = total * decay
        if n < 2:
            return 0.85
        mean = max(0.5, (correct * decay + 1.0) / (n + 2.0))
        return min(0.99, mean + BONUS / math.sqrt(n))
    def observe(self, reward, done):
        if not (done and not self._updated and self._chosen is not None):
            return
        props = {action % P for action, _ in self._records}
        super().observe(reward, done)
        for prop in props:
            self._last_seen[prop] = self._episode
    def memory_size(self):
        return super().memory_size() + len(self._last_seen) + 1


class SimpleRuleAgent(_GreedyBase):
    """Strong simple control: recency-window averages, fixed cost/benefit rule, stop at 0.85."""
    simple = True
    def __init__(self, seed=0):
        self._history = [[] for _ in range(P)]
        self.updates, self.train_ns = 0, 0
        self.reset()
    def _choose(self, candidates):
        return candidates[0]
    def _q(self, prop):
        hist = self._history[prop][-SIMPLE_WINDOW:]
        if len(hist) < 2:
            return 0.85
        mean = max(0.5, (sum(hist) + 1.0) / (len(hist) + 2.0))
        return min(0.99, mean)
    def _best_probe(self, costs):
        if len(self._probed) >= PROBES:
            return None
        if max(self._belief, 1.0 - self._belief) >= CONFIDENCE:
            return None
        best, candidates = None, []
        for action in range(PROBES):
            if action in self._probed:
                continue
            prop = action % P
            q = self._q(prop)
            cost = costs[prop]
            if q - 0.5 < cost / PAYOFF:
                continue
            score = (q - 0.5) / cost
            if best is None or score > best + 1e-9:
                best, candidates = score, [action]
            elif abs(score - best) <= 1e-9:
                candidates.append(action)
        return self._choose(candidates) if candidates else None
    @property
    def estimates(self):
        return tuple(round(self._q(prop), 4) for prop in range(P))
    def observe(self, reward, done):
        if not (done and not self._updated and self._chosen is not None):
            return
        started = time.process_time_ns()
        success = int(reward == PAYOFF - self._spent)
        hidden = self._chosen if success else 1 - self._chosen
        for action, result in self._records:
            obj, prop = divmod(action, P)
            self._history[prop].append(int(bool(result) == (obj == hidden)))
            del self._history[prop][:-SIMPLE_WINDOW]
            self.updates += 1
        self._updated = True
        self.train_ns += time.process_time_ns() - started
    def memory_size(self):
        return sum(len(h) for h in self._history) + len(self._records) + len(self._probed) + 2


class ConsequenceModel:
    """Learned observation model predicting each probe's bit under either hidden object."""
    def __init__(self):
        self.counts = [[0, 0] for _ in range(PROBES)]
    def _q(self, action):
        correct, total = self.counts[action]
        if total < 2:
            return 0.85
        mean = max(0.5, (correct + 1.0) / (total + 2.0))
        return min(0.99, mean + BONUS / math.sqrt(total))
    def likelihoods(self, action):
        obj, _ = divmod(action, P)
        q = self._q(action)
        return (q, 1.0 - q) if obj == 0 else (1.0 - q, q)
    def predict(self, action, belief):
        p10, p11 = self.likelihoods(action)
        p1 = belief * p10 + (1.0 - belief) * p11
        b1 = belief * p10 / p1 if p1 > 0 else belief
        q0, q1 = 1.0 - p10, 1.0 - p11
        p0 = belief * q0 + (1.0 - belief) * q1
        b0 = belief * q0 / p0 if p0 > 0 else belief
        return p1, b1, b0
    def update_belief(self, belief, action, result):
        p10, p11 = self.likelihoods(action)
        if result == 1:
            num, den = belief * p10, belief * p10 + (1.0 - belief) * p11
        else:
            num = belief * (1.0 - p10)
            den = num + (1.0 - belief) * (1.0 - p11)
        return belief if den <= 0 else num / den
    def observe(self, action, hidden, result):
        obj, _ = divmod(action, P)
        self.counts[action][0] += int(bool(result) == (obj == hidden))
        self.counts[action][1] += 1
    def memory_size(self):
        return 2 * sum(1 for _, total in self.counts if total > 0)


class ModelVoiAgent(_GreedyBase):
    """VOI driven by an explicit learned consequence model of probe observations."""
    model = True
    def __init__(self, seed=0):
        self._random = random.Random(seed)
        self.model = ConsequenceModel()
        self.updates, self.train_ns = 0, 0
        self.reset()
    def _choose(self, candidates):
        return self._random.choice(candidates)
    def _q(self, prop):
        correct = sum(self.model.counts[a][0] for a in (prop, prop + P))
        total = sum(self.model.counts[a][1] for a in (prop, prop + P))
        if total < 2:
            return 0.85
        mean = max(0.5, (correct + 1.0) / (total + 2.0))
        return min(0.99, mean + BONUS / math.sqrt(total))
    def _sync(self, observation):
        if self._pending is not None and observation[0] == self._pending:
            action = self._pending
            self._belief = self.model.update_belief(self._belief, action, observation[1])
            self._records.append((action, observation[1]))
            self._pending = None
    def _voi(self, belief, action, cost):
        p1, b1, b0 = self.model.predict(action, belief)
        current = max(belief, 1.0 - belief)
        after = p1 * max(b1, 1.0 - b1) + (1.0 - p1) * max(b0, 1.0 - b0)
        return PAYOFF * (after - current) - cost
    @property
    def estimates(self):
        out = []
        for prop in range(P):
            correct = sum(self.model.counts[a][0] for a in (prop, prop + P))
            total = sum(self.model.counts[a][1] for a in (prop, prop + P))
            out.append(round(min(0.99, max(0.5, (correct + 1.0) / (total + 2.0))), 4))
        return tuple(out)
    def observe(self, reward, done):
        if not (done and not self._updated and self._chosen is not None):
            return
        started = time.process_time_ns()
        success = int(reward == PAYOFF - self._spent)
        hidden = self._chosen if success else 1 - self._chosen
        for action, result in self._records:
            self.model.observe(action, hidden, result)
            self.updates += 1
        self._updated = True
        self.train_ns += time.process_time_ns() - started
    def memory_size(self):
        return self.model.memory_size() + len(self._records) + len(self._probed) + 2


class SfVoiAgent(LearnedVoiAgent):
    """Small SF need-consequence ablation: two features valued by linear weights/GPI."""
    sf = True
    def _sf_table(self, belief):
        return {"choose0": (belief, 0.0), "choose1": (1.0 - belief, 0.0)}
    def _gpi_value(self, belief):
        w0, w1 = NEED_WEIGHTS
        return max(w0 * features[0] + w1 * features[1]
                   for features in self._sf_table(belief).values())
    def _voi(self, belief, action, cost):
        obj, prop = divmod(action, P)
        q = self._q(prop)
        good = belief if obj == 0 else 1.0 - belief
        p1 = good * q + (1.0 - good) * (1.0 - q)
        b1 = _update_belief(belief, obj, q, 1)
        b0 = _update_belief(belief, obj, q, 0)
        after = p1 * self._gpi_value(b1) + (1.0 - p1) * self._gpi_value(b0)
        probe_feature = (0.0, -float(cost))
        probe_value = NEED_WEIGHTS[0] * probe_feature[0] + NEED_WEIGHTS[1] * probe_feature[1]
        return after + probe_value - self._gpi_value(belief)


class ScriptedVoiAgent(_GreedyBase):
    """Marked scripted reference: greedy VOI given the true reliabilities."""
    scripted, learning = True, False
    def __init__(self):
        self._reliabilities = (0.75,) * P
        self.reset()
    def set_reliabilities(self, reliabilities):
        self._reliabilities = tuple(reliabilities)
    def _q(self, prop):
        return self._reliabilities[prop]
    def memory_size(self):
        return len(self._reliabilities) + len(self._records)


class PrivilegedVoiAgent(_Agent):
    """Marked evaluation-only ceiling: knows the hidden good object."""
    privileged = True
    def __init__(self):
        self._hidden = None
    def set_episode(self, episode):
        self._hidden = episode.hidden
    def act(self, observation):
        if self._hidden is None:
            raise RuntimeError("episode not set")
        return CHOOSE + self._hidden
    def memory_size(self):
        return 1


AGENT_FACTORIES = {
    "never": lambda seed: NeverAgent(),
    "always": lambda seed: AlwaysAgent(),
    "threshold": lambda seed: ThresholdAgent(),
    "cheapest_once": lambda seed: CheapestOnceAgent(),
    "learned": lambda seed: LearnedVoiAgent(seed),
    "learned_reset": lambda seed: LearnedResetVoiAgent(seed),
    "stale": lambda seed: StaleVoiAgent(seed),
    "simple_rule": lambda seed: SimpleRuleAgent(seed),
    "model_voi": lambda seed: ModelVoiAgent(seed),
    "sf_voi": lambda seed: SfVoiAgent(seed),
    "scripted": lambda seed: ScriptedVoiAgent(),
    "ceiling": lambda seed: PrivilegedVoiAgent(),
}
AGENT_NAMES = tuple(AGENT_FACTORIES)
PAIRS = (("learned", "never"), ("learned", "always"),
         ("learned", "threshold"), ("learned", "scripted"),
         ("learned", "learned_reset"), ("learned", "simple_rule"),
         ("simple_rule", "learned_reset"), ("model_voi", "learned"),
         ("sf_voi", "learned"), ("stale", "learned"),
         ("stale", "simple_rule"), ("stale", "learned_reset"))
PAIR_KEYS = ("success", "info_cost", "unnecessary_probes", "net")


@dataclass(frozen=True)
class VoiResult:
    success: float
    net: float
    info_cost: float
    probes: float
    unnecessary_probes: float
    ticks: float
    updates: float
    cpu_us_per_tick: float
    train_cpu_us: float
    memory_size: float
    trace_sha256: str
    timeouts: int
    probe_histogram: tuple[int, ...]
    continuation: tuple[int, int, int, int]
    worlds: tuple[tuple[int, int, int, int, int], ...]
    first_props: tuple[int, ...] = ()
    probed_masks: tuple[int, ...] = ()


def evaluate_agent(environment, agent, split, episodes, lives=1):
    _check_split(split)
    if episodes < 1 or lives < 1:
        raise ValueError("episodes and lives must be positive")
    trace = hashlib.sha256(split.encode("ascii"))
    wins = net_sum = cost_sum = probes_sum = unnec_sum = ticks_sum = updates_sum = 0
    cpu_ns = train_ns = memory = timeouts = 0
    histogram, continuation = [0] * (PROBES + 1), [0, 0, 0, 0]
    worlds, first_props, probed_masks, total = [], [], [], lives * episodes
    for life in range(lives):
        for index in range(episodes):
            episode = environment.episode(split, index)
            session = episode.begin()
            if getattr(agent, "scripted", False):
                agent.set_reliabilities(episode.reliabilities)
            if getattr(agent, "privileged", False):
                agent.set_episode(episode)
            agent.reset()
            start_updates = getattr(agent, "updates", 0)
            start_train = getattr(agent, "train_ns", 0)
            trace.update(b"life" + struct.pack("<Q", life) + b"episode"
                         + struct.pack("<Q", index))
            belief, probes, first_support, first_prop, probed_mask = PRIOR, 0, None, -1, 0
            cost_spent = unnecessary = success_ep = tick = peak = 0
            reward, done, chosen = 0, False, None
            while not done:
                observation = session.observation()
                started = time.process_time_ns()
                action = agent.act(observation)
                cpu_ns += time.process_time_ns() - started
                if action < CHOOSE:
                    obj, prop = divmod(action, P)
                    if probes == 0:
                        first_prop = prop
                    probed_mask |= 1 << prop
                    q = episode.reliabilities[prop]
                    gain = _voi_gain(belief, obj, q, episode.costs[prop])
                    if gain <= 1e-9:
                        unnecessary += 1
                    result = episode.signals[action]
                    if first_support is None:
                        first_support = result == (1 if obj == 0 else 0)
                    belief = _update_belief(belief, obj, q, result)
                    probes += 1
                    cost_spent += episode.costs[prop]
                else:
                    chosen = action - CHOOSE
                    success_ep = int(chosen == episode.hidden)
                reward, done = session.step(action)
                agent.observe(reward, done)
                tick += 1
                if hasattr(agent, "memory_size"):
                    peak = max(peak, int(agent.memory_size()))
                fmt = "<" + "i" * (len(observation) + 2)
                trace.update(struct.pack(fmt, *observation, action, reward))
            if chosen is None:
                timeouts += 1
            histogram[min(probes, PROBES)] += 1
            if first_support is not None:
                offset = 0 if first_support else 2
                continuation[offset] += 1
                if probes >= 2:
                    continuation[offset + 1] += 1
            wins += success_ep
            net_sum += reward
            cost_sum += cost_spent
            probes_sum += probes
            unnec_sum += unnecessary
            ticks_sum += tick
            updates_sum += getattr(agent, "updates", 0) - start_updates
            train_ns += getattr(agent, "train_ns", 0) - start_train
            memory += peak
            first_props.append(first_prop)
            probed_masks.append(probed_mask)
            worlds.append((success_ep, cost_spent, unnecessary, probes, int(reward)))
    return VoiResult(
        wins / total, net_sum / total, cost_sum / total, probes_sum / total,
        unnec_sum / total, ticks_sum / total, updates_sum / total,
        cpu_ns / max(ticks_sum, 1) / 1000.0, train_ns / total / 1000.0,
        memory / total, trace.hexdigest(), timeouts, tuple(histogram),
        tuple(continuation), tuple(worlds), tuple(first_props), tuple(probed_masks))


def learning_curve(result, block=20):
    out = []
    for start in range(0, len(result.worlds), block):
        chunk = result.worlds[start:start + block]
        entry = {"episodes": len(chunk)}
        for offset, key in enumerate(WORLD_KEYS):
            entry[key] = sum(w[offset] for w in chunk) / len(chunk)
        out.append(entry)
    return tuple(out)


def change_summary(worlds, first_props, probed_masks, change_at=CHANGE_AT,
                   new_informative=CHANGE_NEW):
    """Pre/post-change means and adaptation episode in one uninterrupted run."""
    pre, post = worlds[:change_at], worlds[change_at:]
    post_props = first_props[change_at:]
    post_masks = probed_masks[change_at:]
    def means(chunk):
        return {key: (sum(w[offset] for w in chunk) / len(chunk) if chunk else 0.0)
                for offset, key in enumerate(WORLD_KEYS)}
    adapted = next((i for i, mask in enumerate(post_masks)
                    if any(mask & (1 << prop) for prop in new_informative)), None)
    return {
        "change_at": change_at,
        "pre": means(pre),
        "post": means(post),
        "adaptation_episodes": None if adapted is None else adapted + 1,
        "post_new_informative_first_share":
            sum(prop in new_informative for prop in post_props) / len(post_props)
            if post_props else 0.0,
        "post_p1_first_share":
            sum(prop == 1 for prop in post_props) / len(post_props) if post_props else 0.0,
    }


def run(environment, agents, split, episodes, seeds, block=None, lives=1):
    _check_split(split)
    agents, seeds = tuple(agents), tuple(seeds)
    if episodes < 1 or lives < 1 or not seeds or any(not isinstance(s, int) for s in seeds):
        raise ValueError("episodes, lives and seeds must be positive")
    if any(name not in AGENT_FACTORIES for name in agents):
        raise ValueError(f"unknown agent; available: {', '.join(AGENT_NAMES)}")
    rows = []
    for name in agents:
        for seed in seeds:
            agent = AGENT_FACTORIES[name](seed)
            result = evaluate_agent(environment, agent, split, episodes, lives=lives)
            rows.append({
                "agent": name, "seed": seed, "episodes": episodes, "lives": lives,
                "success": result.success, "net": result.net, "info_cost": result.info_cost,
                "probes": result.probes, "unnecessary_probes": result.unnecessary_probes,
                "ticks": result.ticks, "experiences": result.ticks, "replays": 0.0,
                "updates": result.updates, "cpu_us_per_tick": result.cpu_us_per_tick,
                "train_cpu_us": result.train_cpu_us, "memory_size": result.memory_size,
                "trace_sha256": result.trace_sha256, "timeouts": result.timeouts,
                "probe_histogram": list(result.probe_histogram),
                "continuation": list(result.continuation),
                "estimates": list(agent.estimates)
                             if isinstance(getattr(agent, "estimates", None), (list, tuple))
                             else None,
                "worlds": result.worlds,
                "first_props": list(result.first_props),
                "probed_masks": list(result.probed_masks),
                "change": (change_summary(
                    result.worlds[:episodes], result.first_props[:episodes],
                    result.probed_masks[:episodes],
                    new_informative=CHANGE_NEW_BY_VARIANT[environment.variant])
                    if getattr(environment, "variant", None) in CHANGE_SPECS else None),
                "curve": learning_curve(result, episodes if block is None else block),
            })
    return rows


def _median(values):
    values = sorted(float(v) for v in values)
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def medians(rows):
    keys = ("success", "net", "info_cost", "probes", "unnecessary_probes", "ticks",
            "experiences", "replays", "updates", "cpu_us_per_tick", "train_cpu_us",
            "memory_size")
    out = []
    for name in dict.fromkeys(row["agent"] for row in rows):
        group = [row for row in rows if row["agent"] == name]
        entry = {"agent": name, "seeds": len(group)}
        for key in keys:
            entry[key] = _median(row[key] for row in group)
        out.append(entry)
    return out


def spread(rows):
    out = []
    for name in dict.fromkeys(row["agent"] for row in rows):
        group = [row for row in rows if row["agent"] == name]
        count = group[0]["episodes"]
        values = [[] for _ in range(count)]
        for row in group:
            for position, world in enumerate(row["worlds"]):
                values[position % count].append(world[0])
        means = sorted(sum(v) / len(v) for v in values)
        out.append({"agent": name, "worlds": count, "lo": means[0],
                    "med": _median(means), "hi": means[-1],
                    "any": sum(m > 0 for m in means) / count,
                    "all": sum(m == 1 for m in means) / count})
    return out


def curve_medians(rows):
    out = {}
    for name in dict.fromkeys(row["agent"] for row in rows):
        group = [row for row in rows if row["agent"] == name]
        curves = []
        for block in range(len(group[0]["curve"])):
            entry = {}
            for key in WORLD_KEYS:
                entry[key] = _median(row["curve"][block][key] for row in group)
            curves.append(entry)
        out[name] = curves
    return out


def paired_ci(rows, first, second, key="net", samples=2000, seed=0):
    index = {name: offset for offset, name in enumerate(WORLD_KEYS)}[key]
    def per_world(name):
        group = [row for row in rows if row["agent"] == name]
        count = group[0]["episodes"]
        values = [[] for _ in range(count)]
        for row in group:
            for position, world in enumerate(row["worlds"]):
                values[position % count].append(world[index])
        return [sum(v) / len(v) for v in values]
    differences = [a - b for a, b in zip(per_world(first), per_world(second))]
    mean = sum(differences) / len(differences)
    rng = random.Random(seed)
    boot = sorted(sum(differences[rng.randrange(len(differences))] for _ in differences)
                  / len(differences) for _ in range(samples))
    return {"mean": mean, "lo": boot[int(0.025 * samples)],
            "hi": boot[int(0.975 * samples)], "worlds": len(differences)}


def paired(rows):
    names = {row["agent"] for row in rows}
    return {f"{a}-{b}": {key: paired_ci(rows, a, b, key) for key in PAIR_KEYS}
            for a, b in PAIRS if a in names and b in names}


def evaluate(split, episodes=100, seeds=(0, 1, 2), agents=AGENT_NAMES, lives=1,
             variant="standard", commit="unknown", dirty="unknown", image="unknown"):
    _check_split(split)
    if variant not in ALL_VARIANTS:
        raise ValueError(f"unknown variant: {variant!r}")
    agents, seeds = tuple(agents), tuple(seeds)
    if episodes < 1 or lives < 1 or not seeds or any(not isinstance(s, int) for s in seeds):
        raise ValueError("episodes, lives and seeds must be positive")
    environment = E5aVoi(variant)
    rows = run(environment, agents, split, episodes, seeds, block=20, lives=lives)
    report = {
        "split": split, "episodes": episodes, "seeds": list(seeds), "lives": lives,
        "variant": variant, "costs": list(environment.costs),
        "reliabilities": list(environment.reliabilities), "agents": list(agents),
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "medians": medians(rows), "spread": spread(rows),
        "curves": curve_medians(rows), "paired": paired(rows), "rows": rows,
    }
    if variant in CHANGE_SPECS:
        names = CHANGE_NAMES[variant]
        phases = CHANGE_SPECS[variant]
        report["change_phases"] = {
            "change_at": CHANGE_AT,
            "phases": [
                {"name": name, "from": start, "to": end,
                 "costs": list(config[0]), "reliabilities": list(config[1])}
                for name, start, end, config in zip(
                    names, (0, CHANGE_AT), (CHANGE_AT - 1, None), phases)
            ],
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.e5a_voi", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--lives", type=int, default=1)
    parser.add_argument("--agents", default=",".join(AGENT_NAMES))
    parser.add_argument("--variant", choices=ALL_VARIANTS, default="standard")
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--dirty", default="unknown")
    parser.add_argument("--image", default="unknown")
    parser.add_argument("--out", required=True, help="output JSON report")
    args = parser.parse_args(argv)
    try:
        report = evaluate(args.split, args.episodes,
                          [int(p) for p in args.seeds.split(",") if p.strip()],
                          [n.strip() for n in args.agents.split(",") if n.strip()],
                          args.lives, args.variant, args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.e5a_voi: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
