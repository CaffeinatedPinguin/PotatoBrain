"""ab1: discovery of shared material properties from behaviour and transfer to new objects.

Objects have a visible appearance and a hidden material class.  Only the reaction of an
object to two probe actions is observable; the two bits form a material's behaviour
signature.  A task need is an abstract code; its satisfying signature is learned only
from task reward.  A resident clusters observed objects by signature/prototype,
associates needs with prototypes, and transfers that representation to unseen objects.
Controls: appearance-keyed property memory, no transfer (appearance lookup), random
grouping and a marked provided-property ceiling.  ``val`` only; ``test`` is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import resource
import struct
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

from .env import SPLITS, derive_seed
from .e5a_voi import (PAYOFF as VOI_PAYOFF, LearnedVoiAgent,
                      _update_belief, _voi_gain, accuracy_gain, choose_voi, InfoChoice)
from .skill_analogy import _ints

OBJECTS, MATERIALS, PROBES = 4, 4, 2
SIGNATURES = tuple((material >> 1, material & 1) for material in range(MATERIALS))
CHOOSE_BASE = OBJECTS * PROBES
ACTIONS = CHOOSE_BASE + OBJECTS
BUDGET = OBJECTS + 1
EXPERIENCE_LOOKS = 8
EXPERIENCE, TRANSFER = 24, 8
KINDS = ("same_look", "new_look", "trap")
OBSERVATION_SIZE = OBJECTS + 1 + 3 + 1
NOISE, DROPOUT = 0.15, 0.15
NEW_EPISODES, SUCCESS_STREAK = 40, 3
FRESH_BASE = 10_000_000


@dataclass(frozen=True)
class Episode:
    kind: str
    need: int
    appearances: tuple[int, ...]
    materials: tuple[int, ...]
    target_material: int
    index: int
    noise: float = 0.0
    dropout: float = 0.0
    noise_seed: int = 0

    def __post_init__(self):
        for name, value in (("noise", self.noise), ("dropout", self.dropout)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not 0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be a probability in [0, 1]")
        if self.noise + self.dropout > 1.0 + 1e-12:
            raise ValueError("noise + dropout must not exceed 1")

    def begin(self):
        return Session(self)


class Session:
    """Budgeted object-choice episode; agents receive observations only."""

    def __init__(self, episode):
        self._episode, self._tick, self._done = episode, 0, False
        self._last = (-1, -1, -1)
        self._reaction_rng = (random.Random(episode.noise_seed)
                              if episode.noise or episode.dropout else None)

    def observation(self):
        return (self._episode.appearances + (self._episode.need,)
                + self._last + (BUDGET - self._tick,))

    def step(self, action):
        if self._done:
            raise RuntimeError("the episode is already finished")
        if not isinstance(action, int) or isinstance(action, bool) or not 0 <= action < ACTIONS:
            raise ValueError(f"unknown action: {action}")
        episode, reward = self._episode, 0
        if action < CHOOSE_BASE:
            obj, probe = divmod(action, PROBES)
            reaction = SIGNATURES[episode.materials[obj]][probe]
            if self._reaction_rng is not None:
                roll = self._reaction_rng.random()
                if roll < episode.dropout:
                    reaction = -1
                elif roll < episode.dropout + episode.noise:
                    reaction = 1 - reaction
            self._last = (obj, probe, reaction)
            done = self._tick + 1 >= BUDGET
        else:
            obj = action - CHOOSE_BASE
            reward = int(episode.materials[obj] == episode.target_material)
            self._last, done = (obj, PROBES, -1), True
        self._tick += 1
        self._done = done
        return reward, done


def _episode(kind, need, appearances, materials, target, index):
    return Episode(kind, need, tuple(appearances), tuple(materials), target, index)


def _material_for_need(rng):
    need_of_material = list(range(MATERIALS))
    rng.shuffle(need_of_material)
    material_for_need = [None] * MATERIALS
    for material, need in enumerate(need_of_material):
        material_for_need[need] = material
    return material_for_need


def _world(split, index):
    seed = derive_seed("skill-abstraction", split, index)
    rng = random.Random(seed)
    material_for_need = _material_for_need(rng)
    fresh_per_kind = {"same_look": OBJECTS - 1, "new_look": OBJECTS, "trap": 2}
    fresh_count = TRANSFER * sum(fresh_per_kind.values())
    ids = rng.sample(range(1, 10_000_000), EXPERIENCE_LOOKS + fresh_count)
    exp_looks = tuple(ids[:EXPERIENCE_LOOKS])
    fresh = iter(ids[EXPERIENCE_LOOKS:])
    exp_materials = [material for material in range(MATERIALS) for _ in range(2)]
    rng.shuffle(exp_materials)
    exp_material = dict(zip(exp_looks, exp_materials))
    experience = []
    exp_rng = random.Random(derive_seed(seed, "experience"))
    for i in range(EXPERIENCE):
        need = exp_rng.randrange(MATERIALS)
        target = material_for_need[need]
        target_looks = [a for a in exp_looks if exp_material[a] == target]
        chosen = [exp_rng.choice(target_looks)]
        others = [a for a in exp_rng.sample(list(exp_looks), len(exp_looks))
                  if a != chosen[0]]
        chosen += others[: OBJECTS - 1]
        exp_rng.shuffle(chosen)
        experience.append(_episode("experience", need, chosen,
                                   [exp_material[a] for a in chosen], target, i))
    transfer = []
    for kind in KINDS:
        rng = random.Random(derive_seed(seed, "transfer", kind))
        for i in range(TRANSFER):
            need = rng.randrange(MATERIALS)
            target = material_for_need[need]
            if kind == "same_look":
                target_looks = [a for a in exp_looks if exp_material[a] == target]
                chosen = [rng.choice(target_looks)]
                materials = [exp_material[chosen[0]]]
                chosen += [next(fresh) for _ in range(OBJECTS - 1)]
                materials += [rng.randrange(MATERIALS) for _ in range(OBJECTS - 1)]
            elif kind == "new_look":
                chosen = [next(fresh) for _ in range(OBJECTS)]
                materials = list(range(MATERIALS))
                rng.shuffle(materials)
            else:
                trap_looks = [a for a in exp_looks if exp_material[a] == target]
                target_look, other = next(fresh), next(fresh)
                other_material = rng.choice([m for m in range(MATERIALS)
                                             if m != target])
                replace = [m for m in range(MATERIALS) if m != target]
                rng.shuffle(replace)
                chosen = trap_looks + [target_look, other]
                materials = [replace[0], replace[1], target, other_material]
                order = list(range(OBJECTS))
                rng.shuffle(order)
                chosen = [chosen[j] for j in order]
                materials = [materials[j] for j in order]
            transfer.append(_episode(kind, need, chosen, materials, target, i))
    order_rng = random.Random(derive_seed(seed, "order"))
    order_rng.shuffle(transfer)
    return tuple(experience), tuple(transfer)


def episodes(split, index):
    """The experience and transfer episode stream of one independent life."""
    if split not in SPLITS or split == "test":
        raise ValueError("abstraction runs on val (or train), never test")
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("world index must be non-negative")
    return _world(split, index)


class BaseAgent:
    provided = False
    privileged = False

    def reset_life(self):
        pass

    def reset(self):
        pass

    def observe(self, reward, done):
        pass

    def memory_size(self):
        return 0


class PrototypeAgent(BaseAgent):
    """One mechanism: online behaviour-signature prototypes + reward-linked need map."""

    def __init__(self, seed=0):
        self._seed, self._rng = seed, random.Random(seed)
        self.prototypes, self.need_sig, self.need_excluded = set(), {}, {}
        self.updates, self.train_ns = 0, 0
        self.prototype_updates = self.need_updates = 0
        self.reset()

    def reset_life(self):
        self._rng = random.Random(self._seed)
        self.prototypes, self.need_sig, self.need_excluded = set(), {}, {}
        self.updates, self.train_ns = 0, 0
        self.prototype_updates = self.need_updates = 0
        self.reset()

    def reset(self):
        self._partial = [{} for _ in range(OBJECTS)]
        self._appearances = (-1,) * OBJECTS
        self._need, self._steps_left = -1, 0
        self._taken, self._chosen_sig = None, None

    def _tie(self, options):
        options = tuple(options)
        return options[0] if len(options) == 1 else self._rng.choice(options)

    def _after_probe(self, obj):
        pass

    def _record_reaction(self, obj, probe, bit):
        self._partial[obj][probe] = bit
        if len(self._partial[obj]) == PROBES:
            signature = (self._partial[obj][0], self._partial[obj][1])
            if signature not in self.prototypes:
                started = time.process_time_ns()
                self.prototypes.add(signature)
                self.prototype_updates += 1
                self.updates += 1
                self.train_ns += time.process_time_ns() - started
        self._after_probe(obj)

    def _known_sig(self, obj):
        partial = self._partial[obj]
        if len(partial) == PROBES:
            return (partial[0], partial[1])
        return None

    def _take_choice(self, obj):
        self._taken = CHOOSE_BASE + obj
        self._chosen_sig = self._known_sig(obj)
        return self._taken

    def _pick_probe(self, acts, target):
        scores = {a: sum(1 for proto in self.prototypes if proto[a] == target[a])
                  for a in acts}
        low = min(scores.values())
        return self._tie([a for a in acts if scores[a] == low])

    def _ingest(self, observation):
        self._appearances = tuple(observation[:OBJECTS])
        self._need = observation[OBJECTS]
        last_obj, last_probe, last_reaction = observation[OBJECTS + 1: OBJECTS + 4]
        self._steps_left = observation[OBJECTS + 4]
        if last_obj >= 0 and last_probe in range(PROBES) and last_reaction in (0, 1):
            self._record_reaction(last_obj, last_probe, last_reaction)

    def act(self, observation):
        self._ingest(observation)
        self._taken, self._chosen_sig = None, None
        need = self._need
        target = self.need_sig.get(need)
        excluded = self.need_excluded.get(need, set())
        if target is not None:
            confirmed = [i for i in range(OBJECTS) if self._known_sig(i) == target]
            if confirmed:
                return self._take_choice(self._tie(confirmed))
            viable = []
            for i in range(OBJECTS):
                if self._known_sig(i) is not None:
                    continue
                if all(self._partial[i][a] == target[a] for a in self._partial[i]):
                    viable.append(i)
            if self._steps_left > 1 and viable:
                partial = [i for i in viable if self._partial[i]]
                obj = self._tie(partial or viable)
                acts = [a for a in range(PROBES) if a not in self._partial[obj]]
                if acts:
                    return obj * PROBES + self._pick_probe(acts, target)
            return self._take_choice(self._tie(viable or list(range(OBJECTS))))
        known = [i for i in range(OBJECTS)
                 if (sig := self._known_sig(i)) is not None and sig not in excluded]
        if known:
            return self._take_choice(self._tie(known))
        incomplete = [i for i in range(OBJECTS)
                      if self._known_sig(i) is None and len(self._partial[i]) < PROBES]
        if self._steps_left > 1 and incomplete:
            obj = self._tie(incomplete)
            acts = [a for a in range(PROBES) if a not in self._partial[obj]]
            if acts:
                return obj * PROBES + self._tie(acts)
        return self._take_choice(self._tie(list(range(OBJECTS))))

    def observe(self, reward, done):
        if (not done or self._taken is None or self._taken < CHOOSE_BASE
                or self._chosen_sig is None):
            return
        need, signature = self._need, self._chosen_sig
        if reward == 1:
            if self.need_sig.get(need) != signature:
                started = time.process_time_ns()
                self.need_sig[need] = signature
                self.need_excluded.get(need, set()).discard(signature)
                self.need_updates += 1
                self.updates += 1
                self.train_ns += time.process_time_ns() - started
        elif self.need_sig.get(need) != signature:
            excluded = self.need_excluded.setdefault(need, set())
            if signature not in excluded:
                started = time.process_time_ns()
                excluded.add(signature)
                self.need_updates += 1
                self.updates += 1
                self.train_ns += time.process_time_ns() - started

    def memory_size(self):
        return (len(self.prototypes) + len(self.need_sig)
                + sum(len(values) for values in self.need_excluded.values())
                + sum(len(partial) for partial in self._partial))


class NoPrototypeSetAgent(PrototypeAgent):
    """Ablation: same need map/reward learning and probing, no stored prototype set."""

    def _record_reaction(self, obj, probe, bit):
        self._partial[obj][probe] = bit
        self._after_probe(obj)


class AppearanceMemoryAgent(PrototypeAgent):
    """Current solution: recall property by appearance and trust it without probing."""

    def __init__(self, seed=0):
        self.appearance_sig, self.appearance_updates = {}, 0
        super().__init__(seed)

    def reset_life(self):
        self.appearance_sig, self.appearance_updates = {}, 0
        super().reset_life()

    def _known_sig(self, obj):
        appearance = self._appearances[obj] if obj < len(self._appearances) else -1
        if appearance in self.appearance_sig:
            return self.appearance_sig[appearance]
        return super()._known_sig(obj)

    def _after_probe(self, obj):
        appearance = self._appearances[obj] if obj < len(self._appearances) else -1
        if appearance in (-1,) or appearance in self.appearance_sig:
            return
        signature = super()._known_sig(obj)
        if signature is not None:
            started = time.process_time_ns()
            self.appearance_sig[appearance] = signature
            self.appearance_updates += 1
            self.updates += 1
            self.train_ns += time.process_time_ns() - started

    def memory_size(self):
        return super().memory_size() + len(self.appearance_sig)


class RandomGroupingAgent(PrototypeAgent):
    """Control: group observed objects by random 2-bit labels instead of reactions."""

    def _record_reaction(self, obj, probe, bit):
        super()._record_reaction(obj, probe, self._rng.randrange(2))


class NoTransferAgent(BaseAgent):
    """Control: learn only appearance -> need answers; no behaviour transfer."""

    def __init__(self, seed=0):
        self._seed, self._rng = seed, random.Random(seed)
        self.appearance_need, self.failed, self.updates, self.train_ns = {}, set(), 0, 0
        self.prototype_updates = self.need_updates = self.appearance_updates = 0
        self.reset()

    def reset_life(self):
        self._rng = random.Random(self._seed)
        self.appearance_need, self.failed, self.updates, self.train_ns = {}, set(), 0, 0
        self.prototype_updates = self.need_updates = self.appearance_updates = 0
        self.reset()

    def reset(self):
        self._appearances, self._need, self._taken, self._chosen_app = (-1,) * OBJECTS, -1, None, -1

    def _tie(self, options):
        options = tuple(options)
        return options[0] if len(options) == 1 else self._rng.choice(options)

    def act(self, observation):
        self._appearances, self._need = tuple(observation[:OBJECTS]), observation[OBJECTS]
        self._taken = None
        need = self._need
        known = [i for i, app in enumerate(self._appearances)
                 if self.appearance_need.get(app) == need]
        if known:
            obj = self._tie(known)
        else:
            untried = [i for i, app in enumerate(self._appearances)
                       if (app, need) not in self.failed]
            obj = self._tie(untried or list(range(OBJECTS)))
        self._taken, self._chosen_app = CHOOSE_BASE + obj, self._appearances[obj]
        return self._taken

    def observe(self, reward, done):
        if not done or self._taken is None:
            return
        appearance, need = self._chosen_app, self._need
        started = time.process_time_ns()
        changed = False
        if reward == 1:
            if self.appearance_need.get(appearance) != need:
                self.appearance_need[appearance] = need
                changed = True
        elif (appearance, need) not in self.failed:
            self.failed.add((appearance, need))
            changed = True
        if changed:
            self.appearance_updates += 1
            self.updates += 1
            self.train_ns += time.process_time_ns() - started

    def memory_size(self):
        return len(self.appearance_need) + len(self.failed)


class ProvidedCeilingAgent(BaseAgent):
    """Marked ceiling: true material properties are provided, no learning or probing."""

    provided, privileged = True, True

    def __init__(self):
        self._target = 0

    def set_episode(self, episode):
        self._target = next(i for i, material in enumerate(episode.materials)
                            if material == episode.target_material)

    def act(self, observation):
        return CHOOSE_BASE + self._target

    def memory_size(self):
        return 1


AGENT_FACTORIES = {
    "prototypes": lambda seed: PrototypeAgent(seed),
    "no_prototypes": lambda seed: NoPrototypeSetAgent(seed),
    "appearance_memory": lambda seed: AppearanceMemoryAgent(seed),
    "no_transfer": lambda seed: NoTransferAgent(seed),
    "random_grouping": lambda seed: RandomGroupingAgent(seed),
    "ceiling": lambda seed: ProvidedCeilingAgent(),
}
AGENT_NAMES = tuple(AGENT_FACTORIES)
PROVIDED = {"ceiling"}


def _metrics(agent):
    return {
        "prototypes": (len(agent.prototypes) if hasattr(agent, "prototypes") else 0),
        "appearance_entries": (len(agent.appearance_sig)
                               if hasattr(agent, "appearance_sig") else 0),
        "updates": getattr(agent, "updates", 0),
        "prototype_updates": getattr(agent, "prototype_updates", 0),
        "need_updates": getattr(agent, "need_updates", 0),
        "appearance_updates": getattr(agent, "appearance_updates", 0),
        "train_ns": getattr(agent, "train_ns", 0),
    }


def evaluate(split, worlds=10, seeds=(0, 1, 2), agents=AGENT_NAMES,
             experience=EXPERIENCE, transfer=TRANSFER):
    """Run independent lives on val; returns per-world/per-seed rows and summaries."""
    if split not in SPLITS or split == "test":
        raise ValueError("abstraction runs on val (or train), never test")
    if not isinstance(worlds, int) or worlds < 1 or not seeds:
        raise ValueError("worlds and seeds must be positive")
    if not isinstance(experience, int) or not isinstance(transfer, int) \
            or experience < 0 or transfer < 0:
        raise ValueError("experience and transfer counts must be non-negative")
    for name in agents:
        if name not in AGENT_FACTORIES:
            raise ValueError(f"unknown agent: {name}")
    rows = []
    for name in agents:
        for seed in seeds:
            for world in range(worlds):
                agent = AGENT_FACTORIES[name](seed)
                agent.reset_life()
                exp_eps, transfer_eps = episodes(split, world)
                picked = {kind: 0 for kind in KINDS}
                selected_transfer = []
                for episode in transfer_eps:
                    if picked[episode.kind] < transfer:
                        selected_transfer.append(episode)
                        picked[episode.kind] += 1
                episode_list = list(exp_eps[:experience]) + selected_transfer
                counters = {
                    "experience_success": [0, 0], "same_look": [0, 0],
                    "new_look": [0, 0], "trap": [0, 0],
                }
                steps = transfer_steps = act_ns = 0
                peak_memory = 0
                trace = hashlib.sha256(split.encode("ascii"))
                trace.update(struct.pack("<QQ", world, seed))
                for episode in episode_list:
                    session = episode.begin()
                    if getattr(agent, "privileged", False) and hasattr(agent, "set_episode"):
                        agent.set_episode(episode)
                    agent.reset()
                    done, reward, ep_steps = False, 0, 0
                    while not done:
                        observation = session.observation()
                        started = time.process_time_ns()
                        action = agent.act(observation)
                        act_ns += time.process_time_ns() - started
                        reward, done = session.step(action)
                        agent.observe(reward, done)
                        ep_steps += 1
                        steps += 1
                        peak_memory = max(peak_memory, int(agent.memory_size()))
                        trace.update(struct.pack(f"<{len(observation)}i", *observation)
                                     + struct.pack("<ii", action, reward))
                    if episode.kind == "experience":
                        counters["experience_success"][0] += reward
                        counters["experience_success"][1] += 1
                    else:
                        counters[episode.kind][0] += reward
                        counters[episode.kind][1] += 1
                        transfer_steps += ep_steps
                metrics = _metrics(agent)
                total_transfer = sum(counters[k][1] for k in KINDS)
                transfer_success = (sum(counters[k][0] for k in KINDS) / total_transfer
                                    if total_transfer else None)
                row = {
                    "agent": name, "seed": seed, "world": world,
                    "provided": name in PROVIDED,
                    "experience_success": (counters["experience_success"][0]
                                           / max(counters["experience_success"][1], 1)),
                    **{kind: (counters[kind][0] / counters[kind][1]
                              if counters[kind][1] else None) for kind in KINDS},
                    "transfer_success": transfer_success,
                    "wrong_generalizations": sum(counters[k][1] - counters[k][0]
                                                 for k in KINDS),
                    "experiences": steps, "transfer_experiences": transfer_steps,
                    "replays": 0, "updates": metrics["updates"],
                    "prototype_updates": metrics["prototype_updates"],
                    "need_updates": metrics["need_updates"],
                    "appearance_updates": metrics["appearance_updates"],
                    "prototypes": metrics["prototypes"],
                    "appearance_entries": metrics["appearance_entries"],
                    "memory_entries": peak_memory,
                    "cpu_us_per_step": act_ns / max(steps, 1) / 1000.0,
                    "update_cpu_us": (metrics["train_ns"] / 1e3
                                      / max(len(episode_list), 1)),
                    "trace_sha256": trace.hexdigest(),
                }
                rows.append(row)
    summary = _summary(rows)
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "agents": list(agents), "experience": experience, "transfer": transfer,
        "kinds": list(KINDS), "matrices": {"objects": OBJECTS, "materials": MATERIALS},
        "manifest": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "provided_ceiling": "ceiling receives true material properties; not a learner",
        },
        "rows": rows, "summary": summary, "by_seed": _by_seed(rows),
    }


def _median(values):
    values = sorted(values)
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def _summary(rows):
    keys = ("experience_success", *KINDS, "transfer_success", "wrong_generalizations",
            "experiences", "transfer_experiences", "replays", "updates",
            "prototype_updates", "need_updates", "appearance_updates", "prototypes",
            "appearance_entries", "memory_entries", "cpu_us_per_step", "update_cpu_us")
    out = []
    for name in dict.fromkeys(row["agent"] for row in rows):
        group = [row for row in rows if row["agent"] == name]
        entry = {"agent": name, "rows": len(group), "provided": name in PROVIDED}
        for key in keys:
            values = [row[key] for row in group if row[key] is not None]
            entry[key] = _median(values) if values else None
            entry[key + "_min"] = min(values) if values else None
            entry[key + "_max"] = max(values) if values else None
        out.append(entry)
    return out


def _by_seed(rows):
    keys = ("experience_success", *KINDS, "transfer_success", "wrong_generalizations",
            "experiences", "transfer_experiences", "updates", "prototype_updates",
            "need_updates", "appearance_updates", "prototypes",
            "appearance_entries", "memory_entries", "cpu_us_per_step", "update_cpu_us")
    out = []
    for name in dict.fromkeys(row["agent"] for row in rows):
        seeds = list(dict.fromkeys(row["seed"] for row in rows if row["agent"] == name))
        for seed in seeds:
            group = [row for row in rows if row["agent"] == name and row["seed"] == seed]
            entry = {"agent": name, "seed": seed, "worlds": len(group),
                     "provided": name in PROVIDED}
            for key in keys:
                values = [row[key] for row in group if row[key] is not None]
                entry[key] = _median(values) if values else None
            out.append(entry)
    return out


AB2_ARMS = ("simple", "prototypes", "appearance_memory", "no_transfer", "fresh", "ceiling")
AB2_FACTORIES = {
    "simple": lambda seed: NoPrototypeSetAgent(seed),
    "prototypes": lambda seed: PrototypeAgent(seed),
    "appearance_memory": lambda seed: AppearanceMemoryAgent(seed),
    "no_transfer": lambda seed: NoTransferAgent(seed),
    "fresh": lambda seed: NoPrototypeSetAgent(seed),
    "ceiling": lambda seed: ProvidedCeilingAgent(),
}
AB2_DISCOVERY = set(AB2_ARMS) - {"fresh", "ceiling"}

APP3_OBJECTS = 2
APP3_CHOOSE = APP3_OBJECTS * PROBES
APP3_ACTIONS = APP3_CHOOSE + APP3_OBJECTS
APP3_OBSERVATION_SIZE = APP3_OBJECTS + 1 + 3 + APP3_CHOOSE + APP3_CHOOSE
APP3_COST_OPTIONS = (1, 4, 10, 20)
APP3_AVAILABILITY = 0.7
APP3_FRESH_BASE = 20_000_000
AB3_ARMS = ("voi", "fresh", "no_abstraction", "appearance_memory",
            "heuristic", "ceiling")
AB3_DISCOVERY = {"voi", "heuristic", "appearance_memory", "no_abstraction"}
AB4_ARMS = ("transfer", "no_transfer", "fresh", "no_abstraction", "ceiling")
AB5_ARMS = ("rejectable_prior", "sticky_prior", "no_prior", "fresh",
            "no_abstraction", "ceiling")
AB5_DISCOVERY = {"rejectable_prior", "sticky_prior", "no_prior", "no_abstraction"}


def episodes2(split, index, noise=NOISE, dropout=DROPOUT, new_episodes=NEW_EPISODES):
    """ab2: noisy/partial discovery stream then a fresh unknown-object application."""
    if split not in SPLITS or split == "test":
        raise ValueError("abstraction runs on val (or train), never test")
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("world index must be non-negative")
    if not isinstance(new_episodes, int) or isinstance(new_episodes, bool) \
            or new_episodes < 0:
        raise ValueError("new episodes must be non-negative")
    Episode("application", 0, (0,) * OBJECTS, (0,) * OBJECTS, 0, 0, noise, dropout)
    experience, _ = _world(split, index)
    discovery = tuple(
        replace(ep, noise=noise, dropout=dropout,
                noise_seed=derive_seed("skill-abstraction-ab2", split, index,
                                       "experience", ep.index))
        for ep in experience)
    seed = derive_seed("skill-abstraction", split, index)
    material_for_need = _material_for_need(random.Random(seed))
    fresh_rng = random.Random(derive_seed("skill-abstraction-ab2", split, index, "fresh"))
    fresh_ids = iter(fresh_rng.sample(range(FRESH_BASE, FRESH_BASE + 10_000_000),
                                      new_episodes * OBJECTS))
    app_rng = random.Random(derive_seed("skill-abstraction-ab2", split, index, "application"))
    application = []
    for i in range(new_episodes):
        need = app_rng.randrange(MATERIALS)
        target = material_for_need[need]
        decoy = target ^ (MATERIALS - 1)
        materials = [target] + [decoy] * (OBJECTS - 1)
        appearances = [next(fresh_ids) for _ in range(OBJECTS)]
        order = list(range(OBJECTS))
        app_rng.shuffle(order)
        application.append(Episode(
            "application", need,
            tuple(appearances[j] for j in order),
            tuple(materials[j] for j in order), target, i,
            noise, dropout,
            derive_seed("skill-abstraction-ab2", split, index, "application", i)))
    return discovery, tuple(application)


@dataclass(frozen=True)
class AppEpisode:
    """ab3: two fresh objects, complement goal, public probe costs/availability."""
    need: int
    appearances: tuple[int, ...]
    materials: tuple[int, ...]
    target_material: int
    index: int
    costs: tuple[int, ...]
    available: tuple[bool, ...]
    noise: float = 0.0
    dropout: float = 0.0
    noise_seed: int = 0
    kind: str = "application"

    def __post_init__(self):
        for name, value in (("noise", self.noise), ("dropout", self.dropout)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not 0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be a probability in [0, 1]")
        if self.noise + self.dropout > 1.0 + 1e-12:
            raise ValueError("noise + dropout must not exceed 1")
        if len(self.appearances) != APP3_OBJECTS or len(self.materials) != APP3_OBJECTS:
            raise ValueError("application needs two appearances and materials")
        if len(self.costs) != APP3_CHOOSE or any(
                not isinstance(c, int) or isinstance(c, bool) or c < 1 for c in self.costs):
            raise ValueError("application needs positive integer probe costs")
        if len(self.available) != APP3_CHOOSE or any(
                not isinstance(a, bool) for a in self.available):
            raise ValueError("application needs boolean probe availability")

    def begin(self):
        return AppSession(self)


class AppSession:
    """Budgeted complement-choice episode with paid, sometimes unavailable probes."""

    def __init__(self, episode):
        self._episode, self._tick, self._done = episode, 0, False
        self._last, self._cost, self._used = (-1, -1), 0, set()
        self._reaction_rng = (random.Random(episode.noise_seed)
                              if episode.noise or episode.dropout else None)

    def observation(self):
        ep = self._episode
        return (ep.appearances + (ep.need, self._last[0], self._last[1],
                                  BUDGET - self._tick) + ep.costs
                + tuple(int(a) for a in ep.available))

    def step(self, action):
        if self._done:
            raise RuntimeError("the episode is already finished")
        if not isinstance(action, int) or isinstance(action, bool) \
                or not 0 <= action < APP3_ACTIONS:
            raise ValueError(f"unknown action: {action}")
        ep = self._episode
        if action < APP3_CHOOSE:
            if not ep.available[action]:
                raise ValueError(f"probe action unavailable: {action}")
            if action in self._used:
                raise ValueError(f"probe action already used: {action}")
            obj, probe = divmod(action, PROBES)
            reaction = SIGNATURES[ep.materials[obj]][probe]
            if self._reaction_rng is not None:
                roll = self._reaction_rng.random()
                if roll < ep.dropout:
                    reaction = -1
                elif roll < ep.dropout + ep.noise:
                    reaction = 1 - reaction
            self._last = (action, reaction)
            self._used.add(action)
            self._cost += ep.costs[action]
            self._tick += 1
            return 0, False
        obj = action - APP3_CHOOSE
        success = int(ep.materials[obj] == ep.target_material)
        reward = VOI_PAYOFF * success - self._cost
        self._last, self._tick, self._done = (action, 0), self._tick + 1, True
        return reward, True


def episodes3(split, index, noise=NOISE, dropout=DROPOUT, new_episodes=NEW_EPISODES):
    """ab3: noisy discovery then complement-choice application with paid/unavailable probes."""
    if split not in SPLITS or split == "test":
        raise ValueError("abstraction runs on val (or train), never test")
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("world index must be non-negative")
    if not isinstance(new_episodes, int) or isinstance(new_episodes, bool) \
            or new_episodes < 1:
        raise ValueError("new episodes must be positive")
    if not isinstance(noise, (int, float)) or isinstance(noise, bool) or not 0 <= noise <= 1 \
            or not isinstance(dropout, (int, float)) or isinstance(dropout, bool) \
            or not 0 <= dropout <= 1 or noise + dropout > 1 + 1e-12:
        raise ValueError("noise and dropout must be probabilities with noise+dropout <= 1")
    discovery, _ = episodes2(split, index, noise, dropout, 1)
    seed = derive_seed("skill-abstraction", split, index)
    material_for_need = _material_for_need(random.Random(seed))
    app_rng = random.Random(derive_seed("skill-abstraction-ab3", split, index, "application"))
    fresh_rng = random.Random(derive_seed("skill-abstraction-ab3", split, index, "fresh"))
    fresh_ids = iter(fresh_rng.sample(range(APP3_FRESH_BASE, APP3_FRESH_BASE + 10_000_000),
                                      new_episodes * APP3_OBJECTS))
    application = []
    for i in range(new_episodes):
        need = app_rng.randrange(MATERIALS)
        source = material_for_need[need]
        target = source ^ (MATERIALS - 1)
        materials = [target, source]
        app_rng.shuffle(materials)
        appearances = tuple(next(fresh_ids) for _ in range(APP3_OBJECTS))
        costs = tuple(app_rng.choice(APP3_COST_OPTIONS) for _ in range(APP3_CHOOSE))
        available = tuple(bool(app_rng.random() < APP3_AVAILABILITY)
                          for _ in range(APP3_CHOOSE))
        application.append(AppEpisode(
            need, appearances, tuple(materials), target, i, costs, available,
            noise, dropout, derive_seed("skill-abstraction-ab3", split, index,
                                        "application", i)))
    return discovery, tuple(application)


class ApplicationVoiAgent(BaseAgent):
    """ab3: complement need map from discovery + e5a_voi probe VOI under costs/availability."""

    def __init__(self, seed=0, target_sig=None, policy="voi"):
        self._seed, self._rng = seed, random.Random(seed)
        self._initial_target, self.policy = dict(target_sig or {}), policy
        self._qmodel = LearnedVoiAgent(seed)
        self.target_sig = dict(self._initial_target)
        self.updates = self.need_updates = self.reliability_updates = 0
        self.prototype_updates = self.appearance_updates = 0
        self.train_ns = self.probes = self.info_cost = 0
        self.reset()

    def reset_life(self):
        self._rng, self._qmodel = random.Random(self._seed), LearnedVoiAgent(self._seed)
        self.target_sig = dict(self._initial_target)
        self.updates = self.need_updates = self.reliability_updates = 0
        self.prototype_updates = self.appearance_updates = 0
        self.train_ns = self.probes = self.info_cost = 0
        self.reset()

    def reset(self):
        self._appearances, self._need = (-1,) * APP3_OBJECTS, -1
        self._partial = [{} for _ in range(APP3_OBJECTS)]
        self._used, self._pending, self._belief = set(), None, 0.5
        self._steps_left, self._costs, self._available = 0, (), ()
        self._spent, self._records, self._taken = 0, [], None

    def _q(self, probe):
        return self._qmodel._q(probe)

    def _probe(self, action):
        self._used.add(action)
        self._pending = action
        self.probes += 1
        self.info_cost += self._costs[action]
        self._spent += self._costs[action]
        return action

    def _choose(self, obj):
        self._taken = APP3_CHOOSE + obj
        return self._taken

    def _ingest(self, observation):
        self._appearances = tuple(observation[:APP3_OBJECTS])
        self._need = observation[APP3_OBJECTS]
        last_action, last_reaction = observation[APP3_OBJECTS + 1: APP3_OBJECTS + 3]
        self._steps_left = observation[APP3_OBJECTS + 3]
        self._costs = tuple(observation[APP3_OBJECTS + 4: APP3_OBJECTS + 4 + APP3_CHOOSE])
        self._available = tuple(bool(a) for a in
                                observation[APP3_OBJECTS + 4 + APP3_CHOOSE:])
        if self._pending is not None and last_action == self._pending:
            action, self._pending = self._pending, None
            obj, probe = divmod(action, PROBES)
            if last_reaction in (0, 1):
                self._partial[obj][probe] = last_reaction
                target = self.target_sig.get(self._need)
                if target is not None:
                    match = int(last_reaction == target[probe])
                    self._belief = _update_belief(self._belief, obj, self._q(probe), match)
                    self._records.append((action, match))

    def _unknown_action(self):
        for obj in range(APP3_OBJECTS):
            if len(self._partial[obj]) >= PROBES:
                continue
            choices = [a for a in range(APP3_CHOOSE)
                       if a // PROBES == obj and a % PROBES not in self._partial[obj]
                       and a not in self._used and self._available[a]]
            if choices:
                return self._probe(min(choices, key=lambda a: (self._costs[a], a)))
        return self._choose(0)

    def _voi_action(self):
        candidates = []
        for action in range(APP3_CHOOSE):
            obj, probe = divmod(action, PROBES)
            candidates.append(InfoChoice(
                action, accuracy_gain(self._belief, obj, self._q(probe)),
                self._costs[action],
                available=action not in self._used and self._available[action]))
        chosen, _ = choose_voi(candidates, rng=self._rng)
        if chosen is not None:
            return self._probe(chosen)
        return self._choose(0 if self._belief >= 0.5 else 1)

    def _heuristic_action(self):
        if not self._used:
            choices = [a for a in range(APP3_CHOOSE) if self._available[a]]
            if choices:
                return self._probe(min(choices, key=lambda a: (self._costs[a], a)))
        return self._choose(0 if self._belief >= 0.5 else 1)

    def _confirm_action(self, target):
        confirmed = [i for i in range(APP3_OBJECTS)
                     if len(self._partial[i]) == PROBES
                     and (self._partial[i][0], self._partial[i][1]) == target]
        if confirmed:
            return self._choose(confirmed[0])
        viable = [i for i in range(APP3_OBJECTS)
                  if all(self._partial[i][p] == target[p] for p in self._partial[i])]
        for i in viable:
            for probe in range(PROBES):
                action = i * PROBES + probe
                if (probe not in self._partial[i] and action not in self._used
                        and self._available[action]):
                    return self._probe(action)
        return self._choose(viable[0] if viable else 0)

    def act(self, observation):
        self._ingest(observation)
        self._taken = None
        if self._steps_left <= 1:
            return self._choose(0 if self._belief >= 0.5 else 1)
        target = self.target_sig.get(self._need)
        if target is None:
            return self._unknown_action()
        if self.policy == "heuristic":
            return self._heuristic_action()
        if self.policy == "confirm":
            return self._confirm_action(target)
        return self._voi_action()

    def observe(self, reward, done):
        if not done or self._taken is None or self._taken < APP3_CHOOSE:
            return
        chosen = self._taken - APP3_CHOOSE
        success = int(reward == VOI_PAYOFF - self._spent)
        hidden = chosen if success else 1 - chosen
        need = self._need
        started = time.process_time_ns()
        changed = False
        if self._records and self.target_sig.get(need) is not None:
            for action, match in self._records:
                obj, probe = divmod(action, PROBES)
                self._qmodel.counts[probe][0] += int(match == int(obj == hidden))
                self._qmodel.counts[probe][1] += 1
                self.reliability_updates += 1
                self.updates += 1
                changed = True
        partial = self._partial[chosen]
        if len(partial) == PROBES:
            sig = (partial[0], partial[1])
            inferred = sig if success else tuple(1 - bit for bit in sig)
            if self.target_sig.get(need) != inferred:
                self.target_sig[need] = inferred
                self.need_updates += 1
                self.updates += 1
                changed = True
        if changed:
            self.train_ns += time.process_time_ns() - started

    def memory_size(self):
        return (2 * len(self.target_sig)
                + sum(len(partial) for partial in self._partial)
                + sum(2 for _, total in self._qmodel.counts if total > 0)
                + len(self._used) + len(self._records) + 2)


class RejectablePriorAgent(ApplicationVoiAgent):
    """ab5: prior goal usefulness is a rejectable hypothesis separate from property knowledge.

    Object property knowledge (completed probe signatures) is stored only in
    ``property_signatures``/``property_updates`` from probe observations; reward
    updates only usefulness evidence ``evidence``, ``rejected_sigs`` and the
    accepted ``target_sig`` map.  No complement rule is used on failure: a
    contradiction rejects the prior claim for that need (``reject_after``) and
    the agent probes properties before choosing a non-rejected signature.
    ``reject_after=None`` is the sticky-prior control that never rejects.
    """

    def __init__(self, seed=0, prior=None, policy="voi", reject_after=1):
        self._initial_prior = dict(prior or {})
        self.reject_after = reject_after
        super().__init__(seed, {}, policy)
        self._reset_knowledge()

    def _reset_knowledge(self):
        self.prior_claims = dict(self._initial_prior)
        self.target_sig = dict(self._initial_prior)
        self.rejected_needs = set()
        self.prior_rejected_needs = set()
        self.rejected_sigs = {}
        self.evidence = {}
        self.contradiction_counts = {}
        self.property_signatures = set()
        self.property_updates = 0
        self.usefulness_updates = 0
        self.prior_rejections = 0
        self.prior_contradictions = 0
        self.prior_confirmations = 0

    def reset_life(self):
        super().reset_life()
        self._reset_knowledge()

    def reset(self):
        super().reset()
        self._property_recorded = set()

    def _ingest(self, observation):
        super()._ingest(observation)
        last_action, last_reaction = observation[APP3_OBJECTS + 1: APP3_OBJECTS + 3]
        if (isinstance(last_action, int) and 0 <= last_action < APP3_CHOOSE
                and last_reaction in (0, 1)):
            obj, _ = divmod(last_action, PROBES)
            if len(self._partial[obj]) == PROBES and obj not in self._property_recorded:
                sig = (self._partial[obj][0], self._partial[obj][1])
                self._property_recorded.add(obj)
                self.property_updates += 1
                self.property_signatures.add(sig)

    def _fallback_choice(self):
        rejected = self.rejected_sigs.get(self._need, set())
        safe, unknown = [], []
        for obj in range(APP3_OBJECTS):
            partial = self._partial[obj]
            if len(partial) == PROBES:
                sig = (partial[0], partial[1])
                if sig not in rejected:
                    safe.append(obj)
            else:
                unknown.append(obj)
        return safe[0] if safe else (unknown[0] if unknown else 0)

    def _unknown_action(self):
        for obj in range(APP3_OBJECTS):
            if len(self._partial[obj]) >= PROBES:
                continue
            choices = [a for a in range(APP3_CHOOSE)
                       if a // PROBES == obj and a % PROBES not in self._partial[obj]
                       and a not in self._used and self._available[a]]
            if choices:
                return self._probe(min(choices, key=lambda a: (self._costs[a], a)))
        return self._choose(self._fallback_choice())

    def act(self, observation):
        self._ingest(observation)
        self._taken = None
        target = self.target_sig.get(self._need)
        if self._steps_left <= 1:
            if target is not None:
                return self._choose(0 if self._belief >= 0.5 else 1)
            return self._choose(self._fallback_choice())
        if target is None:
            return self._unknown_action()
        if self.policy == "heuristic":
            return self._heuristic_action()
        if self.policy == "confirm":
            return self._confirm_action(target)
        return self._voi_action()

    def _evidence(self, need, sig, useful):
        bucket = self.evidence.setdefault(need, {}).setdefault(sig, [0, 0])
        bucket[0 if useful else 1] += 1
        self.usefulness_updates += 1

    def _reject_claim(self, need, claim):
        if need in self.rejected_needs:
            return
        prior = (need not in self.prior_rejected_needs
                 and self.prior_claims.get(need) == claim)
        if self.target_sig.get(need) == claim:
            del self.target_sig[need]
        self.rejected_sigs.setdefault(need, set()).add(claim)
        self.rejected_needs.add(need)
        if prior:
            self.prior_rejected_needs.add(need)
            self.prior_rejections += 1
        self.need_updates += 1
        self.updates += 1

    def observe(self, reward, done):
        if not done or self._taken is None or self._taken < APP3_CHOOSE:
            return
        chosen = self._taken - APP3_CHOOSE
        success = int(reward == VOI_PAYOFF - self._spent)
        hidden = chosen if success else 1 - chosen
        need = self._need
        started = time.process_time_ns()
        changed = False
        claim = self.target_sig.get(need)
        if self._records and claim is not None:
            for action, match in self._records:
                obj, probe = divmod(action, PROBES)
                self._qmodel.counts[probe][0] += int(match == int(obj == hidden))
                self._qmodel.counts[probe][1] += 1
                self.reliability_updates += 1
                self.updates += 1
                changed = True
        partial = self._partial[chosen]
        sig = (partial[0], partial[1]) if len(partial) == PROBES else None
        if sig is not None:
            self._evidence(need, sig, bool(success))
            if success:
                if self.target_sig.get(need) != sig:
                    self.target_sig[need] = sig
                    self.need_updates += 1
                    self.updates += 1
                    changed = True
                self.rejected_sigs.get(need, set()).discard(sig)
                if need not in self.rejected_needs and self.prior_claims.get(need) == sig:
                    self.prior_confirmations += 1
            else:
                self.rejected_sigs.setdefault(need, set()).add(sig)
                if claim is not None and claim == sig:
                    is_prior = (need not in self.prior_rejected_needs
                                and self.prior_claims.get(need) == claim)
                    if is_prior:
                        self.prior_contradictions += 1
                    count = self.contradiction_counts.get(need, 0) + 1
                    self.contradiction_counts[need] = count
                    if (self.reject_after is not None and count >= self.reject_after
                            and need not in self.rejected_needs):
                        self._reject_claim(need, claim)
                        changed = True
        elif not success and claim is not None:
            is_prior = (need not in self.prior_rejected_needs
                        and self.prior_claims.get(need) == claim)
            if is_prior:
                self.prior_contradictions += 1
            count = self.contradiction_counts.get(need, 0) + 1
            self.contradiction_counts[need] = count
            if (self.reject_after is not None and count >= self.reject_after
                    and need not in self.rejected_needs):
                self._reject_claim(need, claim)
                changed = True
        if changed:
            self.train_ns += time.process_time_ns() - started

    def memory_size(self):
        return (super().memory_size() + len(self.property_signatures)
                + sum(len(v) for v in self.rejected_sigs.values())
                + sum(len(v) for v in self.evidence.values())
                + len(self.rejected_needs) + 2)


class AppLookupAgent(BaseAgent):
    """No-abstraction control: appearance -> need lookup, never probes."""

    def __init__(self, seed=0, appearance_need=None, failed=None):
        self._seed, self._rng = seed, random.Random(seed)
        self._initial_app = dict(appearance_need or {})
        self._initial_failed = set(failed or ())
        self.appearance_need, self.failed = dict(self._initial_app), set(self._initial_failed)
        self.updates = self.appearance_updates = 0
        self.prototype_updates = self.need_updates = self.reliability_updates = 0
        self.train_ns = 0
        self.reset()

    def reset_life(self):
        self._rng = random.Random(self._seed)
        self.appearance_need, self.failed = dict(self._initial_app), set(self._initial_failed)
        self.updates = self.appearance_updates = 0
        self.prototype_updates = self.need_updates = self.reliability_updates = 0
        self.train_ns = 0
        self.reset()

    def reset(self):
        self._appearances, self._need, self._taken, self._chosen_app = (-1,) * APP3_OBJECTS, -1, None, -1

    def act(self, observation):
        self._appearances, self._need = tuple(observation[:APP3_OBJECTS]), observation[APP3_OBJECTS]
        self._taken = None
        need = self._need
        known = [i for i, app in enumerate(self._appearances)
                 if self.appearance_need.get(app) == need]
        if known:
            obj = known[0]
        else:
            untried = [i for i, app in enumerate(self._appearances)
                       if (app, need) not in self.failed]
            obj = untried[0] if untried else 0
        self._taken, self._chosen_app = APP3_CHOOSE + obj, self._appearances[obj]
        return self._taken

    def observe(self, reward, done):
        if not done or self._taken is None:
            return
        appearance, need = self._chosen_app, self._need
        started = time.process_time_ns()
        changed = False
        if reward == VOI_PAYOFF:
            if self.appearance_need.get(appearance) != need:
                self.appearance_need[appearance] = need
                changed = True
        elif (appearance, need) not in self.failed:
            self.failed.add((appearance, need))
            changed = True
        if changed:
            self.appearance_updates += 1
            self.updates += 1
            self.train_ns += time.process_time_ns() - started

    def memory_size(self):
        return len(self.appearance_need) + len(self.failed)


class AppCeilingAgent(BaseAgent):
    """Marked ceiling: true target object is provided, no probes or updates."""

    provided, privileged = True, True

    def __init__(self):
        self._target = 0

    def set_episode(self, episode):
        self._target = episode.materials.index(episode.target_material)

    def act(self, observation):
        return APP3_CHOOSE + self._target

    def memory_size(self):
        return 1


def _metrics3(agent):
    return {
        "updates": getattr(agent, "updates", 0),
        "prototype_updates": getattr(agent, "prototype_updates", 0),
        "need_updates": getattr(agent, "need_updates", 0),
        "reliability_updates": getattr(agent, "reliability_updates", 0),
        "appearance_updates": getattr(agent, "appearance_updates", 0),
        "prototypes": len(agent.prototypes) if hasattr(agent, "prototypes") else 0,
        "appearance_entries": (len(agent.appearance_sig)
                               if hasattr(agent, "appearance_sig") else 0),
        "train_ns": getattr(agent, "train_ns", 0),
    }


def _first_streak(rewards, streak):
    """1-based episode index ending the first run of ``streak`` successes, else None."""
    run = 0
    for position, reward in enumerate(rewards, 1):
        run = run + 1 if reward == 1 else 0
        if run >= streak:
            return position
    return None


AB2_KEYS = (
    "discovery_success", "discovery_experiences", "new_success", "new_experiences",
    "new_episodes_to_threshold", "new_experiences_to_threshold", "threshold_reached",
    "wrong_new_generalizations", "replays", "updates", "discovery_updates", "new_updates",
    "prototype_updates", "need_updates", "appearance_updates", "prototypes",
    "appearance_entries", "memory_entries", "cpu_us_per_step", "update_cpu_us",
    "new_update_cpu_us",
)


def evaluate_ab2(split, worlds=10, seeds=(0, 1, 2), agents=AB2_ARMS,
                 experience=EXPERIENCE, new_episodes=NEW_EPISODES,
                 noise=NOISE, dropout=DROPOUT, success_streak=SUCCESS_STREAK,
                 commit="unknown", dirty="unknown", image="unknown"):
    """Run ab2 independent lives on val; returns per-world/per-seed rows and summaries."""
    if split not in SPLITS or split == "test":
        raise ValueError("abstraction runs on val (or train), never test")
    if not isinstance(worlds, int) or isinstance(worlds, bool) or worlds < 1 or not seeds:
        raise ValueError("worlds and seeds must be positive")
    if not isinstance(experience, int) or isinstance(experience, bool) \
            or not 0 <= experience <= EXPERIENCE:
        raise ValueError("experience must be in 0..EXPERIENCE")
    if not isinstance(new_episodes, int) or isinstance(new_episodes, bool) \
            or new_episodes < 1:
        raise ValueError("new episodes must be positive")
    if not isinstance(success_streak, int) or isinstance(success_streak, bool) \
            or success_streak < 1:
        raise ValueError("success streak must be positive")
    if not isinstance(noise, (int, float)) or isinstance(noise, bool) or not 0 <= noise <= 1 \
            or not isinstance(dropout, (int, float)) or isinstance(dropout, bool) \
            or not 0 <= dropout <= 1 or noise + dropout > 1 + 1e-12:
        raise ValueError("noise and dropout must be probabilities with noise+dropout <= 1")
    for name in agents:
        if name not in AB2_FACTORIES:
            raise ValueError(f"unknown agent: {name}")
    rows = []
    for name in agents:
        for seed in seeds:
            for world in range(worlds):
                agent = AB2_FACTORIES[name](seed)
                agent.reset_life()
                discovery_eps, app_eps = episodes2(split, world, noise, dropout, new_episodes)
                discovery_eps = discovery_eps[:experience]
                if name not in AB2_DISCOVERY:
                    discovery_eps = ()
                trace = hashlib.sha256(split.encode("ascii"))
                trace.update(struct.pack("<QQ", world, seed))
                steps = act_ns = 0
                peak_memory = 0
                phase_steps = {"discovery": 0, "application": 0}
                phase_act_ns = {"discovery": 0, "application": 0}

                def play(episode, phase):
                    nonlocal steps, act_ns, peak_memory
                    session = episode.begin()
                    if getattr(agent, "privileged", False) and hasattr(agent, "set_episode"):
                        agent.set_episode(episode)
                    agent.reset()
                    done, reward, ep_steps = False, 0, 0
                    while not done:
                        observation = session.observation()
                        started = time.process_time_ns()
                        action = agent.act(observation)
                        elapsed = time.process_time_ns() - started
                        act_ns += elapsed
                        phase_act_ns[phase] += elapsed
                        reward, done = session.step(action)
                        agent.observe(reward, done)
                        ep_steps += 1
                        steps += 1
                        phase_steps[phase] += 1
                        peak_memory = max(peak_memory, int(agent.memory_size()))
                        trace.update(struct.pack(f"<{len(observation)}i", *observation)
                                     + struct.pack("<ii", action, reward))
                    return reward, ep_steps

                disc_hits = 0
                for episode in discovery_eps:
                    reward, _ = play(episode, "discovery")
                    disc_hits += reward
                disc_metrics = _metrics(agent)
                new_rewards, new_step_counts = [], []
                for episode in app_eps:
                    reward, ep_steps = play(episode, "application")
                    new_rewards.append(reward)
                    new_step_counts.append(ep_steps)
                metrics = _metrics(agent)
                streak_end = _first_streak(new_rewards, success_streak)
                reached = streak_end is not None
                used_episodes = streak_end if reached else len(new_rewards)
                cumulative = 0
                threshold_steps = 0
                for count in new_step_counts[:used_episodes]:
                    cumulative += count
                threshold_steps = cumulative
                new_hits = sum(new_rewards)
                rows.append({
                    "agent": name, "seed": seed, "world": world,
                    "provided": name in PROVIDED,
                    "discovery_success": (disc_hits / len(discovery_eps)
                                          if discovery_eps else None),
                    "discovery_experiences": phase_steps["discovery"],
                    "new_success": new_hits / len(app_eps),
                    "new_experiences": phase_steps["application"],
                    "new_episodes_to_threshold": used_episodes,
                    "new_experiences_to_threshold": threshold_steps,
                    "threshold_reached": reached,
                    "wrong_new_generalizations": len(app_eps) - new_hits,
                    "replays": 0,
                    "updates": metrics["updates"],
                    "discovery_updates": disc_metrics["updates"],
                    "new_updates": metrics["updates"] - disc_metrics["updates"],
                    "prototype_updates": metrics["prototype_updates"],
                    "need_updates": metrics["need_updates"],
                    "appearance_updates": metrics["appearance_updates"],
                    "prototypes": metrics["prototypes"],
                    "appearance_entries": metrics["appearance_entries"],
                    "memory_entries": peak_memory,
                    "cpu_us_per_step": act_ns / max(steps, 1) / 1000.0,
                    "new_cpu_us_per_step": (phase_act_ns["application"]
                                            / max(phase_steps["application"], 1) / 1000.0),
                    "update_cpu_us": (metrics["train_ns"] / 1e3
                                      / max(len(discovery_eps) + len(app_eps), 1)),
                    "new_update_cpu_us": ((metrics["train_ns"] - disc_metrics["train_ns"]) / 1e3
                                          / max(len(app_eps), 1)),
                    "trace_sha256": trace.hexdigest(),
                })
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "agents": list(agents), "experience": experience, "new_episodes": new_episodes,
        "success_streak": success_streak, "noise": noise, "dropout": dropout,
        "matrices": {"objects": OBJECTS, "materials": MATERIALS},
        "manifest": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "commit": commit, "dirty": dirty, "image": image,
            "provided_ceiling": "ceiling receives true target properties; not a learner",
            "reactions": "per probe dropout gives -1 missing, else noise flips the bit; reward exact",
            "application": "fresh unknown looks; one target material and three complement decoys; "
                           "same need->material map as discovery",
        },
        "rows": rows, "summary": _summary2(rows), "by_seed": _by_seed2(rows),
    }


def _summary2(rows):
    out = []
    keys = AB2_KEYS + ("new_cpu_us_per_step",)
    for name in dict.fromkeys(row["agent"] for row in rows):
        group = [row for row in rows if row["agent"] == name]
        entry = {"agent": name, "rows": len(group), "provided": name in PROVIDED}
        for key in keys:
            values = [row[key] for row in group if row[key] is not None]
            entry[key] = _median(values) if values else None
            entry[key + "_min"] = min(values) if values else None
            entry[key + "_max"] = max(values) if values else None
        entry["threshold_share"] = sum(row["threshold_reached"] for row in group) / len(group)
        out.append(entry)
    return out


def _by_seed2(rows):
    out = []
    keys = AB2_KEYS + ("new_cpu_us_per_step",)
    for name in dict.fromkeys(row["agent"] for row in rows):
        seeds = list(dict.fromkeys(row["seed"] for row in rows if row["agent"] == name))
        for seed in seeds:
            group = [row for row in rows if row["agent"] == name and row["seed"] == seed]
            entry = {"agent": name, "seed": seed, "worlds": len(group),
                     "provided": name in PROVIDED}
            for key in keys:
                values = [row[key] for row in group if row[key] is not None]
                entry[key] = _median(values) if values else None
            entry["threshold_share"] = sum(row["threshold_reached"] for row in group) / len(group)
            out.append(entry)
    return out


AB3_KEYS = (
    "discovery_success", "discovery_experiences", "new_success", "new_experiences",
    "net", "new_episodes_to_threshold", "new_experiences_to_threshold", "threshold_reached",
    "probes", "info_cost", "probe_episodes", "no_probe_episodes", "unnecessary_probes",
    "available_probes", "replays", "updates", "discovery_updates", "new_updates",
    "prototype_updates", "need_updates", "reliability_updates", "appearance_updates",
    "prototypes", "appearance_entries", "memory_entries", "cpu_us_per_step",
    "new_cpu_us_per_step", "update_cpu_us", "new_update_cpu_us",
)


def _complement_map(need_sig):
    return {need: (1 - sig[0], 1 - sig[1]) for need, sig in need_sig.items()}


def evaluate_ab3(split, worlds=10, seeds=(0, 1, 2), agents=AB3_ARMS,
                 experience=EXPERIENCE, new_episodes=NEW_EPISODES,
                 noise=NOISE, dropout=DROPOUT, success_streak=SUCCESS_STREAK,
                 commit="unknown", dirty="unknown", image="unknown"):
    """Run ab3 independent lives on val; returns per-world/per-seed rows and summaries."""
    if split not in SPLITS or split == "test":
        raise ValueError("abstraction runs on val (or train), never test")
    if not isinstance(worlds, int) or isinstance(worlds, bool) or worlds < 1 or not seeds:
        raise ValueError("worlds and seeds must be positive")
    if not isinstance(experience, int) or isinstance(experience, bool) \
            or not 0 <= experience <= EXPERIENCE:
        raise ValueError("experience must be in 0..EXPERIENCE")
    if not isinstance(new_episodes, int) or isinstance(new_episodes, bool) \
            or new_episodes < 1:
        raise ValueError("new episodes must be positive")
    if not isinstance(success_streak, int) or isinstance(success_streak, bool) \
            or success_streak < 1:
        raise ValueError("success streak must be positive")
    if not isinstance(noise, (int, float)) or isinstance(noise, bool) or not 0 <= noise <= 1 \
            or not isinstance(dropout, (int, float)) or isinstance(dropout, bool) \
            or not 0 <= dropout <= 1 or noise + dropout > 1 + 1e-12:
        raise ValueError("noise and dropout must be probabilities with noise+dropout <= 1")
    for name in agents:
        if name not in AB3_ARMS and name not in AB4_ARMS:
            raise ValueError(f"unknown agent: {name}")
    q_true = ((1.0 - noise - dropout) / (1.0 - dropout)) if dropout < 1.0 else 0.5
    rows = []
    for name in agents:
        for seed in seeds:
            for world in range(worlds):
                discovery_eps, app_eps = episodes3(split, world, noise, dropout, new_episodes)
                if name in AB3_DISCOVERY or name in ("transfer", "no_transfer"):
                    discovery_eps = discovery_eps[:experience]
                else:
                    discovery_eps = ()
                trace = hashlib.sha256(split.encode("ascii"))
                trace.update(struct.pack("<QQ", world, seed))
                steps = act_ns = peak_memory = app_steps = app_act_ns = 0
                phase_steps = {"discovery": 0, "application": 0}

                def play_disc(agent, episode):
                    nonlocal steps, act_ns, peak_memory
                    session = episode.begin()
                    agent.reset()
                    done, reward, ep_steps = False, 0, 0
                    while not done:
                        observation = session.observation()
                        started = time.process_time_ns()
                        action = agent.act(observation)
                        act_ns += time.process_time_ns() - started
                        reward, done = session.step(action)
                        agent.observe(reward, done)
                        ep_steps += 1
                        steps += 1
                        phase_steps["discovery"] += 1
                        peak_memory = max(peak_memory, int(agent.memory_size()))
                        trace.update(struct.pack(f"<{len(observation)}i", *observation)
                                     + struct.pack("<ii", action, reward))
                    return reward

                disc_agent = None
                if name in AB3_DISCOVERY or name in ("transfer", "no_transfer"):
                    if name in ("voi", "heuristic", "transfer", "no_transfer"):
                        disc_agent = NoPrototypeSetAgent(seed)
                    elif name == "appearance_memory":
                        disc_agent = AppearanceMemoryAgent(seed)
                    else:
                        disc_agent = NoTransferAgent(seed)
                    disc_agent.reset_life()
                disc_hits = 0
                for episode in discovery_eps:
                    disc_hits += play_disc(disc_agent, episode)
                disc_metrics = (_metrics3(disc_agent) if disc_agent is not None
                                else _metrics3(AppCeilingAgent()))
                if name in ("voi", "fresh"):
                    target = (_complement_map(disc_agent.need_sig)
                              if name == "voi" else {})
                    agent = ApplicationVoiAgent(seed, target, "voi")
                elif name == "transfer":
                    agent = ApplicationVoiAgent(seed, dict(disc_agent.need_sig), "voi")
                elif name == "no_transfer":
                    agent = ApplicationVoiAgent(seed, {}, "voi")
                elif name == "heuristic":
                    agent = ApplicationVoiAgent(seed, _complement_map(disc_agent.need_sig),
                                                "heuristic")
                elif name == "appearance_memory":
                    agent = ApplicationVoiAgent(seed, _complement_map(disc_agent.need_sig),
                                                "confirm")
                elif name == "no_abstraction":
                    agent = AppLookupAgent(seed, disc_agent.appearance_need,
                                           disc_agent.failed)
                else:
                    agent = AppCeilingAgent()
                agent.reset_life()
                new_rewards, new_step_counts = [], []
                probes_life = info_cost_life = probe_episodes = unnecessary = 0
                available_total = sum(sum(ep.available) for ep in app_eps)
                for episode in app_eps:
                    session = episode.begin()
                    if getattr(agent, "privileged", False) and hasattr(agent, "set_episode"):
                        agent.set_episode(episode)
                    agent.reset()
                    done, ep_steps, ep_success, ep_probes = False, 0, 0, 0
                    true_belief = 0.5
                    while not done:
                        observation = session.observation()
                        started = time.process_time_ns()
                        action = agent.act(observation)
                        elapsed = time.process_time_ns() - started
                        act_ns += elapsed
                        app_act_ns += elapsed
                        if action < APP3_CHOOSE:
                            obj, probe = divmod(action, PROBES)
                            if _voi_gain(true_belief, obj, q_true,
                                         episode.costs[action]) <= 1e-9:
                                unnecessary += 1
                        reward, done = session.step(action)
                        if action < APP3_CHOOSE:
                            ep_probes += 1
                            probes_life += 1
                            info_cost_life += episode.costs[action]
                            reaction = session._last[1]
                            if reaction in (0, 1):
                                probe = action % PROBES
                                match = int(reaction == SIGNATURES[
                                    episode.target_material][probe])
                                true_belief = _update_belief(
                                    true_belief, action // PROBES, q_true, match)
                        else:
                            ep_success = int(
                                episode.materials[action - APP3_CHOOSE]
                                == episode.target_material)
                        agent.observe(reward, done)
                        ep_steps += 1
                        steps += 1
                        app_steps += 1
                        phase_steps["application"] += 1
                        peak_memory = max(peak_memory, int(agent.memory_size()))
                        trace.update(struct.pack(f"<{len(observation)}i", *observation)
                                     + struct.pack("<ii", action, reward))
                    if ep_probes:
                        probe_episodes += 1
                    new_rewards.append(ep_success)
                    new_step_counts.append(ep_steps)
                metrics = _metrics3(agent)
                streak_end = _first_streak(new_rewards, success_streak)
                reached = streak_end is not None
                used_episodes = streak_end if reached else len(new_rewards)
                threshold_steps = sum(new_step_counts[:used_episodes])
                new_hits = sum(new_rewards)
                disc_count = len(discovery_eps) + len(app_eps)
                rows.append({
                    "agent": name, "seed": seed, "world": world,
                    "provided": name in PROVIDED,
                    "discovery_success": (disc_hits / len(discovery_eps)
                                          if discovery_eps else None),
                    "discovery_experiences": phase_steps["discovery"],
                    "new_success": new_hits / len(app_eps),
                    "new_experiences": phase_steps["application"],
                    "net": (VOI_PAYOFF * new_hits - info_cost_life) / len(app_eps),
                    "new_episodes_to_threshold": used_episodes,
                    "new_experiences_to_threshold": threshold_steps,
                    "threshold_reached": reached,
                    "probes": probes_life, "info_cost": info_cost_life,
                    "probe_episodes": probe_episodes,
                    "no_probe_episodes": len(app_eps) - probe_episodes,
                    "unnecessary_probes": unnecessary,
                    "available_probes": available_total,
                    "replays": 0,
                    "updates": disc_metrics["updates"] + metrics["updates"],
                    "discovery_updates": disc_metrics["updates"],
                    "new_updates": metrics["updates"],
                    "prototype_updates": (disc_metrics["prototype_updates"]
                                          + metrics["prototype_updates"]),
                    "need_updates": (disc_metrics["need_updates"]
                                     + metrics["need_updates"]),
                    "reliability_updates": (disc_metrics["reliability_updates"]
                                            + metrics["reliability_updates"]),
                    "appearance_updates": (disc_metrics["appearance_updates"]
                                           + metrics["appearance_updates"]),
                    "prototypes": metrics["prototypes"],
                    "appearance_entries": max(disc_metrics["appearance_entries"],
                                              metrics["appearance_entries"]),
                    "memory_entries": peak_memory,
                    "cpu_us_per_step": act_ns / max(steps, 1) / 1000.0,
                    "new_cpu_us_per_step": app_act_ns / max(app_steps, 1) / 1000.0,
                    "update_cpu_us": ((disc_metrics["train_ns"] + metrics["train_ns"])
                                      / 1e3 / max(disc_count, 1)),
                    "new_update_cpu_us": metrics["train_ns"] / 1e3 / max(len(app_eps), 1),
                    "trace_sha256": trace.hexdigest(),
                })
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "agents": list(agents), "experience": experience, "new_episodes": new_episodes,
        "success_streak": success_streak, "noise": noise, "dropout": dropout,
        "matrices": {"objects": OBJECTS, "application_objects": APP3_OBJECTS,
                     "materials": MATERIALS},
        "manifest": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "commit": commit, "dirty": dirty, "image": image,
            "provided_ceiling": "ceiling receives the true target object; not a learner",
            "reactions": "per probe dropout gives -1 missing, else noise flips the bit; "
                         "terminal reward = 20*success - probe costs",
            "application": "two globally fresh objects: one complement of the discovery "
                           "need material (target), one discovery need material (decoy); "
                           "one-use probes with public costs and availability",
            "cost_options": list(APP3_COST_OPTIONS),
            "availability": APP3_AVAILABILITY,
        },
        "rows": rows, "summary": _summary3(rows), "by_seed": _by_seed3(rows),
    }


def _summary3(rows):
    return _group3(rows, False)


def _by_seed3(rows):
    return _group3(rows, True)


def _group3(rows, by_seed):
    out = []
    for name in dict.fromkeys(row["agent"] for row in rows):
        groups = {}
        for row in rows:
            if row["agent"] != name:
                continue
            key = row["seed"] if by_seed else name
            groups.setdefault(key, []).append(row)
        for key, group in groups.items():
            entry = {"agent": name, "provided": name in PROVIDED}
            if by_seed:
                entry["seed"] = key
                entry["worlds"] = len(group)
            else:
                entry["rows"] = len(group)
            for key_name in AB3_KEYS:
                values = [row[key_name] for row in group if row[key_name] is not None]
                entry[key_name] = _median(values) if values else None
                if not by_seed:
                    entry[key_name + "_min"] = min(values) if values else None
                    entry[key_name + "_max"] = max(values) if values else None
            entry["threshold_share"] = sum(row["threshold_reached"]
                                           for row in group) / len(group)
            out.append(entry)
    return out


def evaluate_ab4(split, worlds=10, seeds=(0, 1, 2), agents=AB4_ARMS,
                 experience=EXPERIENCE, new_episodes=NEW_EPISODES,
                 noise=NOISE, dropout=DROPOUT, success_streak=SUCCESS_STREAK,
                 commit="unknown", dirty="unknown", image="unknown"):
    """Cross-goal transfer from own discovery memory without a handed transfer rule."""
    report = evaluate_ab3(split, worlds, seeds, agents, experience, new_episodes,
                          noise, dropout, success_streak, commit, dirty, image)
    report["protocol"] = "ab4"
    report["manifest"]["transfer"] = (
        "transfer starts from its own discovery need->signature map (no handed "
        "complement map) and corrects it from application rewards; no_transfer gets "
        "the same discovery episodes with an empty map; fresh has no discovery")
    return report


AB5_KEYS = (
    "discovery_success", "discovery_experiences", "new_success", "new_experiences",
    "net", "threshold_reached", "new_experiences_to_threshold", "probes", "info_cost",
    "probe_episodes", "no_probe_episodes", "unnecessary_probes", "prior_claims",
    "rejection_events", "rejected_needs", "first_rejection_episode",
    "first_rejection_experience", "success_before_rejection",
    "success_after_rejection", "prior_rejection_events", "prior_rejected_needs",
    "first_prior_rejection_episode", "first_prior_rejection_experience",
    "success_before_prior_rejection", "success_after_prior_rejection",
    "prior_contradictions", "prior_confirmations",
    "property_signatures", "property_updates", "usefulness_updates", "replays",
    "updates", "discovery_updates", "new_updates", "memory_entries",
    "cpu_us_per_step", "new_cpu_us_per_step",
)


def evaluate_ab5(split, worlds=5, seeds=(0, 1, 2), agents=AB5_ARMS,
                 experience=EXPERIENCE, new_episodes=NEW_EPISODES,
                 noise=NOISE, dropout=DROPOUT, success_streak=SUCCESS_STREAK,
                 reject_after=1, commit="unknown", dirty="unknown", image="unknown"):
    """Property/usefulness separation and rejection of prior goal hypotheses (val only)."""
    if split not in SPLITS or split == "test":
        raise ValueError("abstraction runs on val (or train), never test")
    if not isinstance(worlds, int) or worlds < 1 or not seeds:
        raise ValueError("worlds and seeds must be positive")
    if not isinstance(experience, int) or isinstance(experience, bool) \
            or not 0 <= experience <= EXPERIENCE:
        raise ValueError("experience must be in 0..EXPERIENCE")
    if not isinstance(new_episodes, int) or new_episodes < 1:
        raise ValueError("new episodes must be positive")
    if not isinstance(success_streak, int) or success_streak < 1:
        raise ValueError("success streak must be positive")
    if not isinstance(noise, (int, float)) or isinstance(noise, bool) or not 0 <= noise <= 1 \
            or not isinstance(dropout, (int, float)) or isinstance(dropout, bool) \
            or not 0 <= dropout <= 1 or noise + dropout > 1 + 1e-12:
        raise ValueError("noise and dropout must be probabilities with noise+dropout <= 1")
    for name in agents:
        if name not in AB5_ARMS:
            raise ValueError(f"unknown agent: {name}")
    q_true = ((1.0 - noise - dropout) / (1.0 - dropout)) if dropout < 1.0 else 0.5
    rows = []
    for name in agents:
        for seed in seeds:
            for world in range(worlds):
                discovery_eps, app_eps = episodes3(split, world, noise, dropout, new_episodes)
                disc_agent = None
                if name in AB5_DISCOVERY:
                    if name == "no_abstraction":
                        disc_agent = NoTransferAgent(seed)
                    else:
                        disc_agent = NoPrototypeSetAgent(seed)
                    disc_agent.reset_life()
                disc_steps = disc_hits = 0
                peak_memory = 0
                if disc_agent is not None:
                    for episode in discovery_eps[:experience]:
                        session, done = episode.begin(), False
                        disc_agent.reset()
                        reward = 0
                        while not done:
                            action = disc_agent.act(session.observation())
                            reward, done = session.step(action)
                            disc_agent.observe(reward, done)
                            disc_steps += 1
                            peak_memory = max(peak_memory, int(disc_agent.memory_size()))
                        disc_hits += reward
                disc_metrics = (_metrics3(disc_agent) if disc_agent is not None
                                else {key: 0 for key in (
                                    "updates", "need_updates", "reliability_updates",
                                    "appearance_updates", "prototype_updates")})
                if name == "ceiling":
                    agent = AppCeilingAgent()
                elif name == "no_abstraction":
                    agent = AppLookupAgent(seed, disc_agent.appearance_need,
                                           disc_agent.failed)
                else:
                    prior = (dict(disc_agent.need_sig)
                             if name in ("rejectable_prior", "sticky_prior") else {})
                    agent = RejectablePriorAgent(
                        seed, prior, "voi",
                        reject_after if name != "sticky_prior" else None)
                agent.reset_life()
                prior_claims = len(getattr(agent, "prior_claims", {}))
                steps = act_ns = app_steps = app_act_ns = 0
                probes_life = info_cost_life = probe_episodes = unnecessary = 0
                successes, step_counts = [], []
                rejection_events = rejected_now = 0
                first_rejection_episode = first_rejection_experience = None
                before_rej, after_rej = [], []
                prior_events = prior_rejected_now = 0
                first_prior_episode = first_prior_experience = None
                before_prior, after_prior = [], []
                for episode_index, episode in enumerate(app_eps, 1):
                    session = episode.begin()
                    if getattr(agent, "privileged", False) and hasattr(agent, "set_episode"):
                        agent.set_episode(episode)
                    agent.reset()
                    done, ep_steps, ep_success, ep_probes = False, 0, 0, 0
                    true_belief = 0.5
                    had_rejection = first_rejection_episode is not None
                    rejected_before = set(getattr(agent, "rejected_needs", ()))
                    had_prior_rejection = first_prior_episode is not None
                    prior_before = set(getattr(agent, "prior_rejected_needs", ()))
                    while not done:
                        observation = session.observation()
                        started = time.process_time_ns()
                        action = agent.act(observation)
                        elapsed = time.process_time_ns() - started
                        act_ns += elapsed
                        app_act_ns += elapsed
                        if action < APP3_CHOOSE:
                            obj, probe = divmod(action, PROBES)
                            if _voi_gain(true_belief, obj, q_true,
                                         episode.costs[action]) <= 1e-9:
                                unnecessary += 1
                        reward, done = session.step(action)
                        if action < APP3_CHOOSE:
                            ep_probes += 1
                            probes_life += 1
                            info_cost_life += episode.costs[action]
                            reaction = session._last[1]
                            if reaction in (0, 1):
                                probe = action % PROBES
                                match = int(reaction == SIGNATURES[
                                    episode.target_material][probe])
                                true_belief = _update_belief(
                                    true_belief, action // PROBES, q_true, match)
                        else:
                            ep_success = int(
                                episode.materials[action - APP3_CHOOSE]
                                == episode.target_material)
                        agent.observe(reward, done)
                        ep_steps += 1
                        steps += 1
                        app_steps += 1
                        peak_memory = max(peak_memory, int(agent.memory_size()))
                    if ep_probes:
                        probe_episodes += 1
                    rejected_after = set(getattr(agent, "rejected_needs", ()))
                    new_rejected = rejected_after - rejected_before
                    if new_rejected:
                        rejection_events += len(new_rejected)
                        if first_rejection_episode is None:
                            first_rejection_episode = episode_index
                            first_rejection_experience = steps
                    rejected_now = len(rejected_after)
                    prior_after = set(getattr(agent, "prior_rejected_needs", ()))
                    new_prior = prior_after - prior_before
                    if new_prior:
                        prior_events += len(new_prior)
                        if first_prior_episode is None:
                            first_prior_episode = episode_index
                            first_prior_experience = steps
                    prior_rejected_now = len(prior_after)
                    (after_rej if had_rejection else before_rej).append(ep_success)
                    (after_prior if had_prior_rejection else before_prior).append(ep_success)
                    successes.append(ep_success)
                    step_counts.append(ep_steps)
                metrics = _metrics3(agent)
                hits = sum(successes)
                used_episodes = _first_streak(successes, success_streak)
                reached = used_episodes is not None
                threshold_steps = sum(step_counts[:(used_episodes or len(successes))])
                rows.append({
                    "agent": name, "seed": seed, "world": world,
                    "provided": name in PROVIDED,
                    "discovery_success": (disc_hits / len(discovery_eps[:experience])
                                          if name in AB5_DISCOVERY and experience else None),
                    "discovery_experiences": disc_steps,
                    "new_success": hits / len(app_eps),
                    "new_experiences": step_counts and sum(step_counts),
                    "net": (VOI_PAYOFF * hits - info_cost_life) / len(app_eps),
                    "threshold_reached": reached,
                    "new_experiences_to_threshold": threshold_steps,
                    "probes": probes_life, "info_cost": info_cost_life,
                    "probe_episodes": probe_episodes,
                    "no_probe_episodes": len(app_eps) - probe_episodes,
                    "unnecessary_probes": unnecessary,
                    "prior_claims": prior_claims,
                    "rejection_events": rejection_events,
                    "rejected_needs": rejected_now,
                    "first_rejection_episode": first_rejection_episode,
                    "first_rejection_experience": first_rejection_experience,
                    "success_before_rejection": (sum(before_rej) / len(before_rej)
                                                 if before_rej else None),
                    "success_after_rejection": (sum(after_rej) / len(after_rej)
                                                if after_rej else None),
                    "prior_rejection_events": prior_events,
                    "prior_rejected_needs": prior_rejected_now,
                    "first_prior_rejection_episode": first_prior_episode,
                    "first_prior_rejection_experience": first_prior_experience,
                    "success_before_prior_rejection": (sum(before_prior) / len(before_prior)
                                                       if before_prior else None),
                    "success_after_prior_rejection": (sum(after_prior) / len(after_prior)
                                                      if after_prior else None),
                    "prior_contradictions": getattr(agent, "prior_contradictions", 0),
                    "prior_confirmations": getattr(agent, "prior_confirmations", 0),
                    "property_signatures": len(getattr(agent, "property_signatures", ())),
                    "property_updates": getattr(agent, "property_updates", 0),
                    "usefulness_updates": getattr(agent, "usefulness_updates", 0),
                    "replays": 0,
                    "updates": disc_metrics["updates"] + metrics["updates"],
                    "discovery_updates": disc_metrics["updates"],
                    "new_updates": metrics["updates"],
                    "memory_entries": peak_memory,
                    "cpu_us_per_step": act_ns / max(steps, 1) / 1000.0,
                    "new_cpu_us_per_step": app_act_ns / max(app_steps, 1) / 1000.0,
                })
    return {
        "protocol": "ab5", "split": split, "worlds": worlds, "seeds": list(seeds),
        "agents": list(agents), "experience": experience, "new_episodes": new_episodes,
        "success_streak": success_streak, "reject_after": reject_after,
        "noise": noise, "dropout": dropout,
        "manifest": {
            "python": platform.python_version(), "commit": commit,
            "dirty": dirty, "image": image,
            "provided_ceiling": "ceiling receives the true target object; not a learner",
            "knowledge_split": "probe-only property_signatures vs reward-only usefulness"
                               " evidence/target_sig; no complement inference on failure",
            "transfer_rule": "prior is own discovery need->signature map; rejectable "
                             "hypothesis vs sticky control; no _complement_map",
        },
        "rows": rows, "summary": _group5(rows, False), "by_seed": _group5(rows, True),
    }


def _group5(rows, by_seed):
    out = []
    for name in dict.fromkeys(row["agent"] for row in rows):
        groups = {}
        for row in rows:
            if row["agent"] != name:
                continue
            key = row["seed"] if by_seed else name
            groups.setdefault(key, []).append(row)
        for key, group in groups.items():
            entry = {"agent": name, "provided": name in PROVIDED}
            if by_seed:
                entry["seed"] = key
                entry["worlds"] = len(group)
            else:
                entry["rows"] = len(group)
            for field in AB5_KEYS:
                values = [row[field] for row in group if row[field] is not None]
                entry[field] = _median(values) if values else None
                if not by_seed:
                    entry[field + "_min"] = min(values) if values else None
                    entry[field + "_max"] = max(values) if values else None
            entry["threshold_share"] = (sum(row["threshold_reached"] for row in group)
                                       / len(group))
            out.append(entry)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.skill_abstraction",
                                     description=__doc__)
    parser.add_argument("--split", default="val")
    parser.add_argument("--out", required=True)
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--agents", default=None)
    parser.add_argument("--experience", type=int, default=EXPERIENCE)
    parser.add_argument("--transfer", type=int, default=TRANSFER)
    parser.add_argument("--protocol", choices=("ab1", "ab2", "ab3", "ab4", "ab5"), default="ab1")
    parser.add_argument("--noise", type=float, default=NOISE)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--new-episodes", type=int, default=NEW_EPISODES)
    parser.add_argument("--success-streak", type=int, default=SUCCESS_STREAK)
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--dirty", default="unknown")
    parser.add_argument("--image", default="unknown")
    args = parser.parse_args(argv)
    agents = (tuple(args.agents.split(",")) if args.agents is not None else
              (AB5_ARMS if args.protocol == "ab5" else
               (AB4_ARMS if args.protocol == "ab4" else
                (AB3_ARMS if args.protocol == "ab3" else
                 (AB2_ARMS if args.protocol == "ab2" else AGENT_NAMES)))))
    try:
        if args.protocol == "ab5":
            report = evaluate_ab5(args.split, args.worlds, _ints(args.seeds, "seeds"),
                                  agents, args.experience, args.new_episodes, args.noise,
                                  args.dropout, args.success_streak,
                                  commit=args.commit, dirty=args.dirty, image=args.image)
        elif args.protocol == "ab4":
            report = evaluate_ab4(args.split, args.worlds, _ints(args.seeds, "seeds"),
                                  agents, args.experience, args.new_episodes,
                                  args.noise, args.dropout, args.success_streak,
                                  args.commit, args.dirty, args.image)
        elif args.protocol == "ab3":
            report = evaluate_ab3(args.split, args.worlds, _ints(args.seeds, "seeds"), agents,
                                  args.experience, args.new_episodes, args.noise,
                                  args.dropout, args.success_streak,
                                  args.commit, args.dirty, args.image)
        elif args.protocol == "ab2":
            report = evaluate_ab2(args.split, args.worlds, _ints(args.seeds, "seeds"), agents,
                                  args.experience, args.new_episodes, args.noise,
                                  args.dropout, args.success_streak,
                                  args.commit, args.dirty, args.image)
        else:
            report = evaluate(args.split, args.worlds, _ints(args.seeds, "seeds"), agents,
                              args.experience, args.transfer)
    except ValueError as error:
        print(f"lab.skill_abstraction: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
