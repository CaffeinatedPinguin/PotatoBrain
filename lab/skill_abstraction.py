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
    parser.add_argument("--protocol", choices=("ab1", "ab2"), default="ab1")
    parser.add_argument("--noise", type=float, default=NOISE)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--new-episodes", type=int, default=NEW_EPISODES)
    parser.add_argument("--success-streak", type=int, default=SUCCESS_STREAK)
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--dirty", default="unknown")
    parser.add_argument("--image", default="unknown")
    args = parser.parse_args(argv)
    agents = (tuple(args.agents.split(",")) if args.agents is not None else
              (AB2_ARMS if args.protocol == "ab2" else AGENT_NAMES))
    try:
        if args.protocol == "ab2":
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
