"""E5a step 2: free acquisition of material information across episodes.
The environment is ``E5a(delivered=False)``: same worlds, need schedule and cost as
step 1, but the agent starts at the episode start with no delivered probe history.
Agents see observations and rewards only; ``FreePrivilegedAgent`` is a marked
evaluation-only oracle.  ``LearnedProbeAgent`` learns one cross-episode policy
weight: before the need it chooses (with a Bernoulli policy) whether to seek and
probe unknown appearances; only the episode reward updates the weight.
"""
from __future__ import annotations
import hashlib
import heapq
import math
import random
import struct
import time
from dataclasses import dataclass
from . import e5a_agents, grid
from .env import SPLITS

MANIPULATE = e5a_agents.MANIPULATE
OBJECT_BASE, NEED_ACTIVE, NEED_PROPERTY = 3, 17, 18
REACTION = 21


class LearnedProbeAgent(e5a_agents.FeaturePlannerAgent):
    """Feature+map navigator with a learned cross-episode probing policy.

    Learning rule: one Bernoulli decision per episode (probe unknown appearances
    before the need, or do not manipulate before it).  With p = sigmoid(weight),
    a ~ Bernoulli(p); after the terminal reward r, one REINFORCE update
    weight += lr * (r - baseline) * (a - p), baseline += 0.1 * (r - baseline).
    Budget: 2 persistent scalars, one sample and one update per episode; no
    exploration bonus and no reward other than the task reward.
    """
    learning = True

    def __init__(self, seed=0, reset_each=False, lr=0.5):
        self._random = random.Random(seed)
        self._reset_each, self._lr = reset_each, lr
        self.weight, self.baseline, self.updates, self.train_ns = 0.0, 0.0, 0, 0
        self.reset()

    def _choose_probe_mode(self):
        p = 1.0 / (1.0 + math.exp(-self.weight))
        self._prob = p
        self._decision = int(self._random.random() < p)
        return bool(self._decision)

    def reset(self):
        e5a_agents.FeaturePlannerAgent.reset(self)
        if self._reset_each:
            self.weight, self.baseline, self.updates = 0.0, 0.0, 0
        self._updated, self._was_active = False, False
        self._probe_mode = self._choose_probe_mode()

    def observe(self, reward, done):
        if not (self.learning and not self._reset_each and done and not self._updated):
            return
        started = time.process_time_ns()
        advantage = reward - self.baseline
        self.weight = max(-4.0, min(4.0, self.weight
                                    + self._lr * advantage * (self._decision - self._prob)))
        self.baseline += 0.1 * (reward - self.baseline)
        self.updates += 1
        self._updated = True
        self.train_ns += time.process_time_ns() - started

    def _nearest(self, cells):
        return min(cells, key=lambda c: (abs(c[0] - self._pos[0]) + abs(c[1] - self._pos[1]), c))

    def _unknown(self):
        cells = [c for c, appearance in self.objects.items() if appearance not in self.features]
        return self._nearest(cells) if cells else None

    def _matching(self, need):
        cells = [c for c, appearance in self.objects.items()
                 if self.features.get(appearance) == need]
        if not cells:
            cells = [c for c, appearance in self.objects.items()
                     if appearance not in self.features]
        return self._nearest(cells) if cells else None

    def _path_to(self, target, adjacent):
        start = (self._pos, self._heading)
        best, came, heap, goal = {start: 0}, {}, [(0, start)], None
        while heap:
            cost, state = heapq.heappop(heap)
            if cost != best[state]:
                continue
            cell, heading = state
            dr, dc = grid.DIRECTIONS[heading]
            if (adjacent and (cell[0] + dr, cell[1] + dc) == target) or (
                    not adjacent and cell == target):
                goal = state
                break
            forward = (cell[0] + dr, cell[1] + dc)
            for action in (grid.FORWARD, grid.TURN_LEFT, grid.TURN_RIGHT):
                if action == grid.FORWARD:
                    if forward in self._walls:
                        continue
                    step, nxt = (1 if forward in self._free else 4), (forward, heading)
                else:
                    h2 = (heading + 3) % 4 if action == grid.TURN_LEFT else (heading + 1) % 4
                    step, nxt = 1, (cell, h2)
                new_cost = cost + step
                if new_cost < best.get(nxt, 10**9):
                    best[nxt], came[nxt] = new_cost, (state, action)
                    heapq.heappush(heap, (new_cost, nxt))
        if goal is None:
            return None
        actions = []
        while goal != start:
            goal, action = came[goal][0], came[goal][1]
            actions.append(action)
        return actions[::-1]

    def _plan_to(self, target):
        path = self._path_to(target, True)
        return [] if path is None else path + [MANIPULATE]

    def _explore(self):
        known = self._free | self._walls
        if not self._free:
            return None
        frontier = set()
        for r, c in self._free:
            for dr, dc in grid.DIRECTIONS:
                cell = (r + dr, c + dc)
                if cell not in known:
                    frontier.add(cell)
        if not frontier:
            return None
        return self._path_to(self._nearest(frontier), False)

    def act(self, observation):
        self._sync(observation)
        self._record(observation)
        active = bool(observation[NEED_ACTIVE])
        if active and not self._was_active:
            self._was_active, self._plan = True, []
        if not self._plan:
            if active:
                target = self._matching(observation[NEED_PROPERTY])
                self._plan = self._plan_to(target) if target is not None else []
                if not self._plan:
                    self._plan = self._explore() or []
            elif self._probe_mode:
                target = self._unknown()
                self._plan = self._plan_to(target) if target is not None else []
                if not self._plan:
                    self._plan = self._explore() or []
        if self._plan:
            return self._plan.pop(0)
        return grid.TURN_LEFT

    def memory_size(self):
        return super().memory_size() + (2 if self.learning else 0)


class ScriptedProbeAgent(LearnedProbeAgent):
    """Marked scripted reference: always probe unknown appearances before the need."""
    scripted = True
    learning = False

    def __init__(self):
        super().__init__(seed=0)

    def _choose_probe_mode(self):
        self._prob, self._decision = 1.0, 1
        return True


class FreePrivilegedAgent:
    """Evaluation-only ceiling: true optimal approach to a matching object."""
    privileged = True

    def __init__(self):
        self._actions, self._index = (), 0

    def set_episode(self, episode):
        from .e5a import _approach
        options = []
        for obj in episode.objects:
            if obj.prop == episode.need_property:
                found = _approach(episode.walls, episode.size, episode.start,
                                  episode.heading, obj.cell)
                if found is not None:
                    options.append(found[0])
        self._actions = tuple(min(options, key=len)) if options else ()

    def reset(self):
        self._index = 0

    def act(self, observation):
        if self._index < len(self._actions):
            action = self._actions[self._index]
            self._index += 1
            return action
        return MANIPULATE

    def observe(self, reward, done):
        pass

    def memory_size(self):
        return len(self._actions)


AGENT_FACTORIES = {
    "learner": lambda seed: LearnedProbeAgent(seed),
    "learner_reset": lambda seed: LearnedProbeAgent(seed, reset_each=True),
    "retry_planner": lambda seed: e5a_agents.RetryPlannerAgent(),
    "cheap_automaton": lambda seed: e5a_agents.CheaperFirstAutomaton(),
    "random": lambda seed: e5a_agents.RandomAgent(seed),
    "probe_reference": lambda seed: ScriptedProbeAgent(),
    "privileged": lambda seed: FreePrivilegedAgent(),
}
AGENT_NAMES = tuple(AGENT_FACTORIES)


@dataclass(frozen=True)
class FreeResult:
    success: float
    ticks: float
    out_of_view: float
    probes_before_need: float
    probes_after_need: float
    updates: float
    cpu_us_per_tick: float
    train_cpu_us: float
    memory_size: float
    trace_sha256: str
    worlds: tuple[tuple[int, int, int], ...] = ()


def evaluate_free(environment, agent, split, episodes, allow_test=False, lives=1):
    if split not in SPLITS or (split == "test" and not allow_test) or episodes < 1 or lives < 1:
        raise ValueError("unsupported split, episode count or lives")
    if getattr(environment, "delivered", True):
        raise ValueError("free evaluation requires delivered=False")
    trace = hashlib.sha256(split.encode("ascii"))
    wins = information = ticks_total = probes_pre = probes_post = updates = 0
    cpu_ns = train_ns = memory = 0
    worlds, total = [], lives * episodes
    for life in range(lives):
        for index in range(episodes):
            episode = environment.episode(split, index)
            session = episode.begin()
            if getattr(agent, "privileged", False):
                agent.set_episode(episode)
            agent.reset()
            start_updates = getattr(agent, "updates", 0)
            start_train_ns = getattr(agent, "train_ns", 0)
            trace.update(b"life" + struct.pack("<Q", life) + b"episode"
                         + struct.pack("<Q", index))
            matching = {o.appearance for o in episode.objects if o.prop == episode.need_property}
            hidden, pre, failed_post, post = None, 0, 0, 0
            reward, done, tick, peak = 0, False, 0, 0
            observed, win_appearance = {}, None
            while not done:
                observation = session.observation()
                active = bool(observation[NEED_ACTIVE])
                front_code = observation[grid.VIEW_INDEX[(1, 0)]]
                front = front_code - OBJECT_BASE if front_code >= OBJECT_BASE else None
                if observation[REACTION] and front is not None:
                    observed[front] = observation[REACTION] - 1
                if active and hidden is None:
                    hidden = not any(code >= OBJECT_BASE
                                     and code - OBJECT_BASE in matching
                                     for code in observation[: grid.VIEW_SIZE])
                started = time.process_time_ns()
                action = agent.act(observation)
                cpu_ns += time.process_time_ns() - started
                reward, done = session.step(action)
                executed = session.performed
                agent.observe(reward, done)
                tick += 1
                if hasattr(agent, "memory_size"):
                    peak = max(peak, int(agent.memory_size()))
                if executed == MANIPULATE and not active:
                    pre += 1
                if executed == MANIPULATE and active:
                    post += 1
                    if reward == 0:
                        failed_post += 1
                if reward == 1:
                    win_appearance = front
                trace.update(bytes(observation) + struct.pack("<ii", executed, reward))
            wins += int(reward == 1)
            out = int(reward == 1 and bool(hidden) and failed_post == 0
                      and win_appearance is not None
                      and observed.get(win_appearance) == episode.need_property)
            information += out
            ticks_total, probes_pre, probes_post = ticks_total + tick, probes_pre + pre, probes_post + post
            updates += getattr(agent, "updates", 0) - start_updates
            train_ns += getattr(agent, "train_ns", 0) - start_train_ns
            memory += peak
            worlds.append((int(reward == 1), out, pre))
    return FreeResult(wins / total, ticks_total / total, information / total,
                      probes_pre / total, probes_post / total, updates / total,
                      cpu_ns / max(ticks_total, 1) / 1000.0, train_ns / total / 1000.0,
                      memory / total, trace.hexdigest(), tuple(worlds))


def learning_curve(result, block=20):
    out = []
    for start in range(0, len(result.worlds), block):
        chunk = result.worlds[start:start + block]
        out.append({"episodes": len(chunk),
                    "success": sum(w for w, _, _ in chunk) / len(chunk),
                    "probes_before_need": sum(p for _, _, p in chunk) / len(chunk)})
    return tuple(out)


def run(environment, agents, split, episodes, seeds, block=None, lives=1):
    rows = []
    for name in agents:
        for seed in seeds:
            agent = AGENT_FACTORIES[name](seed)
            r = evaluate_free(environment, agent, split, episodes, lives=lives)
            rows.append({"agent": name, "seed": seed, "success": r.success, "ticks": r.ticks,
                         "out_of_view": r.out_of_view,
                         "probes_before_need": r.probes_before_need,
                         "probes_after_need": r.probes_after_need, "updates": r.updates,
                         "cpu_us_per_tick": r.cpu_us_per_tick, "train_cpu_us": r.train_cpu_us,
                         "memory_size": r.memory_size, "trace_sha256": r.trace_sha256,
                         "weight": getattr(agent, "weight", None),
                         "baseline": getattr(agent, "baseline", None),
                         "episodes": episodes, "lives": lives, "worlds": r.worlds,
                         "curve": learning_curve(r, episodes if block is None else block)})
    return rows


def medians(rows):
    keys = ("success", "ticks", "out_of_view", "probes_before_need", "probes_after_need",
            "updates", "cpu_us_per_tick", "train_cpu_us", "memory_size")
    out = []
    for name in dict.fromkeys(row["agent"] for row in rows):
        group = [row for row in rows if row["agent"] == name]
        entry = {"agent": name, "seeds": len(group)}
        for key in keys:
            values = sorted(float(row[key]) for row in group)
            mid = len(values) // 2
            entry[key] = values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2
        out.append(entry)
    return out


def spread(rows):
    """Per-world success spread over seeds/lives; worlds may repeat with lives."""
    out = []
    for name in dict.fromkeys(row["agent"] for row in rows):
        group = [row for row in rows if row["agent"] == name]
        count = group[0]["episodes"]
        values = [[] for _ in range(count)]
        for row in group:
            for position, world in enumerate(row["worlds"]):
                values[position % count].append(world[0])
        means = sorted(sum(v) / len(v) for v in values)
        mid = len(means) // 2
        median = means[mid] if len(means) % 2 else (means[mid - 1] + means[mid]) / 2
        out.append({"agent": name, "worlds": count, "lo": means[0], "med": median,
                    "hi": means[-1], "any": sum(m > 0 for m in means) / count,
                    "all": sum(m == 1 for m in means) / count})
    return out


def curve_medians(rows):
    out = {}
    for name in dict.fromkeys(row["agent"] for row in rows):
        group = [row for row in rows if row["agent"] == name]
        curves = []
        for block in range(len(group[0]["curve"])):
            entry = {}
            for key in ("success", "probes_before_need"):
                values = sorted(float(row["curve"][block][key]) for row in group)
                mid = len(values) // 2
                entry[key] = values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2
            curves.append(entry)
        out[name] = curves
    return out


def paired_ci(rows, first, second, key="probes_before_need", samples=2000, seed=0):
    """Paired per-world mean difference between agents and deterministic bootstrap 95% CI."""
    index = {"success": 0, "out_of_view": 1, "probes_before_need": 2}[key]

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
    return {"mean": mean, "lo": boot[int(0.025 * samples)], "hi": boot[int(0.975 * samples)],
            "worlds": len(differences)}
