"""LOOP1 S1 control/toggle calibration (train calibration, val screening).

Controls see only the public ``Observation``: existing random/reactive stubs, a wall
follower, an explicit-memory bounded planner and a tabular Q learner, plus shortcut
probes (camper, cyclic).  The marked privileged ceiling is evaluator-only and uses
true world truth.  Each difficulty flag is toggled off one at a time; ``test`` is
refused by API and CLI.  Timings on a shared host are not citable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import resource
import statistics
import sys
import time
from collections import deque
from pathlib import Path

from lab.env import SPLITS
from lab.loop1_contract import (Brain, COUNTER_KEYS, Evaluator, RandomBrain, ReactiveBrain,
                                Runner, canonical, sha256_json)
from lab.loop1_world import (ACTION_NAMES, DEFAULT_FLAGS, DIRECTIONS, FLAG_NAMES, FREE,
                             INITIAL_NEEDS, NEED_MAX, PHASE_LENGTH, RADIUS, REFILL, RES_A,
                             RES_B, SCHEDULE_CLOSED, SCHEDULE_PERIOD, SIZE, STAY, CONSUME,
                             UNKNOWN, WALL, Body, World, body_seed, evaluator_seed,
                             normalize_flags)

EXPERIMENT = "loop1-s1"
DEFAULT_WORLDS = 6
DEFAULT_SEEDS = (0, 1, 2)
CALIBRATION_TICKS = (64, 96, 128)
FROZEN_TICKS = 64  # frozen by train calibration (first passing absent; tie -> smaller)
CONTROL_ARMS = ("random", "reactive", "wall_follower", "planner", "q_learning")
SHORTCUT_ARMS = ("camper", "cyclic")
ARMS = CONTROL_ARMS + SHORTCUT_ARMS
PLANNER_NODES = 64
CYCLE_ACTIONS = (0, 1, 2, 3, 5, 4)
CRITERIA = {
    "primary_endpoint": "survival_fraction = alive_steps / ticks",
    "strongest_simple_control_below": 0.8,
    "ceiling_at_least": 0.8,
    "ceiling_minus_random_at_least": 0.2,
    "inconclusive_difference_below": 0.2,
    "toggle_load_bearing_at_least": 0.2,
}


def _side(obs) -> int:
    return math.isqrt(len(obs.sensor_patch))


def _blocked_full(full, cell) -> bool:
    row, col = cell
    if not (0 <= row < SIZE and 0 <= col < SIZE):
        return True
    return full[row * SIZE + col] == WALL


class _FullTracker:
    """Track own position under full-view observations (map visible, position hidden)."""

    def __init__(self, full=None):
        self.candidates = set()
        if full is not None:
            self.init(full)

    def init(self, full):
        self.candidates = {(r, c) for r in range(1, SIZE - 1)
                           for c in range(1, SIZE - 1)
                           if full[r * SIZE + c] not in (WALL, RES_A, RES_B)}

    def update(self, full, action, outcome):
        if action >= 4:
            return
        dr, dc = DIRECTIONS[action]
        if outcome == "moved":
            self.candidates = {(r + dr, c + dc) for r, c in self.candidates
                               if not _blocked_full(full, (r + dr, c + dc))}
        elif outcome == "blocked":
            self.candidates = {(r, c) for r, c in self.candidates
                               if _blocked_full(full, (r + dr, c + dc))}
        if not self.candidates:
            self.init(full)

    def pos(self):
        return next(iter(self.candidates)) if len(self.candidates) == 1 else None

    def split_action(self, full) -> int:
        if len(self.candidates) <= 1:
            return 0
        best = None
        for action in range(4):
            dr, dc = DIRECTIONS[action]
            blocked = sum(1 for r, c in self.candidates
                          if _blocked_full(full, (r + dr, c + dc)))
            score = min(blocked, len(self.candidates) - blocked)
            if best is None or score > best[0]:
                best = (score, action)
        return best[1]


class WallFollowerBrain(Brain):
    """Simple local wall/edge follower; memoryless in partial view (heading only)."""

    kind = "wall_follower"

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.heading = 0
        self.full_map = None
        self.tracker = None

    def _consume_here(self, obs, center_code):
        need = 0 if obs.own_needs[0] <= obs.own_needs[1] else 1
        if center_code == RES_A + need and obs.own_needs[need] <= NEED_MAX - 1:
            return CONSUME
        return None

    def act(self, observation):
        self._decide()
        patch = observation.sensor_patch
        side = _side(observation)
        if side == SIZE:
            self.full_map = patch
            if self.tracker is None:
                self.tracker = _FullTracker(patch)
            pos = self.tracker.pos()
            if pos is None:
                return self.tracker.split_action(patch)
            center = patch[pos[0] * SIZE + pos[1]]
            consume = self._consume_here(observation, center)
            if consume is not None:
                return consume
            order = [self.heading, (self.heading + 1) % 4, (self.heading + 3) % 4,
                     (self.heading + 2) % 4]
            for action in order:
                dr, dc = DIRECTIONS[action]
                nxt = (pos[0] + dr, pos[1] + dc)
                if not _blocked_full(patch, nxt):
                    self.heading = action
                    return action
            return STAY
        center = patch[len(patch) // 2]
        consume = self._consume_here(observation, center)
        if consume is not None:
            return consume
        order = [self.heading, (self.heading + 1) % 4, (self.heading + 3) % 4,
                 (self.heading + 2) % 4]
        for action in order:
            dr, dc = DIRECTIONS[action]
            index = (RADIUS + dr) * side + (RADIUS + dc)
            if patch[index] in (FREE, RES_A, RES_B):
                self.heading = action
                return action
        return STAY

    def observe(self, observation, action, next_observation, outcome, done):
        self._experience()
        if _side(next_observation) == SIZE:
            full = next_observation.sensor_patch
            self.full_map = full
            if self.tracker is None:
                self.tracker = _FullTracker(full)
            self.tracker.update(full, action, outcome)

    def snapshot(self):
        snap = super().snapshot()
        snap["wall"] = {"heading": self.heading,
                        "full_map": list(self.full_map) if self.full_map is not None else None,
                        "candidates": ([list(c) for c in sorted(self.tracker.candidates)]
                                       if self.tracker is not None else None)}
        return snap

    def restore(self, snap):
        super().restore(snap)
        data = snap.get("wall", {})
        self.heading = int(data.get("heading", 0))
        full = data.get("full_map")
        self.full_map = tuple(full) if full is not None else None
        cand = data.get("candidates")
        self.tracker = None
        if cand is not None:
            self.tracker = _FullTracker()
            self.tracker.candidates = {(int(r), int(c)) for r, c in cand}


class PlannerBrain(Brain):
    """Explicit-memory bounded planner on the observed local map (no privileged map)."""

    kind = "planner"

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.pos = (0, 0)
        self.map = {}
        self.resources = {0: set(), 1: set()}
        self.full_map = None
        self.tracker = None

    def _update_patch(self, obs):
        patch = obs.sensor_patch
        if _side(obs) != 2 * RADIUS + 1:
            return
        side = 2 * RADIUS + 1
        for index, code in enumerate(patch):
            if code == UNKNOWN:
                continue
            dr, dc = index // side - RADIUS, index % side - RADIUS
            cell = (self.pos[0] + dr, self.pos[1] + dc)
            self.map[cell] = code
            if code == RES_A:
                self.resources[0].add(cell)
            elif code == RES_B:
                self.resources[1].add(cell)

    def _record_full_resources(self, full):
        for index, code in enumerate(full):
            cell = (index // SIZE, index % SIZE)
            if code == RES_A:
                self.resources[0].add(cell)
            elif code == RES_B:
                self.resources[1].add(cell)

    def _bfs(self, start, is_goal, passable, limit=PLANNER_NODES):
        queue = deque([(start, [])])
        seen = {start}
        nodes = 0
        while queue and nodes < limit:
            cell, path = queue.popleft()
            nodes += 1
            for action, (dr, dc) in enumerate(DIRECTIONS):
                nxt = (cell[0] + dr, cell[1] + dc)
                if nxt in seen:
                    continue
                new_path = path + [action]
                if is_goal(nxt):
                    return new_path
                if not passable(nxt):
                    continue
                seen.add(nxt)
                queue.append((nxt, new_path))
        return None

    def _resource_path(self, pos, need, passable):
        if not self.resources[need]:
            return None
        return self._bfs(pos, lambda c: c in self.resources[need], passable)

    def _explore_path(self, pos):
        return self._bfs(pos, lambda c: c not in self.map,
                         lambda c: c in self.map and self.map[c] != WALL)

    def _choose_path(self, pos, needs, passable, center_code, need_here=None):
        need = 0 if needs[0] <= needs[1] else 1
        if center_code == RES_A + need and needs[need] <= NEED_MAX - 1:
            return CONSUME
        path = self._resource_path(pos, need, passable)
        if not path:
            path = self._resource_path(pos, 1 - need, passable)
        if not path:
            path = self._explore_path(pos)
        if path:
            return path[0]
        for action, (dr, dc) in enumerate(DIRECTIONS):
            nxt = (pos[0] + dr, pos[1] + dc)
            if not passable(nxt):
                continue
            if need_here is not None and not _blocked_full(need_here, nxt):
                return action
            if need_here is None and self.map.get(nxt) not in (None, WALL):
                return action
        return STAY

    def act(self, observation):
        self._decide()
        side = _side(observation)
        if side == SIZE:
            full = observation.sensor_patch
            self.full_map = full
            if self.tracker is None:
                self.tracker = _FullTracker(full)
            self._record_full_resources(full)
            pos = self.tracker.pos()
            if pos is None:
                return self.tracker.split_action(full)
            center = full[pos[0] * SIZE + pos[1]]
            return self._choose_path(pos, observation.own_needs,
                                     lambda c: not _blocked_full(full, c),
                                     center, need_here=full)
        self._update_patch(observation)
        center = observation.sensor_patch[len(observation.sensor_patch) // 2]
        return self._choose_path(self.pos, observation.own_needs,
                                 lambda c: self.map.get(c, FREE) != WALL, center)

    def observe(self, observation, action, next_observation, outcome, done):
        self._experience()
        if _side(next_observation) == SIZE:
            full = next_observation.sensor_patch
            self.full_map = full
            if self.tracker is None:
                self.tracker = _FullTracker(full)
            self.tracker.update(full, action, outcome)
            self._record_full_resources(full)
            return
        if action < 4:
            dr, dc = DIRECTIONS[action]
            if outcome == "moved":
                self.pos = (self.pos[0] + dr, self.pos[1] + dc)
            elif outcome == "blocked":
                self.map[(self.pos[0] + dr, self.pos[1] + dc)] = WALL
        self._update_patch(next_observation)

    def snapshot(self):
        snap = super().snapshot()
        snap["planner"] = {
            "pos": list(self.pos),
            "map": [[r, c, code] for (r, c), code in self.map.items()],
            "resources": {str(k): [list(c) for c in sorted(v)]
                          for k, v in self.resources.items()},
            "full_map": list(self.full_map) if self.full_map is not None else None,
            "candidates": ([list(c) for c in sorted(self.tracker.candidates)]
                           if self.tracker is not None else None),
        }
        return snap

    def restore(self, snap):
        super().restore(snap)
        data = snap.get("planner", {})
        self.pos = tuple(int(x) for x in data.get("pos", [0, 0]))
        self.map = {(int(r), int(c)): int(code) for r, c, code in data.get("map", [])}
        self.resources = {0: set(), 1: set()}
        for key, coords in data.get("resources", {}).items():
            self.resources[int(key)] = {(int(r), int(c)) for r, c in coords}
        full = data.get("full_map")
        self.full_map = tuple(full) if full is not None else None
        cand = data.get("candidates")
        self.tracker = None
        if cand is not None:
            self.tracker = _FullTracker()
            self.tracker.candidates = {(int(r), int(c)) for r, c in cand}


class QBrain(Brain):
    """Tabular Q learner with observation-only state and own-needs reward."""

    kind = "q_learning"

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.q = {}
        self.last_state = None
        self.last_action = None
        self.alpha, self.gamma, self.epsilon = 0.2, 0.9, 0.2

    def _state(self, obs):
        patch = obs.sensor_patch
        side = _side(obs)
        b0 = min(4, obs.own_needs[0] // 16)
        b1 = min(4, obs.own_needs[1] // 16)
        if side == 2 * RADIUS + 1:
            center = len(patch) // 2
            local = (patch[center], patch[center - side], patch[center + 1],
                     patch[center + side], patch[center - 1])
        else:
            local = tuple(patch)
        return local + (b0, b1, obs.last_outcome)

    def act(self, observation):
        self._decide()
        state = self._state(observation)
        values = self.q.setdefault(state, [0.0] * 6)
        if self.rng.random() < self.epsilon:
            action = self.rng.randrange(6)
        else:
            action = max(range(6), key=lambda a: (values[a], -a))
        self.last_state, self.last_action = state, action
        self.counters["predictions"] += 1
        return action

    def observe(self, observation, action, next_observation, outcome, done):
        self._experience()
        reward = sum(next_observation.own_needs) - sum(observation.own_needs)
        if done:
            reward -= 100.0
        state = self.last_state if self.last_state is not None else self._state(observation)
        action = self.last_action if self.last_action is not None else action
        values = self.q.setdefault(state, [0.0] * 6)
        next_values = self.q.setdefault(self._state(next_observation), [0.0] * 6)
        target = reward + (0.0 if done else self.gamma * max(next_values))
        values[action] += self.alpha * (target - values[action])
        self.counters["updates"] += 1

    def snapshot(self):
        snap = super().snapshot()
        snap["q"] = {"entries": [[list(k), list(v)] for k, v in self.q.items()],
                     "last_state": list(self.last_state) if self.last_state else None,
                     "last_action": self.last_action}
        return snap

    def restore(self, snap):
        super().restore(snap)
        data = snap.get("q", {})
        self.q = {tuple(k): [float(x) for x in v] for k, v in data.get("entries", [])}
        last = data.get("last_state")
        self.last_state = tuple(last) if last is not None else None
        self.last_action = data.get("last_action")


class CamperBrain(ReactiveBrain):
    """Shortcut probe: reach a visible resource, then stay there and consume forever."""

    kind = "camper"

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.camping = False

    def act(self, observation):
        patch = observation.sensor_patch
        center = patch[len(patch) // 2]
        if self.camping or center in (RES_A, RES_B):
            self.camping = True
            self._decide()
            return CONSUME if center in (RES_A, RES_B) else STAY
        return super().act(observation)

    def snapshot(self):
        snap = super().snapshot()
        snap["camper"] = {"camping": self.camping}
        return snap

    def restore(self, snap):
        super().restore(snap)
        self.camping = bool(snap.get("camper", {}).get("camping", False))


class CycleBrain(Brain):
    """Shortcut probe: fixed cyclic action sequence independent of observations."""

    kind = "cyclic"

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.index = 0

    def act(self, observation):
        self._decide()
        action = CYCLE_ACTIONS[self.index % len(CYCLE_ACTIONS)]
        self.index += 1
        return action

    def observe(self, observation, action, next_observation, outcome, done):
        self._experience()

    def snapshot(self):
        snap = super().snapshot()
        snap["cycle"] = {"index": self.index}
        return snap

    def restore(self, snap):
        super().restore(snap)
        self.index = int(snap.get("cycle", {}).get("index", 0))


class NoNeedsWorld(World):
    """Evaluator-only diagnostic: needs held constant so they cannot affect survival."""

    def step(self, body, action):
        body.needs = list(INITIAL_NEEDS)
        observation, _ = super().step(body, action)
        body.needs = list(INITIAL_NEEDS)
        body.alive, body.done = True, False
        return self.observe(body), False


def make_s1_brain(arm: str, seed: int = 0) -> Brain:
    if arm == "random":
        return RandomBrain(seed)
    if arm == "reactive":
        return ReactiveBrain(seed)
    if arm == "wall_follower":
        return WallFollowerBrain(seed)
    if arm == "planner":
        return PlannerBrain(seed)
    if arm == "q_learning":
        return QBrain(seed)
    if arm == "camper":
        return CamperBrain(seed)
    if arm == "cyclic":
        return CycleBrain(seed)
    raise ValueError(f"unknown arm: {arm!r}")


def _true_path(world, start, goal):
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        cell, path = queue.popleft()
        if cell == goal:
            return path
        for action, (dr, dc) in enumerate(DIRECTIONS):
            nxt = (cell[0] + dr, cell[1] + dc)
            if nxt in seen or world.blocked(nxt):
                continue
            seen.add(nxt)
            queue.append((nxt, path + [action]))
    return None


def _ceiling_action(world, body) -> int:
    """Marked privileged ceiling: true map, needs, stocks/timers and schedule."""
    here = world.resource_index(body.pos)
    if (here is not None and world.resource_available(here)
            and body.needs[here] <= NEED_MAX - 4):
        return CONSUME
    needs = (0, 1) if world.flags["two_needs"] else (0,)
    best = None
    for need in needs:
        path = _true_path(world, body.pos, world.resource_cells[need])
        if path is None:
            continue
        arrival = world.tick + len(path)
        stock_ready = arrival
        if world.flags["delayed_consequence"] and world.stocks[need] == 0:
            stock_ready = max(arrival, world.tick + world.timers[need])
        when = stock_ready
        for _ in range(200):
            if world._open(need, when):
                break
            when += 1
        wait = when - world.tick
        after_target = min(NEED_MAX, body.needs[need] - wait + REFILL)
        other = 1 - need
        after_other = (body.needs[other] - wait
                       if world.flags["two_needs"] and other in needs else NEED_MAX)
        margin = min(after_target, after_other)
        key = (margin, -wait)
        if best is None or key > best[0]:
            best = (key, path)
    if best is None:
        return STAY
    path = best[1]
    return path[0] if path else STAY


def _run_life(split, index, seed, arm, ticks, flags, needs_off=False):
    if arm == "ceiling":
        world = NoNeedsWorld(split, index, flags) if needs_off else World(split, index, flags)
        body = Body(world.start, body_seed(split, index))
        evaluator = Evaluator(evaluator_seed(split, index))
        started = time.process_time_ns()
        actions = []
        for _ in range(ticks):
            action = _ceiling_action(world, body)
            next_obs, done = world.step(body, action)
            evaluator.record(world, body, action, next_obs.last_outcome, done)
            actions.append(action)
            if done:
                break
        elapsed_ns = time.process_time_ns() - started
        counters = {name: 0 for name in COUNTER_KEYS}
        counters["own_exp"] = counters["delivered_exp"] = counters["decisions"] = len(actions)
        state_bytes = len(canonical({"world": world.snapshot(), "body": body.snapshot()}))
        brain_bytes = 0
    else:
        world = NoNeedsWorld(split, index, flags) if needs_off else World(split, index, flags)
        body = Body(world.start, body_seed(split, index))
        brain = make_s1_brain(arm, seed)
        evaluator = Evaluator(evaluator_seed(split, index))
        runner = Runner(world, body, brain, evaluator)
        started = time.process_time_ns()
        actions = runner.run(ticks)
        elapsed_ns = time.process_time_ns() - started
        counters = dict(brain.counters)
        state_bytes = len(canonical(runner.snapshot()))
        brain_bytes = len(canonical(brain.snapshot()))
    score = evaluator.alive_steps / ticks if ticks else 0.0
    row = {
        "world": index, "seed": seed, "arm": arm, "privileged": arm == "ceiling",
        "steps": len(actions), "score": score, "alive": bool(body.alive),
        "done": bool(body.done), "final_needs": list(body.needs),
        "counters": counters, "evaluator": evaluator.summary(),
        "cpu_us_per_tick": (elapsed_ns / len(actions) / 1000.0) if actions else 0.0,
        "state_bytes": state_bytes, "brain_bytes": brain_bytes,
        "actions_sha256": hashlib.sha256(bytes(actions)).hexdigest(),
    }
    return row


def _row(split, index, seed, arm, ticks, flags, needs_off=False, check_det=False):
    row = _run_life(split, index, seed, arm, ticks, flags, needs_off=needs_off)
    if check_det:
        again = _run_life(split, index, seed, arm, ticks, flags, needs_off=needs_off)
        row["deterministic"] = (row["actions_sha256"] == again["actions_sha256"]
                                and row["score"] == again["score"]
                                and row["final_needs"] == again["final_needs"])
    else:
        row["deterministic"] = True
    return row


def _stats(values):
    if not values:
        return {"min": 0.0, "median": 0.0, "max": 0.0, "mean": 0.0}
    return {"min": min(values), "median": statistics.median(values),
            "max": max(values), "mean": sum(values) / len(values)}


def _bootstrap_ci(values, draws=1000):
    if not values:
        return [0.0, 0.0]
    rng = random.Random(0)
    medians = []
    for _ in range(draws):
        sample = [values[rng.randrange(len(values))] for _ in values]
        medians.append(statistics.median(sample))
    medians.sort()
    return [medians[int(0.025 * (draws - 1))], medians[int(0.975 * (draws - 1))]]


def _summary(rows, seeds):
    arms = []
    for row in rows:
        if row["arm"] not in arms:
            arms.append(row["arm"])
    out = []
    for arm in arms:
        group = [row for row in rows if row["arm"] == arm]
        scores = [row["score"] for row in group]
        cpu = [row["cpu_us_per_tick"] for row in group]
        states = [row["state_bytes"] for row in group]
        brains = [row["brain_bytes"] for row in group]
        worlds = sorted({row["world"] for row in group})
        item = {
            "arm": arm, "runs": len(group),
            "median_score": statistics.median(scores),
            "min_score": min(scores), "max_score": max(scores),
            "mean_score": sum(scores) / len(scores),
            "bootstrap_ci95": _bootstrap_ci(scores),
            "alive_runs": sum(1 for row in group if row["alive"]),
            "per_seed": {str(seed): _stats([row["score"] for row in group
                                            if row["seed"] == seed]) for seed in seeds},
            "per_world": {str(world): _stats([row["score"] for row in group
                                              if row["world"] == world]) for world in worlds},
            "cpu_us_per_tick": _stats(cpu),
            "state_bytes": _stats(states), "brain_bytes": _stats(brains),
            "deterministic_all": all(row["deterministic"] for row in group),
        }
        for name in COUNTER_KEYS:
            item[name + "_total"] = sum(row["counters"][name] for row in group)
        out.append(item)
    return out


def _criterion(summary):
    by_arm = {item["arm"]: item["median_score"] for item in summary}
    simple = {arm: by_arm[arm] for arm in CONTROL_ARMS}
    strongest_arm = max(CONTROL_ARMS, key=lambda arm: (simple[arm], -CONTROL_ARMS.index(arm)))
    strongest = simple[strongest_arm]
    ceiling = by_arm["ceiling"]
    random_score = simple["random"]
    return {
        "strongest_simple_arm": strongest_arm, "strongest_simple_median": strongest,
        "ceiling_median": ceiling, "random_median": random_score,
        "ceiling_minus_random": ceiling - random_score,
        "strongest_below_0_8": strongest < CRITERIA["strongest_simple_control_below"],
        "ceiling_at_least_0_8": ceiling >= CRITERIA["ceiling_at_least"],
        "ceiling_above_random_0_2": ceiling - random_score >= CRITERIA["ceiling_minus_random_at_least"],
        "pass": (strongest < CRITERIA["strongest_simple_control_below"]
                 and ceiling >= CRITERIA["ceiling_at_least"]
                 and ceiling - random_score >= CRITERIA["ceiling_minus_random_at_least"]),
    }


def _layout_info(split, worlds, flags):
    info = {}
    for index in range(worlds):
        world = World(split, index, flags)
        info[str(index)] = {
            "layout_sha256": sha256_json({"walls": sorted(list(c) for c in world.walls),
                                          "resources": [list(c) for c in world.resource_cells]}),
            "schedule_offsets": list(world.schedule_offsets),
            "period": SCHEDULE_PERIOD, "closed": SCHEDULE_CLOSED,
            "phase_length": PHASE_LENGTH,
            "walls": [list(c) for c in sorted(world.walls)],
            "resource_cells": [list(c) for c in world.resource_cells],
        }
    return info


def _evaluate_rows(split, worlds, seeds, ticks, flags, arms, check_det):
    rows = []
    for index in range(worlds):
        for seed in seeds:
            for arm in arms:
                rows.append(_row(split, index, seed, arm, ticks, flags, check_det=check_det))
    return rows


def evaluate(split: str = "val", worlds: int = DEFAULT_WORLDS,
             seeds: tuple[int, ...] = DEFAULT_SEEDS, ticks: int | None = None,
             flags: dict | None = None, commit: str = "unknown",
             dirty: str = "unknown", image: str = "unknown",
             include_toggles: bool = True, include_shortcuts: bool = True,
             check_determinism: bool = True, arms: tuple[str, ...] | None = None) -> dict:
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    ticks = FROZEN_TICKS if ticks is None else ticks
    seeds = tuple(seeds)
    if (not isinstance(worlds, int) or worlds < 1 or not isinstance(ticks, int)
            or ticks < 1 or not seeds
            or any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds)):
        raise ValueError("worlds and ticks must be positive; seeds must be integers")
    flags = normalize_flags(flags)
    arm_list = list(arms) if arms is not None else list(ARMS)
    all_arms = arm_list if "ceiling" in arm_list else arm_list + ["ceiling"]
    rows = _evaluate_rows(split, worlds, seeds, ticks, flags, all_arms, check_determinism)
    summary = _summary(rows, seeds)
    criterion = _criterion(summary)
    result = {
        "experiment": EXPERIMENT, "mode": "screen", "split": split, "worlds": worlds,
        "seeds": list(seeds), "ticks": ticks, "flags": flags,
        "flag_names": list(FLAG_NAMES), "default_flags": dict(DEFAULT_FLAGS),
        "arms": all_arms, "simple_controls": list(CONTROL_ARMS),
        "shortcut_arms": list(SHORTCUT_ARMS), "marked_ceiling": "ceiling",
        "criteria": dict(CRITERIA), "commit": commit, "dirty": dirty, "image": image,
        "python": platform.python_version(), "platform": platform.platform(),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "determinism": {
            "rows": len(rows),
            "deterministic_rows": sum(row["deterministic"] for row in rows),
            "all_deterministic": all(row["deterministic"] for row in rows),
        },
        "criterion": criterion, "rows": rows, "summary": summary,
    }
    toggles = {}
    if include_toggles:
        for flag in FLAG_NAMES:
            toggle_flags = normalize_flags({**flags, flag: False})
            toggle_rows = _evaluate_rows(split, worlds, seeds, ticks, toggle_flags,
                                         all_arms, False)
            toggle_summary = _summary(toggle_rows, seeds)
            base_by_arm = {item["arm"]: item["median_score"] for item in summary}
            toggles[flag] = {
                "flags": toggle_flags, "summary": toggle_summary,
                "delta_vs_base": {item["arm"]: item["median_score"] - base_by_arm[item["arm"]]
                                  for item in toggle_summary},
                "rows": toggle_rows,
            }
    result["toggles"] = toggles
    if include_shortcuts:
        by_arm = {item["arm"]: item for item in summary}
        needs_rows = []
        main_hashes = {(row["world"], row["seed"], row["arm"]): row["actions_sha256"]
                       for row in rows}
        for index in range(worlds):
            for seed in seeds:
                for arm in all_arms:
                    needs_rows.append(_row(split, index, seed, arm, ticks, flags,
                                           needs_off=True))
        needs_summary = _summary(needs_rows, seeds)
        differ = {arm: sum(1 for row in needs_rows
                           if row["arm"] == arm
                           and row["actions_sha256"] != main_hashes[
                               (row["world"], row["seed"], row["arm"])]) / len(seeds) / worlds
                  for arm in all_arms}
        info = _layout_info(split, worlds, flags)
        train_info = _layout_info("train", worlds, flags)
        val_hashes = {item["layout_sha256"] for item in info.values()}
        train_hashes = {item["layout_sha256"] for item in train_info.values()}
        result["shortcuts"] = {
            "a_camper": {
                "arm": "camper", "median_score": by_arm["camper"]["median_score"],
                "two_needs_off_median": (toggles["two_needs"]["summary"][
                    [i["arm"] for i in toggles["two_needs"]["summary"]].index("camper")]
                    ["median_score"] if "two_needs" in toggles else None),
            },
            "b_schedule": {
                "period": SCHEDULE_PERIOD, "closed": SCHEDULE_CLOSED,
                "phase_length": PHASE_LENGTH,
                "schedule_offsets": {w: item["schedule_offsets"] for w, item in info.items()},
                "offsets_unique_across_worlds": len(
                    {tuple(item["schedule_offsets"]) for item in info.values()}) == len(info),
                "availability_change_delta": (
                    toggles["availability_change"]["delta_vs_base"]
                    if "availability_change" in toggles else None),
            },
            "c_layouts": {
                "val_layout_hashes": {w: item["layout_sha256"] for w, item in info.items()},
                "train_layout_hashes": {w: item["layout_sha256"]
                                        for w, item in train_info.items()},
                "val_matches_train": bool(val_hashes & train_hashes),
                "unique_val_layouts": len(val_hashes),
                "val_world_info": info,
            },
            "d_cyclic": {"arm": "cyclic", "median_score": by_arm["cyclic"]["median_score"]},
            "e_needs_off": {
                "summary": needs_summary,
                "action_differ_share": differ,
                "needs_on_summary": summary,
            },
        }
    return result


def calibrate(split: str = "train", worlds: int = DEFAULT_WORLDS,
              seeds: tuple[int, ...] = DEFAULT_SEEDS,
              candidates: tuple[int, ...] = CALIBRATION_TICKS,
              commit: str = "unknown", dirty: str = "unknown",
              image: str = "unknown") -> dict:
    if split != "train":
        raise ValueError("calibration only on train; val and test are refused")
    seeds = tuple(seeds)
    candidates = tuple(candidates)
    if not candidates or any(not isinstance(t, int) or t < 1 for t in candidates):
        raise ValueError("candidate tick budgets must be positive integers")
    results = []
    for ticks in candidates:
        result = evaluate("train", worlds, seeds, ticks=ticks, commit=commit,
                          dirty=dirty, image=image, include_toggles=False,
                          include_shortcuts=False, check_determinism=True,
                          arms=CONTROL_ARMS)
        results.append({"ticks": ticks, "summary": result["summary"],
                        "criterion": result["criterion"],
                        "determinism": result["determinism"], "rows": result["rows"]})
    passing = [item for item in results if item["criterion"]["pass"]]
    if passing:
        chosen = passing[0]["ticks"]
        reason = "first ascending candidate passing the registered criterion"
    else:
        best = max(results, key=lambda item: (
            item["criterion"]["ceiling_median"]
            - item["criterion"]["strongest_simple_median"], -item["ticks"]))
        chosen = best["ticks"]
        reason = "no passing candidate; maximum ceiling minus strongest simple control"
    return {
        "experiment": EXPERIMENT, "mode": "calibration", "split": "train",
        "worlds": worlds, "seeds": list(seeds), "candidates": list(candidates),
        "chosen_ticks": chosen, "selection_reason": reason,
        "commit": commit, "dirty": dirty, "image": image,
        "python": platform.python_version(), "platform": platform.platform(),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "criteria": dict(CRITERIA), "results": results,
    }


def render_report(result: dict) -> str:
    criterion = result["criterion"]
    lines = [
        f"experiment: {result['experiment']} mode: {result['mode']} split: {result['split']} "
        f"worlds: {result['worlds']} seeds: {result['seeds']} ticks: {result['ticks']}",
        f"commit: {result['commit']} dirty: {result['dirty']} image: {result['image']} "
        f"python: {result['python']}",
        f"flags: {result['flags']}",
        f"criteria: {result['criteria']}",
        f"criterion: strongest={criterion['strongest_simple_arm']} "
        f"{criterion['strongest_simple_median']:.3f} ceiling={criterion['ceiling_median']:.3f} "
        f"random={criterion['random_median']:.3f} "
        f"ceiling-random={criterion['ceiling_minus_random']:.3f} pass={criterion['pass']}",
        f"determinism: {result['determinism']}",
        f"peak_rss_kib: {result['peak_rss_kib']}",
        "", "| arm | runs | median | min | max | CI95 | own | deliv | upd | rep | pred | "
        "dec | cpu_us/tick min/med/max | state_bytes min/med/max | brain_bytes min/med/max | "
        "alive | det |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for item in result["summary"]:
        ci = item["bootstrap_ci95"]
        cpu, state, brain = item["cpu_us_per_tick"], item["state_bytes"], item["brain_bytes"]
        lines.append(
            f"| {item['arm']} | {item['runs']} | {item['median_score']:.3f} | "
            f"{item['min_score']:.3f} | {item['max_score']:.3f} | "
            f"{ci[0]:.3f}..{ci[1]:.3f} | {item['own_exp_total']} | "
            f"{item['delivered_exp_total']} | {item['updates_total']} | "
            f"{item['replays_total']} | {item['predictions_total']} | "
            f"{item['decisions_total']} | {cpu['min']:.3f}/{cpu['median']:.3f}/"
            f"{cpu['max']:.3f} | {state['min']:.0f}/{state['median']:.0f}/"
            f"{state['max']:.0f} | {brain['min']:.0f}/{brain['median']:.0f}/"
            f"{brain['max']:.0f} | {item['alive_runs']} | "
            f"{int(item['deterministic_all'])} |")
    arms = [item["arm"] for item in result["summary"]]
    lines += ["", "| world | seed | " + " | ".join(arms) + " |",
              "|---|---|" + "|".join("---" for _ in arms) + "|"]
    scores = {(row["world"], row["seed"], row["arm"]): row["score"] for row in result["rows"]}
    for world in sorted({row["world"] for row in result["rows"]}):
        for seed in result["seeds"]:
            cells = " | ".join(f"{scores[(world, seed, arm)]:.3f}" for arm in arms)
            lines.append(f"| {world} | {seed} | {cells} |")
    if result.get("toggles"):
        lines += ["", "| toggle | arm | base_median | toggle_median | delta |",
                  "|---|---|---|---|---|"]
        base = {item["arm"]: item["median_score"] for item in result["summary"]}
        for flag, data in result["toggles"].items():
            for item in data["summary"]:
                lines.append(
                    f"| {flag} | {item['arm']} | {base[item['arm']]:.3f} | "
                    f"{item['median_score']:.3f} | "
                    f"{data['delta_vs_base'][item['arm']]:+.3f} |")
    shortcuts = result.get("shortcuts")
    if shortcuts:
        lines += ["", f"shortcut_a_camper: {shortcuts['a_camper']}",
                  f"shortcut_b_schedule: {shortcuts['b_schedule']}",
                  f"shortcut_c_layouts: val_matches_train="
                  f"{shortcuts['c_layouts']['val_matches_train']} unique_val_layouts="
                  f"{shortcuts['c_layouts']['unique_val_layouts']}",
                  f"shortcut_d_cyclic: {shortcuts['d_cyclic']}",
                  "shortcut_e_needs_off: action_differ_share="
                  f"{shortcuts['e_needs_off']['action_differ_share']}"]
        lines += ["", "| arm | needs_on_median | needs_off_median | action_differ_share |",
                  "|---|---|---|---|"]
        needs_on = {item["arm"]: item["median_score"]
                    for item in shortcuts["e_needs_off"]["needs_on_summary"]}
        for item in shortcuts["e_needs_off"]["summary"]:
            lines.append(
                f"| {item['arm']} | {needs_on[item['arm']]:.3f} | "
                f"{item['median_score']:.3f} | "
                f"{shortcuts['e_needs_off']['action_differ_share'][item['arm']]:.3f} |")
    return "\n".join(lines)


def render_calibration(result: dict) -> str:
    lines = [
        f"experiment: {result['experiment']} mode: calibration split: {result['split']} "
        f"worlds: {result['worlds']} seeds: {result['seeds']} "
        f"candidates: {result['candidates']}",
        f"commit: {result['commit']} dirty: {result['dirty']} image: {result['image']} "
        f"python: {result['python']}",
        f"chosen_ticks: {result['chosen_ticks']} reason: {result['selection_reason']}",
        f"criteria: {result['criteria']}",
        f"peak_rss_kib: {result['peak_rss_kib']}",
    ]
    for item in result["results"]:
        crit = item["criterion"]
        lines.append(
            f"candidate ticks={item['ticks']}: strongest={crit['strongest_simple_arm']} "
            f"{crit['strongest_simple_median']:.3f} ceiling={crit['ceiling_median']:.3f} "
            f"random={crit['random_median']:.3f} "
            f"ceiling-random={crit['ceiling_minus_random']:.3f} pass={crit['pass']} "
            f"deterministic={item['determinism']['all_deterministic']}")
        lines += ["| arm | median | min | max | CI95 | own | deliv | upd | rep | pred | dec | "
                  "cpu_us/tick med | state_bytes med | brain_bytes med |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm in item["summary"]:
            ci = arm["bootstrap_ci95"]
            lines.append(
                f"| {arm['arm']} | {arm['median_score']:.3f} | {arm['min_score']:.3f} | "
                f"{arm['max_score']:.3f} | {ci[0]:.3f}..{ci[1]:.3f} | "
                f"{arm['own_exp_total']} | {arm['delivered_exp_total']} | "
                f"{arm['updates_total']} | {arm['replays_total']} | "
                f"{arm['predictions_total']} | {arm['decisions_total']} | "
                f"{arm['cpu_us_per_tick']['median']:.3f} | "
                f"{arm['state_bytes']['median']:.0f} | {arm['brain_bytes']['median']:.0f} |")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m lab.loop1_s1", description=__doc__)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--worlds", type=int, default=DEFAULT_WORLDS)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--ticks", type=int, default=None)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--candidates", default="64,96,128")
    parser.add_argument("--no-toggles", action="store_true")
    parser.add_argument("--no-shortcuts", action="store_true")
    parser.add_argument("--no-determinism", action="store_true")
    parser.add_argument("--render", action="store_true",
                        help="print report text for an existing JSON --render-in file")
    parser.add_argument("--render-in", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--dirty", default="unknown")
    parser.add_argument("--image", default="unknown")
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    if args.render:
        if not args.render_in:
            print("lab.loop1_s1: --render requires --render-in", file=sys.stderr)
            return 2
        data = json.loads(Path(args.render_in).read_text(encoding="utf-8"))
        text = (render_calibration(data) if data.get("mode") == "calibration"
                else render_report(data))
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return 0
    if args.split not in ("train", "val"):
        print("lab.loop1_s1: only train or val are allowed; the test split is refused",
              file=sys.stderr)
        return 2
    if not args.out:
        print("lab.loop1_s1: --out is required", file=sys.stderr)
        return 2
    try:
        seeds = tuple(int(part) for part in args.seeds.split(",") if part != "")
        if args.calibrate:
            if args.split != "train":
                raise ValueError("calibration only on train; val and test are refused")
            candidates = tuple(int(part) for part in args.candidates.split(",") if part != "")
            result = calibrate(args.split, args.worlds, seeds, candidates,
                               commit=args.commit, dirty=args.dirty, image=args.image)
        else:
            if args.split != "val":
                raise ValueError("screening only on val; use --calibrate for train")
            result = evaluate(args.split, args.worlds, seeds, ticks=args.ticks,
                              include_toggles=not args.no_toggles,
                              include_shortcuts=not args.no_shortcuts,
                              check_determinism=not args.no_determinism,
                              commit=args.commit, dirty=args.dirty, image=args.image)
    except ValueError as error:
        print(f"lab.loop1_s1: {error}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
