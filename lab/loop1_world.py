"""LOOP1 S0 minimal 2D world with body, resources, needs and independent toggles.

Deterministic 7x7 grid: walls, one resource cell per need, finite stock with recharge
delay, hidden availability schedule and two decaying needs.  A brain sees only an
``Observation`` built from the fixed local patch, its own need levels, the public outcome
of its last action and ``done``.  World and body have separate snapshots and RNGs; ``test``
is refused.  The module is an integrity harness for LOOP1 S0, not a capability experiment.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from lab.env import SPLITS, derive_seed

WORLD_SPEC_VERSION = 1
OBSERVATION_VERSION = 1
SIZE = 7
RADIUS = 2
NEED_MAX = 64
INITIAL_NEEDS = (40, 40)
NEED_DECAY = 1
REFILL = 16
STOCK = 2
RECHARGE_DELAY = 8
PHASE_LENGTH = 24
SCHEDULE_PERIOD = 20
SCHEDULE_CLOSED = 4
FLAG_NAMES = ("partial_view", "two_needs", "exploration", "delayed_consequence",
              "availability_change", "midlife_change")
DEFAULT_FLAGS = {name: True for name in FLAG_NAMES}
UNKNOWN, FREE, WALL, RES_A, RES_B = 0, 1, 2, 3, 4
# Actions: 0..3 move N/E/S/W, 4 stay, 5 consume.
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
ACTION_NAMES = ("move_N", "move_E", "move_S", "move_W", "stay", "consume")
STAY, CONSUME = 4, 5


def _check_split(split: str) -> None:
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")


def _check_index(index: int) -> None:
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def world_seed(split: str, index: int) -> int:
    _check_split(split)
    _check_index(index)
    return derive_seed("loop1-world", WORLD_SPEC_VERSION, split, index)


def domain_seed(domain: str, split: str, index: int) -> int:
    _check_split(split)
    _check_index(index)
    return derive_seed("loop1-" + domain, WORLD_SPEC_VERSION, split, index)


def body_seed(split: str, index: int) -> int:
    return domain_seed("body", split, index)


def evaluator_seed(split: str, index: int) -> int:
    return domain_seed("evaluator", split, index)


def rng_state(rng: random.Random) -> list:
    version, internal, gauss = rng.getstate()
    return [version, list(internal), gauss]


def rng_from_state(data) -> random.Random:
    if not isinstance(data, list) or len(data) != 3:
        raise ValueError("bad RNG state")
    rng = random.Random()
    rng.setstate((int(data[0]), tuple(int(x) for x in data[1]), data[2]))
    return rng


def normalize_flags(flags: dict | None = None) -> dict:
    out = dict(DEFAULT_FLAGS)
    if flags:
        for name, value in flags.items():
            if name not in out or not isinstance(value, bool):
                raise ValueError(f"unknown or non-bool flag: {name!r}")
            out[name] = value
    return out


def _chebyshev(a, b) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def allowed_starts(size: int = SIZE, radius: int = RADIUS) -> tuple[tuple[int, int], ...]:
    """Interior starts with at least two cells outside the local radius patch."""
    interior = [(r, c) for r in range(1, size - 1) for c in range(1, size - 1)]
    out = []
    for cell in interior:
        if sum(1 for other in interior
               if other != cell and _chebyshev(cell, other) > radius) >= 2:
            out.append(cell)
    return tuple(out)


ALLOWED_STARTS = allowed_starts()


@dataclass(frozen=True)
class Observation:
    """Public observation whitelist: no seed, split, map, schedule or labels."""

    version: int
    sensor_patch: tuple[int, ...]
    own_needs: tuple[int, ...]
    last_outcome: str
    done: bool

    def as_dict(self) -> dict:
        return {"version": self.version, "sensor_patch": list(self.sensor_patch),
                "own_needs": list(self.own_needs), "last_outcome": self.last_outcome,
                "done": self.done}


class Body:
    """Physiology and position, snapshotted separately from the world."""

    def __init__(self, start, seed: int = 0):
        self.pos = (int(start[0]), int(start[1]))
        self.needs = list(INITIAL_NEEDS)
        self.alive, self.done = True, False
        self.last_outcome = "init"
        self.rng = random.Random(seed)

    def refill(self, need: int) -> None:
        self.needs[need] = min(NEED_MAX, self.needs[need] + REFILL)

    def snapshot(self) -> dict:
        return {"version": WORLD_SPEC_VERSION, "pos": list(self.pos),
                "needs": list(self.needs), "alive": self.alive, "done": self.done,
                "last_outcome": self.last_outcome, "rng": rng_state(self.rng)}

    def restore(self, snap: dict) -> None:
        if snap.get("version") != WORLD_SPEC_VERSION:
            raise ValueError("unsupported body version")
        self.pos = (int(snap["pos"][0]), int(snap["pos"][1]))
        self.needs = [int(x) for x in snap["needs"]]
        self.alive, self.done = bool(snap["alive"]), bool(snap["done"])
        self.last_outcome = str(snap["last_outcome"])
        self.rng = rng_from_state(snap["rng"])

    @classmethod
    def from_snapshot(cls, snap: dict) -> "Body":
        body = cls((0, 0))
        body.restore(snap)
        return body


class World:
    """Deterministic 2D world; its snapshot excludes the body and the brain."""

    def __init__(self, split: str, index: int, flags: dict | None = None,
                 start: tuple[int, int] | None = None):
        self.split, self.index = split, index
        self.flags = normalize_flags(flags)
        self.seed = world_seed(split, index)
        self.size = SIZE
        self.radius = RADIUS if self.flags["partial_view"] else self.size // 2
        interior = [(r, c) for r in range(1, self.size - 1)
                    for c in range(1, self.size - 1)]
        allowed = allowed_starts(self.size, RADIUS)
        if not allowed:
            raise ValueError("no allowed start position satisfies exploration feasibility")
        if start is None:
            self.start = random.Random(derive_seed(self.seed, "start")).choice(allowed)
        else:
            self.start = (int(start[0]), int(start[1]))
            if self.start not in allowed:
                raise ValueError(
                    "start position excluded: fewer than two interior cells outside "
                    f"the radius-{RADIUS} initial patch")
        wall_candidates = [c for c in interior if c != self.start
                           and _chebyshev(c, self.start) > 1]
        if len(wall_candidates) < 3:
            raise ValueError("not enough wall candidates away from the start")
        layout = random.Random(derive_seed(self.seed, "layout"))
        walls = None
        for _ in range(64):
            trial = frozenset(layout.sample(wall_candidates, 3))
            if self._connected(trial):
                walls = trial
                break
        if walls is None:
            raise ValueError("no connected 3-wall layout for the start position")
        self.walls = walls
        res_rng = random.Random(derive_seed(self.seed, "resources"))
        if self.flags["exploration"]:
            pool = [c for c in interior if c != self.start
                    and _chebyshev(c, self.start) > RADIUS and c not in self.walls]
        else:
            pool = [c for c in interior if c != self.start
                    and _chebyshev(c, self.start) <= 1 and c not in self.walls]
        if len(pool) < 2:
            raise ValueError("resource placement infeasible for exploration setting")
        self.resource_cells = tuple(res_rng.sample(pool, 2))
        sched = random.Random(derive_seed(self.seed, "schedule"))
        self.schedule_offsets = (sched.randrange(SCHEDULE_PERIOD),
                                 sched.randrange(SCHEDULE_PERIOD))
        self.stocks, self.timers = [STOCK, STOCK], [0, 0]
        self.tick = 0
        self.rng = random.Random(derive_seed(self.seed, "world_rng"))

    def _connected(self, walls: frozenset) -> bool:
        seen, stack = {self.start}, [self.start]
        while stack:
            row, col = stack.pop()
            for dr, dc in DIRECTIONS:
                nxt = (row + dr, col + dc)
                if (nxt in seen or nxt[0] <= 0 or nxt[0] >= self.size - 1
                        or nxt[1] <= 0 or nxt[1] >= self.size - 1 or nxt in walls):
                    continue
                seen.add(nxt)
                stack.append(nxt)
        interior = self.size - 2
        return len(seen) == interior * interior - len(walls)

    def blocked(self, cell) -> bool:
        row, col = cell
        if not (0 <= row < self.size and 0 <= col < self.size):
            return True
        if row in (0, self.size - 1) or col in (0, self.size - 1):
            return True
        return cell in self.walls

    def resource_index(self, cell) -> int | None:
        cell = (cell[0], cell[1])
        for index, pos in enumerate(self.resource_cells):
            if pos == cell:
                return index
        return None

    def _open(self, need: int, tick: int) -> bool:
        if self.flags["midlife_change"]:
            phase = (tick // PHASE_LENGTH) % 3
            if phase == 1 and need == 0:
                return False
        if self.flags["availability_change"]:
            offset = self.schedule_offsets[need]
            if (tick + offset) % SCHEDULE_PERIOD < SCHEDULE_CLOSED:
                return False
        return True

    def resource_available(self, need: int, tick: int | None = None) -> bool:
        tick = self.tick if tick is None else tick
        if not self._open(need, tick):
            return False
        return not self.flags["delayed_consequence"] or self.stocks[need] > 0

    def cell_code(self, cell, tick: int | None = None) -> int:
        tick = self.tick if tick is None else tick
        if not (0 <= cell[0] < self.size and 0 <= cell[1] < self.size):
            return UNKNOWN
        if self.blocked(cell):
            return WALL
        need = self.resource_index(cell)
        if need is not None and self.resource_available(need, tick):
            return RES_A + need
        return FREE

    def observe(self, body: Body) -> Observation:
        if not self.flags["partial_view"]:
            patch = tuple(self.cell_code((r, c))
                          for r in range(self.size) for c in range(self.size))
        else:
            radius = self.radius
            row0, col0 = body.pos
            patch = tuple(self.cell_code((row0 + dr, col0 + dc))
                          for dr in range(-radius, radius + 1)
                          for dc in range(-radius, radius + 1))
        return Observation(OBSERVATION_VERSION, patch, tuple(body.needs),
                           body.last_outcome, body.done)

    def step(self, body: Body, action: int) -> tuple[Observation, bool]:
        if body.done:
            raise RuntimeError("the resident life is already finished")
        outcome = "invalid"
        if isinstance(action, int) and not isinstance(action, bool) and 0 <= action < 6:
            if action < 4:
                dr, dc = DIRECTIONS[action]
                nxt = (body.pos[0] + dr, body.pos[1] + dc)
                if self.blocked(nxt):
                    outcome = "blocked"
                else:
                    body.pos = nxt
                    outcome = "moved"
            elif action == STAY:
                outcome = "stayed"
            else:
                need = self.resource_index(body.pos)
                if need is not None and self.resource_available(need):
                    body.refill(need)
                    if self.flags["delayed_consequence"]:
                        self.stocks[need] -= 1
                        if self.stocks[need] == 0:
                            self.timers[need] = RECHARGE_DELAY
                    outcome = "consumed_A" if need == 0 else "consumed_B"
                else:
                    outcome = "no_resource"
        if self.flags["delayed_consequence"]:
            for need in range(2):
                if self.stocks[need] == 0 and self.timers[need] > 0:
                    self.timers[need] -= 1
                    if self.timers[need] == 0:
                        self.stocks[need] = STOCK
        for need in range(2):
            if need == 1 and not self.flags["two_needs"]:
                continue
            body.needs[need] = max(0, body.needs[need] - NEED_DECAY)
        if body.needs[0] == 0 or (self.flags["two_needs"] and body.needs[1] == 0):
            body.alive, body.done = False, True
        body.last_outcome = outcome
        self.tick += 1
        return self.observe(body), body.done

    def snapshot(self) -> dict:
        return {"version": WORLD_SPEC_VERSION, "split": self.split,
                "index": self.index, "seed": self.seed, "flags": dict(self.flags),
                "size": self.size, "radius": self.radius,
                "walls": [list(c) for c in sorted(self.walls)],
                "start": list(self.start),
                "resource_cells": [list(c) for c in self.resource_cells],
                "stocks": list(self.stocks), "timers": list(self.timers),
                "schedule_offsets": list(self.schedule_offsets), "tick": self.tick,
                "rng": rng_state(self.rng)}

    def restore(self, snap: dict) -> None:
        if snap.get("version") != WORLD_SPEC_VERSION:
            raise ValueError("unsupported world spec version")
        self.split, self.index = snap["split"], int(snap["index"])
        self.seed, self.flags = int(snap["seed"]), normalize_flags(snap["flags"])
        self.size, self.radius = int(snap["size"]), int(snap["radius"])
        self.walls = frozenset((int(r), int(c)) for r, c in snap["walls"])
        self.start = (int(snap["start"][0]), int(snap["start"][1]))
        self.resource_cells = tuple((int(c[0]), int(c[1])) for c in snap["resource_cells"])
        self.stocks = [int(x) for x in snap["stocks"]]
        self.timers = [int(x) for x in snap["timers"]]
        self.schedule_offsets = (int(snap["schedule_offsets"][0]),
                                 int(snap["schedule_offsets"][1]))
        self.tick = int(snap["tick"])
        self.rng = rng_from_state(snap["rng"])

    @classmethod
    def from_snapshot(cls, snap: dict) -> "World":
        world = cls.__new__(cls)
        world.restore(snap)
        return world
