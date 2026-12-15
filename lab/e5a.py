"""E5a: probe a hidden material property, then satisfy a later need.
Occluded E3a-style grid and cone.  Objects share a hidden physical property per
appearance drawn each episode; manipulating the adjacent object in front costs a tick
and reveals its reaction.  Delivered history probes each appearance once (cheapest
first) before the need; ``delivered=False`` changes only the history source.  After the
turn only manipulating a matching object at its location rewards.
"""
from __future__ import annotations
import random
from dataclasses import dataclass
from . import grid
from .e3a import _LAYOUT, _REQUIRED
from .env import SPLITS, derive_seed
ATTEMPTS, Cell, Walls = 200, grid.Cell, grid.Walls
MANIPULATE, ACTIONS = 3, (grid.FORWARD, grid.TURN_LEFT, grid.TURN_RIGHT, 3)
UNKNOWN, FREE, WALL, OBJECT_BASE = grid.UNKNOWN, grid.FREE, grid.WALL, 3
NEED_ACTIVE, NEED_PROPERTY, LAST_ACTION, BUMPED, REACTION = 17, 18, 19, 20, 21
OBSERVATION_SIZE, FAMILIES = 22, ("maze", "open")
def _inside(cell, size):
    return 0 <= cell[0] < size and 0 <= cell[1] < size
def view(walls, size, objects, pos, heading):
    """17 cone codes: 0 unknown, 1 free, 2 wall, 3+appearance for an object."""
    fwd, right = grid.DIRECTIONS[heading], grid.DIRECTIONS[(heading + 1) % 4]
    at = lambda x, y: (pos[0] + x * fwd[0] + y * right[0], pos[1] + x * fwd[1] + y * right[1])
    clear = {}
    def is_clear(offset):
        if offset in clear:
            return clear[offset]
        clear[offset] = False
        for x, y in _REQUIRED[offset]:
            cell = at(x, y)
            if not _inside(cell, size) or cell in walls or ((x, y) in _LAYOUT and not is_clear((x, y))):
                return False
        clear[offset] = True
        return True
    out = []
    for offset in grid.VIEW_LAYOUT:
        cell = at(*offset)
        out.append(UNKNOWN if not is_clear(offset) else WALL if cell in walls
                   else OBJECT_BASE + objects[cell] if cell in objects else FREE)
    return tuple(out)
@dataclass(frozen=True)
class Obj:
    cell: Cell
    appearance: int
    prop: int
@dataclass(frozen=True)
class Episode:
    """Immutable episode contents; agents never receive it."""
    size: int; family: str; walls: Walls; start: Cell; heading: int
    objects: tuple[Obj, ...]; reactions: tuple[int, ...]; need_property: int
    prologue: tuple[int, ...]; query_pos: Cell; query_heading: int
    delivered: bool; optimal: int; budget: int; seed: int
    def begin(self):
        return Session(self)
def _turns(current, wanted):
    return [[], [grid.TURN_RIGHT], [grid.TURN_RIGHT] * 2, [grid.TURN_LEFT]][(wanted - current) % 4]
def _simulate(walls, size, pos, heading, actions):
    for action in actions:
        if action != MANIPULATE:
            pos, heading, _ = grid.move(walls, size, pos, heading, action)
    return pos, heading
def _approach(walls, size, pos, heading, target):
    """Cheapest actions ending adjacent to ``target`` facing it: (actions, stand, heading)."""
    best = None
    for direction, (dr, dc) in enumerate(grid.DIRECTIONS):
        stand = (target[0] - dr, target[1] - dc)
        if not _inside(stand, size) or stand in walls:
            continue
        path = grid.plan(walls, size, pos, heading, stand)
        if path is None:
            continue
        _, h = _simulate(walls, size, pos, heading, path)
        actions = list(path) + _turns(h, direction)
        if best is None or len(actions) < len(best[0]):
            best = (actions, stand, direction)
    return best
def optimal_plan(episode):
    """Shortest free-phase plan using the true world (privileged evaluation only)."""
    plans = [tuple(f[0]) + (MANIPULATE,)
             for o in episode.objects if o.prop == episode.need_property
             for f in [_approach(episode.walls, episode.size, episode.query_pos,
                                 episode.query_heading, o.cell)] if f]
    return min(plans, key=len) if plans else ()
class Session:
    """Scripted delivered-history prologue, then a budgeted free need phase."""
    def __init__(self, episode):
        self._episode = episode
        (self._row, self._col), self._heading = episode.start, episode.heading
        self._index = self._tick = self._reaction = self._bumped = 0
        self._last_action, self._done = 3, False
        self._cells = {o.cell: o.appearance for o in episode.objects}
        self.performed = 3
    @property
    def forced(self):
        return self._episode.delivered and self._index < len(self._episode.prologue)
    def observation(self):
        ep = self._episode
        codes = view(ep.walls, ep.size, self._cells, (self._row, self._col), self._heading)
        active = int(self._tick >= len(ep.prologue))
        return codes + (active, ep.need_property if active else 0, self._last_action, self._bumped, self._reaction)
    def step(self, action):
        if self._done:
            raise RuntimeError("the episode is already finished")
        if action not in ACTIONS:
            raise ValueError(f"unknown action: {action}")
        ep, forced = self._episode, self.forced
        active = self._tick >= len(ep.prologue)
        if forced:
            action, self._index = ep.prologue[self._index], self._index + 1
        self.performed = action
        reward = 0
        if action == MANIPULATE:
            dr, dc = grid.DIRECTIONS[self._heading]
            obj = next((o for o in ep.objects if o.cell == (self._row + dr, self._col + dc)), None)
            self._bumped = 0
            self._reaction = ep.reactions[obj.appearance] + 1 if obj else 0
            reward = int(active and obj is not None and obj.prop == ep.need_property)
        else:
            (self._row, self._col), self._heading, bumped = grid.move(
                ep.walls, ep.size, (self._row, self._col), self._heading, action)
            self._bumped, self._reaction = int(bumped), 0
        self._last_action, self._tick = action, self._tick + 1
        if forced:
            return 0, False
        self._done = bool(reward) or self._tick >= len(ep.prologue) + ep.budget
        return reward, self._done
class E5a:
    """Step-1 environment: identical delivered probe history for every agent variant."""
    def __init__(self, size=9, family="maze", causal=False, delivered=True):
        if not isinstance(size, int) or size < 5 or size % 2 == 0:
            raise ValueError("size must be an odd integer of at least 5")
        if family not in FAMILIES:
            raise ValueError(f"unknown geometry family: {family!r}")
        self.size, self.family, self.causal, self.delivered = size, family, causal, delivered
    def episode(self, split, index, props=None, order="cheap"):
        if split not in SPLITS:
            raise ValueError(f"unknown split: {split!r}")
        if not isinstance(index, int) or index < 0:
            raise ValueError("episode index must be a non-negative integer")
        if order not in ("cheap", "expensive"):
            raise ValueError(f"unknown probe order: {order!r}")
        count = 3 if self.family == "open" else 2
        if props is not None and (len(props) != count or any(v not in (0, 1) for v in props)):
            raise ValueError(f"props must be {count} bits")
        base = derive_seed("e5a", self.size, self.family, split, index)
        for attempt in range(ATTEMPTS):
            seed = derive_seed(base, attempt)
            rng = random.Random(seed)
            walls = set(grid.maze(self.size, rng))
            if self.family == "open":
                walls -= {cell for cell in walls if rng.random() < 0.45}
            walls = frozenset(walls)
            free = [(r, c) for r in range(self.size) for c in range(self.size) if (r, c) not in walls]
            start, heading = free[rng.randrange(len(free))], rng.randrange(4)
            values = [rng.randrange(2) for _ in range(count)]
            if len(set(values)) == 1:
                values[rng.randrange(count)] ^= 1
            properties = tuple(values) if props is None else tuple(props)
            spots = [cell for cell in free if cell != start]
            rng.shuffle(spots)
            objects = sorted((Obj(cell, i % count, properties[i % count])
                              for i, cell in enumerate(spots[: 2 * count])), key=lambda o: o.cell)
            need = rng.randrange(2)
            cells = {o.cell: o.appearance for o in objects}
            options = []
            for pos in free:
                if pos in cells:
                    continue
                for h in range(4):
                    if all(code < OBJECT_BASE for code in view(walls, self.size, cells, pos, h)):
                        near = min(abs(pos[0] - o.cell[0]) + abs(pos[1] - o.cell[1]) for o in objects)
                        if 2 <= near <= 4:
                            options.append((pos, h))
            if not options:
                continue
            query_pos, query_heading = options[rng.randrange(len(options))]
            if self.causal:
                stream = random.Random(derive_seed(seed, "reaction"))
                reactions = tuple(stream.randrange(2) for _ in range(count))
            else:
                reactions = properties
            prologue, ok = _prologue(walls, self.size, start, heading, objects, query_pos,
                                     query_heading, properties, order)
            if not ok:
                continue
            empty = Episode(self.size, self.family, walls, start, heading, tuple(objects), reactions, need,
                            prologue, query_pos, query_heading, self.delivered, 0, 0, seed)
            plan = optimal_plan(empty)
            if len(plan) < 3:
                continue
            return Episode(self.size, self.family, walls, start, heading, tuple(objects), reactions, need,
                           prologue, query_pos, query_heading, self.delivered, len(plan), 2 * len(plan) + 8, seed)
        raise RuntimeError(f"no episode for size {self.size} at {split}/{index}")
def _prologue(walls, size, start, heading, objects, query_pos, query_heading, properties, order):
    pos, current, actions, probed = start, heading, [], set()
    while len(probed) < len(properties):
        choices = []
        for obj in objects:
            if obj.appearance in probed:
                continue
            found = _approach(walls, size, pos, current, obj.cell)
            if found is not None:
                choices.append((len(found[0]), obj.appearance, found))
        if not choices:
            return (), False
        key = min if order == "cheap" else max
        _, appearance, (approach, stand, face) = key(choices, key=lambda item: item[0])
        actions.extend(approach + [MANIPULATE])
        pos, current, probed = stand, face, probed | {appearance}
    path = grid.plan(walls, size, pos, current, query_pos)
    if path is None:
        return (), False
    p, h = _simulate(walls, size, pos, current, path)
    if p != query_pos:
        return (), False
    return tuple(actions + path + _turns(h, query_heading)), True
