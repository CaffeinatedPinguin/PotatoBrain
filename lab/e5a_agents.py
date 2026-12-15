"""Observation-only E5a agents; no agent imports the environment module.
Observation: 17 cone codes, need_active, need_property, last_action, bumped, reaction.
All variants share delivered history.  MapPlannerAgent ignores probe outcomes (causal
baseline); PrivilegedPlannerAgent is an evaluation-only oracle.
"""
from __future__ import annotations
import heapq
import random
from . import grid
MANIPULATE = 3
WALL, OBJECT_BASE = grid.WALL, 3
NEED_ACTIVE, NEED_PROPERTY, LAST_ACTION, BUMPED, REACTION = 17, 18, 19, 20, 21
FRONT, LEFT, AHEAD = grid.VIEW_INDEX[(1, 0)], grid.VIEW_INDEX[(0, -1)], grid.VIEW_INDEX[(1, 0)]
def _wander(codes):
    if codes[LEFT] == grid.FREE or codes[LEFT] >= OBJECT_BASE:
        return grid.TURN_LEFT
    if codes[AHEAD] == grid.FREE or codes[AHEAD] >= OBJECT_BASE:
        return grid.FORWARD
    return grid.TURN_RIGHT
def _steer(codes, targets):
    best = None
    for index, (forward, right) in enumerate(grid.VIEW_LAYOUT):
        code = codes[index]
        if code < OBJECT_BASE or code - OBJECT_BASE not in targets:
            continue
        key = (forward + abs(right), index)
        if best is None or key < best[0]:
            best = (key, forward, right)
    if best is None:
        return None
    _, forward, right = best
    if forward == 1 and right == 0:
        return MANIPULATE
    if forward > 0 and forward >= abs(right):
        return grid.FORWARD
    return grid.TURN_RIGHT if right > 0 else grid.TURN_LEFT
def _front(codes):
    return codes[FRONT] - OBJECT_BASE if codes[FRONT] >= OBJECT_BASE else None
class _Agent:
    def reset(self): pass
    def observe(self, reward, done): pass
    def memory_size(self): return 0
class RandomAgent(_Agent):
    def __init__(self, seed=0): self._random = random.Random(seed)
    def act(self, observation): return self._random.randrange(4)
class ReactiveAgent(_Agent):
    """Current observation only: approach visible objects and try the front one."""
    def act(self, observation):
        codes = observation[: grid.VIEW_SIZE]
        if observation[NEED_ACTIVE] and codes[FRONT] >= OBJECT_BASE:
            return MANIPULATE
        targets = {code - OBJECT_BASE for code in codes if code >= OBJECT_BASE}
        action = _steer(codes, targets) if targets else None
        return _wander(codes) if action is None else action
class LastResultAgent(_Agent):
    """Remembers only the appearance and outcome of the last probe."""
    def reset(self): self._appearance = self._prop = None
    def act(self, observation):
        codes = observation[: grid.VIEW_SIZE]
        if observation[REACTION]:
            appearance = _front(codes)
            if appearance is not None:
                self._appearance, self._prop = appearance, observation[REACTION] - 1
        targets = ({self._appearance} if observation[NEED_PROPERTY] == self._prop
                   and self._appearance is not None
                   else {code - OBJECT_BASE for code in codes if code >= OBJECT_BASE})
        action = _steer(codes, targets) if targets else None
        return _wander(codes) if action is None else action
    def memory_size(self): return int(self._appearance is not None)
class DecayingCounterAgent(_Agent):
    """Per-appearance decaying evidence; old probes fade during the delay."""
    def __init__(self, decay=0.85, floor=0.15):
        self._decay, self._floor, self._evidence = decay, floor, {}
    def _tick(self, observation):
        for appearance in list(self._evidence):
            values = [value * self._decay for value in self._evidence[appearance]]
            if max(values) < self._floor:
                del self._evidence[appearance]
            else:
                self._evidence[appearance] = values
        if observation[REACTION]:
            appearance = _front(observation[: grid.VIEW_SIZE])
            if appearance is not None:
                self._evidence.setdefault(appearance, [0.0, 0.0])[observation[REACTION] - 1] += 1.0
    def act(self, observation):
        self._tick(observation)
        codes, need = observation[: grid.VIEW_SIZE], observation[NEED_PROPERTY]
        targets = {a for a, (w0, w1) in self._evidence.items() if w1 != w0 and int(w1 > w0) == need}
        action = _steer(codes, targets) if targets else None
        return _wander(codes) if action is None else action
    def memory_size(self): return len(self._evidence)
class FeatureMemoryAgent(_Agent):
    """Stores property per appearance feature; searches with the current cone only."""
    def __init__(self): self.features = {}
    def reset(self): self.features = {}
    def _record(self, observation):
        if observation[REACTION]:
            appearance = _front(observation[: grid.VIEW_SIZE])
            if appearance is not None:
                self.features[appearance] = observation[REACTION] - 1
    def act(self, observation):
        self._record(observation)
        codes = observation[: grid.VIEW_SIZE]
        targets = {a for a, prop in self.features.items() if prop == observation[NEED_PROPERTY]}
        action = _steer(codes, targets) if targets else None
        return _wander(codes) if action is None else action
    def memory_size(self): return len(self.features)
class CheaperFirstAutomaton(FeatureMemoryAgent):
    """Simple automaton: probe the cheapest visible unknown appearance first."""
    def _cheapest_unknown(self, codes):
        best = None
        for index, (forward, right) in enumerate(grid.VIEW_LAYOUT):
            code = codes[index]
            if code < OBJECT_BASE or code - OBJECT_BASE in self.features:
                continue
            key = (forward + abs(right), index)
            if best is None or key < best[0]:
                best = (key, code - OBJECT_BASE)
        return set() if best is None else {best[1]}
    def act(self, observation):
        self._record(observation)
        codes = observation[: grid.VIEW_SIZE]
        targets = {a for a, prop in self.features.items() if prop == observation[NEED_PROPERTY]}
        targets = targets or self._cheapest_unknown(codes)
        action = _steer(codes, targets) if targets else None
        return _wander(codes) if action is None else action
class FeaturePlannerAgent(_Agent):
    """Feature memory plus a planner over the privately remembered odometry map."""
    use_features = True
    def __init__(self): self.reset()
    def reset(self):
        self.features, self.objects = {}, {}
        self._walls, self._free = set(), set()
        self._pos, self._heading, self._plan = (0, 0), 0, []
    def _sync(self, observation):
        last, bumped = observation[LAST_ACTION], observation[BUMPED]
        if last == grid.TURN_LEFT:
            self._heading = (self._heading + 3) % 4
        elif last == grid.TURN_RIGHT:
            self._heading = (self._heading + 1) % 4
        elif last == grid.FORWARD:
            dr, dc = grid.DIRECTIONS[self._heading]
            nxt = (self._pos[0] + dr, self._pos[1] + dc)
            if bumped:
                self._walls.add(nxt); self._free.discard(nxt); self._plan = []
            else:
                self._pos = nxt
        self._free.add(self._pos)
    def _record(self, observation):
        dr, dc = grid.DIRECTIONS[self._heading]
        rr, rc = grid.DIRECTIONS[(self._heading + 1) % 4]
        for index, (forward, right) in enumerate(grid.VIEW_LAYOUT):
            code = observation[index]
            if code == grid.UNKNOWN:
                continue
            cell = (self._pos[0] + forward * dr + right * rr, self._pos[1] + forward * dc + right * rc)
            if code == WALL:
                self._walls.add(cell); self._free.discard(cell)
            else:
                self._free.add(cell)
                if code >= OBJECT_BASE:
                    self.objects[cell] = code - OBJECT_BASE
        if observation[REACTION] and observation[LAST_ACTION] == MANIPULATE:
            dr, dc = grid.DIRECTIONS[self._heading]
            appearance = self.objects.get((self._pos[0] + dr, self._pos[1] + dc))
            if appearance is not None:
                self.features[appearance] = observation[REACTION] - 1
    def _plan_to(self, target):
        start = (self._pos, self._heading)
        best, came, heap, goal = {start: 0}, {}, [(0, start)], None
        while heap:
            cost, state = heapq.heappop(heap)
            if cost != best[state]:
                continue
            cell, heading = state
            dr, dc = grid.DIRECTIONS[heading]
            if (cell[0] + dr, cell[1] + dc) == target:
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
            return []
        actions = []
        while goal != start:
            goal, action = came[goal][0], came[goal][1]
            actions.append(action)
        return actions[::-1] + [MANIPULATE]
    def act(self, observation):
        self._sync(observation); self._record(observation)
        if observation[NEED_ACTIVE] and not self._plan:
            candidates = list(self.objects)
            if self.use_features:
                matching = [c for c, a in self.objects.items() if self.features.get(a) == observation[NEED_PROPERTY]]
                if matching:
                    candidates = matching
            if candidates:
                target = min(candidates, key=lambda c: (abs(c[0] - self._pos[0]) + abs(c[1] - self._pos[1]), c))
                self._plan = self._plan_to(target)
        if self._plan:
            return self._plan.pop(0)
        return _wander(observation[: grid.VIEW_SIZE])
    def memory_size(self):
        return len(self._walls) + len(self._free) + len(self.objects) + len(self.features)
class MapPlannerAgent(FeaturePlannerAgent):
    """Causal-control planner: map and object locations only, no probe-outcome memory."""
    use_features = False
    def _record(self, observation):
        super()._record(observation[:REACTION] + (0,))
        self.features = {}
class RetryPlannerAgent(MapPlannerAgent):
    """Map planner with retry: remembers objects that gave reward 0 and tries another."""
    def reset(self):
        super().reset()
        self._failed, self._pending, self._attempted = set(), None, None
    def act(self, observation):
        self._sync(observation); self._record(observation)
        if observation[NEED_ACTIVE] and not self._plan:
            candidates = [c for c in self.objects if c not in self._failed] or list(self.objects)
            if candidates:
                target = min(candidates, key=lambda c: (abs(c[0] - self._pos[0]) + abs(c[1] - self._pos[1]), c))
                self._pending = target
                self._plan = self._plan_to(target)
        if self._plan:
            action = self._plan.pop(0)
            if action == MANIPULATE and observation[NEED_ACTIVE]:
                self._attempted = self._pending
            return action
        return _wander(observation[: grid.VIEW_SIZE])
    def observe(self, reward, done):
        if self._attempted is not None:
            if reward == 0:
                self._failed.add(self._attempted)
            self._attempted = None
    def memory_size(self):
        return len(self._walls) + len(self._free) + len(self.objects) + len(self._failed)

class PrivilegedPlannerAgent(_Agent):
    """Evaluation-only oracle: follows the true optimal free-phase plan."""
    privileged = True
    def __init__(self): self._plan, self._index = (), 0
    def set_episode(self, episode):
        from .e5a import optimal_plan
        self._plan = optimal_plan(episode)
    def reset(self): self._index = 0
    def act(self, observation):
        if observation[NEED_ACTIVE] and self._index < len(self._plan):
            action = self._plan[self._index]
            self._index += 1
            return action
        return grid.FORWARD
    def memory_size(self): return len(self._plan)
