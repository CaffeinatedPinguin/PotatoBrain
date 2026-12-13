"""Observation-only agents for the S0 skill world; none of them reads the hidden rules."""

from __future__ import annotations

import random

from lab.skill import BITS, OPS
from lab.skill_agent import PlanningAgent


def _hamming(left, right):
    return sum(a != b for a, b in zip(left, right))


class RandomAgent:
    """Uniform random operations; the floor control."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, item, goal):
        return self.rng.randrange(OPS)

    def observe(self, item, op, result):
        pass


class GreedyAgent:
    """Shortcut: the step that most cuts Hamming distance from the observed table, no planning.

    An unseen pair is assumed to leave the item unchanged; when no known operation helps, it
    tries an unexplored one at random.
    """

    def __init__(self, seed=0):
        self.rng, self.table = random.Random(seed), {}

    def act(self, item, goal):
        distance = best_distance = _hamming(item, goal)
        best = 0
        for op in range(OPS):
            candidate = _hamming(self.table.get((item, op), item), goal)
            if candidate < best_distance:
                best, best_distance = op, candidate
        if best_distance < distance:
            return best
        untried = [op for op in range(OPS) if (item, op) not in self.table]
        return self.rng.choice(untried or list(range(OPS)))

    def observe(self, item, op, result):
        self.table[(item, op)] = result


class _CountingPlanner(PlanningAgent):
    """Planner that counts the nodes it expands during the last ``act``."""

    def __init__(self, seed=0):
        super().__init__(seed)
        self.nodes, self._seen = 0, set()

    def act(self, item, goal):
        self.nodes, self._seen = 0, set()
        return super().act(item, goal)

    def _expand(self, item):
        if item not in self._seen:
            self._seen.add(item)
            self.nodes += 1


class TableAgent(_CountingPlanner):
    """Remembers only exact ``(item, operation) -> result`` pairs."""

    def __init__(self, seed=0):
        super().__init__(seed)
        self.table = {}

    def predict(self, item, op):
        self._expand(item)
        return self.table.get((item, op))

    def observe(self, item, op, result):
        super().observe(item, op, result)
        self.table[(item, op)] = result


class HistoryAgent(_CountingPlanner):
    """Every ``(condition, value, target)`` rule consistent with the observations, with no
    assumption of one rule per target bit; it predicts only when all of them agree."""

    RULES = tuple((c, v, t) for c in range(BITS) for v in (0, 1) for t in range(BITS))

    def __init__(self, seed=0):
        super().__init__(seed)
        self._rules = {op: self.RULES for op in range(OPS)}

    def observe(self, item, op, result):
        super().observe(item, op, result)
        changed = [bit for bit in range(BITS) if item[bit] != result[bit]]
        if len(changed) > 1:
            self._rules[op] = ()
        elif changed:
            self._rules[op] = tuple(r for r in self._rules[op]
                                    if r[2] == changed[0] and item[r[0]] == r[1])
        else:
            self._rules[op] = tuple(r for r in self._rules[op] if item[r[0]] != r[1])

    def predict(self, item, op):
        self._expand(item)
        fired, quiet = set(), False
        for condition, value, target in self._rules[op]:
            if item[condition] != value:
                quiet = True
            else:
                fired.add(target)
                if len(fired) > 1:
                    return None
        if quiet:
            return None if fired else item
        if not fired:
            return None
        target = fired.pop()
        return item[:target] + (1 - item[target],) + item[target + 1:]


AGENTS = {"random": RandomAgent, "greedy": GreedyAgent, "table": TableAgent,
          "history": HistoryAgent}
