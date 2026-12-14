"""Observation-only agents for the S0 skill world; none of them reads the hidden rules."""

from __future__ import annotations

import random

from lab.skill import BITS, OPS, Item
from lab.skill_agent import PlanningAgent
from lab.skill_model import FeatureModelAgent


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
    """The strongest reference here that uses only observations plus the facts of this family.

    Family knowledge (nothing else): a rule is ``(condition, value, target)`` with
    ``condition != target``, and the operations have pairwise different target bits (the targets
    are a permutation). A single changed bit pins the target; a quiet step removes candidates whose
    condition matches it. A target pinned for one operation is removed from every other operation
    until nothing changes; this propagates pinned targets (injectivity), not a full
    permutation/Hall search. ``predict`` answers only when every surviving rule agrees, so it never
    predicts wrongly; without a plan it tries the untried operation with the most candidates left.
    """

    RULES = tuple((c, v, t) for c in range(BITS) for v in (0, 1) for t in range(BITS) if c != t)

    def __init__(self, seed=0):
        super().__init__(seed)
        self._rules = {op: self.RULES for op in range(OPS)}

    def _eliminate(self):
        """Remove targets pinned by one operation from every other operation's candidates."""
        while True:
            owned = {}
            for op, rules in self._rules.items():
                targets = {rule[2] for rule in rules}
                if len(targets) == 1:
                    owned[op] = targets.pop()
            removed = False
            for op, rules in self._rules.items():
                banned = {target for other, target in owned.items() if other != op}
                if banned:
                    kept = tuple(rule for rule in rules if rule[2] not in banned)
                    if len(kept) != len(rules):
                        self._rules[op], removed = kept, True
            if not removed:
                return

    def observe(self, item, op, result):
        super().observe(item, op, result)
        changed = [bit for bit in range(BITS) if item[bit] != result[bit]]
        rules = self._rules[op]
        if len(changed) > 1:
            self._rules[op] = ()
        elif changed:
            target = changed[0]
            self._rules[op] = tuple(r for r in rules if r[2] == target and item[r[0]] == r[1])
        else:
            self._rules[op] = tuple(r for r in rules if item[r[0]] != r[1])
        self._eliminate()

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

    def _explore(self, item):
        untried = [op for op in range(OPS) if (item, op) not in self.tried]
        if not untried:
            return self.rng.choice(list(range(OPS)))
        return max(untried, key=lambda op: (len(self._rules[op]), -op))


class ModelAgent(FeatureModelAgent, _CountingPlanner):
    """The S1 feature model with the same node counting as the other planners."""

    def predict(self, item: Item, op: int) -> Item | None:
        self._expand(item)
        return super().predict(item, op)


def _one_step(actor, item: Item, goal: Item) -> int:
    """Predict every operation and take the closest predicted result; seeded tie break."""
    if item == goal:
        return 0
    distances = []
    for op in range(OPS):
        predicted = actor.predict(item, op)
        distances.append(_hamming(item if predicted is None else predicted, goal))
    closest = min(distances)
    return actor.rng.choice([op for op, distance in enumerate(distances)
                             if distance == closest])


class OneStepAgent(FeatureModelAgent):
    """The same feature model, but the action comes from one-step predictions only.

    For every operation it predicts the next item (an unknown prediction is treated as no change)
    and takes the operation whose predicted result is closest to the goal in Hamming distance;
    ties are broken with the seeded stream. There is no search, so no nodes are expanded.
    """

    def act(self, item: Item, goal: Item) -> int:
        return _one_step(self, item, goal)


class IdealAgent(_CountingPlanner):
    """Control, not a learner: ``predict`` is the true world, so no model error remains."""

    def __init__(self, env, seed=0):
        super().__init__(seed)
        self.env = env

    def predict(self, item: Item, op: int) -> Item:
        self._expand(item)
        return self.env.apply(item, op)


class IdealOneStepAgent:
    """The ideal predictions without search; the no-planning half of the oracle control."""

    def __init__(self, env, seed=0):
        self.env, self.rng = env, random.Random(seed)

    def predict(self, item: Item, op: int) -> Item:
        return self.env.apply(item, op)

    def observe(self, item: Item, op: int, result: Item) -> None:
        pass

    def act(self, item: Item, goal: Item) -> int:
        return _one_step(self, item, goal)


class ReuseAgent(ModelAgent):
    """The model planner that executes a remembered plan; replans after a wrong prediction."""

    def __init__(self, seed=0):
        super().__init__(seed)
        self.reuse = True


class ReuseMemoryAgent(ReuseAgent):
    """``ReuseAgent`` plus predicted suffixes shared across tasks while the model is unchanged."""

    def __init__(self, seed=0):
        super().__init__(seed)
        self.plan_memory = {}


AGENTS = {"random": RandomAgent, "greedy": GreedyAgent, "table": TableAgent,
          "history": HistoryAgent, "model": ModelAgent, "oneshot": OneStepAgent}
REUSE_AGENTS = {"reuse": ReuseAgent, "reuse_memory": ReuseMemoryAgent}
ORACLE_AGENTS = {"ideal": IdealAgent, "ideal_oneshot": IdealOneStepAgent}
