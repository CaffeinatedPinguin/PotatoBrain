"""Observation-only agents for the few-shot pilot; they see observations and their rewards only."""

from __future__ import annotations

import random

CODE, ACTIONS = 16, 4
CONSEQUENCE, CANDIDATE, DECIDE = 26, 28, 29
REQUESTED = slice(21, 25)

def _hot(block):
    return block.index(1) if 1 in block else 0

class _MemoryAgent:
    """Rewarded actions per code; without one, an untried action is drawn at random."""

    def __init__(self, seed=0, capacity=None):
        self._seed, self._capacity = seed, capacity
        self._random = random.Random(seed)
        self.reset()

    def reset(self):
        self._random.seed(self._seed)
        self._rewarded = {}
        self._tried = {}
        self._order = []
        self._candidates = []
        self._requested = 0

    def _touch(self, code):
        if code in self._order:
            self._order.remove(code)
        self._order.append(code)
        if self._capacity is not None and len(self._order) > self._capacity:
            old = self._order.pop(0)
            self._rewarded.pop(old, None)
            self._tried.pop(old, None)

    def _remember(self, code, action, reward):
        self._tried.setdefault(code, set()).add(action)
        if reward == 1:
            self._rewarded[code] = action
        elif self._rewarded.get(code) == action:
            del self._rewarded[code]
        self._touch(code)

    def _answer(self, code):
        if code in self._rewarded:
            return self._rewarded[code]
        options = [a for a in range(ACTIONS) if a not in self._tried.get(code, set())]
        return self._random.choice(options) if options else self._random.randrange(ACTIONS)

    def _decide(self):
        if len(self._candidates) < 2:
            return self._random.randrange(2)
        first, second = self._candidates[-2:]
        matches = [i for i, code in enumerate((first, second))
                   if self._rewarded.get(code) == self._requested]
        return matches[0] if len(matches) == 1 else self._random.randrange(2)

    def act(self, observation):
        if observation[CONSEQUENCE] == 1:
            self._remember(observation[:CODE], _hot(observation[16:20]), observation[20])
            return 0
        if observation[CANDIDATE] == 1:
            self._candidates.append(observation[:CODE])
            self._requested = _hot(observation[REQUESTED])
            return 0
        if observation[DECIDE] == 1:
            return self._decide()
        return self._answer(observation[:CODE])

class RandomAgent:
    """A seeded random action; it never learns."""

    def __init__(self, seed):
        self._random = random.Random(seed)

    def reset(self):
        pass

    def act(self, observation):
        if observation[CONSEQUENCE] == 1:
            return 0
        if observation[DECIDE] == 1:
            return self._random.randrange(2)
        return self._random.randrange(ACTIONS)

class FullStore(_MemoryAgent):
    """Remembers every rewarded action; the best possible observation-only agent."""

class SlotStore(_MemoryAgent):
    """Keeps ``slots`` codes; the oldest is evicted and a re-store refreshes the code."""

    def __init__(self, slots=16, seed=0):
        if slots < 1:
            raise ValueError("slots must be positive")
        super().__init__(seed, slots)

class LastConsequence(_MemoryAgent):
    """Keeps only the most recent consequence."""

    def __init__(self, seed=0):
        super().__init__(seed, 1)
