"""The planner shared by every skill agent; agents differ only in ``predict``."""

from __future__ import annotations

import random

from lab.skill import OPS, Item

MAX_NODES = 256  # the whole 8-bit state space (2 ** 8); the planning budget is an S2 topic


class PlanningAgent:
    """Plan over predicted results; without a plan, try something not yet tried.

    Subclasses implement ``predict(item, op)`` (the expected result, or None when unknown) and
    may extend ``observe``. ``act`` sees only the current item and the goal item.
    """

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.tried: set[tuple[Item, int]] = set()

    def predict(self, item: Item, op: int) -> Item | None:
        raise NotImplementedError

    def observe(self, item: Item, op: int, result: Item) -> None:
        self.tried.add((item, op))

    def plan(self, item: Item, goal: Item) -> list[int] | None:
        """Shortest predicted operation list from ``item`` to ``goal`` within the node budget.

        ``[]`` when the item already is the goal; no prediction is consulted then.
        """
        if item == goal:
            return []
        paths: dict[Item, list[int]] = {item: []}
        queue = [item]
        for expanded, node in enumerate(queue):
            if expanded >= MAX_NODES:
                break
            for op in range(OPS):
                result = self.predict(node, op)
                if result is None or result in paths:
                    continue
                paths[result] = paths[node] + [op]
                if result == goal:
                    return paths[result]
                queue.append(result)
        return None

    def _explore(self, item: Item) -> int:
        """Operation to try when no plan exists; subclasses prefer informative pairs."""
        untried = [op for op in range(OPS) if (item, op) not in self.tried]
        return self.rng.choice(untried or list(range(OPS)))

    def act(self, item: Item, goal: Item) -> int:
        """First operation of the plan, else an exploratory one; 0 at the goal, without planning."""
        if item == goal:
            return 0
        path = self.plan(item, goal)
        return path[0] if path else self._explore(item)
