"""The planner shared by every skill agent; agents differ only in ``predict``."""

from __future__ import annotations

import random

from lab.skill import OPS, Item

MAX_NODES = 256  # one node per expanded item; the same budget for every agent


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
        """Shortest predicted operation list from ``item`` to ``goal`` within the node budget."""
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

    def act(self, item: Item, goal: Item) -> int:
        path = self.plan(item, goal)
        if path:
            return path[0]
        untried = [op for op in range(OPS) if (item, op) not in self.tried]
        return self.rng.choice(untried or list(range(OPS)))
