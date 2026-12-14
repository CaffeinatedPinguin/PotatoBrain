"""The planner shared by every skill agent; agents differ only in ``predict``."""

from __future__ import annotations

import random

from lab.skill import OPS, Item

MAX_NODES = 256  # the whole 8-bit state space (2 ** 8); the planning budget is an S2 topic


class PlanningAgent:
    """Plan over predicted results; without a plan, try something not yet tried.

    Subclasses implement ``predict(item, op)``; ``act`` sees only the current item and the goal.
    With ``reuse`` a plan runs until a wrong prediction or its end; ``remember`` caches suffixes
    per ``(state, goal)``, cleared by ``observe``.
    """

    def __init__(self, seed: int = 0, budget: int = MAX_NODES, reuse: bool = False,
                 remember: bool = False) -> None:
        if budget < 1:
            raise ValueError("budget must be positive")
        self.rng = random.Random(seed)
        self.tried: set[tuple[Item, int]] = set()
        self.budget = budget
        self.reuse = reuse
        self.plan_memory: dict[tuple[Item, Item], tuple[int, ...]] | None = (
            {} if remember else None)
        self.reset_plan()

    def predict(self, item: Item, op: int) -> Item | None:
        raise NotImplementedError

    def observe(self, item: Item, op: int, result: Item) -> None:
        self.tried.add((item, op))
        self.reset_plan()  # the model may have changed under the plan being executed
        if self.plan_memory is not None:
            self.plan_memory.clear()

    def reset_plan(self) -> None:
        """Forget the plan being executed, but not the cross-task plan memory."""
        self._plan: list[int] = []
        self._plan_goal: Item | None = None
        self._expected: Item | None = None

    def _remember(self, parent: dict[Item, tuple[Item, int] | None], goal: Item) -> None:
        """Store the suffix to ``goal`` for every state on the found shortest path."""
        if self.plan_memory is None:
            return
        suffix: list[int] = []
        node: Item | None = goal
        while node is not None:
            self.plan_memory[(node, goal)] = tuple(reversed(suffix))
            step = parent[node]
            if step is not None:
                node, op = step
                suffix.append(op)
            else:
                node = None

    def plan(self, item: Item, goal: Item) -> list[int] | None:
        """Shortest predicted operation list within the node budget; ``[]`` at the goal.

        A cached suffix for the unchanged model is returned without expanding a node.
        """
        if item == goal:
            return []
        if self.plan_memory is not None and (item, goal) in self.plan_memory:
            return list(self.plan_memory[(item, goal)])
        paths: dict[Item, list[int]] = {item: []}
        parent: dict[Item, tuple[Item, int] | None] = {item: None}
        queue = [item]
        for expanded, node in enumerate(queue):
            if expanded >= self.budget:
                break
            for op in range(OPS):
                result = self.predict(node, op)
                if result is None or result in paths:
                    continue
                paths[result] = paths[node] + [op]
                parent[result] = (node, op)
                if result == goal:
                    self._remember(parent, goal)
                    return paths[result]
                queue.append(result)
        return None

    def _explore(self, item: Item) -> int:
        """Operation to try when no plan exists; subclasses prefer informative pairs."""
        untried = [op for op in range(OPS) if (item, op) not in self.tried]
        return self.rng.choice(untried or list(range(OPS)))

    def act(self, item: Item, goal: Item) -> int:
        """First operation of the plan, else an exploratory one; 0 at the goal, without planning.

        With ``reuse`` the plan continues while the predicted result was right.
        """
        if item == goal:
            self.reset_plan()
            return 0
        if self.reuse and self._plan and self._plan_goal == goal and self._expected == item:
            op = self._plan.pop(0)
            self._expected = self.predict(item, op)
            return op
        self.reset_plan()
        path = self.plan(item, goal)
        if not path:
            return self._explore(item)
        if self.reuse:
            self._plan, self._plan_goal = path[1:], goal
            self._expected = self.predict(item, path[0])
        return path[0]
