"""LAB-009 rung 6: observation-only map memory and a bounded, resumable planner.

The agent keeps a private map built only from observations. Planning is A* over
``(cell, heading)`` with a node budget; a search can be paused, resumed or cancelled
without reading environment state.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import platform
import sys

from . import grid


class BoundedPlanner:
    """Resumable A* over ``(pos, heading)`` with a total node budget.

    ``heuristic=None`` uses Manhattan to the target; ``lambda cell: 0`` gives the
    bounded uniform-cost alternative used in A10.
    """

    def __init__(self, walls, size, pos, heading, target, budget=4096, heuristic=None):
        if size < 1 or target is None:
            raise ValueError("planner needs a valid map and target")
        self.walls, self.size, self.target = walls, size, target
        self.budget, self.nodes, self.plan = max(1, int(budget)), 0, None
        self.status, self._counter = "searching", 0
        self._heuristic = heuristic or (lambda cell: abs(cell[0] - target[0]) + abs(cell[1] - target[1]))
        self._best = {(pos, heading): 0}
        self._came = {(pos, heading): (None, -1)}
        self._heap: list[tuple[int, int, int, tuple[grid.Cell, int]]] = []
        if pos == target:
            self.status, self.plan = "found", []
        else:
            self._push(0, (pos, heading))
    def _push(self, cost: int, state: tuple[grid.Cell, int]) -> None:
        self._counter += 1
        heapq.heappush(self._heap, (cost + self._heuristic(state[0]), cost, self._counter, state))
    def _next(self, state: tuple[grid.Cell, int], action: int):
        (row, col), heading = state
        if action != grid.FORWARD:
            return ((row, col), (heading + (3 if action == grid.TURN_LEFT else 1)) % 4), False
        dr, dc = grid.DIRECTIONS[heading]
        cell = (row + dr, col + dc)
        if 0 <= cell[0] < self.size and 0 <= cell[1] < self.size and cell not in self.walls:
            return (cell, heading), False
        return state, True
    def _found(self, goal: tuple[grid.Cell, int]) -> list[int]:
        actions: list[int] = []
        while self._came[goal][0] is not None:
            goal, action = self._came[goal][0], self._came[goal][1]
            actions.append(action)
        return actions[::-1]
    def step(self, limit: int | None = None) -> list[int] | None:
        """Expand at most ``limit`` nodes, always capped by the total budget."""
        if self.status != "searching":
            return self.plan
        remaining = self.budget - self.nodes
        cap = remaining if limit is None else min(max(1, int(limit)), remaining)
        expanded = 0
        while self._heap and expanded < cap and self.nodes < self.budget:
            _f, cost, _seq, state = heapq.heappop(self._heap)
            if cost != self._best.get(state):
                continue
            if state[0] == self.target:
                self.plan, self.status = self._found(state), "found"
                return self.plan
            self.nodes += 1
            expanded += 1
            for action in (grid.FORWARD, grid.TURN_LEFT, grid.TURN_RIGHT):
                nxt, bumped = self._next(state, action)
                if bumped or cost + 1 >= self._best.get(nxt, 1 << 60):
                    continue
                self._best[nxt], self._came[nxt] = cost + 1, (state, action)
                self._push(cost + 1, nxt)
        if not self._heap:
            self.status = "unreachable"
        elif self.nodes >= self.budget:
            self.status = "exhausted"
        return None
    def run(self, limit: int | None = None) -> list[int] | None:
        return self.step(limit)
    def cancel(self) -> str:
        if self.status == "searching":
            self.status = "cancelled"
        return self.status
    def resume(self) -> "BoundedPlanner":
        if self.status == "cancelled":
            self.status = "searching"
        return self


class Rung6Agent:
    """Private observation map plus the bounded planner, on E3a and E3b."""

    def __init__(self, max_nodes: int = 4096) -> None:
        self.max_nodes = max_nodes
        self.reset()
    def reset(self) -> None:
        self._pos: grid.Cell = (0, 0)
        self._heading = self._size = 0
        self._walls: set[grid.Cell] = set()
        self._target: grid.Cell | None = None
        self._plan: list[int] = []
        self._planner: BoundedPlanner | None = None
        self._have_map = False
    def _sync(self, observation: tuple[int, ...]) -> None:
        last, bumped = observation[grid.LAST_ACTION], observation[grid.BUMPED]
        if last in (grid.TURN_LEFT, grid.TURN_RIGHT):
            self._heading = (self._heading + (3 if last == grid.TURN_LEFT else 1)) % 4
        elif last == grid.FORWARD and not bumped:
            dr, dc = grid.DIRECTIONS[self._heading]
            self._pos = (self._pos[0] + dr, self._pos[1] + dc)
    def _record_view(self, observation: tuple[int, ...]) -> None:
        dr, dc = grid.DIRECTIONS[self._heading]
        rr, rc = grid.DIRECTIONS[(self._heading + 1) % 4]
        for index, (forward, right) in enumerate(grid.VIEW_LAYOUT):
            code = observation[index]
            if code == grid.UNKNOWN:
                continue
            cell = (self._pos[0] + forward * dr + right * rr, self._pos[1] + forward * dc + right * rc)
            if code == grid.WALL:
                self._walls.add(cell)
            else:
                self._walls.discard(cell)
                if code == grid.TARGET:
                    self._target = cell
    def _plan_for(self, walls, size, pos, heading, target) -> list[int] | None:
        self._planner = BoundedPlanner(walls, size, pos, heading, target, self.max_nodes)
        return self._planner.run()
    def _act_e3a(self, observation: tuple[int, ...]) -> int:
        self._sync(observation)
        self._record_view(observation)
        if observation[grid.BUMPED]:
            self._plan, self._planner = [], None
        if observation[grid.QUERY] and not self._plan and self._target and self._pos != self._target:
            cells = self._walls | {self._pos, self._target}
            row0, col0 = min(c[0] for c in cells), min(c[1] for c in cells)
            size = max(max(c[0] for c in cells) - row0, max(c[1] for c in cells) - col0) + 1
            shift = lambda cell: (cell[0] - row0, cell[1] - col0)
            walls = frozenset(shift(cell) for cell in self._walls)
            actions = self._plan_for(walls, size, shift(self._pos), self._heading, shift(self._target))
            if actions is not None:
                self._plan = actions
        return self._plan.pop(0) if self._plan else grid.FORWARD
    def _act_e3b(self, observation: tuple[int, ...]) -> int:
        size = math.isqrt(len(observation) - 4)
        if size < 5 or size * size + 4 != len(observation):
            raise ValueError("unrecognised observation")
        row, col, heading, bumped = observation[-4:]
        if not self._have_map:
            self._size = size
            self._walls = {(i // size, i % size) for i, code in enumerate(observation[: size * size]) if code == 1}
            target = observation.index(2)
            self._target = (target // size, target % size)
            self._have_map = True
        self._pos, self._heading = (row, col), heading
        if bumped:
            self._plan, self._planner = [], None
        if not self._plan and self._pos != self._target:
            actions = self._plan_for(self._walls, self._size, self._pos, self._heading, self._target)
            if actions is not None:
                self._plan = actions
        return self._plan.pop(0) if self._plan else grid.FORWARD
    def act(self, observation: tuple[int, ...]) -> int:
        return self._act_e3a(observation) if len(observation) == grid.VIEW_SIZE + 3 else self._act_e3b(observation)
    def observe(self, reward: int, done: bool) -> None:
        pass


def _view(observation: tuple[int, ...]):
    if len(observation) == grid.VIEW_SIZE + 3:
        return observation[: grid.VIEW_SIZE]
    size = math.isqrt(len(observation) - 4)
    if size < 5 or size * size + 4 != len(observation):
        raise ValueError("unrecognised observation")
    row, col, heading, _bumped = observation[-4:]
    free = lambda cell: 0 <= cell[0] < size and 0 <= cell[1] < size and observation[cell[0] * size + cell[1]] != 1
    return size, free, row, col, heading


def _turn(side: int, turn: int) -> int:
    return grid.TURN_RIGHT if (turn > 0) == (side > 0) else grid.TURN_LEFT


class WallFollowerAgent:
    """Planner-free right-hand wall follower using only local observations."""

    def reset(self) -> None:
        pass
    def act(self, observation: tuple[int, ...]) -> int:
        if len(observation) == grid.VIEW_SIZE + 3:
            codes = observation[: grid.VIEW_SIZE]
            for action, offset in ((grid.TURN_RIGHT, (0, 1)), (grid.FORWARD, (1, 0)), (grid.TURN_LEFT, (0, -1))):
                if codes[grid.VIEW_INDEX[offset]] in (grid.FREE, grid.TARGET):
                    return action
            return grid.TURN_RIGHT
        size, free, row, col, heading = _view(observation)
        for turn, direction in ((1, (heading + 1) % 4), (0, heading), (-1, (heading + 3) % 4)):
            dr, dc = grid.DIRECTIONS[direction]
            if free((row + dr, col + dc)):
                return grid.FORWARD if turn == 0 else _turn(1, turn)
        return grid.TURN_RIGHT
    def observe(self, reward: int, done: bool) -> None:
        pass


class SmallAutomatonAgent:
    """Planner-free two-state automaton: follows one wall side and switches when blocked."""

    def __init__(self) -> None:
        self.reset()
    def reset(self) -> None:
        self._side = 1
    def act(self, observation: tuple[int, ...]) -> int:
        if len(observation) == grid.VIEW_SIZE + 3:
            codes = observation[: grid.VIEW_SIZE]
            front = codes[grid.VIEW_INDEX[(1, 0)]]
            if front not in (grid.FREE, grid.TARGET) and codes[grid.VIEW_INDEX[(0, self._side)]] not in (grid.FREE, grid.TARGET):
                self._side = -self._side
            if codes[grid.VIEW_INDEX[(0, self._side)]] in (grid.FREE, grid.TARGET):
                return _turn(self._side, 1)
            if front in (grid.FREE, grid.TARGET):
                return grid.FORWARD
            if codes[grid.VIEW_INDEX[(0, -self._side)]] in (grid.FREE, grid.TARGET):
                return _turn(self._side, -1)
            return _turn(self._side, 1)
        size, free, row, col, heading = _view(observation)
        dr, dc = grid.DIRECTIONS[(heading + self._side) % 4]
        drf, dcf = grid.DIRECTIONS[heading]
        if not free((row + drf, col + dcf)) and not free((row + dr, col + dc)):
            self._side = -self._side
        side = self._side
        for direction, action in (((heading + side) % 4, _turn(side, 1)), (heading, grid.FORWARD),
                                  ((heading - side) % 4, _turn(side, -1))):
            ddr, ddc = grid.DIRECTIONS[direction]
            if free((row + ddr, col + ddc)):
                return action
        return _turn(side, 1)
    def observe(self, reward: int, done: bool) -> None:
        pass


def run_e3(episodes: int = 50, split: str = "val") -> dict[str, object]:
    """Deterministic val comparison of rung 6 and the E3 controls (no seed matrix)."""
    if split != "val":
        raise ValueError("LAB-009 screening runs on the val split only")
    from . import grid_agents, grid_eval
    from .e3a import E3a
    from .e3b import E3b
    agents = {
        "e3a": {"rung6": Rung6Agent, "memory": grid_agents.MapMemoryAgent,
                "memoryless": grid_agents.MemorylessViewAgent, "wall_follower": WallFollowerAgent,
                "automaton": SmallAutomatonAgent, "random0": lambda: grid_agents.RandomGridAgent(0)},
        "e3b": {"rung6": Rung6Agent, "planner": grid_agents.PlannerAgent, "greedy": grid_agents.GreedyAgent,
                "wall_follower": WallFollowerAgent, "automaton": SmallAutomatonAgent,
                "random0": lambda: grid_agents.RandomGridAgent(0)},
    }
    rows = []
    for env_name, factory in (("e3a", E3a), ("e3b", E3b)):
        for size in (5, 9, 15):
            for name, make in agents[env_name].items():
                r = grid_eval.evaluate(factory(size), make(), split, episodes)
                rows.append({"env": env_name, "size": size, "agent": name, "episodes": episodes,
                             "success": r.success, "spl": r.spl, "trace_sha256": r.trace_sha256,
                             "cpu_us_per_act": r.cpu_us_per_act, "peak_rss_kib": r.peak_rss_kib})
    return {"split": split, "episodes": episodes, "rows": rows}


def result_checksum(result: dict[str, object]) -> str:
    payload = json.dumps(result, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def e3_table_lines(result: dict[str, object]) -> list[str]:
    agents = list(dict.fromkeys(row["agent"] for row in result["rows"]))
    fields = ("success", "spl", "cpu_us_per_act", "peak_rss_kib", "trace_sha256")
    lines = ["\t".join(["env", "size", "episodes"] + [f"{a}:{f}" for a in agents for f in fields])]
    groups: dict[tuple, dict] = {}
    for row in result["rows"]:
        groups.setdefault((row["env"], row["size"], row["episodes"]), {})[row["agent"]] = row
    for key, by_agent in groups.items():
        cells = list(map(str, key))
        for agent in agents:
            cells += [str(by_agent.get(agent, {}).get(field, "")) for field in fields]
        lines.append("\t".join(cells).rstrip())
    return lines


def write_record(result, out_path, manifest_path, command, image, pilot, commit=None, dirty=None):
    commit, dirty = commit or "unknown", dirty or "unknown"
    if not pilot and (commit == "unknown" or dirty != "no"):
        raise RuntimeError("clean tree with known --commit and --dirty no required (or pass --pilot)")
    digest = result_checksum(result)
    metadata = {"commit": commit, "dirty": dirty, "image": image, "python": platform.python_version(),
                "platform": platform.platform(), "pilot": "yes" if pilot else "no",
                "split": result["split"], "episodes": result["episodes"], "command": command,
                "result_sha256": digest, "output": out_path}
    record = dict(result)
    record["manifest"] = metadata
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    if manifest_path is not None:
        lines = [f"# LAB-009 E3 val run ({'noisy pilot' if pilot else 'clean-tree final'})"]
        lines += [f"{key}: {metadata[key]}" for key in metadata]
        lines += ["## e3_rows"] + e3_table_lines(result)
        with open(manifest_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.rung6")
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--split", default="val")
    parser.add_argument("--image", default="python:3.13.18-slim")
    parser.add_argument("--commit")
    parser.add_argument("--dirty", choices=("yes", "no", "unknown"))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args(argv)
    result = run_e3(args.episodes, args.split)
    raw = list(argv) if argv is not None else sys.argv[1:]
    try:
        write_record(result, args.out, args.manifest, "python -m lab.rung6 " + " ".join(raw),
                     args.image, args.pilot, commit=args.commit, dirty=args.dirty)
    except RuntimeError as problem:
        print(f"lab.rung6: {problem}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
