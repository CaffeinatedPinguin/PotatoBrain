"""P3/U1: fragments cut from own successful plans and reused as BFS macro steps on held-out tasks."""


from __future__ import annotations

import argparse, json, platform, random, sys, time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

from lab.env import SPLITS, derive_seed
from lab.skill import OPS, Item, practice_items, world
from lab.skill_agent import PlanningAgent
from lab.skill_model import FeatureModelAgent
from lab.skill_tasks import Task, _depths, practice, tasks

BUDGET, EXPERIENCE = 10, 256  # fixed before the recorded val run; scratch solves < 0.5 there
PRACTICE_DEPTHS, PRACTICE_TASKS = (2, 3), 8
FRAGMENT_LENGTHS, MIN_SUPPORT = (2, 3), 2
TEST_DEPTHS, TEST_TASKS, SEEDS = (2, 4, 8), 4, (0, 1, 2)
AGENTS = ("scratch", "fragments", "random", "oracle")
UNKNOWN = "unknown"


@dataclass(frozen=True)
class Fragment:
    """An operation sub-plan and the number of successful plans that contained it."""

    ops: tuple[int, ...]
    support: int = 0


def practice_tasks(split: str, index: int, depth: int, count: int, seed: int = 0) -> list[Task]:
    """Seeded verified tasks with both start and goal in the practice items."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")
    if depth < 1 or count < 0:
        raise ValueError("depth must be positive and count non-negative")
    if count == 0:
        return []
    env, pool = world(split, index), sorted(practice_items(split, index))
    rng = random.Random(derive_seed("skill-fragments-practice", split, index, depth, seed))
    starts = list(pool)
    rng.shuffle(starts)
    found: list[Task] = []
    for start in starts:
        goals = [item for item in pool if _depths(env, start).get(item) == depth]
        rng.shuffle(goals)
        found.extend(Task(start, goal, depth) for goal in goals)
        if len(found) >= count:
            return found[:count]
    return found[:count]


def plan_with_fragments(model, start: Item, goal: Item, fragments=(), limit: int = BUDGET
                        ) -> tuple[list[int] | None, int]:
    """BFS where a primitive operation or a fragment is one transition and one node."""
    if start == goal:
        return [], 0
    moves = [(op,) for op in range(model.ops)] + [fragment.ops for fragment in fragments]
    paths, queue, nodes = {start: []}, deque([start]), 0
    while queue and nodes < limit:
        node = queue.popleft()
        nodes += 1
        for move in moves:
            item = node
            for op in move:
                item = model.predict(item, op)
                if item is None:
                    break
            if item is None or item in paths:
                continue
            paths[item] = paths[node] + list(move)
            if item == goal:
                return paths[item], nodes
            queue.append(item)
    return None, nodes


def discover(model, tasks: list[Task], limit: int = BUDGET, min_support: int = MIN_SUPPORT,
             lengths=FRAGMENT_LENGTHS) -> tuple[list[Fragment], dict]:
    """Cut fragments from successful predicted plans; reads predictions only, executes no world step."""
    if limit < 1 or min_support < 1 or not lengths or min(lengths) < 1:
        raise ValueError("limit, min_support and lengths must be positive")
    started, nodes, solved, planned_steps = time.process_time_ns(), 0, 0, 0
    support: Counter = Counter()
    for task in tasks:
        path, expanded = plan_with_fragments(model, task.start, task.goal, (), limit)
        nodes += expanded
        if path is None:
            continue
        solved, planned_steps = solved + 1, planned_steps + len(path)
        for size in lengths:
            for position in range(len(path) - size + 1):
                support[tuple(path[position:position + size])] += 1
    library = [Fragment(ops, count) for ops, count in support.items() if count >= min_support]
    library.sort(key=lambda fragment: (-fragment.support, -len(fragment.ops), fragment.ops))
    return library, {"tasks": len(tasks), "solved": solved, "nodes": nodes,
                     "ms": (time.process_time_ns() - started) / 1e6,
                     "planned_steps": planned_steps, "experienced_steps": 0,
                     "candidates": len(support), "library": len(library),
                     "memory_fragments": len(library),
                     "memory_ops": sum(len(fragment.ops) for fragment in library)}


def random_fragments(fragments: list[Fragment], seed: int = 0) -> list[Fragment]:
    """Random operation fragments with the same count and length multiset."""
    rng = random.Random(seed)
    return [Fragment(tuple(rng.randrange(OPS) for _ in range(len(item.ops))), 0) for item in fragments]


class FragmentAgent(FeatureModelAgent):
    """The S1 feature model with optional fragment steps and a node budget per plan call."""

    def __init__(self, fragments=(), seed: int = 0, limit: int = BUDGET) -> None:
        super().__init__(seed)
        self.ops, self.fragments, self.limit = OPS, tuple(fragments), limit
        self.nodes, self.plan_length = 0, 0

    def plan(self, item: Item, goal: Item) -> list[int] | None:
        path, self.nodes = plan_with_fragments(self, item, goal, self.fragments, self.limit)
        self.plan_length = len(path) if path is not None else 0
        return path


class _OracleAgent(FragmentAgent):
    """True rules only for the evaluation ceiling; never used by discovery or the resident."""
    def __init__(self, env, limit: int = BUDGET) -> None:
        super().__init__((), 0, limit)
        self.env, self.ops = env, len(env.rules)

    def predict(self, item: Item, op: int) -> Item:
        return self.env.apply(item, op)

    def observe(self, item: Item, op: int, result: Item) -> None:
        PlanningAgent.observe(self, item, op, result)


def _play(env, agent, task: Task, limit: int, learn: bool) -> dict:
    item, nodes, planned, longest, observed, steps = task.start, 0, 0, 0, 0, 0
    observed_pairs = set()
    for _ in range(limit):
        if item == task.goal:
            break
        op = agent.act(item, task.goal)
        nodes += getattr(agent, "nodes", 0)
        length = getattr(agent, "plan_length", 0)
        planned += length
        longest = max(longest, length)
        result = env.apply(item, op)
        steps += 1
        if learn:
            agent.observe(item, op, result)
            observed += 1
            observed_pairs.add((item, op))
        item = result
    return {"solved": item == task.goal, "nodes": nodes, "planned_steps": planned,
            "longest_plan": longest, "experienced_steps": steps, "observations": observed,
            "observed_pairs": frozenset(observed_pairs)}


def evaluate(split: str = "val", worlds: int = 10, count: int = TEST_TASKS,
             seeds=SEEDS, depths=TEST_DEPTHS, limit: int = BUDGET,
             experience: int = EXPERIENCE, *, commit: str = UNKNOWN, dirty: str = UNKNOWN,
             image: str = UNKNOWN) -> dict:
    """Run discovery once per world, then every planner on held-out tasks; refuses test."""
    if split not in SPLITS or split == "test":
        raise ValueError("the test split is refused; this screening runs on val or train")
    if worlds < 1 or count < 1 or experience < 1 or limit < 1 or not seeds or not depths or any(
            depth < 1 for depth in depths):
        raise ValueError("worlds, count, experience, limit, seeds and depths must be positive")
    rows, discovery = [], []
    for index in range(worlds):
        env, pairs = world(split, index), practice(split, index, experience)
        practice_keys = {(item, op) for item, op in pairs}
        model = FragmentAgent(seed=0, limit=limit)
        for item, op in pairs:
            model.observe(item, op, env.apply(item, op))
        model.prepare()
        training = [task for depth in PRACTICE_DEPTHS
                    for task in practice_tasks(split, index, depth, PRACTICE_TASKS)]
        library, stats = discover(model, training, limit)
        stats.update(world=index, experience=len(pairs), practice_steps=len(pairs),
                     experience_memory=len(practice_keys))
        discovery.append(stats)
        held = {depth: tasks(split, index, depth, count) for depth in depths}
        for seed in seeds:
            control = random_fragments(library, derive_seed("skill-fragments-random", split,
                                                            index, seed))
            for name in AGENTS:
                chosen = {"scratch": (), "fragments": library, "random": control,
                          "oracle": ()}[name]
                practice_steps = 0 if name == "oracle" else len(pairs)
                observed = set() if name == "oracle" else set(practice_keys)
                if name == "oracle":
                    agent = _OracleAgent(env, limit)
                else:
                    agent = FragmentAgent(chosen, seed, limit)
                    for item, op in pairs:
                        agent.observe(item, op, env.apply(item, op))
                    agent.prepare()
                for depth in depths:
                    cells = [_play(env, agent, task, 2 * depth, name != "oracle")
                             for task in held[depth]]
                    for cell in cells:
                        observed.update(cell["observed_pairs"])
                    solved = sum(cell["solved"] for cell in cells)
                    longest = [cell["longest_plan"] for cell in cells
                               if cell["solved"] and cell["longest_plan"]]
                    base = index, seed, name, depth, len(cells)
                    rows.append({
                        "world": base[0], "seed": base[1], "agent": base[2], "depth": base[3],
                        "tasks": base[4], "solved": solved / base[4] if base[4] else None,
                        "nodes": (sum(c["nodes"] for c in cells) / base[4]
                                  if base[4] else None),
                        "plan_length": sum(longest) / len(longest) if longest else None,
                        "planned_steps": sum(c["planned_steps"] for c in cells),
                        "practice_steps": practice_steps,
                        "experienced_steps": sum(c["experienced_steps"] for c in cells),
                        "test_observations": sum(c["observations"] for c in cells),
                        "memory_fragments": len(chosen),
                        "memory_ops": sum(len(item.ops) for item in chosen),
                        "experience_memory": len(observed)})
    summary = []
    for name in AGENTS:
        for depth in depths:
            cells = [row for row in rows
                     if row["agent"] == name and row["depth"] == depth and row["tasks"]]
            if not cells:
                continue
            total = sum(row["tasks"] for row in cells)
            found = [row["plan_length"] for row in cells if row["plan_length"] is not None]
            summary.append({
                "agent": name, "depth": depth, "tasks": total,
                "solved": sum(row["solved"] * row["tasks"] for row in cells) / total,
                "nodes": sum(row["nodes"] * row["tasks"] for row in cells) / total,
                "plan_length": sum(found) / len(found) if found else None,
                "planned_steps": sum(r["planned_steps"] for r in cells) / total,
                "practice_steps": sum(r["practice_steps"] for r in cells) / len(cells),
                "experienced_steps": sum(r["experienced_steps"] for r in cells) / total,
                "test_observations": sum(r["test_observations"] for r in cells) / total,
                "memory_fragments": sum(r["memory_fragments"] for r in cells) / len(cells),
                "memory_ops": sum(r["memory_ops"] for r in cells) / len(cells),
                "experience_memory": sum(r["experience_memory"] for r in cells) / len(cells)})
    total = sum(item["tasks"] for item in discovery)
    averages = {key: (sum(item[key] for item in discovery) / total if total else None)
                for key in ("solved", "nodes", "ms")}
    totals = {key: sum(item[key] for item in discovery)
              for key in ("planned_steps", "practice_steps", "experienced_steps",
                          "candidates", "library", "memory_fragments", "memory_ops",
                          "experience_memory")}
    manifest = {"commit": commit, "dirty": dirty, "image": image,
                "python": platform.python_version()}
    return {"split": split, "worlds": worlds, "tasks": count, "seeds": list(seeds),
            "depths": list(depths), "budget": limit, "experience": experience,
            "manifest": manifest, "discovery": discovery, "results": rows, "summary": summary,
            "discovery_summary": {"tasks": total, **averages, **totals}}


def _ints(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.skill_fragments", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    for name, default in (("worlds", "10"), ("tasks", str(TEST_TASKS)),
                          ("seeds", ",".join(map(str, SEEDS))),
                          ("depths", ",".join(map(str, TEST_DEPTHS))),
                          ("budget", str(BUDGET)), ("experience", str(EXPERIENCE)),
                          ("commit", UNKNOWN), ("image", UNKNOWN)):
        parser.add_argument(f"--{name}", default=default)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        report = evaluate(args.split, int(args.worlds), int(args.tasks), _ints(args.seeds),
                          _ints(args.depths), int(args.budget), int(args.experience),
                          commit=args.commit, dirty=args.dirty, image=args.image)
    except ValueError as error:
        print(f"lab.skill_fragments: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
