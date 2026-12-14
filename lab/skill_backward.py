"""P2: backward planning from a partial goal against forward planning (16-bit worlds).

A world is a seeded chain of single-condition flip rules plus distractor rules that act on spare
bits. The chain sets ``depth`` goal bits in a forced order, so the shortest plan is the chain. A
goal fixes the last ``goal_size`` chain bits (one, two, four or the whole chain), so the goal size
is the only goal variable and no bit outside the chain is added; the goal bits are sorted so their
order never reveals the chain. The operation pool has ``depth + 16`` slots: the chain numbers are
sampled from it with a seed that excludes the distractor count, and the distractors take the
remaining numbers in a seeded order, with the unused slots padded by never-firing rules. The chain,
its bit roles, its operation numbers and the tasks are therefore identical for every count. Both
planners get the same rules, start, goal constraints and node limit (a backward node is a set of
conditions); forward BFS tests the goal, backward regression flips a constrained target, adds the
rule's condition and rejects contradictions. Plans are verified in the real world.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from lab.env import SPLITS, derive_seed
from lab.skill import Rule, World

BITS, LIMITS = 16, (64, 256, 1024)
DEPTHS, DISTRACTORS = (4, 8), (0, 8, 16)
POOL = max(DISTRACTORS)  # fixed extra operation slots, so k never reveals a distractor
FAMILIES = ("1", "2", "4", "all")  # goal size: last n chain bits, or the whole chain
GOAL_BITS = 2  # the default partial goal fixes the end of the chain
Item = tuple[int, ...]


@dataclass(frozen=True)
class Task:
    """A start, the full goal item, the chain depth and the partial goal bits (verifier side)."""

    start: Item
    goal: Item
    depth: int
    goal_bits: tuple[int, ...]


@dataclass(frozen=True)
class Goal:
    """A goal as bit-sorted constrained bits and values; planners never receive the task or depth."""

    bits: tuple[int, ...]
    values: tuple[int, ...]

    def __post_init__(self) -> None:
        pairs = sorted(zip(self.bits, self.values))
        object.__setattr__(self, "bits", tuple(bit for bit, _ in pairs))
        object.__setattr__(self, "values", tuple(value for _, value in pairs))

    def matches(self, item: Item) -> bool:
        return all(item[bit] == value for bit, value in zip(self.bits, self.values))


def _check(split: str, index: int) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def backward_world(split: str, index: int, depth: int = 4, distractors: int = 0
                   ) -> tuple[World, tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """The world, the bit permutation, the operation order and the chain goal values.

    Chain operations are ``ops[:depth]``; rule ``i`` flips ``bits[i]`` when ``bits[i - 1]`` has its
    goal value (rule 0 reads the trigger bit). The chain seed excludes ``distractors``, so bits,
    roles, operation numbers and values are the same for every count. The operation pool is
    ``range(depth + 16)``: the chain samples ``depth`` numbers from it, the remaining numbers are
    shuffled once and the first ``distractors`` become distractor rules; unused slots are padded
    with a never-firing rule on a spare bit, so an operation number never reveals a distractor.
    """
    _check(split, index)
    if depth not in DEPTHS:
        raise ValueError("depth must be 4 or 8")
    if distractors not in DISTRACTORS:
        raise ValueError("distractors must be 0, 8 or 16")
    runtime = depth + POOL
    rng = random.Random(derive_seed("skill-backward", split, index, depth))
    bits = rng.sample(range(BITS), BITS)
    chain_ops = rng.sample(range(runtime), depth)
    values = tuple(rng.randrange(2) for _ in range(depth))
    trigger_value = rng.randrange(2)
    trigger, spare = bits[depth], bits[depth + 1:]
    rules = {chain_ops[0]: Rule(trigger, trigger_value, bits[0])}
    for position in range(1, depth):
        rules[chain_ops[position]] = Rule(bits[position - 1], values[position - 1], bits[position])
    remaining = [op for op in range(runtime) if op not in chain_ops]
    random.Random(derive_seed("skill-backward-ops", split, index, depth)).shuffle(remaining)
    distractor_rng = random.Random(derive_seed("skill-backward-distractors", split, index, depth))
    for offset, op in enumerate(remaining):
        if offset < distractors:
            condition = spare[(2 * offset) % len(spare)]
            target = spare[(2 * offset + 1) % len(spare)]
            rules[op] = Rule(condition, distractor_rng.randrange(2), target)
        else:
            rules[op] = Rule(spare[0], 2, spare[0])  # never fires; target never regressed
    ops = chain_ops + remaining[:distractors]
    return World(tuple(rules[op] for op in range(runtime))), bits, tuple(ops), values


def backward_tasks(split: str, index: int, depth: int, distractors: int, count: int,
                   seed: int = 0, goal_size: int = GOAL_BITS) -> list[Task]:
    """``count`` seeded tasks whose unique shortest plan is the chain of ``depth`` operations.

    ``goal_size`` fixes the last ``goal_size`` chain bits (the whole chain when it equals depth),
    so every goal is a suffix of the same chain and no bit outside the chain is added. The task
    seed excludes ``distractors``, so the same tasks are used for every count.
    """
    if not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    if not isinstance(goal_size, int) or not 1 <= goal_size <= depth:
        raise ValueError("goal_size must be between 1 and the chain depth")
    env, bits, ops, values = backward_world(split, index, depth, distractors)
    chain, trigger = bits[:depth], bits[depth]
    trigger_value = env.rules[ops[0]].value
    rng = random.Random(derive_seed("skill-backward-tasks", split, index, depth, seed))
    found: list[Task] = []
    for _ in range(count):
        start = [rng.randrange(2) for _ in range(BITS)]
        for position, bit in enumerate(chain):
            start[bit] = 1 - values[position]
        start[trigger] = trigger_value
        goal = list(start)
        for position, bit in enumerate(chain):
            goal[bit] = values[position]
        found.append(Task(tuple(start), tuple(goal), depth, chain[-goal_size:]))
    return found


def practice_pairs(split: str, index: int, depth: int, distractors: int,
                   per_operation: int, seed: int = 0) -> list[tuple[Item, int]]:
    """Seeded random ``(item, operation)`` pairs, ``per_operation`` per operation on average."""
    if not isinstance(per_operation, int) or per_operation < 1:
        raise ValueError("practice must be a positive integer")
    env, _, _, _ = backward_world(split, index, depth, distractors)
    rng = random.Random(derive_seed("skill-backward-practice", split, index, depth, distractors,
                                    seed))
    return [(tuple(rng.randrange(2) for _ in range(BITS)), rng.randrange(len(env.rules)))
            for _ in range(per_operation * len(env.rules))]


class IdealModel:
    """The true rules; the planners still get no roles and no distractor flags."""

    def __init__(self, env: World) -> None:
        self.ops, self.env, self.rules = len(env.rules), env, dict(enumerate(env.rules))

    def predict(self, item: Item, op: int) -> Item:
        return self.env.apply(item, op)


class RuleModel:
    """Observation-only learner; an operation whose rule stays ambiguous is never used."""

    def __init__(self, ops: int) -> None:
        self.ops, self.samples, self.rules = ops, {}, {}

    def observe(self, item: Item, op: int, result: Item) -> None:
        changed = tuple(bit for bit, (before, after) in enumerate(zip(item, result))
                        if before != after)
        self.samples.setdefault(op, []).append((item, changed))

    def learn(self) -> None:
        """Keep an operation only when its target and its single condition are both pinned."""
        for op, samples in self.samples.items():
            targets = {changed[0] for _, changed in samples if len(changed) == 1}
            fired = [item for item, changed in samples if changed]
            quiet = [item for item, changed in samples if not changed]
            if (len(targets) != 1 or any(len(changed) > 1 for _, changed in samples)
                    or not fired or not quiet):
                continue
            target = targets.pop()
            fits = [(bit, value) for bit in range(len(fired[0])) if bit != target
                    for value in (0, 1)
                    if all(item[bit] == value for item in fired)
                    and all(item[bit] != value for item in quiet)]
            if len(fits) == 1:
                self.rules[op] = Rule(fits[0][0], fits[0][1], target)

    def predict(self, item: Item, op: int) -> Item | None:
        rule = self.rules.get(op)
        return None if rule is None else rule.apply(item)


def _code(item: Item) -> int:
    return sum(bit << position for position, bit in enumerate(item))


def reaches(env: World, task: Task, goal: Goal, path: list[int]) -> bool:
    """Apply the plan in the real world and test the goal; the full task stays with the caller."""
    item = task.start
    for op in path:
        item = env.apply(item, op)
    return goal.matches(item)


def forward_plan(model, start: Item, goal: Goal, limit: int) -> tuple[list[int] | None, int]:
    """BFS over predicted states; a node is an expanded state and the limit caps expansions."""
    if goal.matches(start):
        return [], 0
    paths, queue, nodes = {start: []}, deque([start]), 0
    while queue and nodes < limit:
        node = queue.popleft()
        nodes += 1
        for op in range(model.ops):
            result = model.predict(node, op)
            if result is None or result in paths:
                continue
            paths[result] = paths[node] + [op]
            if goal.matches(result):
                return paths[result], nodes
            queue.append(result)
    return None, nodes


def backward_plan(model, start: Item, goal: Goal, limit: int) -> tuple[list[int] | None, int]:
    """Regress the goal through the known rules; a node is a condition set, not a state.

    A node is ``(mask, values)``; the limit and the counter are the same as forward (expanded
    nodes, checked before the pop) so the two planners are comparable.
    """
    mask = sum(1 << bit for bit in goal.bits)
    values = sum(value << bit for bit, value in zip(goal.bits, goal.values))
    start_code = _code(start)
    if start_code & mask == values:
        return [], 0
    queue, seen, nodes = deque([(mask, values, [])]), {(mask, values)}, 0
    while queue and nodes < limit:
        mask, values, path = queue.popleft()
        nodes += 1
        for op, rule in model.rules.items():
            target, condition = rule.target, rule.condition
            if not ((mask >> target) & 1):
                continue
            if ((mask >> condition) & 1) and ((values >> condition) & 1) != rule.value:
                continue  # the condition contradicts a goal or an earlier condition
            next_mask = mask | (1 << condition)
            next_values = ((values ^ (1 << target)) | (rule.value << condition)) & next_mask
            if (next_mask, next_values) in seen:
                continue
            seen.add((next_mask, next_values))
            next_path = [op] + path
            if start_code & next_mask == next_values:
                return next_path, nodes
            queue.append((next_mask, next_values, next_path))
    return None, nodes


def _median(values: list[float]) -> float | None:
    return None if not values else sorted(values)[len(values) // 2]


def _key(row: dict) -> tuple:
    return (row["family"], row["depth"], row["distractors"], row["mode"], row["planner"],
            row["limit"])


def _goal_size(family: str, depth: int) -> int:
    """Goal bits for a family label: a count, or the whole chain for ``all``."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    return depth if family == "all" else int(family)


def evaluate(split: str = "val", worlds: int = 1, tasks: int = 1, depths=DEPTHS,
             distractors=DISTRACTORS, limits=LIMITS, practice: int = 10, seeds=(0,),
             families=FAMILIES, *, modes=("ideal", "learned"), commit: str = "unknown",
             dirty: str = "unknown", image: str = "unknown") -> dict:
    """Run every cell of family, depth, distractor count, seed, mode, planner and node limit."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; no P2 experiment is registered")
    if worlds < 1 or tasks < 1 or practice < 1 or not seeds:
        raise ValueError("worlds, tasks and practice must be positive and seeds non-empty")
    if (not depths or not distractors or not limits or not families
            or any(family not in FAMILIES for family in families)
            or any(mode not in ("ideal", "learned") for mode in modes)):
        raise ValueError("depths, distractors, limits, families and modes must be known")
    rows = []
    for depth in depths:
        for count in distractors:
            for seed in seeds:
                models, accuracy = [], []
                for index in range(worlds):
                    env, _, active_ops, _ = backward_world(split, index, depth, count)
                    learned = RuleModel(len(env.rules))
                    for item, op in practice_pairs(split, index, depth, count, practice, seed):
                        learned.observe(item, op, env.apply(item, op))
                    learned.learn()
                    generated = []
                    for task in backward_tasks(split, index, depth, count, tasks, seed,
                                               goal_size=depth):
                        goals = {}
                        for family in families:
                            bits = task.goal_bits[-_goal_size(family, depth):]
                            goals[family] = Goal(bits, tuple(task.goal[bit] for bit in bits))
                        generated.append((task, goals))
                    models.append((env, {"ideal": IdealModel(env), "learned": learned},
                                   generated))
                    accuracy.append(sum(learned.rules.get(op) == env.rules[op]
                                        for op in active_ops) / len(active_ops))
                for family in families:
                    for mode in modes:
                        for name, planner in (("forward", forward_plan),
                                              ("backward", backward_plan)):
                            for limit in limits:
                                total = solved = 0
                                nodes = {"solved": 0, "unsolved": 0}
                                cpu = {"solved": 0, "unsolved": 0}
                                for env, built, generated in models:
                                    for task, goals in generated:
                                        started = time.process_time_ns()
                                        path, expanded = planner(built[mode], task.start,
                                                                 goals[family], limit)
                                        elapsed = time.process_time_ns() - started
                                        group = ("solved" if path is not None
                                                 and reaches(env, task, goals[family], path)
                                                 else "unsolved")
                                        solved += group == "solved"
                                        total += 1
                                        nodes[group] += expanded
                                        cpu[group] += elapsed
                                rows.append({
                                    "family": family, "depth": depth, "distractors": count,
                                    "seed": seed, "mode": mode, "planner": name, "limit": limit,
                                    "tasks": total, "solved": solved / total,
                                    "rule_accuracy": sum(accuracy) / len(accuracy),
                                    "nodes_solved": nodes["solved"] / solved if solved else None,
                                    "nodes_unsolved": (nodes["unsolved"] / (total - solved)
                                                       if total > solved else None),
                                    "ms_solved": cpu["solved"] / solved / 1e6 if solved else None,
                                    "ms_unsolved": (cpu["unsolved"] / (total - solved) / 1e6
                                                    if total > solved else None)})
    cells = {}
    for row in rows:
        cells.setdefault(_key(row), []).append(row)
    summary = []
    for key, group in sorted(cells.items()):
        cell = dict(zip(("family", "depth", "distractors", "mode", "planner", "limit"), key))
        cell["seeds"] = len(group)
        for name in ("solved", "rule_accuracy", "nodes_solved", "nodes_unsolved",
                     "ms_solved", "ms_unsolved"):
            cell[name] = _median([row[name] for row in group if row[name] is not None])
        summary.append(cell)
    return {"split": split, "worlds": worlds, "tasks": tasks, "practice": practice,
            "depths": list(depths), "distractors": list(distractors), "limits": list(limits),
            "families": list(families), "modes": list(modes), "seeds": list(seeds),
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "results": rows, "summary": summary}


def _ints(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m lab.skill_backward", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    for name in ("worlds", "tasks", "practice"):
        parser.add_argument(f"--{name}", type=int, default=1 if name != "practice" else 10)
    for name, default in (("depths", "8"), ("distractors", "0,8,16"),
                          ("families", "1,2,4,all"), ("modes", "ideal,learned"),
                          ("limits", "64,256,1024"), ("seeds", "0"),
                          ("commit", "unknown"), ("image", "unknown")):
        parser.add_argument(f"--{name}", default=default)
    parser.add_argument("--dirty", choices=("yes", "no", "unknown"), default="unknown")
    parser.add_argument("--out", required=True)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = evaluate(args.split, args.worlds, args.tasks, _ints(args.depths),
                          _ints(args.distractors), _ints(args.limits), args.practice,
                          _ints(args.seeds),
                          [part.strip() for part in args.families.split(",") if part.strip()],
                          modes=[part.strip() for part in args.modes.split(",") if part.strip()],
                          commit=args.commit, dirty=args.dirty, image=args.image)
    except ValueError as error:
        print(f"lab.skill_backward: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
