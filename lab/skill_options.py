"""Skill discovery: options learned from own trajectories, then composed on new tasks.

A 16-bit, 12-operation world has three seeded forced chains of four flips. Chains A and B are
chained (B needs A's last bit) and C is unused. The resident first learns operation rules from
practice observations, then solves short A and B tasks in the world. From its own successful
trajectories it clusters equal operation sequences and learns an initiation set (literals held
in every observed start) and an effect (consistent changed literals). Those options are macro
transitions with an applicability gate in BFS. Held-out tasks need A then B, including one
context value never paired with training; the given control receives the true options and rules.
"""

from __future__ import annotations

import argparse
import copy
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
from lab.skill_fragments import Fragment, discover as discover_fragments, plan_with_fragments
from lab.skill_model import FeatureModelAgent
from lab.skill_tasks import Task

BITS, OPS, SKILL_LENGTH = 16, 12, 4
BUDGET, DISCOVERY_LIMIT = 3, 512
EXPERIENCE, TRAIN_TASKS = 384, 4
MIN_SUPPORT, MIN_LENGTH = 2, 3
TEST_TASKS, SEEDS = 4, (0, 1, 2)
FRAGMENT_LENGTHS = (2, 3)
UNGATED_LENGTHS = (SKILL_LENGTH,)
AGENTS = ("scratch", "options", "random", "u1", "ungated", "given")
UNKNOWN = "unknown"
_PATTERNS = {
    2: ((0, 1),),
    3: ((0, 1, 0), (0, 0, 1), (0, 1, 1)),
    4: ((0, 1, 0, 1), (0, 0, 1, 1), (1, 0, 1, 0)),
}


@dataclass(frozen=True)
class Roles:
    chains: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    trigger: int
    spare: tuple[int, ...]
    ops: tuple[int, ...]


@dataclass(frozen=True)
class Option:
    """Operation policy with learned initiation literals and effect literals."""

    ops: tuple[int, ...]
    initiation: tuple[tuple[int, int], ...]
    effect: tuple[tuple[int, int], ...]
    support: int = 0

    def matches(self, item) -> bool:
        return all(item[bit] == value for bit, value in self.initiation)

    def apply(self, item):
        if not self.matches(item):
            return None
        result = list(item)
        for bit, value in self.effect:
            result[bit] = value
        return tuple(result)


def _check(split: str, index: int) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


def roles(split: str, index: int) -> Roles:
    _check(split, index)
    bits = random.Random(derive_seed("skill-options-world", split, index)).sample(range(BITS), BITS)
    chains = (tuple(bits[:4]), tuple(bits[4:8]), tuple(bits[8:12]))
    trigger, spare = bits[12], tuple(bits[13:])
    ops = random.Random(derive_seed("skill-options-ops", split, index)).sample(range(OPS), OPS)
    return Roles(chains, trigger, spare, tuple(ops))


def option_world(split: str, index: int) -> World:
    r = roles(split, index)
    rules = {}
    conditions = ((r.trigger, 1), (r.chains[0][-1], 1), (r.chains[1][-1], 1))
    for chain, condition, chain_ops in zip(r.chains, conditions, (r.ops[0:4], r.ops[4:8],
                                                                   r.ops[8:12])):
        rules[chain_ops[0]] = Rule(condition[0], condition[1], chain[0])
        for position in range(1, SKILL_LENGTH):
            rules[chain_ops[position]] = Rule(chain[position - 1], 1, chain[position])
    return World(tuple(rules[op] for op in range(OPS)))


def practice_pairs(split: str, index: int, count: int) -> list[tuple[tuple[int, ...], int]]:
    _check(split, index)
    if count < 0:
        raise ValueError("count must be a non-negative integer")
    rng = random.Random(derive_seed("skill-options-practice", split, index))
    ops = list(range(OPS))
    rng.shuffle(ops)
    return [(tuple(rng.randrange(2) for _ in range(BITS)), ops[position % OPS])
            for position in range(count)]


def _varying(index: int, task: int, position: int, count: int) -> int:
    patterns = _PATTERNS[count]
    pattern = patterns[position % len(patterns)]
    return pattern[(task + index) % count]


def training_tasks(split: str, index: int, count: int = TRAIN_TASKS) -> list[Task]:
    """Interleaved distinct depth-4 A and B tasks; all non-context spare bits vary."""
    _check(split, index)
    if count not in _PATTERNS:
        raise ValueError("training_tasks count must be 2, 3 or 4")
    r = roles(split, index)
    a, b, _ = r.chains
    found = []
    for task in range(count):
        for skill in (0, 1):
            start = [0] * BITS
            if skill == 0:
                start[r.trigger] = 1
                varying = (r.spare[1], r.spare[2])
            else:
                for bit in a:
                    start[bit] = 1
                varying = (r.trigger, r.spare[1], r.spare[2])
            for position, bit in enumerate(varying):
                start[bit] = _varying(index, task, position, count)
            goal = list(start)
            for bit in (a if skill == 0 else b):
                goal[bit] = 1
            found.append(Task(tuple(start), tuple(goal), SKILL_LENGTH))
    return found


def composition_tasks(split: str, index: int, count: int = TEST_TASKS) -> list[Task]:
    """Distinct held-out A-then-B tasks, balanced between training context 0 and unseen 1."""
    _check(split, index)
    if count < 0:
        raise ValueError("count must be a non-negative integer")
    r = roles(split, index)
    a, b = r.chains[0], r.chains[1]
    training = {(task.start, task.goal) for task in training_tasks(split, index)}
    rng = random.Random(derive_seed("skill-options-tasks", split, index))
    pools = {0: [], 1: []}
    for context in (0, 1):
        for left, right in ((0, 0), (0, 1), (1, 0), (1, 1)):
            start = [0] * BITS
            start[r.trigger] = 1
            start[r.spare[0]], start[r.spare[1]], start[r.spare[2]] = context, left, right
            goal = list(start)
            for bit in a + b:
                goal[bit] = 1
            task = Task(tuple(start), tuple(goal), 2 * SKILL_LENGTH)
            if (task.start, task.goal) not in training:
                pools[context].append(task)
        rng.shuffle(pools[context])
    found = []
    while len(found) < count and (pools[0] or pools[1]):
        for context in (0, 1):
            if len(found) < count and pools[context]:
                found.append(pools[context].pop())
    return found


def true_options(split: str, index: int) -> tuple[Option, ...]:
    """Exact A and B options for the marked ceiling; never handed to the resident."""
    r = roles(split, index)
    a, b = r.chains[0], r.chains[1]
    init_a = tuple(sorted(((r.trigger, 1),) + tuple((bit, 0) for bit in a)))
    init_b = tuple(sorted(((a[-1], 1),) + tuple((bit, 0) for bit in b)))
    return (Option(tuple(r.ops[0:4]), init_a, tuple((bit, 1) for bit in a)),
            Option(tuple(r.ops[4:8]), init_b, tuple((bit, 1) for bit in b)))


def learn_options(trajectories, min_support: int = MIN_SUPPORT,
                  min_length: int = MIN_LENGTH) -> tuple[list[Option], dict]:
    """Cluster equal successful action sequences and learn initiation/effect literals."""
    if min_support < 1 or min_length < 1:
        raise ValueError("min_support and min_length must be positive")
    groups: dict[tuple[int, ...], list[tuple[tuple[int, ...], tuple[int, ...]]]] = {}
    for start, ops, end in trajectories:
        ops, start, end = tuple(ops), tuple(start), tuple(end)
        if len(ops) >= min_length:
            if len(start) != len(end):
                raise ValueError("start and end must have the same width")
            groups.setdefault(ops, []).append((start, end))
    options = []
    for ops, samples in groups.items():
        if len(samples) < min_support:
            continue
        width = len(samples[0][0])
        if any(len(start) != width or len(end) != width for start, end in samples):
            raise ValueError("all trajectories must have the same width")
        changes = {tuple(bit for bit, (left, right) in enumerate(zip(start, end))
                         if left != right) for start, end in samples}
        if len(changes) != 1:
            continue
        changed = changes.pop()
        if not changed or any(len({end[bit] for _, end in samples}) != 1 for bit in changed):
            continue
        initiation = tuple((bit, samples[0][0][bit]) for bit in range(width)
                           if all(start[bit] == samples[0][0][bit] for start, _ in samples))
        effect = tuple((bit, samples[0][1][bit]) for bit in changed)
        options.append(Option(ops, initiation, effect, len(samples)))
    options.sort(key=lambda item: (-item.support, -len(item.ops), item.ops, item.initiation,
                                   item.effect))
    stats = {"candidates": len(groups), "library": len(options),
             "memory_ops": sum(len(item.ops) for item in options),
             "support": sum(item.support for item in options)}
    return options, stats


def plan_with_options(model, start, goal, options=(), limit: int = BUDGET):
    """BFS where a primitive operation or an applicable option is one transition and node."""
    if start == goal:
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
            if result == goal:
                return paths[result], nodes
            queue.append(result)
        for option in options:
            result = option.apply(node)
            if result is None or result in paths:
                continue
            paths[result] = paths[node] + list(option.ops)
            if result == goal:
                return paths[result], nodes
            queue.append(result)
    return None, nodes


class OptionAgent(FeatureModelAgent):
    """Observation-only feature model plus either learned options or U1 fragments."""

    def __init__(self, ops: int = OPS, seed: int = 0, options=(), fragments=(),
                 mode: str = "options", limit: int = BUDGET) -> None:
        super().__init__(seed)
        self.ops, self.options, self.fragments = ops, tuple(options), tuple(fragments)
        self.mode, self.limit = mode, limit
        self.nodes, self.plan_length = 0, 0

    def plan(self, item, goal):
        if self.mode == "fragments":
            path, self.nodes = plan_with_fragments(self, item, goal, self.fragments, self.limit)
        else:
            path, self.nodes = plan_with_options(self, item, goal, self.options, self.limit)
        self.plan_length = len(path) if path is not None else 0
        return path

    def act(self, item, goal):
        self.nodes, self.plan_length = 0, 0
        return super().act(item, goal)

    def _explore(self, item):
        untried = [op for op in range(self.ops) if (item, op) not in self.tried]
        return self.rng.choice(untried or list(range(self.ops)))


class GivenAgent(OptionAgent):
    """Marked ceiling: true rules and supplied options, no practice or observations."""

    def __init__(self, env: World, options, limit: int = BUDGET) -> None:
        super().__init__(len(env.rules), 0, options=options, mode="options", limit=limit)
        self._env, self.reuse = env, True

    def predict(self, item, op):
        return self._env.apply(item, op)

    def observe(self, item, op, result) -> None:
        pass


def random_fragments(options, seed: int = 0) -> list[Fragment]:
    """Random action fragments with the same count and length multiset as ``options``."""
    rng = random.Random(seed)
    return [Fragment(tuple(rng.randrange(OPS) for _ in range(len(item.ops))), 0)
            for item in options]


def _play(env, agent, task: Task, limit: int, learn: bool) -> dict:
    item, nodes, planned, longest, observed, steps = task.start, 0, 0, 0, 0, 0
    observed_pairs, states, ops = set(), [item], []
    for _ in range(limit):
        if item == task.goal:
            break
        op = agent.act(item, task.goal)
        nodes += getattr(agent, "nodes", 0)
        length = getattr(agent, "plan_length", 0)
        planned, longest = planned + length, max(longest, length)
        result = env.apply(item, op)
        steps, states, ops = steps + 1, states + [result], ops + [op]
        if learn:
            agent.observe(item, op, result)
            observed += 1
            observed_pairs.add((item, op))
        item = result
    return {"solved": item == task.goal, "nodes": nodes, "planned_steps": planned,
            "longest_plan": longest, "experienced_steps": steps, "observations": observed,
            "observed_pairs": frozenset(observed_pairs), "states": states, "ops": tuple(ops)}


def evaluate(split: str = "val", worlds: int = 10, tasks: int = TEST_TASKS,
             seeds=SEEDS, budget: int = BUDGET, experience: int = EXPERIENCE,
             train_tasks: int = TRAIN_TASKS, min_support: int = MIN_SUPPORT, *,
             commit: str = UNKNOWN, dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    """Discover options from own experience, then compare planners on held-out tasks."""
    if split not in SPLITS or split == "test":
        raise ValueError("the test split is refused; this screening runs on val or train")
    if worlds < 1 or tasks < 1 or experience < 1 or budget < 1 or min_support < 1:
        raise ValueError("worlds, tasks, experience, budget and min_support must be positive")
    if train_tasks not in _PATTERNS or not seeds:
        raise ValueError("train_tasks must be 2, 3 or 4 and seeds non-empty")
    rows, discovery = [], []
    supplied_total = {"skills": 0, "ops": 0, "initiation_literals": 0, "effect_literals": 0}
    for index in range(worlds):
        env, r = option_world(split, index), roles(split, index)
        started = time.process_time_ns()
        supplied_pairs = set()
        discovery_agent = OptionAgent(OPS, seed=0, mode="options", limit=DISCOVERY_LIMIT)
        for item, op in practice_pairs(split, index, experience):
            discovery_agent.observe(item, op, env.apply(item, op))
            supplied_pairs.add((item, op))
        discovery_agent.prepare()
        practice_ms = (time.process_time_ns() - started) / 1e6

        started = time.process_time_ns()
        training = training_tasks(split, index, train_tasks)
        cells = [_play(env, discovery_agent, task, 2 * task.depth, True) for task in training]
        discovery_agent.prepare()
        discovery_ms = (time.process_time_ns() - started) / 1e6
        for cell in cells:
            supplied_pairs.update(cell["observed_pairs"])
        trajectories = [(cell["states"][0], cell["ops"], cell["states"][-1])
                        for cell in cells if cell["solved"] and len(cell["ops"]) >= MIN_LENGTH]
        discovery_experiences = sum(cell["experienced_steps"] for cell in cells)

        started = time.process_time_ns()
        options, stats = learn_options(trajectories, min_support)
        option_ms = (time.process_time_ns() - started) / 1e6
        started = time.process_time_ns()
        u1_fragments, u1_stats = discover_fragments(
            discovery_agent, training, DISCOVERY_LIMIT, min_support, FRAGMENT_LENGTHS)
        u1_ms = (time.process_time_ns() - started) / 1e6
        started = time.process_time_ns()
        ungated_fragments, ungated_stats = discover_fragments(
            discovery_agent, training, DISCOVERY_LIMIT, min_support, UNGATED_LENGTHS)
        ungated_ms = (time.process_time_ns() - started) / 1e6
        given_options = true_options(split, index)
        for option in given_options:
            supplied_total["skills"] += 1
            supplied_total["ops"] += len(option.ops)
            supplied_total["initiation_literals"] += len(option.initiation)
            supplied_total["effect_literals"] += len(option.effect)
        discovery.append({
            "world": index, "tasks": len(training),
            "solved": sum(cell["solved"] for cell in cells) / len(cells),
            "practice_steps": experience, "discovery_experiences": discovery_experiences,
            "experiences_to_library": experience + discovery_experiences, "replays": 0,
            "updates": experience + discovery_experiences,
            "nodes": sum(cell["nodes"] for cell in cells) / len(cells),
            "planned_steps": sum(cell["planned_steps"] for cell in cells),
            "option_library": len(options), "option_ops": stats["memory_ops"],
            "option_candidates": stats["candidates"], "option_support": stats["support"],
            "options": [{"ops": list(item.ops),
                         "initiation": [list(pair) for pair in item.initiation],
                         "effect": [list(pair) for pair in item.effect],
                         "support": item.support} for item in options],
            "u1_candidates": u1_stats["candidates"], "u1_library": len(u1_fragments),
            "u1_ops": sum(len(item.ops) for item in u1_fragments),
            "u1_planned_steps": u1_stats["planned_steps"],
            "ungated_candidates": ungated_stats["candidates"],
            "ungated_library": len(ungated_fragments),
            "ungated_ops": sum(len(item.ops) for item in ungated_fragments),
            "ungated_planned_steps": ungated_stats["planned_steps"],
            "experience_memory": len(supplied_pairs),
            "practice_ms": practice_ms, "discovery_ms": discovery_ms,
            "option_ms": option_ms, "u1_ms": u1_ms, "ungated_ms": ungated_ms})

        held = composition_tasks(split, index, tasks)
        for seed in seeds:
            for name in AGENTS:
                practice_steps = 0 if name == "given" else experience
                discovery_steps = 0 if name == "given" else discovery_experiences
                if name == "given":
                    agent = GivenAgent(env, given_options, budget)
                    memory_skills = len(given_options)
                    memory_ops = sum(len(item.ops) for item in given_options)
                else:
                    agent = copy.deepcopy(discovery_agent)
                    agent.rng, agent.limit, agent.reuse = random.Random(seed), budget, True
                    agent.reset_plan()
                    agent.nodes, agent.plan_length = 0, 0
                    if name == "options":
                        agent.mode, agent.options, agent.fragments = "options", options, ()
                    elif name == "scratch":
                        agent.mode, agent.options, agent.fragments = "options", (), ()
                    elif name == "u1":
                        agent.mode, agent.options = "fragments", ()
                        agent.fragments = tuple(u1_fragments)
                    elif name == "ungated":
                        agent.mode, agent.options = "fragments", ()
                        agent.fragments = tuple(ungated_fragments)
                    else:
                        agent.mode, agent.options = "fragments", ()
                        agent.fragments = tuple(random_fragments(
                            options, derive_seed("skill-options-random", split, index, seed)))
                    memory_skills = len(agent.options or agent.fragments)
                    memory_ops = sum(len(item.ops) for item in (agent.options or agent.fragments))
                started = time.process_time_ns()
                cells = [_play(env, agent, task, 2 * task.depth, False) for task in held]
                cpu_ms = (time.process_time_ns() - started) / 1e6 / len(cells)
                observed_test = set()
                for cell in cells:
                    observed_test.update(cell["observed_pairs"])
                solved_known = [cell["solved"] for cell, task in zip(cells, held)
                                if task.start[r.spare[0]] == 0]
                solved_unseen = [cell["solved"] for cell, task in zip(cells, held)
                                 if task.start[r.spare[0]] == 1]
                test_observations = sum(cell["observations"] for cell in cells)
                longest = [cell["longest_plan"] for cell in cells if cell["solved"]
                           and cell["longest_plan"]]
                rows.append({
                    "world": index, "seed": seed, "agent": name, "tasks": len(held),
                    "solved": sum(cell["solved"] for cell in cells) / len(held),
                    "tasks_known": len(solved_known),
                    "solved_known": (sum(solved_known) / len(solved_known)
                                     if solved_known else None),
                    "tasks_unseen": len(solved_unseen),
                    "solved_unseen": (sum(solved_unseen) / len(solved_unseen)
                                      if solved_unseen else None),
                    "nodes": sum(cell["nodes"] for cell in cells) / len(held),
                    "plan_length": sum(longest) / len(longest) if longest else None,
                    "planned_steps": sum(cell["planned_steps"] for cell in cells),
                    "practice_steps": practice_steps,
                    "discovery_experiences": discovery_steps,
                    "replays": 0, "updates": practice_steps + discovery_steps + test_observations,
                    "experienced_steps": sum(cell["experienced_steps"] for cell in cells),
                    "test_observations": test_observations,
                    "experience_memory": (len(supplied_pairs | observed_test)
                                          if name != "given" else 0),
                    "memory_skills": memory_skills, "memory_ops": memory_ops,
                    "supplied_skills": len(given_options) if name == "given" else 0,
                    "supplied_ops": (sum(len(item.ops) for item in given_options)
                                     if name == "given" else 0),
                    "privileged": name == "given", "cpu_ms": cpu_ms})

    summary = []
    for name in AGENTS:
        cells = [row for row in rows if row["agent"] == name]
        total = sum(row["tasks"] for row in cells)

        def weighted(field: str) -> float:
            return sum(row[field] * row["tasks"] for row in cells) / total

        known = [row for row in cells if row["tasks_known"]]
        unseen = [row for row in cells if row["tasks_unseen"]]
        found = [row["plan_length"] for row in cells if row["plan_length"] is not None]
        summary.append({
            "agent": name, "tasks": total, "solved": weighted("solved"),
            "solved_known": (sum(row["solved_known"] * row["tasks_known"] for row in known)
                             / sum(row["tasks_known"] for row in known) if known else None),
            "solved_unseen": (sum(row["solved_unseen"] * row["tasks_unseen"] for row in unseen)
                              / sum(row["tasks_unseen"] for row in unseen) if unseen else None),
            "nodes": weighted("nodes"),
            "plan_length": sum(found) / len(found) if found else None,
            "planned_steps": sum(row["planned_steps"] for row in cells) / total,
            "practice_steps": sum(row["practice_steps"] for row in cells) / len(cells),
            "discovery_experiences": (sum(row["discovery_experiences"] for row in cells)
                                      / len(cells)),
            "replays": sum(row["replays"] for row in cells) / len(cells),
            "updates": sum(row["updates"] for row in cells) / len(cells),
            "experienced_steps": sum(row["experienced_steps"] for row in cells) / total,
            "test_observations": sum(row["test_observations"] for row in cells) / total,
            "experience_memory": (sum(row["experience_memory"] for row in cells)
                                  / len(cells)),
            "memory_skills": sum(row["memory_skills"] for row in cells) / len(cells),
            "memory_ops": sum(row["memory_ops"] for row in cells) / len(cells),
            "supplied_skills": sum(row["supplied_skills"] for row in cells) / len(cells),
            "supplied_ops": sum(row["supplied_ops"] for row in cells) / len(cells),
            "privileged": name == "given", "cpu_ms": weighted("cpu_ms")})
    total_tasks = sum(item["tasks"] for item in discovery)
    discovery_summary = {
        "worlds": worlds, "tasks": total_tasks,
        "solved": sum(item["solved"] * item["tasks"] for item in discovery) / total_tasks,
        "practice_steps": sum(item["practice_steps"] for item in discovery),
        "discovery_experiences": sum(item["discovery_experiences"] for item in discovery),
        "experiences_to_library_mean": sum(item["experiences_to_library"]
                                           for item in discovery) / worlds,
        "replays": sum(item["replays"] for item in discovery),
        "updates": sum(item["updates"] for item in discovery),
        "option_library": sum(item["option_library"] for item in discovery),
        "option_ops": sum(item["option_ops"] for item in discovery),
        "option_candidates": sum(item["option_candidates"] for item in discovery),
        "u1_library": sum(item["u1_library"] for item in discovery),
        "u1_ops": sum(item["u1_ops"] for item in discovery),
        "u1_candidates": sum(item["u1_candidates"] for item in discovery),
        "u1_planned_steps": sum(item["u1_planned_steps"] for item in discovery),
        "ungated_candidates": sum(item["ungated_candidates"] for item in discovery),
        "ungated_library": sum(item["ungated_library"] for item in discovery),
        "ungated_ops": sum(item["ungated_ops"] for item in discovery),
        "ungated_planned_steps": sum(item["ungated_planned_steps"] for item in discovery),
        "ungated_ms_mean": sum(item["ungated_ms"] for item in discovery) / worlds,
        "experience_memory_mean": sum(item["experience_memory"] for item in discovery) / worlds,
        "nodes_mean": sum(item["nodes"] for item in discovery) / worlds,
        "practice_ms_mean": sum(item["practice_ms"] for item in discovery) / worlds,
        "discovery_ms_mean": sum(item["discovery_ms"] for item in discovery) / worlds,
        "option_ms_mean": sum(item["option_ms"] for item in discovery) / worlds,
        "u1_ms_mean": sum(item["u1_ms"] for item in discovery) / worlds}
    manifest = {"commit": commit, "dirty": dirty, "image": image,
                "python": platform.python_version()}
    return {"split": split, "worlds": worlds, "tasks": tasks, "seeds": list(seeds),
            "budget": budget, "experience": experience, "train_tasks": train_tasks,
            "min_support": min_support, "min_length": MIN_LENGTH,
            "skill_length": SKILL_LENGTH, "composition_depth": 2 * SKILL_LENGTH,
            "fragment_lengths": list(FRAGMENT_LENGTHS), "manifest": manifest,
            "supplied": {"agent": "given", "privileged": True, "worlds": worlds, **supplied_total,
                         "note": "true rules and two true options supplied; 0 learned experiences"},
            "discovery": discovery, "discovery_summary": discovery_summary,
            "results": rows, "summary": summary}


def _ints(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.skill_options", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    for name, default in (("worlds", "10"), ("tasks", str(TEST_TASKS)),
                          ("seeds", ",".join(map(str, SEEDS))), ("budget", str(BUDGET)),
                          ("experience", str(EXPERIENCE)), ("train-tasks", str(TRAIN_TASKS)),
                          ("min-support", str(MIN_SUPPORT)), ("commit", UNKNOWN),
                          ("image", UNKNOWN)):
        parser.add_argument(f"--{name}", default=default)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        report = evaluate(args.split, int(args.worlds), int(args.tasks), _ints(args.seeds),
                          int(args.budget), int(args.experience), int(args.train_tasks),
                          int(args.min_support), commit=args.commit, dirty=args.dirty,
                          image=args.image)
    except ValueError as error:
        print(f"lab.skill_options: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
