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


CONDITION_AGENTS = ("scratch", "options", "refined", "random", "u1", "ungated", "given")
INVALIDATION_AGENTS = ("scratch", "stale", "ungated", "reverify", "given")


def _discover_bundle(env, split, index, experience, train_tasks, min_support):
    """Learn the shared model, raw options and U1/ungated controls from one world."""
    started = time.process_time_ns()
    agent = OptionAgent(OPS, seed=0, mode="options", limit=DISCOVERY_LIMIT)
    supplied = set()
    for item, op in practice_pairs(split, index, experience):
        agent.observe(item, op, env.apply(item, op))
        supplied.add((item, op))
    agent.prepare()
    practice_ms = (time.process_time_ns() - started) / 1e6
    started = time.process_time_ns()
    training = training_tasks(split, index, train_tasks)
    cells = [_play(env, agent, task, 2 * task.depth, True) for task in training]
    agent.prepare()
    discovery_ms = (time.process_time_ns() - started) / 1e6
    for cell in cells:
        supplied.update(cell["observed_pairs"])
    trajectories = [(cell["states"][0], cell["ops"], cell["states"][-1])
                    for cell in cells if cell["solved"] and len(cell["ops"]) >= MIN_LENGTH]
    discovery_experiences = sum(cell["experienced_steps"] for cell in cells)
    started = time.process_time_ns()
    raw_options, stats = learn_options(trajectories, min_support)
    option_ms = (time.process_time_ns() - started) / 1e6
    started = time.process_time_ns()
    u1, u1_stats = discover_fragments(agent, training, DISCOVERY_LIMIT, min_support,
                                      FRAGMENT_LENGTHS)
    u1_ms = (time.process_time_ns() - started) / 1e6
    started = time.process_time_ns()
    ungated, ungated_stats = discover_fragments(agent, training, DISCOVERY_LIMIT, min_support,
                                                UNGATED_LENGTHS)
    ungated_ms = (time.process_time_ns() - started) / 1e6
    return {"agent": agent, "training": training, "cells": cells, "options": raw_options,
            "stats": stats, "u1": u1, "u1_stats": u1_stats, "ungated": ungated,
            "ungated_stats": ungated_stats, "supplied": supplied,
            "discovery_experiences": discovery_experiences, "practice_ms": practice_ms,
            "discovery_ms": discovery_ms, "option_ms": option_ms, "u1_ms": u1_ms,
            "ungated_ms": ungated_ms}


def refine_options(env, options, model=None, bases=None):
    """Counterexample tests: drop a literal when reversing it still gives the learned effect."""
    refined, tests, dropped, experiences, updates, pairs = [], 0, 0, 0, 0, set()
    for option in options:
        if bases is not None and option.ops in bases:
            base = list(bases[option.ops])
        else:
            base = [0] * BITS
            for bit, value in option.initiation:
                base[bit] = value
        kept = []
        for bit, value in option.initiation:
            trial = list(base)
            trial[bit] = 1 - value
            expected = list(trial)
            for ebit, evalue in option.effect:
                expected[ebit] = evalue
            item = tuple(trial)
            for op in option.ops:
                pairs.add((item, op))
                result = env.apply(item, op)
                if model is not None:
                    model.observe(item, op, result)
                    updates += 1
                item = result
                experiences += 1
            tests += 1
            if item == tuple(expected):
                dropped += 1
            else:
                kept.append((bit, value))
        refined.append(Option(option.ops, tuple(kept), option.effect, option.support))
    return refined, {"tests": tests, "dropped_literals": dropped,
                     "kept_literals": tests - dropped, "experiences": experiences,
                     "updates": updates, "pairs": pairs}


def discrimination_tasks(split: str, index: int, count: int = TEST_TASKS) -> list[Task]:
    """Held-out A/B tasks violating accidental training literals, keeping necessary ones."""
    _check(split, index)
    if count < 0:
        raise ValueError("count must be a non-negative integer")
    r = roles(split, index)
    a, b, c, sp = r.chains[0], r.chains[1], r.chains[2], r.spare
    found = []
    for k in range(count):
        start, hi1, hi2, ctx = [0] * BITS, (k >> 1) & 1, (k >> 2) & 1, (k // 2) % 2
        if k % 2 == 0:
            start[r.trigger], start[b[0]] = 1, 1
            for bit, value in ((sp[0], ctx), (sp[1], hi1), (sp[2], hi2),
                               (b[1], hi1), (c[0], hi2)):
                start[bit] = value
            goal = list(start)
            for bit in a:
                goal[bit] = 1
        else:
            start[a[-1]], start[c[0]] = 1, 1
            for bit, value in ((a[1], hi1), (a[2], hi2), (sp[0], ctx), (sp[1], hi1),
                               (sp[2], hi2), (c[1], hi1)):
                start[bit] = value
            goal = list(start)
            for bit in b:
                goal[bit] = 1
        found.append(Task(tuple(start), tuple(goal), SKILL_LENGTH))
    return found


def changed_world(split: str, index: int) -> World:
    """Actual rule change: the last B rule now targets the last spare bit, not B's last bit."""
    env, r = option_world(split, index), roles(split, index)
    rules, old = list(env.rules), env.rules[r.ops[7]]
    rules[r.ops[7]] = Rule(old.condition, old.value, r.spare[2])
    return World(tuple(rules))


def changed_tasks(split: str, index: int, count: int = TEST_TASKS) -> list[Task]:
    """Post-change held-out A-then-changed-B tasks, balanced on context and one spare bit."""
    _check(split, index)
    if count < 0 or count > 4:
        raise ValueError("changed_tasks count must be between 0 and 4")
    r = roles(split, index)
    a, b, sp = r.chains[0], r.chains[1], r.spare
    found, set_bits = [], set(a + b[:3] + (sp[2],))
    for context in (0, 1):
        for left in (0, 1):
            start = [0] * BITS
            start[r.trigger], start[sp[0]], start[sp[1]] = 1, context, left
            goal = tuple(1 if bit in set_bits else start[bit] for bit in range(BITS))
            found.append(Task(tuple(start), goal, 2 * SKILL_LENGTH))
    return found[:count]


def true_changed_options(split: str, index: int) -> tuple[Option, ...]:
    """Exact pre/post-change options for the marked ceiling; never handed to the resident."""
    r = roles(split, index)
    a, b, sp = r.chains[0], r.chains[1], r.spare
    init_a = tuple(sorted(((r.trigger, 1),) + tuple((bit, 0) for bit in a)))
    init_b = tuple(sorted(((a[-1], 1),) + tuple((bit, 0) for bit in b[:3]) + ((sp[2], 0),)))
    effect_b = tuple(sorted([(bit, 1) for bit in b[:3]] + [(sp[2], 1)]))
    return (Option(tuple(r.ops[0:4]), init_a, tuple((bit, 1) for bit in a)),
            Option(tuple(r.ops[4:8]), init_b, effect_b))


def reverify_options(env, model, options, bases=None):
    """Execute each option once in the changed world; keep, or invalidate and relearn it."""
    updated = []
    stats = {"invalidations": 0, "relearned": 0, "experiences": 0, "updates": 0,
             "tests": 0, "dropped_literals": 0, "removed_literals": 0,
             "added_literals": 0, "pairs": set(), "observed": set()}
    for option in options:
        if bases is not None and option.ops in bases:
            start = list(bases[option.ops])
        else:
            start = [0] * BITS
            for bit, value in option.initiation:
                start[bit] = value
        start = item = tuple(start)
        for op in option.ops:
            result = env.apply(item, op)
            model.observe(item, op, result)
            stats["pairs"].add((item, op))
            stats["observed"].add((item, op))
            stats["experiences"] += 1
            stats["updates"] += 1
            item = result
        expected = list(start)
        for bit, value in option.effect:
            expected[bit] = value
        if item == tuple(expected):
            updated.append(option)
            continue
        stats["invalidations"] += 1
        changed = [bit for bit in range(BITS) if item[bit] != start[bit]]
        if not changed:
            continue
        candidate = Option(option.ops, tuple((bit, start[bit]) for bit in range(BITS)),
                           tuple((bit, item[bit]) for bit in changed), option.support)
        refined, rstats = refine_options(env, (candidate,), model=model,
                                         bases={option.ops: start})
        new_option = refined[0]
        old_literals, new_literals = set(option.initiation), set(new_option.initiation)
        stats["removed_literals"] += len(old_literals - new_literals)
        stats["added_literals"] += len(new_literals - old_literals)
        for key in ("tests", "dropped_literals", "experiences", "updates"):
            stats[key] += rstats[key]
        stats["pairs"] |= rstats["pairs"]
        updated.append(new_option)
        stats["relearned"] += 1
    return tuple(updated), stats


def _summarize_rows(rows, group_fields):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[field] for field in group_fields), []).append(row)
    per_task = ("solved", "nodes", "experienced_steps", "test_observations", "cpu_ms")
    per_row = ("practice_steps", "discovery_experiences", "refinement_experiences",
               "change_experiences", "replays", "updates", "experience_memory",
               "memory_skills", "memory_ops", "memory_literals", "invalidations", "relearned")
    summary = []
    for key, cells in sorted(groups.items()):
        total, n = sum(r["tasks"] for r in cells), len(cells)
        item = {**dict(zip(group_fields, key)), "runs": n, "tasks": total,
                "privileged": cells[0]["privileged"],
                "harness_reset": cells[0].get("harness_reset", False)}
        for field in per_task + per_row:
            if field in cells[0]:
                item[field] = (sum(r[field] * r["tasks"] for r in cells) / total
                               if field in per_task else
                               sum(r[field] for r in cells) / n)
        found = [r["plan_length"] for r in cells if r["plan_length"] is not None]
        item["plan_length"] = sum(found) / len(found) if found else None
        summary.append(item)
    return summary


def _aggregate(rows, sum_fields=(), mean_fields=(), weighted_fields=()):
    n, total = len(rows), sum(row.get("tasks", 1) for row in rows) or 1
    out = {field: sum(row.get(field, 0) for row in rows) for field in sum_fields}
    out.update({f"{field}_mean": sum(row.get(field, 0) for row in rows) / n
                for field in mean_fields})
    out.update({field: sum(row.get(field, 0) * row.get("tasks", 1) for row in rows) / total
                for field in weighted_fields})
    return out


class _EnvModel:
    """True-rule predictor used only for evaluator diagnostics, never by a resident."""

    def __init__(self, env):
        self.ops, self.env = len(env.rules), env

    def predict(self, item, op):
        return self.env.apply(item, op)


def _metrics(env, agent, tasks):
    started = time.process_time_ns()
    played = [_play(env, agent, task, 2 * task.depth, False) for task in tasks]
    cpu_ms = (time.process_time_ns() - started) / 1e6 / len(tasks)
    longest = [c["longest_plan"] for c in played if c["solved"] and c["longest_plan"]]
    return {"tasks": len(tasks), "solved": sum(c["solved"] for c in played) / len(tasks),
            "nodes": sum(c["nodes"] for c in played) / len(tasks), "cpu_ms": cpu_ms,
            "plan_length": sum(longest) / len(longest) if longest else None,
            "experienced_steps": sum(c["experienced_steps"] for c in played)}


def _dump_options(choices):
    return [{"ops": list(o.ops), "initiation": [list(p) for p in o.initiation],
             "effect": [list(p) for p in o.effect], "support": o.support} for o in choices]


def _row(index, seed, name, metrics, steps, memory, skills, ops, literals, privileged,
         change=0, extra=None):
    practice, discovery, refinement = steps
    row = {"world": index, "seed": seed, "agent": name, **metrics, "practice_steps": practice,
           "discovery_experiences": discovery, "refinement_experiences": refinement,
           "replays": 0, "updates": practice + discovery + refinement + change,
           "test_observations": 0, "experience_memory": memory, "memory_skills": skills,
           "memory_ops": ops, "memory_literals": literals, "privileged": privileged,
           "harness_reset": name in ("refined", "reverify")}
    row.update(extra or {})
    return row


def evaluate2(split="val", worlds=10, tasks=TEST_TASKS, seeds=SEEDS, budget=BUDGET,
              experience=EXPERIENCE, train_tasks=TRAIN_TASKS, min_support=MIN_SUPPORT, *,
              commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN) -> dict:
    """Discriminate necessary from accidental initiation literals and invalidate changed skills."""
    if split not in SPLITS or split == "test":
        raise ValueError("the test split is refused; this screening runs on val or train")
    if worlds < 1 or tasks < 1 or experience < 1 or budget < 1 or min_support < 1:
        raise ValueError("worlds, tasks, experience, budget and min_support must be positive")
    if train_tasks not in _PATTERNS or not seeds or tasks > 4:
        raise ValueError("train_tasks must be 2, 3 or 4, tasks 1..4 and seeds non-empty")
    condition_discovery, invalidation_discovery = [], []
    condition_rows, invalidation_rows = [], []
    supplied_total = {"skills": 0, "ops": 0, "initiation_literals": 0, "effect_literals": 0}
    for index in range(worlds):
        env = option_world(split, index)
        bundle = _discover_bundle(env, split, index, experience, train_tasks, min_support)
        agent, raw_options = bundle["agent"], bundle["options"]
        cells, training = bundle["cells"], bundle["training"]
        refined_agent = copy.deepcopy(agent)
        started = time.process_time_ns()
        refined_options, rstats = refine_options(env, raw_options, model=refined_agent)
        refined_agent.prepare()
        refine_ms = (time.process_time_ns() - started) / 1e6
        refinement_pairs = rstats.pop("pairs")
        supplied = bundle["supplied"]
        base_memory, refined_memory = len(supplied), len(supplied | refinement_pairs)
        given_options = true_options(split, index)
        true_inits = sorted(item.initiation for item in given_options)
        refined_inits = sorted(item.initiation for item in refined_options)
        disc_exp, ref_stats = bundle["discovery_experiences"], rstats
        condition_discovery.append({
            "world": index, "tasks": len(training), "practice_steps": experience,
            "solved": sum(c["solved"] for c in cells) / len(cells),
            "nodes": sum(c["nodes"] for c in cells) / len(cells),
            "planned_steps": sum(c["planned_steps"] for c in cells),
            "discovery_experiences": disc_exp, "replays": 0,
            "refinement_tests": ref_stats["tests"],
            "refinement_experiences": ref_stats["experiences"],
            "refinement_updates": ref_stats["updates"],
            "refinement_dropped_literals": ref_stats["dropped_literals"],
            "refinement_removed_literals": ref_stats["dropped_literals"],
            "refinement_added_literals": 0, "refinement_kept_literals":
            ref_stats["kept_literals"], "test_state_reset": True,
            "experiences_to_library": experience + disc_exp + ref_stats["experiences"],
            "updates": experience + disc_exp + ref_stats["updates"],
            "option_library": len(raw_options), "option_ops": bundle["stats"]["memory_ops"],
            "option_initiation_literals": sum(len(i.initiation) for i in raw_options),
            "option_candidates": bundle["stats"]["candidates"],
            "refined_library": len(refined_options),
            "refined_ops": sum(len(i.ops) for i in refined_options),
            "refined_initiation_literals": sum(len(i.initiation) for i in refined_options),
            "refined_effect_literals": sum(len(i.effect) for i in refined_options),
            "refined_matches_true": refined_inits == true_inits,
            "options": _dump_options(refined_options),
            "u1_candidates": bundle["u1_stats"]["candidates"],
            "u1_library": len(bundle["u1"]), "u1_ops": sum(len(i.ops) for i in bundle["u1"]),
            "ungated_candidates": bundle["ungated_stats"]["candidates"],
            "ungated_library": len(bundle["ungated"]),
            "ungated_ops": sum(len(i.ops) for i in bundle["ungated"]),
            "experience_memory": base_memory,
            "refinement_experience_memory": refined_memory,
            "practice_ms": bundle["practice_ms"], "discovery_ms": bundle["discovery_ms"],
            "option_ms": bundle["option_ms"], "refine_ms": refine_ms,
            "u1_ms": bundle["u1_ms"], "ungated_ms": bundle["ungated_ms"]})
        for option in given_options:
            supplied_total["skills"] += 1
            supplied_total["ops"] += len(option.ops)
            supplied_total["initiation_literals"] += len(option.initiation)
            supplied_total["effect_literals"] += len(option.effect)
        held = {"composition": composition_tasks(split, index, tasks),
                "discrimination": discrimination_tasks(split, index, tasks)}
        for seed in seeds:
            for name in CONDITION_AGENTS:
                if name == "given":
                    chosen_agent = GivenAgent(env, given_options, budget)
                    choices = given_options
                    practice = discovery = refinement = 0
                    memory, privileged = 0, True
                else:
                    source = refined_agent if name == "refined" else agent
                    chosen_agent = copy.deepcopy(source)
                    chosen_agent.rng = random.Random(seed)
                    chosen_agent.limit, chosen_agent.reuse = budget, True
                    chosen_agent.reset_plan()
                    chosen_agent.nodes = chosen_agent.plan_length = 0
                    if name in ("options", "refined", "scratch"):
                        chosen_agent.mode, chosen_agent.fragments = "options", ()
                        chosen_agent.options = {"options": raw_options,
                                                "refined": refined_options,
                                                "scratch": ()}[name]
                    else:
                        chosen_agent.mode, chosen_agent.options = "fragments", ()
                        if name == "random":
                            chosen_agent.fragments = tuple(random_fragments(
                                raw_options,
                                derive_seed("skill-options-random", split, index, seed)))
                        else:
                            chosen_agent.fragments = tuple(
                                bundle["u1" if name == "u1" else "ungated"])
                    choices = chosen_agent.options or chosen_agent.fragments
                    practice = experience
                    discovery = bundle["discovery_experiences"]
                    refinement = rstats["experiences"] if name == "refined" else 0
                    memory = refined_memory if name == "refined" else base_memory
                    privileged = False
                skills = len(choices)
                ops = sum(len(item.ops) for item in choices)
                literals = sum(len(getattr(item, "initiation", ())) for item in choices)
                for family, held_tasks in held.items():
                    metrics = _metrics(env, chosen_agent, held_tasks)
                    condition_rows.append(_row(
                        index, seed, name, {"family": family, **metrics},
                        (practice, discovery, refinement), memory, skills, ops, literals,
                        privileged))
        changed_env = changed_world(split, index)
        changed_held = changed_tasks(split, index, tasks)
        reverify_agent = copy.deepcopy(refined_agent)
        reverify_agent.limit, reverify_agent.reuse = budget, True
        reverify_agent.reset_plan()
        started = time.process_time_ns()
        updated_options, inv_stats = reverify_options(
            changed_env, reverify_agent, refined_options)
        reverify_agent.prepare()
        change_ms = (time.process_time_ns() - started) / 1e6
        change_pairs = inv_stats.pop("pairs") | inv_stats.pop("observed")
        change_memory = len(supplied | refinement_pairs | change_pairs)
        changed_true = true_changed_options(split, index)
        def _signature(items):
            return sorted((o.ops, tuple(sorted(o.initiation)), tuple(sorted(o.effect)))
                          for o in items)
        true_diag = _EnvModel(changed_env)
        true_model_solved = sum(
            plan_with_options(true_diag, task.start, task.goal, updated_options, budget)[0]
            is not None for task in changed_held) / len(changed_held)
        model_start_errors = sum(
            1 for task in changed_held for op in range(OPS)
            if reverify_agent.predict(task.start, op) != changed_env.apply(task.start, op))
        invalidation_discovery.append({
            "world": index, "tasks": len(changed_held),
            "skills_before": len(refined_options), "skills_after": len(updated_options),
            "invalidations": inv_stats["invalidations"],
            "relearned": inv_stats["relearned"],
            "change_experiences": inv_stats["experiences"],
            "change_updates": inv_stats["updates"],
            "change_tests": inv_stats["tests"],
            "change_dropped_literals": inv_stats["dropped_literals"],
            "change_removed_literals": inv_stats["removed_literals"],
            "change_added_literals": inv_stats["added_literals"],
            "relearned_matches_true": _signature(updated_options) == _signature(changed_true),
            "true_model_solved": true_model_solved,
            "model_start_prediction_errors": model_start_errors,
            "test_state_reset": True,
            "replays": 0, "change_ms": change_ms, "experience_memory": change_memory,
            "skills": _dump_options(updated_options)})
        for seed in seeds:
            for name in INVALIDATION_AGENTS:
                if name == "given":
                    chosen_agent = GivenAgent(changed_env, changed_true, budget)
                    choices = changed_true
                    practice = discovery = refinement = 0
                    memory, privileged = 0, True
                else:
                    source = {"reverify": reverify_agent, "stale": refined_agent}.get(
                        name, agent)
                    chosen_agent = copy.deepcopy(source)
                    chosen_agent.rng = random.Random(seed)
                    chosen_agent.limit, chosen_agent.reuse = budget, True
                    chosen_agent.reset_plan()
                    chosen_agent.nodes = chosen_agent.plan_length = 0
                    if name in ("stale", "reverify", "scratch"):
                        chosen_agent.mode, chosen_agent.fragments = "options", ()
                        chosen_agent.options = {"stale": refined_options,
                                                "reverify": updated_options,
                                                "scratch": ()}[name]
                    else:
                        chosen_agent.mode, chosen_agent.options = "fragments", ()
                        chosen_agent.fragments = tuple(bundle["ungated"])
                    choices = chosen_agent.options or chosen_agent.fragments
                    practice, discovery = experience, bundle["discovery_experiences"]
                    refinement = rstats["experiences"] if name in ("stale", "reverify") else 0
                    memory = (change_memory if name == "reverify" else
                              refined_memory if name == "stale" else base_memory)
                    privileged = False
                skills = len(choices)
                ops = sum(len(item.ops) for item in choices)
                literals = sum(len(getattr(item, "initiation", ())) for item in choices)
                change_steps = inv_stats["experiences"] if name == "reverify" else 0
                metrics = _metrics(changed_env, chosen_agent, changed_held)
                invalidation_rows.append(_row(
                    index, seed, name, metrics, (practice, discovery, refinement),
                    memory, skills, ops, literals, privileged, change=change_steps,
                    extra={"change_experiences": change_steps,
                           "invalidations": (inv_stats["invalidations"]
                                             if name == "reverify" else 0),
                           "relearned": inv_stats["relearned"]
                           if name == "reverify" else 0}))
    condition_summary = _aggregate(condition_discovery, sum_fields=(
        "practice_steps", "discovery_experiences", "refinement_experiences",
        "refinement_tests", "refinement_dropped_literals", "refinement_removed_literals",
        "refinement_added_literals", "refinement_kept_literals",
        "replays", "updates", "option_library", "option_ops", "option_initiation_literals",
        "refined_library", "refined_ops", "refined_initiation_literals",
        "refined_effect_literals", "u1_library", "u1_ops", "ungated_library",
        "ungated_ops"), mean_fields=(
        "experiences_to_library", "nodes", "experience_memory",
        "refinement_experience_memory", "practice_ms", "discovery_ms", "option_ms",
        "refine_ms", "u1_ms", "ungated_ms"), weighted_fields=("solved",))
    invalidation_summary = _aggregate(invalidation_discovery, sum_fields=(
        "skills_before", "skills_after", "invalidations", "relearned", "change_experiences",
        "change_updates", "change_tests", "change_dropped_literals",
        "change_removed_literals", "change_added_literals", "model_start_prediction_errors",
        "replays"), mean_fields=("change_ms", "experience_memory", "true_model_solved"))
    manifest = {"commit": commit, "dirty": dirty, "image": image,
                "python": platform.python_version()}
    return {"experiment": "skill-discovery2", "split": split, "worlds": worlds,
            "tasks": tasks, "seeds": list(seeds), "budget": budget, "experience": experience,
            "train_tasks": train_tasks, "min_support": min_support, "manifest": manifest,
            "supplied": {"agent": "given", "privileged": True, "worlds": worlds,
                         **supplied_total,
                         "note": "true rules and two true options supplied; 0 learned experiences"},
            "condition_discovery": condition_discovery,
            "condition_discovery_summary": condition_summary,
            "condition_results": condition_rows,
            "condition_summary": _summarize_rows(condition_rows, ("agent", "family")),
            "invalidation_discovery": invalidation_discovery,
            "invalidation_discovery_summary": invalidation_summary,
            "invalidation_results": invalidation_rows,
            "invalidation_summary": _summarize_rows(invalidation_rows, ("agent",)),
            "refined_matches_true_worlds": sum(d["refined_matches_true"]
                                                for d in condition_discovery),
            "relearned_matches_true_worlds": sum(d["relearned_matches_true"]
                                                  for d in invalidation_discovery)}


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
    parser.add_argument("--experiment", choices=("discovery", "discovery2"),
                        default="discovery")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    runner = evaluate if args.experiment == "discovery" else evaluate2
    try:
        report = runner(args.split, int(args.worlds), int(args.tasks), _ints(args.seeds),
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
