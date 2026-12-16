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

from lab import e5a_voi, skill_causal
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


def plan_with_options(model, start, goal, options=(), limit: int = BUDGET,
                      blind: bool = False, ops: int | None = None):
    """BFS where a primitive operation or an applicable option is one transition and node."""
    if start == goal:
        return [], 0
    op_count = model.ops if ops is None else ops
    paths, queue, nodes = {start: []}, deque([start]), 0
    while queue and nodes < limit:
        node = queue.popleft()
        nodes += 1
        for op in range(op_count):
            result = model.predict(node, op)
            if result is None or result in paths:
                continue
            paths[result] = paths[node] + [op]
            if result == goal:
                return paths[result], nodes
            queue.append(result)
        for option in options:
            if blind:
                result = list(node)
                for bit, value in option.effect:
                    result[bit] = value
                result = tuple(result)
                if result == node:
                    continue
            else:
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
        self.nodes, self.plan_length, self.blind = 0, 0, False

    def plan(self, item, goal):
        if self.mode == "fragments":
            path, self.nodes = plan_with_fragments(self, item, goal, self.fragments, self.limit)
        else:
            path, self.nodes = plan_with_options(self, item, goal, self.options, self.limit,
                                                 blind=self.blind)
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
    per_task = ("solved", "nodes", "experienced_steps", "test_observations", "cpu_ms",
                "retention_solved")
    per_row = ("practice_steps", "discovery_experiences", "refinement_experiences",
               "change_experiences", "replays", "updates", "experience_memory",
               "memory_skills", "memory_ops", "memory_literals", "invalidations", "relearned",
               "kept")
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


def _metrics(env, agent, tasks, limit=None):
    started = time.process_time_ns()
    played = [_play(env, agent, task, 2 * task.depth if limit is None else limit, False)
              for task in tasks]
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


SK3_AGENTS = ("scratch", "options", "fixed", "voi", "ungated", "random", "u1", "blind",
              "given")
SK3_INVALIDATION_AGENTS = ("scratch", "stale", "ungated", "selective", "reset_all", "given")
SK3_FAMILIES = ("composition", "discrimination", "hazard")
PLAN_LIMIT = 8192
HAZARD_BUDGET = SKILL_LENGTH - 1
HAZARD_PLAN_BUDGET = 64
SK3_HYPOTHESES = (
    skill_causal.Hypothesis("necessary", ("y",), (("x", "y", 0.0),)),
    skill_causal.Hypothesis("accidental", ("y",), (("x", "y", 1.0),)),
)


def sk3_world(split: str, index: int) -> World:
    """SK1 chain world; unused C ops enable reachable context toggles only when enabled."""
    _check(split, index)
    r = roles(split, index)
    rules = list(option_world(split, index).rules)
    enable = r.chains[2][2]
    rules[r.ops[8]] = Rule(r.chains[0][-1], 1, enable)
    rules[r.ops[9]] = Rule(enable, 1, r.trigger)
    rules[r.ops[10]] = Rule(enable, 1, r.spare[0])
    return World(tuple(rules))


def sk3_start_state(split: str, index: int) -> tuple[int, ...]:
    r = roles(split, index)
    item = [0] * BITS
    item[r.trigger], item[r.chains[2][2]] = 1, 1
    for bit in r.chains[0]:
        item[bit] = 1
    return tuple(item)


def sk3_training_tasks(split: str, index: int, count: int = TRAIN_TASKS) -> list[Task]:
    """SK1 training tasks with C distractor bits varied so they enter no initiation set."""
    r = roles(split, index)
    found = []
    for k, task in enumerate(training_tasks(split, index, count)):
        start, goal = list(task.start), list(task.goal)
        for j, bit in enumerate(r.chains[2]):
            start[bit] = goal[bit] = (k // 2 + j) % 2
        found.append(Task(tuple(start), tuple(goal), task.depth))
    return found


def sk3_changed_world(split: str, index: int) -> World:
    env, r = sk3_world(split, index), roles(split, index)
    rules, old = list(env.rules), env.rules[r.ops[7]]
    rules[r.ops[7]] = Rule(old.condition, old.value, r.spare[2])
    return World(tuple(rules))


def sk3_changed_training_tasks(split: str, index: int, count: int = TRAIN_TASKS) -> list[Task]:
    r = roles(split, index)
    b = r.chains[1]
    found = []
    for k, task in enumerate(sk3_training_tasks(split, index, count)):
        start, goal = list(task.start), list(task.goal)
        if k % 2:
            start[r.spare[2]] = 0
            for bit in b[:3]:
                goal[bit] = 1
            goal[b[3]], goal[r.spare[2]] = start[b[3]], 1
        found.append(Task(tuple(start), tuple(goal), task.depth))
    return found


def hazard_tasks(split: str, index: int, count: int = TEST_TASKS) -> list[Task]:
    """Tasks starting with a necessary initiation literal violated (already-set skill bit)."""
    _check(split, index)
    r = roles(split, index)
    a, b = r.chains[0], r.chains[1]
    found = []
    for k in range(count):
        start = [0] * BITS
        start[r.trigger] = 1
        if k % 2 == 0:
            start[a[0]], start[a[1]] = 1, 1
            goal = list(start)
            for bit in a:
                goal[bit] = 1
        else:
            for bit in a:
                start[bit] = 1
            start[b[0]], start[b[1]] = 1, 1
            goal = list(start)
            for bit in b:
                goal[bit] = 1
        found.append(Task(tuple(start), tuple(goal), SKILL_LENGTH - 2))
    return found


def _option_signature(items):
    return sorted((o.ops, tuple(sorted(o.initiation)), tuple(sorted(o.effect))) for o in items)


def _paths_to(model, start, targets, limit=PLAN_LIMIT, cache=None, ops=None):
    """One bounded BFS from start; shortest path to every reachable literal pattern."""
    op_count = getattr(model, "ops", OPS) if ops is None else ops
    remaining = dict(targets)
    found, paths, queue, nodes = {}, {start: []}, deque([start]), 0

    def predict(node, op):
        if cache is None:
            return model.predict(node, op)
        key = (node, op)
        if key not in cache:
            cache[key] = model.predict(node, op)
        return cache[key]

    def check(node):
        for key in list(remaining):
            if all(node[bit] == value for bit, value in remaining[key]):
                found[key] = paths[node]
                del remaining[key]

    check(start)
    while queue and nodes < limit and remaining:
        node = queue.popleft()
        nodes += 1
        for op in range(op_count):
            result = predict(node, op)
            if result is None or result in paths:
                continue
            paths[result] = paths[node] + [op]
            check(result)
            if not remaining:
                break
            queue.append(result)
    return found


def _reachable_refine(env, agent, options, start, seed=0, use_voi=True, full_cost=False,
                      ops=None):
    """Real-action counterexample tests: navigate to a state, execute the option, observe all."""
    rng = random.Random(seed)
    current, dropped, blocked, tested = start, set(), set(), set()
    keys = [(i, bit) for i, opt in enumerate(options) for bit, _ in opt.initiation]
    beliefs = {key: 0.5 for key in keys}
    cache = {}
    stats = {"tests": 0, "dropped_literals": 0, "kept_literals": 0,
             "travel_steps": 0, "test_steps": 0, "experiences": 0, "updates": 0,
             "skipped_unreachable": 0, "untested_literals": 0, "pairs": set()}

    while True:
        targets = {}
        for i, bit in keys:
            if (i, bit) in tested or (i, bit) in blocked:
                continue
            value = dict(options[i].initiation)[bit]
            targets[(i, bit)] = tuple(
                (b, v) for b, v in options[i].initiation if b != bit) + ((bit, 1 - value),)
        paths = _paths_to(agent, current, targets, PLAN_LIMIT, cache=cache, ops=ops)
        choices, paths_by_key = [], {}
        for key in targets:
            index, _ = key
            if key not in paths:
                blocked.add(key)
                stats["skipped_unreachable"] += 1
                continue
            cost = len(paths[key]) + (len(options[index].ops) if full_cost else 0)
            paths_by_key[key] = paths[key]
            if use_voi:
                choices.append(e5a_voi.InfoChoice(
                    key, e5a_voi.accuracy_gain(beliefs[key], 0, 1.0), float(cost)))
            else:
                choices.append(e5a_voi.InfoChoice(key, 0.0, 0.0))
                break
        if not choices:
            break
        if use_voi:
            key, _ = e5a_voi.choose_voi(choices, rng=rng)
            if key is None:
                break
        else:
            key = choices[0].action
        path = paths_by_key[key]
        index, bit = key
        for op in path:
            result = env.apply(current, op)
            agent.observe(current, op, result)
            stats["pairs"].add((current, op))
            current = result
        stats["travel_steps"] += len(path)
        option = options[index]
        expected = list(current)
        for b, v in option.effect:
            expected[b] = v
        for op in option.ops:
            result = env.apply(current, op)
            agent.observe(current, op, result)
            stats["pairs"].add((current, op))
            current = result
        stats["test_steps"] += len(option.ops)
        stats["tests"] += 1
        failure = 0 if current == tuple(expected) else 1
        likes = [skill_causal._likelihood(hyp, ("y", 1), (failure, 1), "pair", 0.0)
                 for hyp in SK3_HYPOTHESES]
        total = sum(likes)
        if total:
            beliefs[key] = likes[0] / total
        tested.add(key)
        if beliefs[key] < 0.5:
            dropped.add(key)
            stats["dropped_literals"] += 1
        else:
            stats["kept_literals"] += 1
    stats["experiences"] = stats["travel_steps"] + stats["test_steps"]
    stats["updates"] = stats["experiences"]
    stats["untested_literals"] = len([k for k in keys if k not in tested and k not in blocked])
    refined = tuple(
        Option(o.ops, tuple(p for p in o.initiation if (i, p[0]) not in dropped),
               o.effect, o.support)
        for i, o in enumerate(options))
    return refined, stats, current


def _verify_reachable(env, agent, options, start, limit=PLAN_LIMIT, ops=None):
    """Execute each option once from its real reached initiation state in the changed world."""
    current = start
    updated = []
    stats = {"tests": 0, "invalidations": 0, "relearned": 0, "travel_steps": 0,
             "test_steps": 0, "experiences": 0, "updates": 0, "pairs": set(),
             "skipped_unreachable": 0}
    for option in options:
        if option.matches(current):
            path = []
        else:
            target = list(current)
            for bit, value in option.initiation:
                target[bit] = value
            path, _ = plan_with_options(agent, current, tuple(target), (), limit,
                                        ops=ops)
        if path is None:
            stats["skipped_unreachable"] += 1
            updated.append(option)
            continue
        for op in path:
            result = env.apply(current, op)
            agent.observe(current, op, result)
            stats["pairs"].add((current, op))
            current = result
        stats["travel_steps"] += len(path)
        if not option.matches(current):
            stats["skipped_unreachable"] += 1
            updated.append(option)
            continue
        before = current
        expected = list(before)
        for bit, value in option.effect:
            expected[bit] = value
        for op in option.ops:
            result = env.apply(current, op)
            agent.observe(current, op, result)
            stats["pairs"].add((current, op))
            current = result
        stats["test_steps"] += len(option.ops)
        stats["tests"] += 1
        if current == tuple(expected):
            updated.append(option)
            continue
        changed = [bit for bit in range(len(before)) if current[bit] != before[bit]]
        if not changed:
            updated.append(option)
            continue
        old_bits = {bit for bit, _ in option.initiation}
        added = [(bit, before[bit]) for bit in changed if bit not in old_bits]
        updated.append(Option(option.ops, tuple(sorted(option.initiation + tuple(added))),
                              tuple((bit, current[bit]) for bit in changed), option.support))
        stats["invalidations"] += 1
        stats["relearned"] += 1
    stats["experiences"] = stats["travel_steps"] + stats["test_steps"]
    stats["updates"] = stats["experiences"]
    return tuple(updated), stats, current


def selective_update(env, agent, options, start, *, limit=PLAN_LIMIT, ops=None):
    """Shared selective-invalidation API for I1/i1d: verify each stored skill by real actions.

    ``env`` is a deterministic world with ``apply(item, op)``; ``agent`` is any
    observation-only model exposing ``predict(item, op)`` and
    ``observe(item, op, result)`` (for I1 pass ``resident.transition`` and
    ``ops=lab.skill.OPS`` when the model has no ``ops`` attribute).  ``options``
    is a sequence of Option-like objects (``ops``, ``initiation``, ``effect``,
    ``support``).  Each option is reached from ``start`` by planning with
    ``agent.predict`` (``limit`` nodes) and executed contiguously in ``env``;
    every action is observed into ``agent``.  Unchanged effects keep the skill;
    an observed effect mismatch invalidates and relearns only that skill's
    effect/initiation literals from the observed before/after state.  No reset,
    no copied world copy, no oracle.  Returns ``(updated_options, stats, current)``
    where ``stats`` counts tests, invalidations, relearned, travel/test steps,
    experiences/updates (full real-action cost), observed pairs and unavailable
    (unreachable) skips.
    """
    return _verify_reachable(env, agent, options, start, limit=limit, ops=ops)


def reachable_refinement(env, agent, options, start, *, seed=0, use_voi=True,
                         full_cost=True, ops=None):
    """Shared public wrapper for real-action VOI counterexample refinement (I1/i1d)."""
    return _reachable_refine(env, agent, options, start, seed=seed, use_voi=use_voi,
                             full_cost=full_cost, ops=ops)


def _sk3_world(payload):
    split, index, tasks, seeds, budget, experience, train_tasks, min_support = payload
    env, r = sk3_world(split, index), roles(split, index)
    start = sk3_start_state(split, index)
    started = time.process_time_ns()
    agent = OptionAgent(OPS, seed=0, mode="options", limit=DISCOVERY_LIMIT)
    supplied = set()
    for item, op in practice_pairs(split, index, experience):
        result = env.apply(item, op)
        agent.observe(item, op, result)
        supplied.add((item, op))
    agent.prepare()
    practice_ms = (time.process_time_ns() - started) / 1e6

    started = time.process_time_ns()
    training = sk3_training_tasks(split, index, train_tasks)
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
    true_opts = true_options(split, index)
    given_counts = {"skills": 0, "ops": 0, "initiation_literals": 0, "effect_literals": 0}
    for option in true_opts:
        given_counts["skills"] += 1
        given_counts["ops"] += len(option.ops)
        given_counts["initiation_literals"] += len(option.initiation)
        given_counts["effect_literals"] += len(option.effect)

    started = time.process_time_ns()
    voi_agent = copy.deepcopy(agent)
    refined_voi, voi_stats, _ = _reachable_refine(
        env, voi_agent, raw_options, start,
        seed=derive_seed("skill-options-voi", split, index), use_voi=True)
    voi_ms = (time.process_time_ns() - started) / 1e6
    started = time.process_time_ns()
    fixed_agent = copy.deepcopy(agent)
    refined_fixed, fixed_stats, _ = _reachable_refine(
        env, fixed_agent, raw_options, start, use_voi=False)
    fixed_ms = (time.process_time_ns() - started) / 1e6
    voi_pairs = voi_stats.pop("pairs")
    fixed_pairs = fixed_stats.pop("pairs")
    base_memory = len(supplied)
    voi_memory = len(supplied | voi_pairs)
    fixed_memory = len(supplied | fixed_pairs)

    condition_discovery = {
        "world": index, "tasks": len(training),
        "solved": sum(cell["solved"] for cell in cells) / len(cells),
        "practice_steps": experience, "discovery_experiences": discovery_experiences,
        "experiences_to_library": experience + discovery_experiences,
        "replays": 0, "updates": experience + discovery_experiences,
        "nodes": sum(cell["nodes"] for cell in cells) / len(cells),
        "option_library": len(raw_options), "option_ops": stats["memory_ops"],
        "option_candidates": stats["candidates"],
        "option_initiation_literals": sum(len(i.initiation) for i in raw_options),
        "option_effect_literals": sum(len(i.effect) for i in raw_options),
        "options": _dump_options(raw_options),
        "voi_library": len(refined_voi), "voi_initiation_literals":
            sum(len(i.initiation) for i in refined_voi),
        "voi_effect_literals": sum(len(i.effect) for i in refined_voi),
        "voi_options": _dump_options(refined_voi),
        "voi_fixed_library": len(refined_fixed),
        "fixed_initiation_literals": sum(len(i.initiation) for i in refined_fixed),
        "fixed_effect_literals": sum(len(i.effect) for i in refined_fixed),
        "voi_matches_true": _option_signature(refined_voi) == _option_signature(true_opts),
        "fixed_matches_true": _option_signature(refined_fixed) == _option_signature(true_opts),
        "voi_tests": voi_stats["tests"], "voi_dropped_literals": voi_stats["dropped_literals"],
        "voi_kept_literals": voi_stats["kept_literals"],
        "voi_travel_steps": voi_stats["travel_steps"], "voi_test_steps": voi_stats["test_steps"],
        "voi_experiences": voi_stats["experiences"], "voi_updates": voi_stats["updates"],
        "voi_skipped_unreachable": voi_stats["skipped_unreachable"],
        "voi_untested_literals": voi_stats["untested_literals"],
        "voi_experience_memory": voi_memory, "test_state_reset": False,
        "fixed_tests": fixed_stats["tests"], "fixed_dropped_literals":
            fixed_stats["dropped_literals"], "fixed_kept_literals": fixed_stats["kept_literals"],
        "fixed_travel_steps": fixed_stats["travel_steps"], "fixed_test_steps":
            fixed_stats["test_steps"], "fixed_experiences": fixed_stats["experiences"],
        "fixed_updates": fixed_stats["updates"], "fixed_skipped_unreachable":
            fixed_stats["skipped_unreachable"], "fixed_experience_memory": fixed_memory,
        "fixed_untested_literals": fixed_stats["untested_literals"],
        "u1_library": len(u1), "u1_ops": sum(len(i.ops) for i in u1),
        "ungated_library": len(ungated), "ungated_ops": sum(len(i.ops) for i in ungated),
        "experience_memory": base_memory,
        "practice_ms": practice_ms, "discovery_ms": discovery_ms, "option_ms": option_ms,
        "u1_ms": u1_ms, "ungated_ms": ungated_ms, "voi_ms": voi_ms, "fixed_ms": fixed_ms}
    condition_rows = []
    held = {"composition": composition_tasks(split, index, tasks),
            "discrimination": discrimination_tasks(split, index, tasks),
            "hazard": hazard_tasks(split, index, tasks)}
    for seed in seeds:
        for name in SK3_AGENTS:
            if name == "given":
                chosen = GivenAgent(env, true_opts, budget)
                choices = true_opts
                practice = discovery = refinement = 0
                memory, privileged, blind = 0, True, False
            else:
                if name == "fixed":
                    source, choices, refinement = fixed_agent, refined_fixed, fixed_stats["experiences"]
                    memory = fixed_memory
                elif name in ("voi", "blind"):
                    source, choices, refinement = voi_agent, refined_voi, voi_stats["experiences"]
                    memory = voi_memory
                else:
                    source = agent
                    choices = raw_options if name == "options" else ()
                    refinement, memory = 0, base_memory
                chosen = copy.deepcopy(source)
                chosen.rng, chosen.limit, chosen.reuse = random.Random(seed), budget, True
                chosen.reset_plan()
                chosen.nodes = chosen.plan_length = 0
                if name in ("ungated", "u1", "random"):
                    chosen.mode, chosen.options = "fragments", ()
                    chosen.fragments = tuple({
                        "ungated": ungated, "u1": u1,
                        "random": random_fragments(raw_options,
                                                   derive_seed("skill-options-random",
                                                               split, index, seed))}[name])
                    choices = chosen.fragments
                else:
                    chosen.mode, chosen.fragments = "options", ()
                    chosen.options = choices
                    chosen.blind = name == "blind"
                practice, discovery, privileged, blind = experience, discovery_experiences, False, name == "blind"
            skills = len(choices)
            ops = sum(len(item.ops) for item in choices)
            literals = sum(len(getattr(item, "initiation", ())) for item in choices)
            for family in SK3_FAMILIES:
                hazard = family == "hazard"
                old_limit = chosen.limit
                chosen.limit = HAZARD_PLAN_BUDGET if hazard else budget
                metrics = _metrics(env, chosen, held[family],
                                   HAZARD_BUDGET if hazard else None)
                chosen.limit = old_limit
                condition_rows.append(_row(
                    index, seed, name, {"family": family, **metrics},
                    (practice, discovery, refinement), memory, skills, ops, literals,
                    privileged, extra={"blind": blind}))

    changed_env = sk3_changed_world(split, index)
    changed_held = changed_tasks(split, index, tasks)
    retention_held = [task for k, task in enumerate(discrimination_tasks(split, index, tasks))
                      if k % 2 == 0]
    changed_true = true_changed_options(split, index)
    started = time.process_time_ns()
    selective_agent = copy.deepcopy(voi_agent)
    selective_options, sel_stats, _ = _verify_reachable(
        changed_env, selective_agent, refined_voi, start)
    selective_ms = (time.process_time_ns() - started) / 1e6
    sel_pairs = sel_stats.pop("pairs")
    selective_memory = len(supplied | voi_pairs | sel_pairs)

    started = time.process_time_ns()
    reset_detect = copy.deepcopy(voi_agent)
    _, detect_stats, reset_current = _verify_reachable(
        changed_env, reset_detect, refined_voi, start)
    detect_stats.pop("pairs")
    reset_agent = OptionAgent(OPS, seed=0, mode="options", limit=DISCOVERY_LIMIT)
    reset_observed = set()
    for item, op in practice_pairs(split, index, experience):
        result = changed_env.apply(item, op)
        reset_agent.observe(item, op, result)
        reset_observed.add((item, op))
    reset_agent.prepare()
    changed_training = sk3_changed_training_tasks(split, index, train_tasks)
    reset_cells = [_play(changed_env, reset_agent, task, 2 * task.depth, True)
                   for task in changed_training]
    for cell in reset_cells:
        reset_observed.update(cell["observed_pairs"])
    retrain_experiences = sum(cell["experienced_steps"] for cell in reset_cells)
    reset_trajectories = [(cell["states"][0], cell["ops"], cell["states"][-1])
                          for cell in reset_cells
                          if cell["solved"] and len(cell["ops"]) >= MIN_LENGTH]
    reset_agent.prepare()
    reset_raw, _ = learn_options(reset_trajectories, min_support)
    reset_start = reset_cells[-1]["states"][-1] if reset_cells else reset_current
    reset_options, reset_ref_stats, _ = _reachable_refine(
        changed_env, reset_agent, reset_raw, reset_start,
        seed=derive_seed("skill-options-reset", split, index), use_voi=True)
    reset_ref_pairs = reset_ref_stats.pop("pairs")
    reset_pairs = reset_observed | reset_ref_pairs
    reset_memory = len(reset_pairs)
    reset_ms = (time.process_time_ns() - started) / 1e6
    reset_experiences = (detect_stats["experiences"] + experience + retrain_experiences
                         + reset_ref_stats["experiences"])
    reset_stats = {
        "invalidations": len(refined_voi), "relearned": len(reset_options),
        "kept": 0, "experiences": reset_experiences, "updates": reset_experiences,
        "travel_steps": detect_stats["travel_steps"] + reset_ref_stats["travel_steps"],
        "test_steps": detect_stats["test_steps"] + reset_ref_stats["test_steps"],
        "practice_experiences": experience,
        "retraining_experiences": retrain_experiences,
        "refinement_tests": reset_ref_stats["tests"],
        "experience_memory": reset_memory}
    invalidation_discovery = {
        "world": index, "tasks": len(changed_held),
        "skills_before": len(refined_voi),
        "selective_skills_after": len(selective_options),
        "selective_invalidations": sel_stats["invalidations"],
        "selective_relearned": sel_stats["relearned"],
        "selective_kept": len(refined_voi) - sel_stats["invalidations"],
        "selective_experiences": sel_stats["experiences"],
        "selective_updates": sel_stats["updates"],
        "selective_travel_steps": sel_stats["travel_steps"],
        "selective_test_steps": sel_stats["test_steps"],
        "selective_tests": sel_stats["tests"],
        "selective_experience_memory": selective_memory,
        "selective_matches_true": _option_signature(selective_options)
                                  == _option_signature(changed_true),
        "selective_options": _dump_options(selective_options),
        "reset_invalidations": reset_stats["invalidations"],
        "reset_relearned": reset_stats["relearned"],
        "reset_experiences": reset_stats["experiences"],
        "reset_updates": reset_stats["updates"],
        "reset_practice_experiences": experience,
        "reset_retraining_experiences": retrain_experiences,
        "reset_travel_steps": reset_stats["travel_steps"],
        "reset_test_steps": reset_stats["test_steps"],
        "reset_tests": reset_ref_stats["tests"],
        "reset_experience_memory": reset_memory,
        "reset_skills_after": len(reset_options),
        "reset_options": _dump_options(reset_options),
        "test_state_reset": False, "replays": 0,
        "selective_ms": selective_ms, "reset_ms": reset_ms}
    invalidation_rows = []
    for seed in seeds:
        for name in SK3_INVALIDATION_AGENTS:
            if name == "given":
                chosen = GivenAgent(changed_env, changed_true, budget)
                choices = changed_true
                practice = discovery = refinement = 0
                memory, privileged, invalidations, relearned, kept, change = 0, True, 0, 0, 0, 0
            elif name == "selective":
                chosen = copy.deepcopy(selective_agent)
                choices, refinement = selective_options, voi_stats["experiences"]
                change, memory = sel_stats["experiences"], selective_memory
                invalidations, relearned = sel_stats["invalidations"], sel_stats["relearned"]
                kept = len(refined_voi) - invalidations
                practice, discovery, privileged = experience, discovery_experiences, False
            elif name == "reset_all":
                chosen = copy.deepcopy(reset_agent)
                choices, refinement = reset_options, voi_stats["experiences"]
                change, memory = reset_stats["experiences"], reset_memory
                invalidations, relearned = reset_stats["invalidations"], reset_stats["relearned"]
                kept = 0
                practice, discovery, privileged = experience, discovery_experiences, False
            elif name == "stale":
                chosen = copy.deepcopy(voi_agent)
                choices, refinement = refined_voi, voi_stats["experiences"]
                change, memory = 0, voi_memory
                invalidations = relearned = 0
                kept = len(refined_voi)
                practice, discovery, privileged = experience, discovery_experiences, False
            else:
                chosen = copy.deepcopy(agent)
                choices = ungated if name == "ungated" else ()
                refinement = change = 0
                memory = base_memory
                invalidations = relearned = kept = 0
                practice, discovery, privileged = experience, discovery_experiences, False
            if name != "given":
                chosen.rng, chosen.limit, chosen.reuse = random.Random(seed), budget, True
                chosen.reset_plan()
                chosen.nodes = chosen.plan_length = 0
                if name == "ungated":
                    chosen.mode, chosen.options = "fragments", ()
                    chosen.fragments = tuple(choices)
                    choices = chosen.fragments
                else:
                    chosen.mode, chosen.fragments, chosen.options = "options", (), choices
            skills = len(choices)
            ops = sum(len(item.ops) for item in choices)
            literals = sum(len(getattr(item, "initiation", ())) for item in choices)
            metrics = _metrics(changed_env, chosen, changed_held)
            chosen.reset_plan()
            retention = _metrics(changed_env, chosen, retention_held)
            invalidation_rows.append(_row(
                index, seed, name, {"family": "changed", **metrics},
                (practice, discovery, refinement), memory, skills, ops, literals,
                privileged, change=change,
                extra={"retention_tasks": len(retention_held),
                       "retention_solved": retention["solved"],
                       "retention_nodes": retention["nodes"],
                       "invalidations": invalidations, "relearned": relearned,
                       "kept": kept}))
    return {"index": index, "condition_discovery": condition_discovery,
            "condition_rows": condition_rows, "invalidation_discovery": invalidation_discovery,
            "invalidation_rows": invalidation_rows, "given_counts": given_counts}


def evaluate3(split="val", worlds=10, tasks=TEST_TASKS, seeds=SEEDS, budget=BUDGET,
              experience=EXPERIENCE, train_tasks=TRAIN_TASKS, min_support=MIN_SUPPORT,
              workers=1, *, commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN) -> dict:
    """Reachable counterexample tests (causal/VOI), harmful misuse and selective invalidation."""
    if split not in SPLITS or split == "test":
        raise ValueError("the test split is refused; this screening runs on val or train")
    if worlds < 1 or tasks < 1 or experience < 1 or budget < 1 or min_support < 1 or workers < 1:
        raise ValueError("worlds, tasks, experience, budget, min_support, workers must be positive")
    if train_tasks not in _PATTERNS or not seeds or tasks > 4:
        raise ValueError("train_tasks must be 2, 3 or 4, tasks 1..4 and seeds non-empty")
    payloads = [(split, i, tasks, tuple(seeds), budget, experience, train_tasks, min_support)
                for i in range(worlds)]
    if workers == 1:
        results = [_sk3_world(payload) for payload in payloads]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers, worlds)) as pool:
            results = list(pool.map(_sk3_world, payloads))
    results.sort(key=lambda item: item["index"])
    condition_discovery = [item["condition_discovery"] for item in results]
    condition_rows = [row for item in results for row in item["condition_rows"]]
    invalidation_discovery = [item["invalidation_discovery"] for item in results]
    invalidation_rows = [row for item in results for row in item["invalidation_rows"]]
    supplied_total = {key: sum(item["given_counts"][key] for item in results)
                      for key in ("skills", "ops", "initiation_literals", "effect_literals")}
    disc_fields = (
        "practice_steps", "discovery_experiences", "replays", "updates", "option_library",
        "option_ops", "option_candidates", "option_initiation_literals",
        "option_effect_literals", "voi_library", "voi_initiation_literals",
        "voi_effect_literals", "voi_tests", "voi_dropped_literals", "voi_kept_literals",
        "voi_travel_steps", "voi_test_steps", "voi_experiences", "voi_updates",
        "voi_skipped_unreachable", "voi_untested_literals", "fixed_tests",
        "fixed_dropped_literals", "fixed_kept_literals", "fixed_travel_steps",
        "fixed_test_steps", "fixed_experiences", "fixed_updates", "fixed_skipped_unreachable",
        "fixed_untested_literals", "u1_library", "u1_ops", "ungated_library", "ungated_ops")
    disc_mean = ("experiences_to_library", "nodes", "experience_memory",
                 "voi_experience_memory", "fixed_experience_memory", "practice_ms",
                 "discovery_ms", "option_ms", "u1_ms", "ungated_ms", "voi_ms", "fixed_ms")
    inv_fields = ("skills_before", "selective_skills_after", "selective_invalidations",
                  "selective_relearned", "selective_kept", "selective_experiences",
                  "selective_updates", "selective_travel_steps", "selective_test_steps",
                  "selective_tests", "reset_invalidations", "reset_relearned",
                  "reset_experiences", "reset_updates", "reset_practice_experiences",
                  "reset_retraining_experiences",
                  "reset_travel_steps", "reset_test_steps", "reset_tests",
                  "reset_skills_after", "replays")
    inv_mean = ("selective_experience_memory", "reset_experience_memory", "selective_ms",
                "reset_ms")
    manifest = {"commit": commit, "dirty": dirty, "image": image,
                "python": platform.python_version()}
    return {
        "experiment": "skill-discovery3", "split": split, "worlds": worlds,
        "tasks": tasks, "seeds": list(seeds), "budget": budget, "experience": experience,
        "train_tasks": train_tasks, "min_support": min_support, "workers": workers,
        "hazard_budget": HAZARD_BUDGET, "manifest": manifest,
        "supplied": {"agent": "given", "privileged": True, "worlds": worlds,
                     **supplied_total,
                     "note": "true rules and two true options supplied; 0 learned experiences"},
        "condition_discovery": condition_discovery,
        "condition_discovery_summary": _aggregate(
            condition_discovery, sum_fields=disc_fields, mean_fields=disc_mean,
            weighted_fields=("solved",)),
        "condition_results": condition_rows,
        "condition_summary": _summarize_rows(condition_rows, ("agent", "family")),
        "condition_seed_summary": _summarize_rows(condition_rows, ("agent", "family", "seed")),
        "invalidation_discovery": invalidation_discovery,
        "invalidation_discovery_summary": _aggregate(
            invalidation_discovery, sum_fields=inv_fields, mean_fields=inv_mean),
        "invalidation_results": invalidation_rows,
        "invalidation_summary": _summarize_rows(invalidation_rows, ("agent",)),
        "invalidation_seed_summary": _summarize_rows(invalidation_rows, ("agent", "seed")),
        "voi_matches_true_worlds": sum(d["voi_matches_true"] for d in condition_discovery),
        "fixed_matches_true_worlds": sum(d["fixed_matches_true"] for d in condition_discovery),
        "selective_matches_true_worlds": sum(d["selective_matches_true"]
                                             for d in invalidation_discovery)}


MULTI_CHANGES = ((7, "spare2"), (10, "spare1"), (7, "spare1"),
                 (9, "spare2"), (7, "spare0"))
MULTI_AGENTS = ("selective", "reset_all", "stale", "given")


def _role_bit(split: str, index: int, name: str) -> int:
    r = roles(split, index)
    return {"b_last": r.chains[1][-1], "spare0": r.spare[0],
            "spare1": r.spare[1], "spare2": r.spare[2]}[name]


def multi_change_world(split: str, index: int, phase: int) -> World:
    """One life with ``phase`` cumulative changes of different rules (0 = SK3 world)."""
    _check(split, index)
    if not isinstance(phase, int) or isinstance(phase, bool) or not 0 <= phase <= len(MULTI_CHANGES):
        raise ValueError(f"phase must be in 0..{len(MULTI_CHANGES)}")
    r = roles(split, index)
    rules = list(sk3_world(split, index).rules)
    for position, name in MULTI_CHANGES[:phase]:
        op = r.ops[position]
        old = rules[op]
        rules[op] = Rule(old.condition, old.value, _role_bit(split, index, name))
    return World(tuple(rules))


def _advance(env, start, ops):
    item = start
    for op in ops:
        item = env.apply(item, op)
    return tuple(item)


def _phase_b_effect(split, index, phase):
    env, r = multi_change_world(split, index, phase), roles(split, index)
    start = [0] * BITS
    a, b, sp = r.chains[0], r.chains[1], r.spare
    for bit in a:
        start[bit] = 1
    target = _role_bit(split, index, "b_last")
    if phase:
        for position, name in MULTI_CHANGES[:phase]:
            if position == 7:
                target = _role_bit(split, index, name)
    start = tuple(start)
    end = _advance(env, start, r.ops[4:8])
    changed = [bit for bit in range(BITS) if end[bit] != start[bit]]
    return env, tuple((bit, end[bit]) for bit in changed), tuple(
        sorted([(r.chains[0][-1], 1)] + [(bit, start[bit]) for bit in changed]))


def multi_change_options(split: str, index: int, phase: int) -> tuple[Option, Option]:
    """True per-phase A and B options for the marked ceiling; never given to residents."""
    r = roles(split, index)
    a = r.chains[0]
    init_a = tuple(sorted(((r.trigger, 1),) + tuple((bit, 0) for bit in a)))
    _, effect_b, init_b = _phase_b_effect(split, index, phase)
    return (Option(tuple(r.ops[0:4]), init_a, tuple((bit, 1) for bit in a)),
            Option(tuple(r.ops[4:8]), init_b, effect_b))


def multi_change_tasks(split: str, index: int, phase: int, count: int = 2):
    """Held-out phase tasks: `count` A-retention and `count` B-change tasks."""
    _check(split, index)
    env, r = multi_change_world(split, index, phase), roles(split, index)
    a, b, sp = r.chains[0], r.chains[1], r.spare
    a_tasks, b_tasks = [], []
    for k in range(count):
        start = [0] * BITS
        start[r.trigger] = 1
        for j, bit in enumerate(sp):
            start[bit] = 0
        for j, bit in enumerate(r.chains[2]):
            start[bit] = (k + j) % 2
        goal = _advance(env, tuple(start), r.ops[0:4])
        a_tasks.append(Task(tuple(start), goal, SKILL_LENGTH))
        start = [0] * BITS
        for bit in a:
            start[bit] = 1
        start[r.trigger] = k % 2
        for bit in b:
            start[bit] = 0
        for bit in sp:
            start[bit] = 0
        goal = _advance(env, tuple(start), r.ops[4:8])
        b_tasks.append(Task(tuple(start), goal, SKILL_LENGTH))
    return tuple(a_tasks), tuple(b_tasks)


def multi_change_training_tasks(split: str, index: int, phase: int,
                                count: int = TRAIN_TASKS):
    _check(split, index)
    env, r = multi_change_world(split, index, phase), roles(split, index)
    a, b, sp = r.chains[0], r.chains[1], r.spare
    found = []
    for k in range(count):
        start = [0] * BITS
        start[r.trigger] = 1
        for j, bit in enumerate(sp[1:]):
            start[bit] = _varying(index, k, j, count)
        for j, bit in enumerate(r.chains[2]):
            start[bit] = (k // 2 + j) % 2
        found.append(Task(tuple(start), _advance(env, tuple(start), r.ops[0:4]),
                          SKILL_LENGTH))
        start = [0] * BITS
        for bit in a:
            start[bit] = 1
        start[r.trigger] = _varying(index, k, 0, count)
        for j, bit in enumerate(r.chains[2]):
            start[bit] = ((k + 1) // 2 + j) % 2
        found.append(Task(tuple(start), _advance(env, tuple(start), r.ops[4:8]),
                          SKILL_LENGTH))
    return found


def _learn_phase(env, split, index, phase, experience, train_tasks, min_support,
                 full_cost=True):
    agent = OptionAgent(OPS, seed=0, mode="options", limit=DISCOVERY_LIMIT)
    observed, practice_steps = set(), 0
    for item, op in practice_pairs(split, index, experience):
        agent.observe(item, op, env.apply(item, op))
        observed.add((item, op))
        practice_steps += 1
    agent.prepare()
    training = multi_change_training_tasks(split, index, phase, train_tasks)
    cells = [_play(env, agent, task, 2 * task.depth, True) for task in training]
    agent.prepare()
    for cell in cells:
        observed.update(cell["observed_pairs"])
    discovery_steps = sum(cell["experienced_steps"] for cell in cells)
    trajectories = [(cell["states"][0], cell["ops"], cell["states"][-1])
                    for cell in cells if cell["solved"] and len(cell["ops"]) >= MIN_LENGTH]
    raw, _ = learn_options(trajectories, min_support)
    refiner = copy.deepcopy(agent)
    current = sk3_start_state(split, index)
    refined, rstats, current = _reachable_refine(
        env, refiner, raw, current,
        seed=derive_seed("skill-options-multi", split, index, phase),
        use_voi=True, full_cost=full_cost)
    pairs = rstats.pop("pairs")
    observed.update(pairs)
    steps = practice_steps + discovery_steps + rstats["experiences"]
    return refiner, refined, current, {
        "experiences": steps, "updates": steps, "observed": observed,
        "practice_steps": practice_steps, "discovery_steps": discovery_steps,
        "refinement_experiences": rstats["experiences"], "refinement_tests": rstats["tests"],
        "refinement_travel": rstats["travel_steps"], "refinement_test": rstats["test_steps"],
        "refinement_skipped": rstats["skipped_unreachable"],
        "raw_literals": sum(len(o.initiation) for o in raw),
        "refined_literals": sum(len(o.initiation) for o in refined),
        "dropped_literals": rstats["dropped_literals"]}


def _multi_metrics(env, agent, a_tasks, b_tasks):
    a = _metrics(env, agent, a_tasks)
    b = _metrics(env, agent, b_tasks)
    tasks = len(a_tasks) + len(b_tasks)
    return {
        "tasks": tasks,
        "changed_solved": b["solved"], "retained_solved": a["solved"],
        "solved": (a["solved"] * len(a_tasks) + b["solved"] * len(b_tasks)) / tasks,
        "nodes": (a["nodes"] * len(a_tasks) + b["nodes"] * len(b_tasks)) / tasks,
        "cpu_ms": (a["cpu_ms"] * len(a_tasks) + b["cpu_ms"] * len(b_tasks)) / tasks,
        "retained_nodes": a["nodes"], "changed_nodes": b["nodes"]}


def evaluate_multi(split="val", worlds=10, tasks=TEST_TASKS, seeds=SEEDS, budget=BUDGET,
                   experience=EXPERIENCE, train_tasks=TRAIN_TASKS, min_support=MIN_SUPPORT,
                   full_cost=True, *, commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN) -> dict:
    """One uninterrupted life with 5 rule changes: selective invalidation vs reset-all."""
    if split not in SPLITS or split == "test":
        raise ValueError("the test split is refused; this screening runs on val or train")
    if worlds < 1 or tasks < 1 or experience < 1 or budget < 1 or min_support < 1:
        raise ValueError("worlds, tasks, experience, budget, min_support must be positive")
    if train_tasks not in _PATTERNS or not seeds or not 1 <= tasks <= 4:
        raise ValueError("train_tasks must be 2, 3 or 4, tasks 1..4 and seeds non-empty")
    rows = []
    for index in range(worlds):
        first = _learn_phase(multi_change_world(split, index, 0), split, index, 0,
                             experience, train_tasks, min_support, full_cost)
        sel_agent, sel_options, sel_current, sel_info = first
        stale_agent, stale_options, stale_info = (
            copy.deepcopy(sel_agent), sel_options, sel_info)
        cumulative = {
            "selective": {"exp": 0, "upd": 0, "inv": 0, "rel": 0,
                          "obs": set(sel_info["observed"])},
            "reset_all": {"exp": 0, "upd": 0, "inv": 0, "rel": 0, "obs": set()},
            "stale": {"exp": 0, "upd": 0, "inv": 0, "rel": 0,
                      "obs": set(stale_info["observed"])},
            "given": {"exp": 0, "upd": 0, "inv": 0, "rel": 0, "obs": set()},
        }
        for phase in range(len(MULTI_CHANGES) + 1):
            env = multi_change_world(split, index, phase)
            a_tasks, b_tasks = multi_change_tasks(split, index, phase, max(1, tasks // 2))
            true_options = multi_change_options(split, index, phase)
            if phase == 0:
                sel_info_p = first[3]
                reset_agent, reset_options, reset_info = (
                    copy.deepcopy(sel_agent), sel_options, first[3])
                reset_info = dict(reset_info)
                reset_info_p = reset_info
                stale_info_p = stale_info
                sel_inv = sel_rel = 0
                reset_inv = reset_rel = 0
            else:
                sel_agent = copy.deepcopy(sel_agent)
                sel_options, sel_stats, sel_current = selective_update(
                    env, sel_agent, sel_options, sk3_start_state(split, index))
                sel_pairs = sel_stats.pop("pairs")
                cumulative["selective"]["obs"] |= sel_pairs
                sel_info_p = {"experiences": sel_stats["experiences"],
                              "updates": sel_stats["updates"]}
                sel_inv, sel_rel = sel_stats["invalidations"], sel_stats["relearned"]
                reset_agent, reset_options, _, reset_info = _learn_phase(
                    env, split, index, phase, experience, train_tasks, min_support,
                    full_cost)
                reset_info_p = reset_info
                reset_inv = len(reset_options)
                reset_rel = len(reset_options)
                stale_info_p = {"experiences": 0, "updates": 0}
            cumulative["selective"]["exp"] += sel_info_p["experiences"]
            cumulative["selective"]["upd"] += sel_info_p["updates"]
            cumulative["selective"]["inv"] += sel_inv
            cumulative["selective"]["rel"] += sel_rel
            cumulative["reset_all"]["exp"] += reset_info_p["experiences"]
            cumulative["reset_all"]["upd"] += reset_info_p["updates"]
            cumulative["reset_all"]["inv"] += reset_inv
            cumulative["reset_all"]["rel"] += reset_rel
            cumulative["reset_all"]["obs"] |= reset_info.get("observed", set())
            cumulative["stale"]["exp"] += stale_info_p["experiences"]
            cumulative["stale"]["upd"] += stale_info_p["updates"]
            for seed in seeds:
                sources = {
                    "selective": (sel_agent, sel_options, sel_info_p, sel_inv, sel_rel),
                    "reset_all": (reset_agent, reset_options, reset_info_p, reset_inv, reset_rel),
                    "stale": (stale_agent, stale_options, stale_info_p, 0, 0),
                    "given": (None, true_options, {"experiences": 0, "updates": 0}, 0, 0),
                }
                for name in MULTI_AGENTS:
                    src, choices, info_p, inv, rel = sources[name]
                    if src is None:
                        chosen = GivenAgent(env, choices, budget)
                        privileged = True
                    else:
                        chosen = copy.deepcopy(src)
                        chosen.rng, chosen.limit, chosen.reuse = random.Random(seed), budget, True
                        chosen.reset_plan()
                        chosen.nodes = chosen.plan_length = 0
                        chosen.mode, chosen.fragments = "options", ()
                        chosen.options = tuple(choices)
                        privileged = False
                    metrics = _multi_metrics(env, chosen, a_tasks, b_tasks)
                    choices = tuple(choices)
                    rows.append({
                        "world": index, "seed": seed, "agent": name, "phase": phase,
                        "rule_change": (list(MULTI_CHANGES[phase - 1]) if phase else None),
                        **metrics,
                        "retention_solved": metrics["retained_solved"],
                        "experienced_steps": info_p["experiences"],
                        "plan_length": None,
                        "phase_experiences": info_p["experiences"],
                        "phase_updates": info_p["updates"],
                        "experiences": cumulative[name]["exp"],
                        "updates": cumulative[name]["upd"],
                        "replays": 0, "test_observations": 0,
                        "memory_pairs": len(cumulative[name]["obs"]),
                        "memory_skills": len(choices),
                        "memory_ops": sum(len(item.ops) for item in choices),
                        "memory_literals": sum(len(getattr(item, "initiation", ()))
                                               for item in choices),
                        "invalidations": inv, "relearned": rel,
                        "kept": (len(choices) - inv if name in ("selective", "stale")
                                 else (0 if name == "given" else 0)),
                        "total_invalidations": cumulative[name]["inv"],
                        "total_relearned": cumulative[name]["rel"],
                        "privileged": privileged, "full_cost": full_cost})
    manifest = {"commit": commit, "dirty": dirty, "image": image,
                "python": platform.python_version()}
    return {"experiment": "skill-life-multi", "split": split, "worlds": worlds,
            "tasks": tasks, "seeds": list(seeds), "budget": budget,
            "experience": experience, "train_tasks": train_tasks,
            "min_support": min_support, "full_cost": full_cost,
            "changes": [list(item) for item in MULTI_CHANGES],
            "manifest": manifest, "rows": rows,
            "summary": _summarize_rows(rows, ("agent", "phase")),
            "life_summary": _summarize_rows(
                [{**row, "phase": "all"} for row in rows], ("agent",))}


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
    parser.add_argument("--workers", default="1")
    parser.add_argument("--experiment",
                        choices=("discovery", "discovery2", "discovery3", "multi"),
                        default="discovery")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    runner = {"discovery": evaluate, "discovery2": evaluate2,
              "discovery3": evaluate3, "multi": evaluate_multi}[args.experiment]
    extra = {"workers": int(args.workers)} if args.experiment == "discovery3" else {}
    try:
        report = runner(args.split, int(args.worlds), int(args.tasks), _ints(args.seeds),
                        int(args.budget), int(args.experience), int(args.train_tasks),
                        int(args.min_support), commit=args.commit, dirty=args.dirty,
                        image=args.image, **extra)
    except ValueError as error:
        print(f"lab.skill_options: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
