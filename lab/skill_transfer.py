"""S6 transfer screening: rules learned in world A reused in a target world B.

B shares 8 - k operations with A (k = 0, 2, 4, 8; k = 8 is unrelated). For 0 < k < 8 a replacement
keeps the target bit and changes the condition/value; k = 8 is an independent world with coincidental
matches replaced. B has one rule per bit. Agents see items, operations and observed results only;
``k`` and the changed operation list never reach an agent.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

from lab.env import SPLITS, derive_seed
from lab.skill import BITS, OPS, Item, Rule, World, items, practice_items, world
from lab.skill_agents import ModelAgent
from lab.skill_eval import _median, _run_tasks  # the frozen protocol and median of the screens
from lab.skill_tasks import Task, practice

CHANGED, EXPERIENCES = (0, 2, 4, 8), (8, 16, 32, 48, 64)
SOURCE_PRACTICE, DEPTH = 128, 4
AGENTS = ("scratch", "transfer"); UNKNOWN = "unknown"

def _alternative(rule: Rule, rng: random.Random) -> Rule:
    choices = [(c, v) for c in range(BITS) for v in (0, 1)
               if c != rule.target and (c, v) != (rule.condition, rule.value)]
    condition, value = rng.choice(choices)
    return Rule(condition, value, rule.target)

def target_world(split: str, index: int, changed: int) -> World:
    if split not in SPLITS or not isinstance(index, int) or index < 0:
        raise ValueError("split must be known and the world index non-negative")
    if changed not in CHANGED:
        raise ValueError(f"changed must be one of {CHANGED}")
    source = world(split, index)
    rng = random.Random(derive_seed("skill-transfer", split, index, changed))
    if changed == OPS:  # unrelated world: no operation kept, even by coincidence
        return World(tuple(rule if rule != old else _alternative(rule, rng)
                           for rule, old in zip(world(split, index + 100).rules, source.rules)))
    replaced = set(rng.sample(range(OPS), changed))
    return World(tuple(_alternative(rule, rng) if op in replaced else rule
                       for op, rule in enumerate(source.rules)))

def _distances(env: World, start: Item) -> dict[Item, int]:
    seen, queue = {start: 0}, [start]
    for node in queue:
        for op in range(OPS):
            nxt = env.apply(node, op)
            if nxt not in seen:
                seen[nxt] = seen[node] + 1
                queue.append(nxt)
    return seen

def target_tasks(split: str, index: int, changed: int, depth: int, count: int) -> list[Task]:
    if depth < 1 or count < 0:
        raise ValueError("depth must be positive and count non-negative")
    if count == 0:
        return []
    env = target_world(split, index, changed)
    allowed = practice_items(split, index) | practice_items(
        split, index + 1000 + 10 * changed if changed else index)
    rng = random.Random(derive_seed("skill-transfer-tasks", split, index, changed, depth))
    starts = [item for item in items() if item not in allowed]
    rng.shuffle(starts)
    tasks = []
    for start in starts:
        goals = [goal for goal, gap in _distances(env, start).items() if gap == depth]
        if goals:
            tasks.append(Task(start, rng.choice(goals), depth))
            if len(tasks) >= count:
                break
    return tasks

def _learn(agent: ModelAgent, env: World, pairs) -> int:
    spent = 0
    for item, op in pairs:
        started = time.process_time_ns()
        agent.observe(item, op, env.apply(item, op))
        spent += time.process_time_ns() - started
    return spent

def evaluate(split, worlds, count, seeds=(0,), commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    if split not in SPLITS or split == "test":
        raise ValueError("split must be train or val; the test split is refused")
    seeds = tuple(seeds)
    if worlds < 1 or count < 0 or not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("worlds must be positive, count non-negative and seeds integers")
    generated = {(i, k): target_tasks(split, i, k, DEPTH, count)
                 for i in range(worlds) for k in CHANGED}
    rows, totals = [], {}
    for i in range(worlds):
        a_env, a_pairs = world(split, i), practice(split, i, SOURCE_PRACTICE)
        for k in CHANGED:
            b_env = target_world(split, i, k)
            b_pairs = practice(split, i + 1000 + 10 * k if k else i, max(EXPERIENCES))
            for size in EXPERIENCES:
                for seed in seeds:
                    for name in AGENTS:
                        agent = ModelAgent(seed)
                        learn_ns = (_learn(agent, a_env, a_pairs) if name == "transfer" else 0)
                        learn_ns += _learn(agent, b_env, b_pairs[:size])
                        started = time.process_time_ns(); agent.prepare()
                        build_ns = time.process_time_ns() - started
                        groups = _run_tasks(
                            b_env, agent, generated[i, k], 2 * DEPTH, learn=False)[6]
                        done = sum(group[0] for group in groups.values())
                        solved = groups["solved"][0]
                        prior = SOURCE_PRACTICE if name == "transfer" else 0
                        rows.append({
                            "world": i, "changed": k, "agent": name, "seed": seed,
                            "experiences_a": prior, "experiences_b": size, "experiences_total": prior + size,
                            "tasks": done, "solved_tasks": solved, "solved": solved / done if done else None,
                            "learn_cpu_us": learn_ns / 1000.0, "build_cpu_us": build_ns / 1000.0})
                        bucket = totals.setdefault((k, size, name, seed), [0] * 10)
                        bucket[0] += solved; bucket[1] += done; bucket[2] += learn_ns / 1000.0
                        bucket[3] += build_ns / 1000.0
                        for base, key in ((4, "solved"), (7, "unsolved")):
                            bucket[base] += groups[key][0]
                            bucket[base + 1] += groups[key][1]
                            bucket[base + 2] += groups[key][2]
    summary = []
    for k in CHANGED:
        for size in EXPERIENCES:
            for name in AGENTS:
                per_seed = [totals[(k, size, name, seed)] for seed in seeds]
                rates = [v[0] / v[1] for v in per_seed if v[1]]
                prior = SOURCE_PRACTICE if name == "transfer" else 0
                summary.append({
                    "changed": k, "experiences_b": size, "agent": name,
                    "experiences_a": prior, "experiences_total": size + prior,
                    "solved_median": _median(rates),
                    "learn_cpu_us_median": _median([v[2] for v in per_seed]),
                    "build_cpu_us_median": _median([v[3] for v in per_seed]),
                    "plan_cpu_us_solved": _median([v[6] / v[4] / 1000.0 for v in per_seed if v[4]]),
                    "plan_cpu_us_unsolved": _median([v[9] / v[7] / 1000.0 for v in per_seed if v[7]]),
                    "plan_nodes_solved": _median([v[5] / v[4] for v in per_seed if v[4]]),
                    "plan_nodes_unsolved": _median([v[8] / v[7] for v in per_seed if v[7]])})
    return {"split": split, "worlds": worlds, "tasks": count, "depth": DEPTH,
            "source_practice": SOURCE_PRACTICE, "changed": list(CHANGED),
            "experiences": list(EXPERIENCES), "agents": list(AGENTS), "seeds": list(seeds),
            "manifest": {"commit": commit, "dirty": dirty, "image": image},
            "rows": rows, "summary": summary}

def main(argv=None):
    """Run the CLI and return an exit code; refusals never write the output file."""
    parser = argparse.ArgumentParser(prog="python -m lab.skill_transfer")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=30)
    parser.add_argument("--tasks", type=int, default=4)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    args = parser.parse_args(argv)
    try:
        report = evaluate(args.split, args.worlds, args.tasks,
                          [int(part) for part in args.seeds.split(",") if part.strip()],
                          args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.skill_transfer: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
