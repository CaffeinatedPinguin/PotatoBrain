"""S8 analogy screening: world B is world A after a seeded bit and operation renaming.

``find_renaming`` assumes the world family and that B is A under one bit and one operation renaming;
it transfers only a unique renaming, else learns B from scratch. Cost: at most 8! bit permutations.
"""

from __future__ import annotations

import argparse, itertools, json, platform, random, statistics, sys, time
from pathlib import Path

from lab.env import SPLITS, derive_seed
from lab.skill import BITS, OPS, Rule, World, world
from lab.skill_agents import HistoryAgent, ModelAgent, RandomAgent
from lab.skill_eval import _run_tasks
from lab.skill_tasks import practice, tasks

RULES = tuple(Rule(c, v, t) for c in range(BITS) for v in (0, 1) for t in range(BITS) if c != t)
IDENTITY = (tuple(range(BITS)), tuple(range(OPS)))
AGENTS = ("scratch", "b_only", "analogy", "raw", "oracle", "history", "random")
BASELINES = tuple(name for name in AGENTS if name != "oracle")


def permuted_world(split, index):
    """World B = A after a seeded bit and operation permutation, with the true renaming."""
    source, rng = world(split, index), random.Random(derive_seed("skill-analogy", split, index))
    bits, ops = tuple(rng.sample(range(BITS), BITS)), tuple(rng.sample(range(OPS), OPS))
    rules = {ops[a]: Rule(bits[r.condition], r.value, bits[r.target])
             for a, r in enumerate(source.rules)}
    return World(tuple(rules[op] for op in range(OPS))), (bits, ops)


def candidates(observations):
    """Rules that reproduce every observation of each operation; None when one has none."""
    found = {op: set(RULES) for op in range(OPS)}
    for item, op, result in observations:
        found[op] = {rule for rule in found[op] if rule.apply(item) == result}
        if not found[op]:
            return None
    return found


def learn(observations):
    """The hidden one-condition rule of every operation when the observations pin one each."""
    found = candidates(observations)
    if found is None or any(len(rules) != 1 for rules in found.values()):
        return None
    return {op: next(iter(rules)) for op, rules in found.items()}


def _matchings(options, limit):
    """Up to ``limit`` perfect operation matchings from A operations to B operations."""
    found, ops = [], [0] * OPS

    def walk(a, used):
        if len(found) >= limit:
            return
        if a == OPS:
            found.append(tuple(ops))
            return
        for b in options[a]:
            if b not in used:
                ops[a] = b
                walk(a + 1, used | {b})

    walk(0, frozenset())
    return found


def find_renaming(source, observations):
    """The unique ``(bits, ops)`` renaming that explains every observation, else None."""
    allowed = candidates(observations)
    if allowed is None:
        return None
    found = None
    for bits in itertools.permutations(range(BITS)):
        options = [[b for b in range(OPS)
                    if Rule(bits[r.condition], r.value, bits[r.target]) in allowed[b]]
                   for r in (source[a] for a in range(OPS))]
        if not all(options):
            continue
        matchings = _matchings(options, 2)
        if len(matchings) > 1 or (matchings and found is not None):
            return None
        if matchings:
            found = (bits, matchings[0])
    return found


class TransferAgent(ModelAgent):
    """Plan with A rules renamed to B; without a renaming, use the local B model."""

    def __init__(self, source, mapping, seed=0):
        super().__init__(seed)
        bits, ops = mapping if source is not None and mapping is not None else (None, None)
        self.rules = None if bits is None else {
            ops[a]: Rule(bits[r.condition], r.value, bits[r.target]) for a, r in source.items()}

    def predict(self, item, op):
        if self.rules is None:
            return super().predict(item, op)
        self._expand(item)
        return self.rules[op].apply(item)


def summarize(rows):
    """Per (kind, B experience, agent) medians and min/max, and the analogy renaming share."""
    cells = {}
    for row in rows:
        cells.setdefault((row["kind"], row["experiences_b"], row["agent"]), []).append(row)
    summary = []
    for (kind, size, name), group in sorted(cells.items()):
        solved = [row["solved"] for row in group]
        summary.append({
            "kind": kind, "experiences_b": size, "agent": name, "seeds": len(group),
            "solved_median": statistics.median(solved),
            "solved_min": min(solved), "solved_max": max(solved),
            "mapping_share": (sum(bool(row["mapping"]) for row in group) / len(group)
                              if name == "analogy" else None),
            **{field: statistics.median(row[field] for row in group) for field in
               ("learn_a_cpu_us", "learn_b_cpu_us", "search_cpu_us", "act_cpu_us")}})
    return summary


def _agent(name, seed, source, mapping, truth, b_rules):
    """The agent of ``name``; only analogy searches, only oracle receives the true renaming."""
    if name == "scratch":
        return ModelAgent(seed)
    if name == "history":
        return HistoryAgent(seed)
    if name == "random":
        return RandomAgent(seed)
    if name == "b_only":
        return TransferAgent(b_rules, IDENTITY, seed) if b_rules is not None else ModelAgent(seed)
    return TransferAgent(source, {"analogy": mapping, "raw": IDENTITY, "oracle": truth}[name], seed)


def evaluate(split, worlds, experiences, seeds, depth=4, count=4):
    """Run every cell frozen; return the per-seed rows, the summary and the manifest."""
    if split not in SPLITS or split == "test":
        raise ValueError("this screening runs on val (or train), never test")
    if worlds < 1 or not experiences or min(experiences) < 0:
        raise ValueError("worlds must be positive and experiences non-negative")
    if depth < 1 or count < 1 or not seeds:
        raise ValueError("depth, task count and seeds must be positive")
    rows = []
    for index in range(worlds):
        a_world = world(split, index)
        started = time.process_time_ns()
        source = learn([(item, op, a_world.apply(item, op))
                        for item, op in practice(split, index, 128)])
        learn_a_ns = time.process_time_ns() - started
        if source is None:
            raise ValueError(f"world {index}: A rules are not unique")
        b_world, ceiling = permuted_world(split, index)
        for kind, env, truth in (("permuted", b_world, ceiling),
                                 ("unrelated", world(split, index + 100), None)):
            checks = tasks(split, index, depth, count, env=env)
            if not checks:
                raise ValueError(f"{kind} world {index} has no depth-{depth} task")
            names = AGENTS if kind == "permuted" else BASELINES
            for size in experiences:
                observations = [(item, op, env.apply(item, op))
                                for item, op in practice(split, index, size)]
                started = time.process_time_ns()
                mapping = find_renaming(source, observations)
                search_ns = time.process_time_ns() - started
                started = time.process_time_ns()
                b_rules = learn(observations)
                b_learn_ns = time.process_time_ns() - started
                for seed in seeds:
                    for name in names:
                        agent = _agent(name, seed, source, mapping, truth, b_rules)
                        started = time.process_time_ns()
                        for item, op, result in observations:
                            agent.observe(item, op, result)
                        if hasattr(agent, "prepare"):
                            agent.prepare()
                        learn_b_ns = time.process_time_ns() - started
                        if name == "b_only":
                            learn_b_ns += b_learn_ns
                        solved, decisions, _, act_ns, tests, _, _ = _run_tasks(
                            env, agent, checks, 2 * depth, learn=False)
                        rows.append({
                            "kind": kind, "world": index, "experiences_b": size,
                            "agent": name, "seed": seed, "solved": solved / len(checks),
                            "mapping": mapping is not None if name == "analogy" else None,
                            "learn_a_cpu_us": (learn_a_ns / 1000
                                               if name in ("analogy", "raw", "oracle") else 0.0),
                            "learn_b_cpu_us": learn_b_ns / 1000,
                            "search_cpu_us": search_ns / 1000 if name == "analogy" else 0.0,
                            "act_cpu_us": act_ns / 1000, "decisions": decisions,
                            "test_observations": tests})
    return {"split": split, "worlds": worlds, "experiences": list(experiences),
            "seeds": list(seeds), "depth": depth, "tasks": count, "agents": list(AGENTS),
            "manifest": {"python": platform.python_version()}, "results": rows,
            "summary": summarize(rows)}


def main(argv=None):
    """Run the screening into ``--out``; a refused run writes nothing and returns 2."""
    parser = argparse.ArgumentParser(prog="python -m lab.skill_analogy", description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        report = evaluate("val", 30, [8, 16, 32, 48], [0, 1, 2])
    except ValueError as error:
        print(f"lab.skill_analogy: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
