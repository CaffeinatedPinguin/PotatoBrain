"""S8/U2a analogy screening: world B is world A after a seeded bit and operation renaming.

``find_renaming`` assumes the world family and that B is A under one bit and one operation renaming;
it transfers only a unique renaming, else learns B from scratch. Cost: at most 8! bit permutations.
U2a adds the A practice size, a partially renamed B (``replaced`` rules differ) and
``find_partial_renaming``: the renaming that renames the most certainly-known rules, the rest learned
from B. Partial matching is not new search; it adds one pass over the same 8! bit permutations.
"""

from __future__ import annotations

import argparse, itertools, json, platform, random, statistics, sys, time
from pathlib import Path

from lab.env import SPLITS, derive_seed
from lab.skill import BITS, OPS, Rule, World, world
from lab.skill_agents import HistoryAgent, ModelAgent, RandomAgent
from lab.skill_eval import _ints, _run_tasks
from lab.skill_tasks import practice, tasks

RULES = tuple(Rule(c, v, t) for c in range(BITS) for v in (0, 1) for t in range(BITS) if c != t)
IDENTITY = (tuple(range(BITS)), tuple(range(OPS)))
AGENTS = ("scratch", "b_only", "analogy", "raw", "oracle", "history", "random", "partial")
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


def certain(observations):
    """The rule of every operation pinned to exactly one candidate; empty when none is."""
    found = candidates(observations)
    if found is None:
        return None
    return {op: next(iter(rules)) for op, rules in found.items() if len(rules) == 1}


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


def partial_world(split, index, replaced):
    """B = renamed A with ``replaced`` rules swapped for other rules on the same target bit.

    The seeded order and draws do not depend on ``replaced``, so the replacements of a smaller
    world are kept by a larger one. Returns the world and the renaming it would have without
    replacements, like ``permuted_world``.
    """
    if not isinstance(replaced, int) or not 0 <= replaced <= OPS:
        raise ValueError("replaced must be an integer in 0..OPS")
    env, truth = permuted_world(split, index)
    if replaced == 0:
        return env, truth
    rng, rules = random.Random(derive_seed("skill-analogy-partial", split, index)), list(env.rules)
    for op in rng.sample(range(OPS), OPS)[:replaced]:
        target = rules[op].target
        rules[op] = rng.choice([rule for rule in RULES
                                if rule.target == target and rule != rules[op]])
    return World(tuple(rules)), truth


def find_partial_renaming(source, observations):
    """The ``(bits, {a: b})`` renaming that renames the most certainly-known rules, else None.

    Only ``source`` (A rules) and ``observations`` (B results) are read, never a world or a true
    renaming. A B operation counts only when its rule is pinned (``certain``), so an unpinned rule
    is learned from B instead of guessed. The first maximum in permutation order wins ties; with
    many replacements several renamings explain the data equally well.
    """
    known = certain(observations)
    if not known or not source:
        return None
    by_rule = {(rule.condition, rule.value, rule.target): b for b, rule in known.items()}
    best = None
    for bits in itertools.permutations(range(BITS)):
        matched = {a: b for a, rule in source.items()
                   if (b := by_rule.get((bits[rule.condition], rule.value, bits[rule.target])))
                   is not None}
        if best is None or len(matched) > len(best[1]):
            best = (bits, matched)
    return best if best is not None and best[1] else None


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


def correct_transfer(source, matched, truth):
    """Whether every transferred rule is the true renaming of its A rule.

    Checks the B operation and the bit renaming on that rule's condition and target, not on bits
    no transferred rule uses. Returns None when there is no truth (damage world) and False when
    nothing was transferred.
    """
    if truth is None:
        return None
    if matched is None or not matched[1]:
        return False
    bits, pairs = matched
    return all(truth[1][a] == b
               and bits[source[a].condition] == truth[0][source[a].condition]
               and bits[source[a].target] == truth[0][source[a].target]
               for a, b in pairs.items())


class PartialTransferAgent(ModelAgent):
    """Plan with the transferred subset of A rules; every other operation uses the local B model."""

    def __init__(self, source, mapping, seed=0):
        super().__init__(seed)
        bits, matched = mapping if source is not None and mapping is not None else (None, {})
        self.rules = None if bits is None else {
            b: Rule(bits[source[a].condition], source[a].value, bits[source[a].target])
            for a, b in matched.items()}

    def predict(self, item, op):
        if self.rules is None or op not in self.rules:
            return super().predict(item, op)
        self._expand(item)
        return self.rules[op].apply(item)


def summarize(rows):
    """Per (kind, A and B experience, replaced, agent) medians; the analogy and partial shares."""
    cells = {}
    for row in rows:
        cells.setdefault((row["kind"], row["experiences_a"], row["experiences_b"],
                          row["replaced"], row["agent"]), []).append(row)
    summary = []
    for (kind, source, size, replaced, name), group in sorted(cells.items()):
        solved = [row["solved"] for row in group]
        summary.append({
            "kind": kind, "experiences_a": source, "experiences_b": size,
            "replaced": replaced, "agent": name, "seeds": len(group),
            "solved_median": statistics.median(solved),
            "solved_min": min(solved), "solved_max": max(solved),
            "mapping_share": (sum(bool(row["mapping"]) for row in group) / len(group)
                              if name == "analogy" else None),
            "transferred_median": (statistics.median(row["transferred"] for row in group)
                                   if name == "partial" else None),
            "correct_share": (None if name != "partial"
                              or all(row["correct"] is None for row in group)
                              else sum(bool(row["correct"]) for row in group) / len(group)),
            **{field: statistics.median(row[field] for row in group) for field in
               ("learn_a_cpu_us", "learn_b_cpu_us", "search_cpu_us", "act_cpu_us")}})
    return summary


def _agent(name, seed, source, mapping, truth, b_rules, partial=None):
    """The agent of ``name``; only analogy searches, only oracle receives the true renaming."""
    if name == "scratch":
        return ModelAgent(seed)
    if name == "history":
        return HistoryAgent(seed)
    if name == "random":
        return RandomAgent(seed)
    if name == "b_only":
        return TransferAgent(b_rules, IDENTITY, seed) if b_rules is not None else ModelAgent(seed)
    if name == "partial":
        return PartialTransferAgent(source, partial, seed)
    return TransferAgent(source, {"analogy": mapping, "raw": IDENTITY, "oracle": truth}[name], seed)


def evaluate(split, worlds, experiences, seeds, depth=4, count=4,
             source_sizes=(128,), replaced=(0,)):
    """Run every cell frozen; return the per-seed rows, the summary and the manifest.

    ``source_sizes`` are A practice sizes; the largest must pin every A rule and carries the S8
    agents. Smaller ones only add the ``partial`` agent, because a sparse source transfers fewer
    known rules. ``replaced`` rules differ in the permuted B. The unrelated damage world is run at
    ``replaced`` 0 only.
    """
    if split not in SPLITS or split == "test":
        raise ValueError("this screening runs on val (or train), never test")
    if worlds < 1 or not experiences or min(experiences) < 0:
        raise ValueError("worlds must be positive and experiences non-negative")
    if depth < 1 or count < 1 or not seeds:
        raise ValueError("depth, task count and seeds must be positive")
    source_sizes, replaced = tuple(source_sizes), tuple(replaced)
    if not source_sizes or min(source_sizes) < 0:
        raise ValueError("source sizes must be non-negative")
    if not replaced or min(replaced) < 0 or max(replaced) > OPS:
        raise ValueError(f"replaced must be integers in 0..{OPS}")
    full = max(source_sizes)
    rows = []
    for index in range(worlds):
        a_world = world(split, index)
        sources, learn_a_ns = {}, {}
        for source_size in source_sizes:
            started = time.process_time_ns()
            sources[source_size] = certain([(item, op, a_world.apply(item, op))
                                            for item, op in practice(split, index, source_size)])
            learn_a_ns[source_size] = time.process_time_ns() - started
        source = sources[full]
        if source is None or len(source) != OPS:
            raise ValueError(f"world {index}: A rules are not unique at {full} pairs")
        for kind in ("permuted", "unrelated"):
            for count_replaced in (replaced if kind == "permuted" else (0,)):
                env, truth = (partial_world(split, index, count_replaced) if kind == "permuted"
                              else (world(split, index + 100), None))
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
                    partial, partial_ns = {}, {}
                    for source_size in source_sizes:
                        started = time.process_time_ns()
                        partial[source_size] = find_partial_renaming(
                            sources[source_size], observations)
                        partial_ns[source_size] = time.process_time_ns() - started
                    for source_size in source_sizes:
                        for seed in seeds:
                            for name in names:
                                if name != "partial" and source_size != full:
                                    continue
                                matched = partial[source_size]
                                agent = _agent(name, seed, sources[source_size], mapping, truth,
                                               b_rules, matched)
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
                                correct = (correct_transfer(sources[source_size], matched, truth)
                                           if name == "partial" else None)
                                rows.append({
                                    "kind": kind, "world": index,
                                    "experiences_a": source_size, "experiences_b": size,
                                    "replaced": count_replaced, "agent": name, "seed": seed,
                                    "solved": solved / len(checks),
                                    "mapping": (mapping is not None
                                                if name == "analogy" else None),
                                    "transferred": (len(matched[1])
                                                    if name == "partial" and matched else 0),
                                    "correct": correct,
                                    "learn_a_cpu_us": (learn_a_ns[source_size] / 1000
                                                       if name in ("analogy", "raw", "oracle",
                                                                   "partial") else 0.0),
                                    "learn_b_cpu_us": learn_b_ns / 1000,
                                    "search_cpu_us": ((search_ns if name == "analogy"
                                                       else partial_ns[source_size])
                                                      / 1000 if name in ("analogy", "partial")
                                                      else 0.0),
                                    "act_cpu_us": act_ns / 1000, "decisions": decisions,
                                    "test_observations": tests})
    return {"split": split, "worlds": worlds, "experiences": list(experiences),
            "source_sizes": list(source_sizes), "replaced": list(replaced),
            "seeds": list(seeds), "depth": depth, "tasks": count, "agents": list(AGENTS),
            "manifest": {"python": platform.python_version()}, "results": rows,
            "summary": summarize(rows)}


def main(argv=None):
    """Run the screening into ``--out``; a refused run writes nothing and returns 2."""
    parser = argparse.ArgumentParser(prog="python -m lab.skill_analogy", description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--worlds", type=int, default=30)
    parser.add_argument("--sources", default="128", help="comma separated A practice sizes")
    parser.add_argument("--experiences", default="8,16,32,48")
    parser.add_argument("--replaced", default="0", help="comma separated replaced B rules")
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args(argv)
    try:
        report = evaluate("val", args.worlds, _ints(args.experiences, "experiences"),
                          _ints(args.seeds, "seeds"), source_sizes=_ints(args.sources, "sources"),
                          replaced=_ints(args.replaced, "replaced"))
    except ValueError as error:
        print(f"lab.skill_analogy: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
