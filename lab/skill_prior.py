"""U3 meta-learning mechanics screen: a pre-life prior over rule structure.
The S0 world draws conditions uniformly. This module keeps 8-bit items and one-target-per-bit
rules and adds hidden regularity: in ``regular`` worlds ``keep`` of 8 rules read
``condition == target + 1 (mod 8)``, the rest a random other bit; ``shifted`` uses ``target - 1``;
``uniform`` is the unchanged S0 world. Train worlds use ``KEEP_TRAIN`` and val worlds the held-out
``KEEP_LIFE``. The prior learner has no hand-coded offset feature: it counts all ordered
``(condition, target)`` bit pairs and condition values from ``train`` worlds only, and stores only
those counts (no rule, item or world).
"""
from __future__ import annotations
import argparse
import json
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from lab.env import SPLITS, derive_seed
from lab.skill import BITS, OPS, Rule, World, items, practice_items, world
from lab.skill_agent import PlanningAgent
from lab.skill_agents import HistoryAgent, IdealAgent, RandomAgent
from lab.skill_eval import _median, _peak_rss_kib, _run_tasks
from lab.skill_tasks import practice
from lab.skill_tasks import tasks as make_tasks
FAMILIES = ("regular", "uniform", "shifted")
AGENTS = ("prior", "no_prior", "wrong_prior", "history", "random", "oracle")
PREDICTIVE = ("prior", "no_prior", "wrong_prior", "history", "oracle")
KEEP_TRAIN, KEEP_LIFE = 6, 4
THRESHOLD = 0.9
EFFECT_MIN_REDUCTION, EFFECT_MIN_SHARE = 0.25, 0.75
CHECKPOINTS = (0, 8, 16, 32, 64, 128, 256)
MAX_EXPERIENCES = CHECKPOINTS[-1]
PRIOR_WORLDS, PROBE_ITEMS, TASKS_PER_DEPTH = 64, 16, 2
TASK_DEPTHS = (2, 4, 8)
INNATE_BUDGET_US = 30 * 60 * 1_000_000
UNKNOWN = "unknown"

@dataclass(frozen=True)
class Prior:
    """Counts of ordered (condition, target) pairs and values from train worlds only."""
    pairs: tuple[int, ...]
    values: tuple[int, int]
    worlds: int

def family_world(split: str, index: int, family: str, keep: int | None = None) -> World:
    """A world of ``family``; ``uniform`` is the unchanged S0 world."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; available: {', '.join(FAMILIES)}")
    if family == "uniform":
        return world(split, index)
    if keep is None:
        keep = KEEP_TRAIN if split == "train" else KEEP_LIFE
    if not isinstance(keep, int) or not 1 <= keep <= OPS:
        raise ValueError("keep must be an integer in 1..OPS")
    delta = 1 if family == "regular" else -1
    rng = random.Random(derive_seed("skill-prior", split, index, family))
    targets = rng.sample(range(BITS), OPS)
    exceptions = set(rng.sample(range(OPS), OPS - keep))
    rules = []
    for op, target in enumerate(targets):
        preferred = (target + delta) % BITS
        condition = (rng.choice([bit for bit in range(BITS)
                                 if bit != target and bit != preferred])
                     if op in exceptions else preferred)
        rules.append(Rule(condition, rng.randrange(2), target))
    return World(tuple(rules))

def learn_prior(split: str = "train", worlds: int = PRIOR_WORLDS,
                family: str = "regular", keep: int = KEEP_TRAIN) -> Prior:
    """Learn only generic pair/value counts from disjoint ``train`` worlds."""
    if split != "train":
        raise ValueError("the pre-life prior is learned from train worlds only")
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; available: {', '.join(FAMILIES)}")
    if not isinstance(worlds, int) or worlds < 1:
        raise ValueError("worlds must be a positive integer")
    pairs, values = [0] * (BITS * BITS), [0, 0]
    for index in range(worlds):
        for rule in family_world(split, index, family, keep).rules:
            pairs[rule.condition * BITS + rule.target] += 1
            values[rule.value] += 1
    return Prior(tuple(pairs), tuple(values), worlds)

def prior_bytes(prior: Prior) -> int:
    """Payload bytes of the prior counts (int tuples only, no rules or items)."""
    return (len(prior.pairs) + len(prior.values)) * 8

ALL_RULES = tuple(Rule(condition, value, target)
                  for target in range(BITS) for condition in range(BITS)
                  if condition != target for value in (0, 1))

class PriorAgent(PlanningAgent):
    """Priority-ordered rule candidates; observations eliminate contradicting candidates.
    ``prior=None`` is the flat-prior control; with a prior, the generic pair/value counts order
    candidates and ties use the seeded stream. ``predict`` is the MAP candidate's result.
    """
    def __init__(self, prior: Prior | None = None, seed: int = 0) -> None:
        super().__init__(seed)
        self.prior = prior
        tie = random.Random(f"skill-prior-tie-{seed}")
        keys = {rule: tie.random() for rule in ALL_RULES}
        ordered = sorted(ALL_RULES, key=lambda rule: (-self._weight(rule), keys[rule]))
        self._candidates = {op: list(ordered) for op in range(OPS)}
        self.updates = self.removed = 0
        self.candidates_start = len(ALL_RULES) * OPS
    def _weight(self, rule: Rule) -> int:
        if self.prior is None:
            return 1
        pair = self.prior.pairs[rule.condition * BITS + rule.target]
        return (pair + 1) * (self.prior.values[rule.value] + 1)
    def observe(self, item, op, result) -> None:
        super().observe(item, op, result)
        old = self._candidates[op]
        new = [rule for rule in old if rule.apply(item) == result]
        if len(new) != len(old):
            self.updates += 1
            self.removed += len(old) - len(new)
        self._candidates[op] = new
    def predict(self, item, op):
        candidates = self._candidates.get(op)
        return None if not candidates else candidates[0].apply(item)
    @property
    def candidates_end(self) -> int:
        return sum(len(rules) for rules in self._candidates.values())

class CountingHistoryAgent(HistoryAgent):
    """HistoryAgent with counters for observations that changed its candidate sets."""
    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.updates = self.removed = 0
        self.candidates_start = sum(len(rules) for rules in self._rules.values())
    def observe(self, item, op, result) -> None:
        before = sum(len(rules) for rules in self._rules.values())
        super().observe(item, op, result)
        after = sum(len(rules) for rules in self._rules.values())
        if after != before:
            self.updates += 1
            self.removed += max(0, before - after)
    @property
    def candidates_end(self) -> int:
        return sum(len(rules) for rules in self._rules.values())

def probe_pairs(split: str, index: int, count_items: int = PROBE_ITEMS):
    """Deterministic held-out ``(item, operation)`` pairs outside the world's practice set."""
    held = [item for item in items() if item not in practice_items(split, index)]
    rng = random.Random(derive_seed("skill-prior-probe", split, index))
    chosen = rng.sample(held, min(count_items, len(held)))
    return [(item, op) for item in chosen for op in range(OPS)]

def accuracy(agent, env: World, probes) -> float:
    return sum(agent.predict(item, op) == env.apply(item, op)
               for item, op in probes) / len(probes)

def _make_agent(name: str, family: str, priors: dict[str, Prior], env: World, seed: int):
    if name == "prior":
        return PriorAgent(priors[family], seed), family
    if name == "no_prior":
        return PriorAgent(None, seed), None
    if name == "wrong_prior":
        source = "shifted" if family == "regular" else "regular"
        return PriorAgent(priors[source], seed), source
    if name == "history":
        return CountingHistoryAgent(seed), None
    if name == "random":
        return RandomAgent(seed), None
    if name == "oracle":
        return IdealAgent(env, seed), None
    raise ValueError(f"unknown agent {name!r}")

def _task_check(agent, env: World, split: str, index: int) -> dict:
    out = {"tasks": 0, "solved": 0, "decisions": 0, "nodes": 0, "act_ns": 0,
           "observations": 0}
    for depth in TASK_DEPTHS:
        generated = make_tasks(split, index, depth, TASKS_PER_DEPTH, env=env)
        result = _run_tasks(env, agent, generated, 2 * depth, learn=True)
        out["tasks"] += len(generated)
        out["solved"] += result[0]
        out["decisions"] += result[1]
        out["nodes"] += result[2]
        out["act_ns"] += result[3]
        out["observations"] += result[4]
        out[f"tasks_{depth}"], out[f"solved_{depth}"] = len(generated), result[0]
    return out

def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None

def _spread(values):
    values = [value for value in values if value is not None]
    return {"median": _median(values), "min": min(values, default=None),
            "max": max(values, default=None), "n": len(values)}

def _by_world(rows, key):
    buckets = {}
    for row in rows:
        if row[key] is not None:
            buckets.setdefault(row["world"], []).append(row[key])
    return {world: _mean(values) for world, values in buckets.items()}

def _curve_by_world(rows, key):
    buckets = {}
    for row in rows:
        if row["curve"] is not None and row["curve"].get(str(key)) is not None:
            buckets.setdefault(row["world"], []).append(row["curve"][str(key)])
    return {world: _mean(values) for world, values in buckets.items()}

def evaluate(split: str = "val", worlds: int = 16, seeds=(0,), families=FAMILIES,
             checkpoints=CHECKPOINTS, max_experiences: int = MAX_EXPERIENCES,
             train_worlds: int = PRIOR_WORLDS, commit: str = UNKNOWN,
             dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    """Learn priors on train worlds, run life curves and frozen depth 2/4 tasks on val worlds."""
    if split not in SPLITS or split == "test":
        raise ValueError("split must be train or val; the test split is refused")
    seeds, families, checkpoints = tuple(seeds), tuple(families), tuple(checkpoints)
    if worlds < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("worlds must be positive and seeds integers")
    if not families or any(family not in FAMILIES for family in families):
        raise ValueError(f"unknown families; available: {', '.join(FAMILIES)}")
    if max_experiences < 1 or not checkpoints or min(checkpoints) < 0 \
            or max(checkpoints) > max_experiences:
        raise ValueError("checkpoints must lie in 0..max_experiences")
    if train_worlds < 1:
        raise ValueError("train_worlds must be positive")
    checkpoints = tuple(sorted(set(checkpoints)))
    started = time.process_time_ns()
    priors, prior_rows = {}, []
    for source in FAMILIES:
        begin = time.process_time_ns()
        prior = learn_prior("train", train_worlds, source, KEEP_TRAIN)
        spent = time.process_time_ns() - begin
        priors[source] = prior
        top = sorted(((count, index // BITS, index % BITS)
                      for index, count in enumerate(prior.pairs) if count),
                     key=lambda entry: (-entry[0], entry[1], entry[2]))[:5]
        prior_rows.append({
            "family": source, "train_worlds": train_worlds,
            "train_rules": sum(prior.pairs), "values": list(prior.values),
            "top_pairs": [{"condition": c, "target": t, "count": n} for n, c, t in top],
            "cpu_us": spent / 1000.0, "bytes": prior_bytes(prior)})
    rows = []
    for family in families:
        for index in range(worlds):
            env = family_world(split, index, family)
            stream = [(item, op, env.apply(item, op))
                      for item, op in practice(split, index, max_experiences)]
            probes = probe_pairs(split, index)
            for seed in seeds:
                for name in AGENTS:
                    agent, source = _make_agent(name, family, priors, env, seed)
                    predictive = name in PREDICTIVE
                    curve = {}
                    if predictive:
                        curve[0] = accuracy(agent, env, probes)
                    reached_at = 0 if predictive and curve[0] >= THRESHOLD else None
                    updates_to = 0 if reached_at == 0 else None
                    learn_ns = threshold_ns = 0
                    for count, (item, op, result) in enumerate(stream, 1):
                        begin = time.process_time_ns()
                        agent.observe(item, op, result)
                        spent = time.process_time_ns() - begin
                        learn_ns += spent
                        if predictive and reached_at is None:
                            threshold_ns += spent
                            value = accuracy(agent, env, probes)
                            if value >= THRESHOLD:
                                reached_at = count
                                updates_to = getattr(agent, "updates", 0)
                            if count in checkpoints:
                                curve[count] = value
                        elif predictive and count in checkpoints:
                            curve[count] = accuracy(agent, env, probes)
                    end_accuracy = accuracy(agent, env, probes) if predictive else None
                    if predictive:
                        for checkpoint in checkpoints:
                            curve.setdefault(checkpoint, end_accuracy)
                    info = _task_check(agent, env, split, index)
                    tasks = info["tasks"]
                    rows.append({
                        "family": family, "world": index, "seed": seed, "agent": name,
                        "prior_source": source, "ceiling": name == "oracle",
                        "experiences": len(stream),
                        "updates": getattr(agent, "updates", 0),
                        "removed": getattr(agent, "removed", 0),
                        "experiences_to_threshold": (
                            reached_at if reached_at is not None
                            else max_experiences + 1 if predictive else None),
                        "reached": reached_at is not None if predictive else None,
                        "updates_to_threshold": updates_to, "accuracy_end": end_accuracy,
                        "curve": ({str(k): curve[k] for k in checkpoints}
                                  if predictive else None),
                        "learn_cpu_us": learn_ns / 1000.0,
                        "cpu_to_threshold_us": threshold_ns / 1000.0,
                        "candidates_start": getattr(agent, "candidates_start", 0),
                        "candidates_end": getattr(agent, "candidates_end", 0),
                        "tasks": tasks, "tasks_solved": info["solved"],
                        "task_rate": info["solved"] / tasks if tasks else None,
                        "task_rate_2": info["solved_2"] / info["tasks_2"] if info["tasks_2"] else None,
                        "task_rate_4": info["solved_4"] / info["tasks_4"] if info["tasks_4"] else None,
                        "task_rate_8": info["solved_8"] / info["tasks_8"] if info["tasks_8"] else None,
                        "task_decisions": info["decisions"], "task_nodes": info["nodes"],
                        "test_observations": info["observations"],
                        "task_act_cpu_us": info["act_ns"] / 1000.0})
    world_rate, summary = {}, []
    for family in families:
        for name in AGENTS:
            selected = [row for row in rows if row["family"] == family and row["agent"] == name]
            keys = ("experiences_to_threshold", "accuracy_end", "task_rate", "task_rate_2",
                    "task_rate_4", "task_rate_8", "test_observations", "learn_cpu_us",
                    "updates", "removed", "updates_to_threshold", "candidates_end",
                    "task_decisions", "task_act_cpu_us")
            fields = {key: _by_world(selected, key) for key in keys}
            cpu_thr = _by_world([r for r in selected if r["reached"] is not None],
                                "cpu_to_threshold_us")
            reached = _by_world([r for r in selected if r["reached"] is not None], "reached")
            curve_median = {str(k): _median(list(_curve_by_world(selected, k).values()))
                            for k in checkpoints}
            world_rate[(family, name)] = fields["task_rate"]
            exp_values = list(fields["experiences_to_threshold"].values())
            task_values = list(fields["task_rate"].values())
            summary.append({
                "family": family, "agent": name, "ceiling": name == "oracle",
                "worlds": len({row["world"] for row in selected}),
                "prior_source": (family if name == "prior" else
                                 ("shifted" if family == "regular" else "regular")
                                 if name == "wrong_prior" else None),
                "reached_share": _mean(list(reached.values())),
                "experiences_to_threshold_median": _median(exp_values),
                "experiences_to_threshold_range": _spread(exp_values),
                "accuracy_end_median": _median(list(fields["accuracy_end"].values())),
                "curve_median": curve_median,
                "updates_median": _median(list(fields["updates"].values())),
                "removed_median": _median(list(fields["removed"].values())),
                "updates_to_threshold_median": _median(
                    list(fields["updates_to_threshold"].values())),
                "candidates_end_median": _median(list(fields["candidates_end"].values())),
                "learn_cpu_us_median": _median(list(fields["learn_cpu_us"].values())),
                "cpu_to_threshold_us_median": _median(list(cpu_thr.values())),
                "task_rate_median": _median(task_values),
                "task_rate_range": _spread(task_values),
                "task_rate_2_median": _median(list(fields["task_rate_2"].values())),
                "task_rate_4_median": _median(list(fields["task_rate_4"].values())),
                "task_rate_8_median": _median(list(fields["task_rate_8"].values())),
                "test_observations_median": _median(
                    list(fields["test_observations"].values())),
                "task_decisions_median": _median(list(fields["task_decisions"].values())),
                "task_nodes_median": _median([row["task_nodes"] for row in selected]),
                "task_act_cpu_us_median": _median(list(fields["task_act_cpu_us"].values())),
                "task_normalized_median": None, "task_normalized_worlds": 0,
                "reference_gap_median": None})
    index_of = {(row["family"], row["agent"]): row for row in summary}
    for family in families:
        hist, rand = world_rate.get((family, "history"), {}), world_rate.get((family, "random"), {})
        gaps = [hist[i] - rand[i] for i in hist if hist[i] is not None
                and rand.get(i) is not None]
        gap_median = _median(gaps) if gaps else None
        for name in AGENTS:
            normalized = []
            for index, rate in world_rate.get((family, name), {}).items():
                if rate is None or hist.get(index) is None or rand.get(index) is None:
                    continue
                gap = hist[index] - rand[index]
                if gap >= 0.2:
                    normalized.append((rate - rand[index]) / gap)
            row = index_of[family, name]
            row["task_normalized_median"] = _median(normalized) if normalized else None
            row["task_normalized_worlds"] = len(normalized)
            row["reference_gap_median"] = gap_median
    world_agent = {}
    for family in families:
        for name in AGENTS:
            selected = [r for r in rows if r["family"] == family and r["agent"] == name]
            buckets = {}
            for row in selected:
                entry = buckets.setdefault(row["world"], {
                    "exp": [], "acc16": [], "task": [], "cpu": [], "reached": []})
                if row["experiences_to_threshold"] is not None:
                    entry["exp"].append(row["experiences_to_threshold"])
                if row["curve"] is not None and "16" in row["curve"]:
                    entry["acc16"].append(row["curve"]["16"])
                if row["task_rate"] is not None:
                    entry["task"].append(row["task_rate"])
                if row["reached"] and row["cpu_to_threshold_us"] is not None:
                    entry["cpu"].append(row["cpu_to_threshold_us"])
                if row["reached"] is not None:
                    entry["reached"].append(float(row["reached"]))
            world_agent[(family, name)] = {
                world: {key: _mean(values) for key, values in entry.items()}
                for world, entry in buckets.items()}
    paired, experience_effect, break_even = [], {}, {}
    for family in families:
        reference = world_agent.get((family, "no_prior"), {})
        reductions = []
        for agent in ("prior", "wrong_prior"):
            current = world_agent.get((family, agent), {})
            if not current:
                continue
            exp_red, acc_diff, task_diff, cpu_saved = [], [], [], []
            for world, cur in current.items():
                ref = reference.get(world)
                if ref is None:
                    continue
                if cur["exp"] is not None and ref["exp"] is not None:
                    reduction = (ref["exp"] - cur["exp"]) / max(ref["exp"], 1)
                    exp_red.append(reduction)
                    if agent == "prior":
                        reductions.append(reduction)
                if cur["acc16"] is not None and ref["acc16"] is not None:
                    acc_diff.append(cur["acc16"] - ref["acc16"])
                if cur["task"] is not None and ref["task"] is not None:
                    task_diff.append(cur["task"] - ref["task"])
                if cur["cpu"] is not None and ref["cpu"] is not None:
                    cpu_saved.append(ref["cpu"] - cur["cpu"])
            paired.append({
                "family": family, "agent": agent, "reference": "no_prior",
                "experience_relative_reduction": _spread(exp_red),
                "share_worlds_shorter": (_mean([float(v > 0) for v in exp_red])
                                         if exp_red else None),
                "accuracy_16_difference": _spread(acc_diff),
                "task_rate_difference": _spread(task_diff),
                "cpu_to_threshold_saved_us": _spread(cpu_saved)})
        median_red = _median(reductions) if reductions else None
        share = _mean([float(v > 0) for v in reductions]) if reductions else None
        experience_effect[family] = {
            "median_relative_reduction": median_red, "share_worlds_shorter": share,
            "material": (median_red is not None and share is not None
                         and median_red >= EFFECT_MIN_REDUCTION
                         and share >= EFFECT_MIN_SHARE),
            "criterion": {"min_relative_reduction": EFFECT_MIN_REDUCTION,
                          "min_share_worlds": EFFECT_MIN_SHARE}}
        prior_cpu = next(row["cpu_us"] for row in prior_rows if row["family"] == family)
        saved = next((entry["cpu_to_threshold_saved_us"]["median"] for entry in paired
                      if entry["family"] == family and entry["agent"] == "prior"), None)
        break_even[family] = {
            "pre_life_cpu_us": prior_cpu,
            "saved_cpu_to_threshold_us_median": saved,
            "break_even_lives": (prior_cpu / saved if saved and saved > 0 else None),
            "innate_budget_cpu_us": INNATE_BUDGET_US,
            "pre_life_fraction_of_innate_budget": prior_cpu / INNATE_BUDGET_US,
            "pre_life_runs_in_innate_budget": INNATE_BUDGET_US / prior_cpu}
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds), "families": list(families),
        "threshold": THRESHOLD, "checkpoints": list(checkpoints),
        "max_experiences": max_experiences, "probe_pairs": PROBE_ITEMS * OPS,
        "train_keep": KEEP_TRAIN, "life_keep": KEEP_LIFE,
        "task_depths": list(TASK_DEPTHS), "tasks_per_depth": TASKS_PER_DEPTH,
        "agents": list(AGENTS), "prior": prior_rows, "results": rows, "summary": summary,
        "paired": paired, "experience_effect": experience_effect, "break_even": break_even,
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "peak_rss_kib": _peak_rss_kib(),
        "evaluate_cpu_us": (time.process_time_ns() - started) / 1000.0}

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.skill_prior", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--train-worlds", type=int, default=PRIOR_WORLDS)
    parser.add_argument("--max-experiences", type=int, default=MAX_EXPERIENCES)
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    try:
        args = parser.parse_args(argv)
    except SystemExit as code:
        return int(code.code)
    try:
        families = tuple(part.strip() for part in args.families.split(",") if part.strip())
        seeds = tuple(int(part) for part in args.seeds.split(",") if part.strip())
        if not seeds:
            raise ValueError("seeds must not be empty")
        checkpoints = tuple(c for c in CHECKPOINTS if c <= args.max_experiences)
        report = evaluate(args.split, args.worlds, seeds, families,
                          checkpoints=checkpoints, max_experiences=args.max_experiences,
                          train_worlds=args.train_worlds, commit=args.commit,
                          dirty=args.dirty, image=args.image)
    except ValueError as error:
        print(f"lab.skill_prior: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
