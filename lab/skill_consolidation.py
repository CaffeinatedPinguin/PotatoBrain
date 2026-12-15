"""Selective consolidation pilot on W3 retention: choose which observed experiences to replay.

Replays come only from the observed archive (lived facts); no hypothetical samples or hidden world
state are generated.  Strategies share the same replay budget (32): ``none`` (no replay control),
``uniform`` (existing W3 source-only random replay), ``newest``, ``error`` (encoding-time surprise),
``utility`` (weak binary change-magnitude proxy); ``ceiling`` replays the surviving source archive as a marked
upper control, not an equal-budget arm.  Retention is checked frozen before/after; B tasks keep the
W3 scratch rule (< 0.8 is inconclusive).  Only ``val`` is allowed and ``test`` is refused.
"""
from __future__ import annotations

import pickle
import random
import time
from dataclasses import dataclass

from lab.env import derive_seed
from lab.protocols import (INCONCLUSIVE, TARGET, UNKNOWN, Tally, agent_memory, frozen_check, ints,
                           manifest, median, peak_rss_kib, require_split, run_cli)
from lab.skill import BITS, world
from lab.skill_agents import ModelAgent
from lab.skill_tasks import practice
from lab.skill_transfer import target_tasks, target_world

BUDGET, SOURCE, DEPTH, CAPACITY = 32, 128, 4, 96
EXPERIENCES, INTERFERENCE_CHANGED, INTERFERENCE_PAIRS = 32, 8, 32
SITUATIONS = (("experiences", EXPERIENCES), ("interference", INTERFERENCE_CHANGED))
STRATEGIES = ("none", "uniform", "newest", "error", "utility", "ceiling")
CONTROL, CEILING = "none", "ceiling"


@dataclass(frozen=True)
class Stored:
    item: tuple[int, ...]
    op: int
    result: tuple[int, ...]
    origin: str
    surprise: int = 0


class Archive:
    """Bounded FIFO store of observed experiences; it records nothing hypothetical."""

    def __init__(self, capacity):
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("archive capacity must be a positive integer")
        self.capacity, self.entries, self.dropped = capacity, [], 0

    def add(self, item, op, result, origin, surprise=0):
        self.entries.append(Stored(item, op, result, origin, surprise))
        if len(self.entries) > self.capacity:
            self.entries.pop(0)
            self.dropped += 1

    def bytes(self):
        return len(pickle.dumps(self.entries))


def _hamming(left, right):
    return sum(a != b for a, b in zip(left, right))


def select(strategy, archive, agent, budget, rng):
    """Return archive entries to replay in chronological order (at most ``budget``)."""
    entries = list(archive.entries)
    if strategy == CONTROL:
        return []
    if strategy == CEILING:
        return [entry for entry in entries if entry.origin == "source"]
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown replay strategy {strategy!r}")
    if not entries or budget <= 0:
        return []
    if strategy == "uniform":
        source = [entry for entry in entries if entry.origin == "source"]
        if not source:
            return []
        picked = rng.sample(range(len(source)), min(budget, len(source)))
        return [source[i] for i in picked]
    if strategy == "newest":
        return entries[-min(budget, len(entries)):]

    if strategy == "error":
        def score(entry):
            return entry.surprise
    else:  # utility weak proxy: changed-bit magnitude, newest tie-break (binary in this world)
        def score(entry):
            return _hamming(entry.item, entry.result)
    ranked = sorted(((score(entry), index, entry) for index, entry in enumerate(entries)),
                    key=lambda row: (row[0], row[1]), reverse=True)[:min(budget, len(entries))]
    return [entry for _, _, entry in sorted(ranked, key=lambda row: row[1])]


def _observe(agent, item, op, result, tally, replay=False):
    started = time.process_time_ns()
    agent.observe(item, op, result)
    tally.learn_ns += time.process_time_ns() - started
    tally.updates += 1
    if replay:
        tally.replays += 1
    else:
        tally.lived += 1


def _lived(agent, archive, item, op, result, origin, tally, timing):
    """Store an observed fact with its surprise (prediction error before observing it)."""
    started = time.process_time_ns()
    predicted = agent.predict(item, op)
    surprise = BITS + 1 if predicted is None else _hamming(predicted, result)
    archive.add(item, op, result, origin, surprise)
    timing["encode_ns"] += time.process_time_ns() - started
    _observe(agent, item, op, result, tally)


def _span(values):
    vals = [v for v in values if v is not None]
    return (min(vals) if vals else None, max(vals) if vals else None)


def evaluate(split="val", worlds=5, seeds=(0, 1, 2), source=SOURCE, tasks=2, depth=DEPTH,
             budget=BUDGET, capacity=CAPACITY, strategies=STRATEGIES, situations=SITUATIONS,
             commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    """Run the selective consolidation pilot on val with equal-budget replay strategies."""
    require_split(split)
    if split != "val":
        raise ValueError("only the val split is allowed for the consolidation pilot")
    seeds, strategies = tuple(seeds), tuple(strategies)
    situations = tuple(tuple(item) for item in situations)
    if worlds < 1 or tasks < 1 or source < 1 or depth < 1:
        raise ValueError("worlds, tasks, source and depth must be positive")
    if not isinstance(budget, int) or not 0 <= budget <= 32:
        raise ValueError("budget must be an integer in 0..32")
    if not isinstance(capacity, int) or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    if not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of integers")
    if not strategies or any(name not in STRATEGIES for name in strategies):
        raise ValueError(f"unknown strategies; available: {', '.join(STRATEGIES)}")
    if len(set(strategies)) != len(strategies):
        raise ValueError("strategies must be unique")
    if not situations or any(tuple(item) not in SITUATIONS for item in situations):
        raise ValueError(f"situations must be in {SITUATIONS}")
    if len(set(situations)) != len(situations):
        raise ValueError("situations must be unique")
    rows = []
    for index in range(worlds):
        env_a = world(split, index)
        a_pairs = practice(split, index, source)
        a_obs = [(item, op, env_a.apply(item, op)) for item, op in a_pairs]
        tasks_a = target_tasks(split, index, 0, depth, tasks)
        env_b = target_world(split, index, 8)
        tasks_b = target_tasks(split, index, 8, depth, tasks)
        later = {
            "experiences": practice(split, index + 1080, EXPERIENCES),
            "interference": [a_pairs[i % len(a_pairs)] for i in range(INTERFERENCE_PAIRS)],
        }
        for factor, level in situations:
            b_obs = [(item, op, env_b.apply(item, op)) for item, op in later[factor]]
            for seed in seeds:
                scratch = ModelAgent(seed)
                for item, op, result in b_obs:
                    scratch.observe(item, op, result)
                scratch_rate = frozen_check(scratch, env_b, tasks_b, depth)
                for strategy in strategies:
                    agent, archive, tally = ModelAgent(seed), Archive(capacity), Tally()
                    timing = {"eval_ns": 0, "act_ns": 0, "decisions": 0, "encode_ns": 0}
                    for item, op, result in a_obs:
                        _lived(agent, archive, item, op, result, "source", tally, timing)
                    before = frozen_check(agent, env_a, tasks_a, depth, timing)
                    for item, op, result in b_obs:
                        _lived(agent, archive, item, op, result, "later", tally, timing)
                    post_situation = frozen_check(agent, env_a, tasks_a, depth, timing)
                    new_pre = frozen_check(agent, env_b, tasks_b, depth, timing)
                    requested = (0 if strategy == CONTROL else
                                 source if strategy == CEILING else budget)
                    replay_seed = (("w3-replay", split, index, seed) if strategy == "uniform"
                                   else ("p23-replay", split, index, seed, factor))
                    rng = random.Random(derive_seed(*replay_seed))
                    started = time.process_time_ns()
                    chosen = select(strategy, archive, agent, requested, rng)
                    select_ns = time.process_time_ns() - started
                    for entry in chosen:
                        _observe(agent, entry.item, entry.op, entry.result, tally, replay=True)
                    new_post = (frozen_check(agent, env_b, tasks_b, depth, timing)
                                if chosen else new_pre)
                    after = frozen_check(agent, env_a, tasks_a, depth, timing)
                    tally.eval_ns += timing["eval_ns"]
                    tally.act_ns += timing["act_ns"]
                    tally.decisions += timing["decisions"]
                    known = before is not None and post_situation is not None
                    loss = before - post_situation if known else None
                    recovery = (after - post_situation
                                if known and after is not None else None)
                    net_loss = before - after if known and after is not None else None
                    trained_fails = new_pre is not None and new_pre < TARGET
                    scratch_learns = scratch_rate is not None and scratch_rate >= TARGET
                    scratch_fails = scratch_rate is not None and scratch_rate < TARGET
                    rows.append({
                        "world": index, "seed": seed, "situation": factor, "level": level,
                        "strategy": strategy, "control": strategy == CONTROL,
                        "ceiling": strategy == CEILING,
                        "equal_budget": strategy not in (CONTROL, CEILING),
                        "budget_requested": requested, "lived": tally.lived,
                        "replay_policy": "observed_archive_only", "hypothetical_samples": 0,
                        "old_before": before, "old_post_situation": post_situation,
                        "old_after": after, "loss": loss, "net_loss": net_loss,
                        "loss_shown": loss is not None and loss >= INCONCLUSIVE,
                        "recovery": recovery,
                        "new_rate_pre": new_pre, "new_rate_post": new_post,
                        "scratch_new_rate": scratch_rate,
                        "failure_to_learn": trained_fails and scratch_learns,
                        "new_task_inconclusive": trained_fails and scratch_fails,
                        "select_cpu_us": select_ns / 1000.0,
                        "encode_cpu_us": timing["encode_ns"] / 1000.0,
                        "archive_capacity": archive.capacity,
                        "archive_stored": len(archive.entries),
                        "archive_dropped": archive.dropped, "archive_bytes": archive.bytes(),
                        **agent_memory(agent), **tally.row()})
    summary = []
    for factor, level in situations:
        for strategy in strategies:
            sel = [r for r in rows if r["situation"] == factor and r["strategy"] == strategy]
            losses = [r["loss"] for r in sel if r["loss"] is not None]
            loss_median = median(losses)
            old_after_min, old_after_max = _span([r["old_after"] for r in sel])
            scratch_min, scratch_max = _span([r["scratch_new_rate"] for r in sel])
            per_seed = {}
            for seed in seeds:
                sub = [r for r in sel if r["seed"] == seed]
                per_seed[str(seed)] = {
                    "runs": len(sub),
                    "old_after_median": median([r["old_after"] for r in sub]),
                    "loss_median": median([r["loss"] for r in sub if r["loss"] is not None]),
                    "recovery_median": median([r["recovery"] for r in sub
                                               if r["recovery"] is not None]),
                    "encode_cpu_us_median": median([r["encode_cpu_us"] for r in sub])}
            summary.append({
                "situation": factor, "level": level, "strategy": strategy, "runs": len(sel),
                "control": strategy == CONTROL, "ceiling": strategy == CEILING,
                "equal_budget": strategy not in (CONTROL, CEILING),
                "budget_requested": 0 if strategy == CONTROL else
                (source if strategy == CEILING else budget),
                "old_before_median": median([r["old_before"] for r in sel]),
                "old_post_situation_median": median([r["old_post_situation"] for r in sel]),
                "old_after_median": median([r["old_after"] for r in sel]),
                "old_after_min": old_after_min, "old_after_max": old_after_max,
                "loss_median": loss_median,
                "net_loss_median": median([r["net_loss"] for r in sel
                                           if r["net_loss"] is not None]),
                "loss_fraction": (sum(r["loss_shown"] for r in sel) / len(sel)) if sel else None,
                "loss_shown": loss_median is not None and loss_median >= INCONCLUSIVE,
                "recovery_median": median([r["recovery"] for r in sel
                                           if r["recovery"] is not None]),
                "new_rate_pre_median": median([r["new_rate_pre"] for r in sel
                                               if r["new_rate_pre"] is not None]),
                "new_rate_post_median": median([r["new_rate_post"] for r in sel
                                                if r["new_rate_post"] is not None]),
                "scratch_new_rate_median": median([r["scratch_new_rate"] for r in sel
                                                   if r["scratch_new_rate"] is not None]),
                "scratch_new_rate_min": scratch_min, "scratch_new_rate_max": scratch_max,
                "failure_to_learn": sum(r["failure_to_learn"] for r in sel),
                "new_task_inconclusive": sum(r["new_task_inconclusive"] for r in sel),
                "lived_median": median([r["lived"] for r in sel]),
                "replays_median": median([r["replays"] for r in sel]),
                "updates_median": median([r["updates"] for r in sel]),
                "learn_cpu_us_median": median([r["learn_cpu_us"] for r in sel]),
                "encode_cpu_us_median": median([r["encode_cpu_us"] for r in sel]),
                "select_cpu_us_median": median([r["select_cpu_us"] for r in sel]),
                "act_cpu_us_median": median([r["act_cpu_us"] for r in sel]),
                "eval_cpu_us_median": median([r["eval_cpu_us"] for r in sel]),
                "state_bytes_median": median([r["state_bytes"] for r in sel]),
                "archive_capacity": capacity,
                "archive_stored_median": median([r["archive_stored"] for r in sel]),
                "archive_dropped_median": median([r["archive_dropped"] for r in sel]),
                "archive_bytes_median": median([r["archive_bytes"] for r in sel]),
                "per_seed": per_seed})
    loss_shown = any(row["loss_shown"] for row in summary)
    return {"protocol": "selective-consolidation-pilot", "split": split, "worlds": worlds,
            "seeds": list(seeds), "source": source, "tasks": tasks, "depth": depth,
            "budget": budget, "capacity": capacity, "strategies": list(strategies),
            "situations": [{"situation": f, "level": l} for f, l in situations],
            "new_experiences": EXPERIENCES, "interference_changed": INTERFERENCE_CHANGED,
            "interference_pairs": INTERFERENCE_PAIRS, "target": TARGET,
            "loss_threshold": INCONCLUSIVE, "loss_shown": loss_shown,
            "replay_policy": "observed_archive_only", "hypothetical_samples": 0,
            "controls": {"current": "uniform", "no_replay": CONTROL, "ceiling": CEILING},
            "ceiling_note": "ceiling replays all archived source observations; not equal-budget",
            "manifest": manifest(commit, dirty, image), "peak_rss_kib": peak_rss_kib(),
            "rows": rows, "summary": summary}


def main(argv=None):
    """CLI for the selective consolidation pilot; refusals never write the output file."""
    defaults = {"--split": "val", "--worlds": 5, "--seeds": "0,1,2", "--source": SOURCE,
                "--tasks": 2, "--depth": DEPTH, "--budget": BUDGET, "--capacity": CAPACITY,
                "--commit": UNKNOWN, "--dirty": UNKNOWN, "--image": UNKNOWN}
    return run_cli("python -m lab.skill_consolidation", defaults, lambda a: evaluate(
        a.split, a.worlds, ints(a.seeds), a.source, a.tasks, a.depth, a.budget, a.capacity,
        STRATEGIES, SITUATIONS, a.commit, a.dirty, a.image), argv)


if __name__ == "__main__":
    raise SystemExit(main())
