"""LAB-008 shared helpers and the new-skill protocol on the skill world.

B is ``target_world(split, index, 8)``; experienced observes A practice first, fresh starts empty
with the same B budget.  Old-task retention is checked frozen before/after B; copies never observe.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from lab.env import SPLITS
from lab.skill import world
from lab.skill_agents import ModelAgent
from lab.skill_eval import _median as median, _peak_rss_kib as peak_rss_kib, _run_tasks
from lab.skill_tasks import practice
from lab.skill_transfer import target_tasks, target_world

UNKNOWN, TARGET, INCONCLUSIVE, DEPTH = "unknown", 0.8, 0.2, 4
NEW_AGENTS, NEW_CHUNKS, NEW_SOURCE = ("experienced", "fresh"), (8, 16, 32, 64), 128


def require_split(split):
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; no LAB-008 experiment is registered")


@dataclass
class Tally:
    """Count lived experiences, replays, updates and decisions apart, with CPU time."""
    lived: int = 0
    replays: int = 0
    updates: int = 0
    act_ns: int = 0
    learn_ns: int = 0
    eval_ns: int = 0
    decisions: int = 0

    def row(self):
        return {"lived": self.lived, "replays": self.replays, "updates": self.updates,
                "decisions": self.decisions, "act_cpu_us": self.act_ns / 1000.0,
                "learn_cpu_us": self.learn_ns / 1000.0, "eval_cpu_us": self.eval_ns / 1000.0,
                "cpu_us_per_act": self.act_ns / 1000.0 / self.decisions if self.decisions else None}


def manifest(commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    return {"commit": commit, "dirty": dirty, "image": image, "python": platform.python_version()}


def ints(text):
    try:
        values = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise ValueError("expected comma separated integers") from None
    if not values:
        raise ValueError("expected a non-empty integer list")
    return values


def parse_args(prog, defaults, argv):
    p = argparse.ArgumentParser(prog=prog)
    for flag, default in defaults.items():
        if flag == "--split":
            p.add_argument(flag, choices=SPLITS, default=default)
        elif flag == "--dirty":
            p.add_argument(flag, choices=("yes", "no", UNKNOWN), default=default)
        elif flag in ("--feedback", "--continue-state"):
            p.add_argument(flag, choices=("yes", "no"), default=default)
        elif isinstance(default, int):
            p.add_argument(flag, type=int, default=default)
        else:
            p.add_argument(flag, default=default)
    p.add_argument("--out", required=True, help="output JSON report")
    return p.parse_args(argv)


def save_report(path, report):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_cli(prog, defaults, build, argv):
    a = parse_args(prog, defaults, argv)
    try:
        report = build(a)
    except ValueError as error:
        print(f"{prog.split()[-1]}: {error}", file=sys.stderr)
        return 2
    save_report(a.out, report)
    return 0


def agent_memory(agent):
    results = sum(len(values) for values in getattr(agent, "_results", {}).values())
    return {"exact_results": results, "state_bytes": len(pickle.dumps(agent))}


def frozen_check(agent, env, tasks, depth=DEPTH, timing=None):
    """Held-out check on a copy that never calls ``observe``; optional CPU timing."""
    started = time.process_time_ns()
    snapshot = copy.deepcopy(agent)
    prepare = getattr(snapshot, "prepare", None)
    if prepare is not None:
        prepare()
    solved, decisions, _nodes, act_ns, _tests, _observe_ns, _groups = _run_tasks(
        env, snapshot, tasks, 2 * depth, learn=False)
    if timing is not None:
        timing["eval_ns"] = timing.get("eval_ns", 0) + time.process_time_ns() - started
        timing["act_ns"] = timing.get("act_ns", 0) + act_ns
        timing["decisions"] = timing.get("decisions", 0) + decisions
    return solved / len(tasks) if tasks else None


def _observe(agent, env, pairs, tally):
    for item, op in pairs:
        started = time.process_time_ns()
        agent.observe(item, op, env.apply(item, op))
        tally.learn_ns += time.process_time_ns() - started
        tally.lived += 1
        tally.updates += 1


def _span(values):
    vals = [v for v in values if v is not None]
    return (min(vals) if vals else None, max(vals) if vals else None)


def evaluate_new_skill(split="val", worlds=10, tasks=2, seeds=(0,), source=NEW_SOURCE,
                       chunks=NEW_CHUNKS, depth=DEPTH, agents=NEW_AGENTS,
                       commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    """New-task learning speed after A training versus fresh at matched B experience."""
    require_split(split)
    seeds, chunks, agents = tuple(seeds), tuple(sorted(set(chunks))), tuple(agents)
    if worlds < 1 or tasks < 1 or source < 1 or depth < 1:
        raise ValueError("worlds, tasks, source and depth must be positive")
    if not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of integers")
    if not chunks or min(chunks) < 1 or max(chunks) > 256:
        raise ValueError("chunks must be positive integers up to 256")
    if not agents or any(name not in NEW_AGENTS for name in agents):
        raise ValueError(f"unknown agents; available: {', '.join(NEW_AGENTS)}")
    rows, curves = [], {}
    for index in range(worlds):
        env_a, env_b = world(split, index), target_world(split, index, 8)
        a_pairs = practice(split, index, source)
        b_pairs = practice(split, index + 1080, max(chunks))
        tasks_a = target_tasks(split, index, 0, depth, tasks)
        tasks_b = target_tasks(split, index, 8, depth, tasks)
        for seed in seeds:
            for name in agents:
                agent, tally = ModelAgent(seed), Tally()
                timing = {"eval_ns": 0, "act_ns": 0, "decisions": 0}
                if name == "experienced":
                    _observe(agent, env_a, a_pairs, tally)
                before = frozen_check(agent, env_a, tasks_a, depth, timing)
                curve, marks = {}, set(chunks)
                for count, (item, op) in enumerate(b_pairs, 1):
                    started = time.process_time_ns()
                    agent.observe(item, op, env_b.apply(item, op))
                    tally.learn_ns += time.process_time_ns() - started
                    tally.lived += 1
                    tally.updates += 1
                    if count in marks:
                        curve[count] = {"new": frozen_check(agent, env_b, tasks_b, depth, timing),
                                        "old": frozen_check(agent, env_a, tasks_a, depth, timing)}
                tally.eval_ns += timing["eval_ns"]
                tally.act_ns += timing["act_ns"]
                tally.decisions += timing["decisions"]
                end = curve.get(chunks[-1], {})
                after, new_end = end.get("old"), end.get("new")
                hits = [c for c in chunks if curve.get(c, {}).get("new") is not None
                        and curve[c]["new"] >= TARGET]
                if hits:
                    position = chunks.index(hits[0])
                    lower = 0 if position == 0 else chunks[position - 1]
                    bracket = f"({lower},{hits[0]}]"
                else:
                    bracket = f">{max(chunks)}"
                loss = before - after if before is not None and after is not None else None
                rows.append({
                    "world": index, "seed": seed, "agent": name, "experiences_b": max(chunks),
                    "experiences_a": source if name == "experienced" else 0,
                    "old_before": before, "old_after": after, "old_loss": loss,
                    "loss_shown": loss is not None and loss >= INCONCLUSIVE,
                    "new_rate_end": new_end, "threshold_bracket": bracket,
                    "reached_target": bool(hits),
                    "failure_to_learn": new_end is not None and new_end < TARGET,
                    **agent_memory(agent), **tally.row()})
                for c in chunks:
                    for key in ("new", "old"):
                        value = curve.get(c, {}).get(key)
                        if value is not None:
                            curves.setdefault((name, c, key), []).append(value)
    summary = []
    for name in agents:
        selected = [r for r in rows if r["agent"] == name]
        brackets = {}
        for row in selected:
            brackets[row["threshold_bracket"]] = brackets.get(row["threshold_bracket"], 0) + 1
        target_counts = {}
        target_fractions = {}
        for c in chunks:
            values = curves.get((name, c, "new"), [])
            hits = sum(value >= TARGET for value in values)
            target_counts[str(c)] = hits
            target_fractions[str(c)] = hits / len(selected) if selected else None
        old_after_min, old_after_max = _span([r["old_after"] for r in selected])
        new_end_min, new_end_max = _span([r["new_rate_end"] for r in selected])
        summary.append({
            "agent": name, "runs": len(selected),
            "experiences_a": source if name == "experienced" else 0,
            "experiences_b_matched": max(chunks),
            "old_before_median": median([r["old_before"] for r in selected]),
            "old_before_min": min(r["old_before"] for r in selected if r["old_before"] is not None),
            "old_before_max": max(r["old_before"] for r in selected if r["old_before"] is not None),
            "old_after_median": median([r["old_after"] for r in selected]),
            "old_after_min": old_after_min, "old_after_max": old_after_max,
            "new_end_median": median([r["new_rate_end"] for r in selected]),
            "new_end_min": new_end_min, "new_end_max": new_end_max,
            "threshold_budget": max(chunks), "brackets": brackets,
            "target_counts_by_chunk": target_counts,
            "target_fraction_by_chunk": target_fractions,
            "never_reached": brackets.get(f">{max(chunks)}", 0),
            "failure_to_learn": sum(r["failure_to_learn"] for r in selected),
            "retention_loss_rows": sum(r["loss_shown"] for r in selected),
            "learn_cpu_us_median": median([r["learn_cpu_us"] for r in selected]),
            "act_cpu_us_median": median([r["act_cpu_us"] for r in selected]),
            "eval_cpu_us_median": median([r["eval_cpu_us"] for r in selected]),
            "state_bytes_median": median([r["state_bytes"] for r in selected]),
            "lived_median": median([r["lived"] for r in selected]),
            "updates_median": median([r["updates"] for r in selected])})
    curve_rows = [{"agent": name, "chunk": c,
                   "new_median": median(curves.get((name, c, "new"), [])),
                   "old_median": median(curves.get((name, c, "old"), []))}
                  for name in agents for c in chunks]
    return {"protocol": "new-skill", "split": split, "worlds": worlds, "tasks": tasks,
            "seeds": list(seeds), "source": source, "chunks": list(chunks), "depth": depth,
            "agents": list(agents), "target": TARGET, "manifest": manifest(commit, dirty, image),
            "peak_rss_kib": peak_rss_kib(), "rows": rows, "curves": curve_rows, "summary": summary}


new_skill_evaluate = evaluate_new_skill


def main(argv=None):
    """CLI for the new-skill protocol; refusals never write the output file."""
    defaults = {"--split": "val", "--worlds": 10, "--tasks": 2, "--seeds": "0,1,2",
                "--source": NEW_SOURCE, "--chunks": "8,16,32,64", "--depth": DEPTH,
                "--agents": ",".join(NEW_AGENTS), "--commit": UNKNOWN, "--dirty": UNKNOWN,
                "--image": UNKNOWN}
    return run_cli("python -m lab.protocols", defaults, lambda a: evaluate_new_skill(
        a.split, a.worlds, a.tasks, ints(a.seeds), a.source, ints(a.chunks), a.depth,
        [n.strip() for n in a.agents.split(",") if n.strip()], a.commit, a.dirty, a.image), argv)


if __name__ == "__main__":
    raise SystemExit(main())
