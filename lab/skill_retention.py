"""W3 retention/consolidation on the skill world: vary one factor at a time.

After A practice the interval varies only time (runner sanity: idle steps with no observations),
new experiences on unrelated B, or interference (conflicting rules on the same A pairs).  No
replay versus at most 32 replayed A experiences; lived experiences, replays and updates are
counted apart.  Retention is checked frozen before/after; loss needs median >= 0.2 and
consolidation is justified only if loss is shown.  B is checked before and after replay, and a
fresh scratch baseline on B is called failure to learn only when scratch reaches 0.8; otherwise
failure to learn B is inconclusive.
"""
from __future__ import annotations

import random
import time

from lab.env import derive_seed
from lab.protocols import (INCONCLUSIVE, TARGET, UNKNOWN, Tally, agent_memory, frozen_check,
                           ints, manifest, median, peak_rss_kib, require_split, run_cli)
from lab.skill import world
from lab.skill_agents import ModelAgent
from lab.skill_tasks import practice
from lab.skill_transfer import target_tasks, target_world

REPLAY_CAP, DEPTH, SOURCE, INTERFERENCE_N = 32, 4, 128, 32
TIMES, NEW_EXPERIENCES = (0, 64, 256), (0, 8, 16, 32, 64)
INTERFERENCE_CHANGED, REPLAYS = (0, 2, 4, 8), (0, REPLAY_CAP)
TIME_NOTE = "runner sanity only (inert no-op; no forgetting evidence)"


def _observe(agent, item, op, result, tally):
    started = time.process_time_ns(); agent.observe(item, op, result)
    tally.learn_ns += time.process_time_ns() - started; tally.updates += 1


def _span(values):
    vals = [v for v in values if v is not None]
    return (min(vals) if vals else None, max(vals) if vals else None)


def evaluate(split="val", worlds=6, seeds=(0, 1, 2), source=SOURCE, tasks=2, depth=DEPTH,
             times=TIMES, experiences=NEW_EXPERIENCES, interference=INTERFERENCE_CHANGED,
             replays=REPLAYS, interference_count=INTERFERENCE_N,
             commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    """Run W3 factors on val with no replay versus at most 32 replays."""
    require_split(split)
    seeds, times, experiences = tuple(seeds), tuple(times), tuple(experiences)
    interference, replays = tuple(interference), tuple(replays)
    if worlds < 1 or tasks < 1 or source < 1 or depth < 1 or interference_count < 1:
        raise ValueError("worlds, tasks, source, depth and interference_count must be positive")
    if not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of integers")
    if not times or any(not isinstance(t, int) or t < 0 for t in times):
        raise ValueError("times must be non-negative integers")
    if not experiences or any(not isinstance(n, int) or n < 0 or n > 256 for n in experiences):
        raise ValueError("experiences must be integers in 0..256")
    if not interference or any(level not in INTERFERENCE_CHANGED for level in interference):
        raise ValueError(f"interference levels must be in {INTERFERENCE_CHANGED}")
    if not replays or any(not isinstance(r, int) or not 0 <= r <= REPLAY_CAP for r in replays):
        raise ValueError(f"replays must be integers in 0..{REPLAY_CAP}")
    rows = []
    for index in range(worlds):
        env_a, tasks_a = world(split, index), target_tasks(split, index, 0, depth, tasks)
        a_pairs = practice(split, index, source)
        a_obs = [(item, op, env_a.apply(item, op)) for item, op in a_pairs]
        max_exp = max(max(experiences, default=0), interference_count)
        env_b_unrel = target_world(split, index, 8)
        tasks_b_unrel = target_tasks(split, index, 8, depth, tasks)
        b_pairs_unrel = practice(split, index + 1080, max_exp)
        for seed in seeds:
            plans = ([("time", level, 0, None, [], None) for level in times]
                     + [("experiences", level, level, 8, b_pairs_unrel[:level], tasks_b_unrel if level else None)
                        for level in experiences]
                     + [("interference", level, interference_count, level,
                         [a_pairs[i % len(a_pairs)] for i in range(interference_count)],
                         target_tasks(split, index, level, depth, tasks) if level else None)
                        for level in interference])
            for factor, level, new_count, changed, pairs, tasks_b in plans:
                env_b = (None if factor == "time" else
                         env_b_unrel if factor == "experiences" else target_world(split, index, changed))
                scratch_rate = None
                if tasks_b is not None:
                    fresh = ModelAgent(seed)
                    for item, op in pairs:
                        fresh.observe(item, op, env_b.apply(item, op))
                    scratch_rate = frozen_check(fresh, env_b, tasks_b, depth)
                for replay_count in replays:
                    agent, tally = ModelAgent(seed), Tally()
                    timing = {"eval_ns": 0, "act_ns": 0, "decisions": 0}
                    for item, op, result in a_obs:
                        _observe(agent, item, op, result, tally); tally.lived += 1
                    before = frozen_check(agent, env_a, tasks_a, depth, timing)
                    if factor == "time":
                        for _ in range(level): pass  # runner sanity: inert idle, no observations
                    for item, op in pairs:
                        _observe(agent, item, op, env_b.apply(item, op), tally); tally.lived += 1
                    new_rate_pre = None
                    if tasks_b is not None:
                        new_rate_pre = frozen_check(agent, env_b, tasks_b, depth, timing)
                    if replay_count:
                        rng = random.Random(derive_seed("w3-replay", split, index, seed))
                        for item, op, result in rng.sample(a_obs, min(replay_count, len(a_obs))):
                            _observe(agent, item, op, result, tally); tally.replays += 1
                    if tasks_b is not None and replay_count:
                        new_rate_post = frozen_check(agent, env_b, tasks_b, depth, timing)
                    else:
                        new_rate_post = new_rate_pre
                    after = frozen_check(agent, env_a, tasks_a, depth, timing)
                    tally.eval_ns += timing["eval_ns"]
                    tally.act_ns += timing["act_ns"]
                    tally.decisions += timing["decisions"]
                    loss = before - after if before is not None and after is not None else None
                    trained_fails = new_rate_pre is not None and new_rate_pre < TARGET
                    scratch_learns = scratch_rate is not None and scratch_rate >= TARGET
                    scratch_fails = scratch_rate is not None and scratch_rate < TARGET
                    rows.append({
                        "world": index, "seed": seed, "factor": factor, "level": level,
                        "idle_steps": level if factor == "time" else 0,
                        "runner_sanity": factor == "time", "source_experiences": source,
                        "new_experiences": new_count, "replays_requested": replay_count,
                        "interference_changed": changed if factor == "interference" else None,
                        "old_before": before, "old_after": after, "loss": loss,
                        "loss_shown": loss is not None and loss >= INCONCLUSIVE,
                        "new_rate_pre": new_rate_pre, "new_rate_post": new_rate_post,
                        "scratch_new_rate": scratch_rate,
                        "scratch_learns": scratch_learns,
                        "failure_to_learn": trained_fails and scratch_learns,
                        "new_task_inconclusive": trained_fails and scratch_fails,
                        **agent_memory(agent), **tally.row()})
    summary = []
    groups = ([("time", level, 0, 0) for level in times]
              + [("experiences", level, level, 8) for level in experiences]
              + [("interference", level, interference_count, level) for level in interference])
    for factor, level, new_count, changed in groups:
        for replay_count in replays:
            sel = [r for r in rows if r["factor"] == factor and r["level"] == level
                   and r["replays_requested"] == replay_count]
            losses = [r["loss"] for r in sel if r["loss"] is not None]
            loss_median = median(losses)
            old_after_min, old_after_max = _span([r["old_after"] for r in sel])
            pre_min, pre_max = _span([r["new_rate_pre"] for r in sel])
            post_min, post_max = _span([r["new_rate_post"] for r in sel])
            scratch_min, scratch_max = _span([r["scratch_new_rate"] for r in sel])
            summary.append({
                "factor": factor, "level": level, "runs": len(sel), "replays_requested": replay_count,
                "runner_sanity": factor == "time",
                "new_experiences": 0 if factor == "time" else new_count,
                "interference_changed": changed if factor == "interference" else None,
                "old_before_median": median([r["old_before"] for r in sel]),
                "old_after_median": median([r["old_after"] for r in sel]),
                "old_after_min": old_after_min, "old_after_max": old_after_max,
                "loss_median": loss_median,
                "loss_fraction": (sum(r["loss_shown"] for r in sel) / len(sel)) if sel else None,
                "loss_shown": loss_median is not None and loss_median >= INCONCLUSIVE,
                "new_rate_pre_median": median([r["new_rate_pre"] for r in sel if r["new_rate_pre"] is not None]),
                "new_rate_pre_min": pre_min, "new_rate_pre_max": pre_max,
                "new_rate_post_median": median([r["new_rate_post"] for r in sel if r["new_rate_post"] is not None]),
                "new_rate_post_min": post_min, "new_rate_post_max": post_max,
                "scratch_new_rate_median": median([r["scratch_new_rate"] for r in sel
                                                   if r["scratch_new_rate"] is not None]),
                "scratch_new_rate_min": scratch_min, "scratch_new_rate_max": scratch_max,
                "failure_to_learn": sum(r["failure_to_learn"] for r in sel),
                "new_task_inconclusive": sum(r["new_task_inconclusive"] for r in sel),
                "lived_median": median([r["lived"] for r in sel]),
                "replays_median": median([r["replays"] for r in sel]),
                "updates_median": median([r["updates"] for r in sel]),
                "learn_cpu_us_median": median([r["learn_cpu_us"] for r in sel]),
                "act_cpu_us_median": median([r["act_cpu_us"] for r in sel]),
                "eval_cpu_us_median": median([r["eval_cpu_us"] for r in sel]),
                "state_bytes_median": median([r["state_bytes"] for r in sel])})
    loss_shown = any(row["loss_shown"] for row in summary)
    return {"protocol": "w3-retention", "split": split, "worlds": worlds, "seeds": list(seeds),
            "source": source, "tasks": tasks, "depth": depth, "time_arm": TIME_NOTE,
            "factors": {"time": list(times), "experiences": list(experiences),
                        "interference": list(interference)},
            "interference_count": interference_count, "replays": list(replays),
            "replay_cap": REPLAY_CAP, "target": TARGET, "loss_threshold": INCONCLUSIVE,
            "loss_shown": loss_shown, "consolidation_justified": loss_shown,
            "manifest": manifest(commit, dirty, image), "peak_rss_kib": peak_rss_kib(),
            "rows": rows, "summary": summary}


def main(argv=None):
    """CLI for the W3 retention protocol; refusals never write the output file."""
    defaults = {"--split": "val", "--worlds": 6, "--seeds": "0,1,2", "--source": SOURCE,
                "--tasks": 2, "--depth": DEPTH, "--times": "0,64,256",
                "--experiences": "0,8,16,32,64", "--interference": "0,2,4,8", "--replays": "0,32",
                "--interference-count": INTERFERENCE_N, "--commit": UNKNOWN, "--dirty": UNKNOWN,
                "--image": UNKNOWN}
    return run_cli("python -m lab.skill_retention", defaults, lambda a: evaluate(
        a.split, a.worlds, ints(a.seeds), a.source, a.tasks, a.depth, ints(a.times),
        ints(a.experiences), ints(a.interference), ints(a.replays), a.interference_count,
        a.commit, a.dirty, a.image), argv)


if __name__ == "__main__":
    raise SystemExit(main())
