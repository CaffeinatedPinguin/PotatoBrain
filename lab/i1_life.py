"""I1 one-resident uninterrupted-life harness: val pilot for stages 1-3.

One ``Resident`` object holds both existing components for one uninterrupted
life: ``skill_i0.I0Agent`` around ``TrackedContext``/``ModelAgent``/``TrueRules``
or ``RandomI0`` for transition knowledge and skill A, and the existing
``e5a_voi`` agents for information choice (skill B).  Stages 4-6 are registered
in ``docs/experiments/i1-protocol.md`` and not run here.  Variants share stream,
worlds, seeds, task/episode budgets and counters; only the resident component
composition or prior life differs.  ``ceiling`` is a marked evaluation-only
oracle.  ``test`` is refused.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import resource
import sys
import time
from pathlib import Path

from lab import e5a_voi, skill_i0
from lab.env import SPLITS
from lab.e5a_voi import (AlwaysAgent, CheapestOnceAgent, LearnedVoiAgent, NeverAgent,
                         PrivilegedVoiAgent, ScriptedVoiAgent, ThresholdAgent)
from lab.i1_env import (A_ASSESS, A_TASKS, B_ASSESS, B_EPISODES, DEPTH, HELDOUT,
                        KNOWLEDGE, EpisodeSlice, a_tasks, heldout_pairs,
                        knowledge_stream, world)
from lab.skill_agents import ModelAgent
from lab.skill_belief import TrackedContext
from lab.skill_eval import _median
from lab.skill_i0 import (I0Agent, RandomI0, TrueRules, _checkpoint, _memory_stats,
                          _observe, _play_task, _reverse)

VARIANTS = ("resident", "overwrite", "scratch", "no_voi", "always", "threshold",
            "cheapest_once", "scripted", "random", "ceiling")
UNKNOWN = "unknown"
STAT_KEYS = ("lived", "delivered", "updates", "predictions")
VOI_BLOCK = 5


class RandomVoi:
    """Uniform random valid VOI action; floor control with no model."""
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def reset(self):
        pass

    def act(self, observation):
        return self.rng.randrange(len(e5a_voi.ACTIONS))

    def observe(self, reward, done):
        pass

    def memory_size(self):
        return 0


class FrozenVoi:
    """Assessment wrapper: acts with a fixed agent state, never updates memory."""
    def __init__(self, agent):
        self._agent = agent

    def reset(self):
        self._agent.reset()

    def act(self, observation):
        return self._agent.act(observation)

    def observe(self, reward, done):
        pass

    def memory_size(self):
        return self._agent.memory_size() if hasattr(self._agent, "memory_size") else 0

    def __getattr__(self, name):
        return getattr(self._agent, name)


def _transition_agent(name: str, env, seed: int):
    if name == "random":
        return RandomI0(seed)
    if name == "ceiling":
        return I0Agent(TrueRules(env), seed)
    model = ModelAgent(seed) if name == "overwrite" else TrackedContext(seed)
    return I0Agent(model, seed)


def _voi_agent(name: str, seed: int):
    if name in ("resident", "overwrite", "scratch"):
        return LearnedVoiAgent(seed)
    if name == "no_voi":
        return NeverAgent()
    if name == "always":
        return AlwaysAgent()
    if name == "threshold":
        return ThresholdAgent()
    if name == "cheapest_once":
        return CheapestOnceAgent()
    if name == "scripted":
        return ScriptedVoiAgent()
    if name == "random":
        return RandomVoi(seed)
    if name == "ceiling":
        return PrivilegedVoiAgent()
    raise ValueError(f"unknown variant {name!r}")


class Resident:
    """One resident object: both persistent components carried through stages 1-3."""
    def __init__(self, name: str, env, seed: int):
        self.name = name
        self.env = env
        self.seed = seed
        self.transition = _transition_agent(name, env, seed)
        self.voi = _voi_agent(name, seed)
        self.stages: list[str] = []


def _counts(agent):
    stats = getattr(agent, "stats", {})
    return {key: int(stats.get(key, 0)) for key in STAT_KEYS}


def _delta(before, after):
    return {key: after[key] - before[key] for key in STAT_KEYS}


def _replays(agent):
    return int(getattr(getattr(agent, "model", None), "replays", 0))


def _stage1(resident: Resident, env, stream, heldout, learn: bool = True):
    """Deliver knowledge observations; report lived/delivered/updated and held-out accuracy."""
    agent = resident.transition
    before, replay0, meter = _counts(agent), _replays(agent), []
    if learn:
        for item, op in stream:
            started = time.process_time_ns()
            result = env.apply(item, op)
            if hasattr(agent, "stats"):
                agent.stats["lived"] += 1
            _observe(agent, item, op, result)
            meter.append(time.process_time_ns() - started)
    hits = 0
    for item, op in heldout:
        started = time.process_time_ns()
        predicted = agent.predict(item, op)
        meter.append(time.process_time_ns() - started)
        hits += int(predicted == env.apply(item, op))
    out = _delta(before, _counts(agent))
    out.update({
        "held_pairs": len(heldout),
        "acquired_hits": hits,
        "knowledge_accuracy": hits / len(heldout) if heldout else None,
        "replays": _replays(agent) - replay0,
        "cpu_us": sum(meter) / 1000.0,
    })
    resident.stages.append("stage1")
    return out


def _stage2(resident: Resident, env, task_list, reverse):
    agent = resident.transition
    before, replay0, meter = _counts(agent), _replays(agent), []
    solved = experiences = ticks = actions = 0
    for task in task_list:
        one = _play_task(agent, env, task, reverse, True, meter)
        solved += int(one["solved"])
        experiences += one["experiences"]
        ticks += one["ticks"]
        actions += one["actions"]
    out = _delta(before, _counts(agent))
    out.update({
        "tasks": len(task_list),
        "solved": solved,
        "solved_rate": solved / len(task_list) if task_list else None,
        "experiences": experiences,
        "ticks": ticks,
        "actions": actions,
        "replays": _replays(agent) - replay0,
        "cpu_us": sum(meter) / 1000.0,
    })
    resident.stages.append("stage2")
    return out


def _run_voi(agent, env, split: str, episodes: int, block: int = VOI_BLOCK):
    """Run existing VOI agents on one episode slice; count ticks/updates per episode."""
    total_ticks = total_updates = timeouts = 0
    success = net = info_cost = probes = unnecessary = 0.0
    act_ns = train_ns = memory = 0
    records = []
    for position in range(episodes):
        episode = env.episode(split, position)
        session = episode.begin()
        if getattr(agent, "scripted", False):
            agent.set_reliabilities(episode.reliabilities)
        if getattr(agent, "privileged", False):
            agent.set_episode(episode)
        agent.reset()
        start_updates, start_train = getattr(agent, "updates", 0), getattr(agent, "train_ns", 0)
        belief, ticks = e5a_voi.PRIOR, 0
        probes_ep = cost_ep = unnec_ep = 0
        chosen, reward, done, peak = None, 0, False, 0
        while not done:
            observation = session.observation()
            started = time.process_time_ns()
            action = agent.act(observation)
            act_ns += time.process_time_ns() - started
            if action < e5a_voi.CHOOSE:
                obj, prop = divmod(action, e5a_voi.P)
                q = episode.reliabilities[prop]
                if e5a_voi._voi_gain(belief, obj, q, episode.costs[prop]) <= 1e-9:
                    unnec_ep += 1
                result = episode.signals[action]
                belief = e5a_voi._update_belief(belief, obj, q, result)
                probes_ep += 1
                cost_ep += episode.costs[prop]
            else:
                chosen = action - e5a_voi.CHOOSE
            reward, done = session.step(action)
            agent.observe(reward, done)
            ticks += 1
            if hasattr(agent, "memory_size"):
                peak = max(peak, int(agent.memory_size()))
        success_ep = int(chosen == episode.hidden)
        updates = getattr(agent, "updates", 0) - start_updates
        train_ns += getattr(agent, "train_ns", 0) - start_train
        timeout = int(chosen is None)
        total_ticks += ticks
        total_updates += updates
        timeouts += timeout
        success += success_ep
        net += reward
        info_cost += cost_ep
        probes += probes_ep
        unnecessary += unnec_ep
        memory += peak
        records.append({"success": success_ep, "net": reward, "info_cost": cost_ep,
                        "probes": probes_ep, "unnecessary": unnec_ep, "ticks": ticks,
                        "updates": updates, "timeout": timeout})
    curve = []
    for start in range(0, len(records), block):
        chunk = records[start:start + block]
        count = len(chunk)
        curve.append({"episodes": count,
                      "success": sum(r["success"] for r in chunk) / count,
                      "probes": sum(r["probes"] for r in chunk) / count,
                      "updates": sum(r["updates"] for r in chunk)})
    early = curve[0] if curve else None
    late = curve[-1] if curve else None
    return {
        "episodes": episodes,
        "success": success / episodes if episodes else None,
        "net": net / episodes if episodes else None,
        "info_cost": info_cost / episodes if episodes else None,
        "probes": probes / episodes if episodes else None,
        "unnecessary_probes": unnecessary / episodes if episodes else None,
        "ticks_mean": total_ticks / episodes if episodes else None,
        "experiences": total_ticks, "lived": total_ticks, "delivered": total_ticks,
        "updates": total_updates, "replays": int(getattr(agent, "replays", 0)),
        "cpu_us": (act_ns + train_ns) / 1000.0,
        "act_cpu_us": act_ns / 1000.0,
        "train_cpu_us": train_ns / 1000.0,
        "timeouts": timeouts,
        "memory_size": memory / episodes if episodes else 0.0,
        "curve": curve,
        "curve_early_success": early["success"] if early else None,
        "curve_late_success": late["success"] if late else None,
        "curve_early_updates": early["updates"] if early else None,
        "curve_late_updates": late["updates"] if late else None,
    }


def _stage3(resident: Resident, life_env, assess_env, split: str,
            episodes: int, assess_episodes: int):
    voi = resident.voi
    result = _run_voi(voi, life_env, split, episodes)
    after = _run_voi(FrozenVoi(copy.deepcopy(voi)), assess_env, split, assess_episodes)
    fresh = _run_voi(FrozenVoi(_voi_agent(resident.name, resident.seed)),
                     assess_env, split, assess_episodes)
    result.update({
        "assess_episodes": assess_episodes,
        "assess_success_fresh": fresh["success"],
        "assess_success_after": after["success"],
        "assess_net_fresh": fresh["net"],
        "assess_net_after": after["net"],
    })
    resident.stages.append("stage3")
    return result


def _memory(resident: Resident):
    stats = dict(_memory_stats(resident.transition))
    counts = getattr(resident.voi, "counts", None)
    return {
        "transition": stats,
        "voi": {
            "counts": (sum(int(n) for _, n in counts)
                       if isinstance(counts, (list, tuple)) else 0),
            "memory_size": (int(resident.voi.memory_size())
                            if hasattr(resident.voi, "memory_size") else 0),
        },
    }


def _peak_rss_kib():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value // 1024 if sys.platform == "darwin" else value)


def _run_stages(resident, env, index, split, stream, heldout, life_tasks,
                assess_tasks, reverse, life_b, assess_b):
    s1 = _stage1(resident, env, stream, heldout, learn=(resident.name != "scratch"))
    s2 = _stage2(resident, env, life_tasks, reverse)
    s2["assess_tasks"] = len(assess_tasks)
    s2["assess_after"] = _checkpoint(resident.transition, env, assess_tasks, reverse)
    s2["assess_after_hits"] = int(round(s2["assess_after"] * len(assess_tasks)))
    s2["assess_fresh"] = _checkpoint(
        _transition_agent(resident.name, env, resident.seed), env, assess_tasks, reverse)
    s2["assess_fresh_hits"] = int(round(s2["assess_fresh"] * len(assess_tasks)))
    s3 = _stage3(resident, life_b, assess_b, split, B_EPISODES, B_ASSESS)
    return {
        "variant": resident.name, "world": index, "seed": resident.seed,
        "scripted": resident.name == "scripted",
        "privileged": resident.name == "ceiling",
        "stages_run": list(resident.stages),
        "stage1": s1, "stage2": s2, "stage3": s3,
        "memory": _memory(resident),
        "cpu_us": s1["cpu_us"] + s2["cpu_us"] + s3["cpu_us"],
        "replays": s1["replays"] + s2["replays"] + s3["replays"],
    }


def evaluate(split: str, worlds: int = 10, seeds=(0, 1, 2), variants=VARIANTS,
             commit: str = UNKNOWN, dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, variants = tuple(seeds), tuple(variants)
    if (worlds < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds)
            or not variants or any(name not in VARIANTS for name in variants)):
        raise ValueError("worlds must be positive, seeds integers and variants known")
    started = time.process_time()
    rows = []
    for index in range(worlds):
        env = world(split, index)
        stream = knowledge_stream(split, index, KNOWLEDGE)
        heldout = heldout_pairs(split, index, HELDOUT)
        pool = a_tasks(split, index, A_TASKS + A_ASSESS, env.rules)
        life_tasks, assess_tasks = pool[:A_TASKS], pool[A_TASKS:A_TASKS + A_ASSESS]
        reverse = _reverse(env.rules)
        base_voi, stride = e5a_voi.E5aVoi("standard"), B_EPISODES + B_ASSESS
        life_b = EpisodeSlice(base_voi, index * stride)
        assess_b = EpisodeSlice(base_voi, index * stride + B_EPISODES)
        for seed in seeds:
            for name in variants:
                resident = Resident(name, env, seed)
                rows.append(_run_stages(resident, env, index, split, stream, heldout,
                                        life_tasks, assess_tasks, reverse, life_b, assess_b))
    summary = []
    for name in variants:
        for seed in seeds:
            group = [row for row in rows
                     if row["variant"] == name and row["seed"] == seed]
            entry = {"variant": name, "seed": seed, "runs": len(group),
                     "scripted": name == "scripted", "privileged": name == "ceiling"}

            def median(field):
                values = []
                for row in group:
                    value = row
                    for part in field.split("."):
                        value = value.get(part) if isinstance(value, dict) else None
                    if value is not None:
                        values.append(value)
                return _median(values)

            for stage_key in ("stage1", "stage2", "stage3"):
                keys = sorted({key for row in group for key in row[stage_key]})
                entry[stage_key] = {}
                for key in keys:
                    values = [row[stage_key].get(key) for row in group]
                    if all(value is None or isinstance(value, (int, float, bool))
                           for value in values):
                        entry[stage_key][key] = median(f"{stage_key}.{key}")
            entry["memory"] = {
                "transition": {key: median(f"memory.transition.{key}")
                               for key in sorted({k for row in group
                                                  for k in row["memory"]["transition"]})},
                "voi": {key: median(f"memory.voi.{key}")
                        for key in sorted({k for row in group
                                           for k in row["memory"]["voi"]})},
            }
            entry["cpu_us"] = median("cpu_us")
            entry["replays"] = median("replays")
            summary.append(entry)
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "variants": list(variants), "privileged": ["ceiling"], "scripted": ["scripted"],
        "stages": ["stage1", "stage2", "stage3"],
        "settings": {"knowledge": KNOWLEDGE, "heldout": HELDOUT,
                     "a_tasks": A_TASKS, "a_assess": A_ASSESS, "depth": DEPTH,
                     "b_episodes": B_EPISODES, "b_assess": B_ASSESS,
                     "voi_block": VOI_BLOCK, "task_actions": skill_i0.TASK_ACTIONS,
                     "task_ticks": skill_i0.TASK_TICKS},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started, "peak_rss_kib": _peak_rss_kib(),
        "rows": rows, "summary": summary,
    }


def _f(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _world_rows(report, variant, seed):
    return sorted((row for row in report["rows"]
                   if row["variant"] == variant and row["seed"] == seed),
                  key=lambda row: row["world"])


def _world_counts(report, variant, seed):
    rows = _world_rows(report, variant, seed)
    life = ",".join(f"{r['stage2']['solved']}/{r['stage2']['tasks']}" for r in rows)
    after = ",".join(f"{r['stage2']['assess_after_hits']}/{r['stage2']['assess_tasks']}"
                     for r in rows)
    bsucc = ",".join(f"{r['stage3']['success']:.2f}" for r in rows)
    return life, after, bsucc


def _curve_string(report, variant, seed):
    rows = _world_rows(report, variant, seed)
    blocks = max((len(r["stage3"]["curve"]) for r in rows), default=0)
    values = []
    for index in range(blocks):
        block = [r["stage3"]["curve"][index]["success"] for r in rows
                 if index < len(r["stage3"]["curve"])]
        values.append(_f(_median(block), 2))
    return "->".join(values)


def render_report(report: dict) -> str:
    """Small deterministic renderer from the report JSON (tables for the doc)."""
    lines = [
        f"split={report['split']} worlds={report['worlds']} "
        f"seeds={report['seeds']} variants={report['variants']}",
        "| variant | seed | k_acc | k_lived | k_del | k_upd | k_pred | k_rep | "
        "A_solved | A_after | A_fresh | A_exp | A_upd | A_pred | A_rep | A_cpu_us |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        k, a = row["stage1"], row["stage2"]
        lines.append(
            f"| {row['variant']} | {row['seed']} | {_f(k['knowledge_accuracy'])} | "
            f"{k['lived']:.0f} | {k['delivered']:.0f} | {k['updates']:.0f} | "
            f"{k['predictions']:.0f} | {k['replays']:.0f} | {_f(a['solved_rate'])} | "
            f"{_f(a['assess_after'])} | {_f(a['assess_fresh'])} | "
            f"{a['experiences']:.0f} | {a['updates']:.0f} | {a['predictions']:.0f} | "
            f"{a['replays']:.0f} | {a['cpu_us']:.1f} |")
    lines += [
        "",
        "| variant | seed | B_success | B_net | B_cost | B_probes | B_unnec | "
        "B_exp | B_upd | B_timeouts | B_after | B_fresh | B_early | B_late | B_curve | B_cpu_us |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        b = row["stage3"]
        lines.append(
            f"| {row['variant']} | {row['seed']} | {_f(b['success'])} | {_f(b['net'], 2)} | "
            f"{_f(b['info_cost'], 2)} | {b['probes']:.2f} | {b['unnecessary_probes']:.2f} | "
            f"{b['experiences']:.0f} | {b['updates']:.0f} | {b['timeouts']:.0f} | "
            f"{_f(b['assess_success_after'])} | {_f(b['assess_success_fresh'])} | "
            f"{_f(b['curve_early_success'])} | {_f(b['curve_late_success'])} | "
            f"{_curve_string(report, row['variant'], row['seed'])} | {b['cpu_us']:.1f} |")
    lines += [
        "",
        "| variant | seed | cpu_us | replays | contexts | obs | rules | log | "
        "voi_counts | voi_memory |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        m = row["memory"]
        t, v = m["transition"], m["voi"]
        lines.append(
            f"| {row['variant']} | {row['seed']} | {row['cpu_us']:.1f} | "
            f"{row['replays']:.0f} | {t['contexts']:.1f} | {t['observations']:.1f} | "
            f"{t['rules']:.1f} | {t['log']:.1f} | {v['counts']:.0f} | "
            f"{v['memory_size']:.1f} |")
    lines += [
        "",
        "Per-world lists (world order): A life solved/tasks, A held-out after hits/tasks, "
        "B life success.",
        "",
        "| variant | seed | A_life_worlds | A_after_worlds | B_success_worlds |",
        "|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        life, after, bsucc = _world_counts(report, row["variant"], row["seed"])
        lines.append(f"| {row['variant']} | {row['seed']} | {life} | {after} | {bsucc} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.i1_life", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        report = evaluate(
            args.split, args.worlds,
            [int(part) for part in args.seeds.split(",") if part.strip()],
            [part.strip() for part in args.variants.split(",") if part.strip()],
            args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.i1_life: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
