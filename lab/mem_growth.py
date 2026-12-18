"""MEM1 memory-growth study of the current resident on ``val`` (not citable).

Reuses the existing I1e default ``minimal`` resident (shared ``LatentModel``,
``GapVoiAcquirer``, ``LearnedVoiAgent``) as the current organism, the existing
``current`` (``TrackedContext``) as a strong control and the marked true-rules
``ceiling`` as a privileged fixed-knowledge reference.  One uninterrupted resident
runs 1x/4x/16x stage cycles (existing ``lab.perf_life._I1DRunner.run``) in stable,
cyclic and variable worlds.  Per checkpoint it reports persistent model, planning
transient, serialization save/restore cost, prediction cost, RSS and tracemalloc,
per-structure entries (contexts, log, model, cache, plans, counters) and CPU per
tick; slopes per structure over experiences with per-world ranges classify growth
as bounded, sublinear or linear.  No resident algorithm is changed; ``test`` is
refused by API and CLI before output.
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import platform
import subprocess
import sys
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from lab import i1_env, i1_life, long_life, perf_life, skill_latent
from lab.env import SPLITS

REGIMES = ("stable", "cyclic", "variable")
AGENT_VARIANTS = ("minimal", "current")
CEILING_VARIANT = "ceiling"
VARIANTS = AGENT_VARIANTS + (CEILING_VARIANT,)
LIFE_LENGTHS = (1, 4, 16)
DEFAULT_WORLDS = 3
DEFAULT_SEEDS = (0,)
PREDICT_PAIRS = 64
UNKNOWN = "unknown"
SLOPE_FIELDS = (
    "state_bytes", "persistent_bytes", "voi_bytes", "planning_bytes",
    "contexts", "log", "model_entries", "model_pending", "cache",
    "plan_entries", "stage_log", "skills", "trajectories", "voi_memory_size",
    "experiences", "delivered", "own", "updates", "replays", "predictions",
    "model_tick", "cause_weight", "switches", "creates", "rejections",
    "cpu_resident_us_per_tick", "cpu_process_us_per_tick",
    "cpu_us_mean", "cpu_us_p95", "cpu_us_max",
    "predict_cpu_us_mean", "predict_cpu_us_max",
    "rss_current_kib", "rss_peak_kib", "rss_delta_kib",
    "python_current_bytes", "python_peak_bytes",
    "state_save_cpu_ms", "state_restore_cpu_ms",
)


def world_index(regime, world, cycle, worlds):
    """World index for a zero-based cycle: stable, alternating cyclic or new variable."""
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}; available: {', '.join(REGIMES)}")
    if regime == "stable":
        return world
    if regime == "cyclic":
        return world + (cycle % 2) * worlds
    return world + cycle * worlds


def _plan_entries(agent):
    thinker = getattr(agent, "thinker", None)
    if thinker is None:
        return 0
    total = (len(getattr(thinker, "plan", ()) or ())
             + len(getattr(thinker, "plan_predictions", ()) or ())
             + len(getattr(thinker, "pending_verify", ()) or ()))
    search = getattr(thinker, "search", None)
    if search is not None:
        total += (len(getattr(search, "paths", {}) or {})
                  + len(getattr(search, "queue", ()) or ())
                  + len(getattr(search, "predictions", {}) or {}))
    return total


def _pickle_size(value):
    try:
        return len(pickle.dumps(value))
    except Exception:
        return None


def _python_bytes(obj, seen=None):
    """Python object size (sys.getsizeof traversal), separate from OS RSS."""
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    total = sys.getsizeof(obj)
    if isinstance(obj, dict):
        for key, value in obj.items():
            total += _python_bytes(key, seen) + _python_bytes(value, seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            total += _python_bytes(item, seen)
    elif isinstance(obj, (str, bytes, bytearray, int, float, bool, type(None))):
        return total
    elif isinstance(obj, (types.ModuleType, type, types.FunctionType,
                          types.BuiltinFunctionType, types.MethodType)):
        return 0
    elif hasattr(obj, "__dict__"):
        total += _python_bytes(vars(obj), seen)
    return total


def _structures(resident):
    model = getattr(resident.transition, "model", None)
    mem = skill_latent._memory(model) if model is not None else {}
    contexts = (len(model.causes) if hasattr(model, "causes")
                else len(model.models) if hasattr(model, "models") else 0)
    sf = getattr(resident, "sf", None)
    stats = getattr(resident.transition, "stats", {})
    voi = resident.voi
    causes = getattr(model, "causes", ()) or ()
    voi_updates = int(getattr(voi, "updates", 0) or 0)
    return {
        "contexts": contexts,
        "log": int(mem.get("log", 0) or 0),
        "model_entries": int(mem.get("pairs", 0) or 0),
        "model_pending": int(mem.get("extra", 0) or 0),
        "cache": (len(getattr(sf, "_cache", {})) if sf is not None else 0),
        "plan_entries": _plan_entries(resident.transition),
        "stage_log": len(getattr(resident, "stages", ()) or ()),
        "skills": len(getattr(resident.transition, "skills", ()) or ()),
        "trajectories": len(getattr(resident, "skill_trajectories", ()) or ()),
        "voi_memory_size": (int(voi.memory_size()) if hasattr(voi, "memory_size")
                            else 0),
        "experiences": int(stats.get("lived", 0)),
        "delivered": int(stats.get("delivered", 0)),
        "own": int(stats.get("own", 0)),
        "updates": int(stats.get("updates", 0)) + voi_updates,
        "replays": int(getattr(model, "replays", 0) or 0),
        "predictions": int(stats.get("predictions", 0)),
        "model_tick": int(getattr(model, "tick", 0) or 0),
        "cause_weight": int(sum(getattr(cause, "weight", 0) for cause in causes)),
        "switches": int(getattr(model, "switches", 0) or 0),
        "creates": int(getattr(model, "creates", 0) or 0),
        "rejections": int(getattr(model, "rejected", 0) or 0),
    }


def _predict_probe(resident, pairs):
    snap = resident.transition.model
    if snap is None:
        return perf_life._cpu_stats([])
    import copy
    probe = copy.deepcopy(snap)
    samples = []
    for item, op in pairs:
        started = time.process_time_ns()
        probe.predict(item, op)
        samples.append(time.process_time_ns() - started)
    return perf_life._cpu_stats(samples)


def _checkpoint(resident, pairs, cycle, ticks, baseline_rss, cycle_cpu_ms,
                resident_cpu_ms, real_ticks, samples, python_peak=0):
    gc.collect()
    rss = perf_life._rss()
    python_current = _python_bytes(resident)
    stored_peak = max(python_peak, python_current)
    state = perf_life._save_state_bytes_i1d(resident)
    prediction = _predict_probe(resident, pairs)
    cpu = perf_life._cpu_stats(samples)
    structures = _structures(resident)
    model = getattr(resident.transition, "model", None)
    record = {
        "cycle": cycle, "ticks": ticks, "cycle_ticks": real_ticks,
        "cycle_cpu_ms": cycle_cpu_ms, "resident_cpu_ms": resident_cpu_ms,
        "cycle_cpu_us_mean": cpu["mean"], "cycle_cpu_us_p95": cpu["p95"],
        "cycle_cpu_us_p99": cpu["p99"], "cycle_cpu_us_max": cpu["max"],
        "cycle_cpu_samples": cpu["samples"],
        "cpu_us_mean": cpu["mean"], "cpu_us_p95": cpu["p95"],
        "cpu_us_p99": cpu["p99"], "cpu_us_max": cpu["max"],
        "cpu_resident_us_per_tick": (resident_cpu_ms * 1000.0 / real_ticks
                                     if real_ticks else None),
        "cpu_process_us_per_tick": (cycle_cpu_ms * 1000.0 / real_ticks
                                    if real_ticks else None),
        "predict_cpu_us_mean": prediction["mean"],
        "predict_cpu_us_p95": prediction["p95"],
        "predict_cpu_us_max": prediction["max"],
        "state_bytes": state["state_size_bytes"],
        "persistent_bytes": long_life._model_bytes(model),
        "voi_bytes": _pickle_size(resident.voi),
        "planning_bytes": long_life._planning_bytes(resident.transition),
        "state_save_cpu_ms": state["state_save_cpu_ms"],
        "state_restore_cpu_ms": state["state_restore_cpu_ms"],
        "state_save_wall_s": state["state_save_wall_s"],
        "state_restore_wall_s": state["state_restore_wall_s"],
        "state_restore_ok": state["state_restore_ok"],
        "rss_current_kib": rss["rss_current_kib"],
        "rss_peak_kib": rss["rss_peak_kib"],
        "rss_delta_kib": max(0, rss["rss_peak_kib"] - baseline_rss),
        "python_current_bytes": python_current, "python_peak_bytes": stored_peak,
        **structures,
    }
    return record


def _ols(points):
    if len(points) < 2:
        return None
    n = len(points)
    sx = sum(x for x, _ in points)
    sy = sum(y for _, y in points)
    sxx = sum(x * x for x, _ in points)
    sxy = sum(x * y for x, y in points)
    denom = n * sxx - sx * sx
    if denom == 0:
        return None
    return (n * sxy - sx * sy) / denom


def _classify(slope_first, slope_second, ratio):
    if slope_second is None:
        return "unmeasured"
    if slope_second <= 0:
        return "bounded"
    if slope_first is None or slope_first <= 0:
        return "unbounded_linear"
    return "unbounded_linear" if ratio is not None and ratio >= 0.5 else "unbounded_sublinear"


def _slopes(checkpoints, metrics):
    def x_value(entry, use_exp):
        value = entry.get("experiences") if use_exp else entry.get("ticks")
        return float(value or 0) / 1000.0

    use_exp = bool(checkpoints) and (
        checkpoints[-1].get("experiences", 0) - checkpoints[0].get("experiences", 0)) > 0
    max_cycle = max((entry["cycle"] for entry in checkpoints), default=0)
    split_cycle = 4 if max_cycle >= 4 else max(1, max_cycle // 2)
    out = {}
    for metric in metrics:
        points = [(entry["cycle"], x_value(entry, use_exp), entry.get(metric))
                  for entry in checkpoints
                  if isinstance(entry.get(metric), (int, float))
                  and not isinstance(entry.get(metric), bool)]
        if len(points) < 2:
            out[metric] = {"slope_first": None, "slope_second": None,
                           "ratio": None, "delta": None, "verdict": "unmeasured",
                           "x_basis": "experiences_per_1000" if use_exp else "ticks_per_1000"}
            continue
        first = [(x, y) for cycle, x, y in points if cycle <= split_cycle]
        second = [(x, y) for cycle, x, y in points if cycle >= split_cycle]
        slope_first = _ols(first) if len(first) >= 2 else None
        slope_second = _ols(second) if len(second) >= 2 else None
        ratio = (slope_second / slope_first
                 if slope_first not in (None, 0) and slope_first > 0 and slope_second is not None
                 else None)
        by_cycle = {cycle: value for cycle, _, value in points}
        delta = (by_cycle[max(by_cycle)] - by_cycle[split_cycle]
                 if split_cycle in by_cycle else None)
        out[metric] = {
            "slope_first": slope_first, "slope_second": slope_second,
            "ratio": ratio, "delta": delta,
            "verdict": _classify(slope_first, slope_second, ratio),
            "x_basis": "experiences_per_1000" if use_exp else "ticks_per_1000",
        }
    return out


def _task_rates(stages):
    s2, s3 = stages.get("stage2", {}), stages.get("stage3", {})
    s5, s6 = stages.get("stage5", {}), stages.get("stage6", {})
    return {
        "stage2_solved_rate": s2.get("solved_rate"),
        "stage3_success": s3.get("success"),
        "stage5_unchanged": s5.get("unchanged_accuracy"),
        "stage5_changed": s5.get("changed_accuracy"),
        "stage6_after_rate": s6.get("after_solved_rate"),
        "stage6_ceiling_rate": s6.get("ceiling_solved_rate"),
    }


def _run_one(job):
    split, regime, world, seed, variant, worlds, lengths = job
    lengths = tuple(sorted(set(int(length) for length in lengths)))
    cycles = max(lengths)
    started_cpu = time.process_time_ns()
    perf_life._reset_peak()
    baseline_rss = perf_life._rss()["rss_current_kib"]
    index0 = world_index(regime, world, 0, worlds)
    env0 = i1_env.world(split, index0)
    resident = i1_life._i1e_resident(variant, env0, seed)
    pairs = i1_env.knowledge_stream(split, index0, PREDICT_PAIRS)
    checkpoints = []
    ticks = 0
    python_peak = 0
    last_rates = {}
    for cycle in range(1, cycles + 1):
        index = world_index(regime, world, cycle - 1, worlds)
        runner = perf_life._I1DRunner(split, index, seed, 0)
        runner.resident = resident
        if variant == CEILING_VARIANT:
            # Evaluator-only marked ceiling: rebind the true-rules oracle to this cycle's base
            # world because the shared stages leave its env at changed/detour after a cycle.
            resident.transition.model.env = runner.env.rules
        cycle_started = time.process_time_ns()
        samples = runner.run()
        cycle_cpu_ms = (time.process_time_ns() - cycle_started) / 1e6
        real_ticks = int(getattr(runner, "real_ticks", 0) or 0)
        ticks += real_ticks
        resident_cpu_ms = int(getattr(runner, "resident_cpu_ns", 0) or 0) / 1e6
        last_rates = _task_rates(runner.stages)
        entry = _checkpoint(
            resident, pairs, cycle, ticks, baseline_rss, cycle_cpu_ms,
            resident_cpu_ms, real_ticks, samples, python_peak)
        python_peak = entry["python_peak_bytes"]
        checkpoints.append(entry)
    selected = {str(entry["cycle"]): entry for entry in checkpoints
                if entry["cycle"] in lengths}
    trace_keys = ("cycle", "ticks", "experiences", "updates", "state_bytes",
                  "persistent_bytes", "planning_bytes", "contexts", "log",
                  "model_entries", "cache", "plan_entries", "stage_log",
                  "cpu_resident_us_per_tick", "predict_cpu_us_mean",
                  "rss_current_kib", "python_current_bytes")
    trace = [{key: entry.get(key) for key in trace_keys} for entry in checkpoints]
    slopes = _slopes(checkpoints, SLOPE_FIELDS)
    final = checkpoints[-1]
    return {
        "split": split, "regime": regime, "world": world, "seed": seed,
        "variant": variant, "privileged": variant == CEILING_VARIANT,
        "cycles": cycles, "life_lengths": list(lengths), "ticks": ticks,
        "experiences": final["experiences"], "delivered": final["delivered"],
        "own": final["own"], "updates": final["updates"],
        "replays": final["replays"], "predictions": final["predictions"],
        "cpu_s": (time.process_time_ns() - started_cpu) / 1e9,
        "checkpoints": selected, "trace": trace, "slopes": slopes,
        "task_rates": last_rates,
    }


def _world_stat(values):
    values = [value for value in values
              if isinstance(value, (int, float)) and not isinstance(value, bool)]
    if not values:
        return None
    return {"median": median(values), "min": min(values), "max": max(values),
            "n": len(values)}


def _summarize(rows, regimes, variants, lengths):
    summary = []
    cycles = max(lengths)
    for regime in regimes:
        for variant in variants:
            group = [row for row in rows
                     if row["regime"] == regime and row["variant"] == variant]
            if not group:
                continue
            per_world = {}
            for world in sorted({row["world"] for row in group}):
                sub = [row for row in group if row["world"] == world]
                per_world[str(world)] = {
                    metric: {key: median([row["slopes"][metric][key]
                                          for row in sub
                                          if isinstance(row["slopes"][metric][key],
                                                        (int, float))])
                             if any(isinstance(row["slopes"][metric][key], (int, float))
                                    for row in sub) else None
                             for key in ("slope_first", "slope_second", "ratio", "delta")}
                    for metric in SLOPE_FIELDS}
            metrics = {}
            for metric in SLOPE_FIELDS:
                worlds = {world: data[metric] for world, data in per_world.items()}
                class_counts = {}
                for values in worlds.values():
                    verdict = _classify(values["slope_first"], values["slope_second"],
                                        values["ratio"])
                    class_counts[verdict] = class_counts.get(verdict, 0) + 1
                s1 = _world_stat([values["slope_first"] for values in worlds.values()])
                s2 = _world_stat([values["slope_second"] for values in worlds.values()])
                ratio = _world_stat([values["ratio"] for values in worlds.values()])
                delta = _world_stat([values["delta"] for values in worlds.values()])
                med_verdict = _classify(
                    s1["median"] if s1 else None,
                    s2["median"] if s2 else None,
                    ratio["median"] if ratio else None)
                final_values = [row["checkpoints"][str(cycles)].get(metric)
                                for row in group
                                if str(cycles) in row["checkpoints"]]
                metrics[metric] = {
                    "slope_first": s1, "slope_second": s2, "ratio": ratio,
                    "delta": delta, "verdict": med_verdict,
                    "world_classes": class_counts, "final": _world_stat(final_values)}
            summary.append({
                "regime": regime, "variant": variant, "runs": len(group),
                "privileged": variant == CEILING_VARIANT,
                "per_world": per_world, "metrics": metrics,
                "task_rates": {key: _world_stat([row["task_rates"].get(key)
                                                 for row in group])
                               for key in group[0]["task_rates"]}})
    return summary


def evaluate(split, worlds=DEFAULT_WORLDS, seeds=DEFAULT_SEEDS, regimes=REGIMES,
             variants=VARIANTS, lengths=LIFE_LENGTHS, jobs=2, isolate=True,
             commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    if split != "val":
        raise ValueError("only val is allowed; train and test are refused")
    regimes, variants, seeds = tuple(regimes), tuple(variants), tuple(seeds)
    lengths = tuple(sorted(set(int(length) for length in lengths)))
    if (not isinstance(worlds, int) or worlds < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)
            or not regimes or any(name not in REGIMES for name in regimes)
            or not variants or any(name not in VARIANTS for name in variants)
            or not lengths or lengths[0] < 1 or lengths[-1] > 128
            or not isinstance(jobs, int) or jobs < 1
            or not isinstance(isolate, bool)):
        raise ValueError("invalid worlds, seeds, regimes, variants, lengths or jobs")
    jobs_list = [(split, regime, world, seed, variant, worlds, lengths)
                 for regime in regimes for world in range(worlds)
                 for seed in seeds for variant in variants]
    started = time.process_time_ns()
    wall_start = time.perf_counter()
    if isolate:
        if jobs > 1 and len(jobs_list) > 1:
            with ThreadPoolExecutor(max_workers=min(jobs, len(jobs_list))) as pool:
                rows = list(pool.map(_isolated_run, jobs_list))
        else:
            rows = [_isolated_run(job) for job in jobs_list]
    else:
        rows = [_run_one(job) for job in jobs_list]
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "regimes": list(regimes), "variants": list(variants),
        "agent_variants": [name for name in variants if name != CEILING_VARIANT],
        "ceiling_variant": CEILING_VARIANT if CEILING_VARIANT in variants else None,
        "life_lengths": list(lengths), "cycles": max(lengths),
        "privileged": ([CEILING_VARIANT] if CEILING_VARIANT in variants else []),
        "settings": {
            "predict_pairs": PREDICT_PAIRS, "jobs": jobs,
            "environment": {
                "stable": "same world index every cycle",
                "cyclic": "two world indices alternate A/B",
                "variable": "a new world index every cycle"},
            "growth_rule": ("slope per 1000 experiences (ticks if no experience growth); "
                            "first interval cycles 1..4, second cycles 4..max; verdict "
                            "from median across worlds: second slope<=0 bounded, positive "
                            "second ratio>=0.5 linear else sublinear, mixed sign unclear; "
                            "empirical up to 16x, not a proof of infinite boundedness"),
            "cpu_note": "stage-meter samples as in perf_life._I1DRunner; shared host "
                        "-> timings not citable",
            "memory_note": "rss from /proc and python sys.getsizeof object size reported "
                           "separately (tracemalloc disabled in runs, ~5x overhead); "
                           "state_bytes is full resident pickle; persistent_bytes is the "
                           "model pickle; planning_bytes is temporary Thinker/search state",
        },
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version(), "platform": platform.platform()},
        "rows": rows,
        "summary": _summarize(rows, regimes, variants, lengths),
        "cpu_s": (time.process_time_ns() - started) / 1e9,
        "wall_s": time.perf_counter() - wall_start,
    }


def _isolated_run(job):
    split, regime, world, seed, variant, worlds, lengths = job
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "mem_growth_run.json"
        command = [sys.executable, "-m", "lab.mem_growth", "--worker",
                   "--split", split, "--regime", regime, "--world", str(world),
                   "--seed", str(seed), "--variant", variant,
                   "--worlds", str(worlds),
                   "--lengths", ",".join(str(x) for x in lengths),
                   "--out", str(output)]
        proc = subprocess.run(command, capture_output=True, text=True,
                              cwd=str(Path(__file__).resolve().parents[1]))
        if proc.returncode != 0:
            raise RuntimeError(f"mem_growth worker failed: {proc.stderr.strip()}")
        return json.loads(output.read_text(encoding="utf-8"))


def _fmt(value, digits=1):
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(report):
    """Compact markdown tables rendered from the report JSON."""
    lines = [f"split={report['split']} worlds={report['worlds']} "
             f"seeds={report['seeds']} regimes={report['regimes']} "
             f"variants={report['variants']} lengths={report['life_lengths']} "
             f"cycles={report['cycles']}"]
    lines += [
        "| regime | variant | world | x | state B | persist B | plan B | ctx | log | "
        "model | cache | plans | stage log | exp | upd | repl | resid us/tick | "
        "cpu mean/p95/max us | save/restore ms | predict mean/max us | RSS KiB | Py B |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in report["rows"]:
        for length in report["life_lengths"]:
            entry = row["checkpoints"].get(str(length))
            if entry is None:
                continue
            cpu = f"{_fmt(entry['cpu_us_mean'])}/{_fmt(entry['cpu_us_p95'])}/{_fmt(entry['cpu_us_max'])}"
            pred = f"{_fmt(entry['predict_cpu_us_mean'])}/{_fmt(entry['predict_cpu_us_max'])}"
            sr = f"{_fmt(entry['state_save_cpu_ms'], 2)}/{_fmt(entry['state_restore_cpu_ms'], 2)}"
            lines.append(
                f"| {row['regime']} | {row['variant']} | {row['world']} | {length}x | "
                f"{_fmt(entry['state_bytes'], 0)} | {_fmt(entry['persistent_bytes'], 0)} | "
                f"{_fmt(entry['planning_bytes'], 0)} | {_fmt(entry['contexts'])} | "
                f"{_fmt(entry['log'])} | {_fmt(entry['model_entries'])} | "
                f"{_fmt(entry['cache'])} | {_fmt(entry['plan_entries'])} | "
                f"{_fmt(entry['stage_log'])} | {_fmt(entry['experiences'])} | "
                f"{_fmt(entry['updates'])} | {_fmt(entry['replays'])} | "
                f"{_fmt(entry['cpu_resident_us_per_tick'])} | {cpu} | {sr} | {pred} | "
                f"{_fmt(entry['rss_current_kib'], 0)} | {_fmt(entry['python_current_bytes'], 0)} |")
    lines += ["",
              "| regime | variant | metric | slope1 med [min..max] | slope2 med [min..max] | "
              "ratio med | delta4-16 med | verdict | final med [min..max] |",
              "|---|---|---|---|---|---|---|---|---|"]
    for entry in report["summary"]:
        for metric in SLOPE_FIELDS:
            item = entry["metrics"][metric]
            if item["verdict"] == "unmeasured":
                continue
            s1, s2, ratio, delta = (item["slope_first"], item["slope_second"],
                                    item["ratio"], item["delta"])
            final = item["final"]

            def interval(stat):
                if stat is None:
                    return "n/a"
                return f"{_fmt(stat['median'], 2)} [{_fmt(stat['min'], 2)}..{_fmt(stat['max'], 2)}]"

            lines.append(
                f"| {entry['regime']} | {entry['variant']} | {metric} | "
                f"{interval(s1)} | {interval(s2)} | "
                f"{_fmt(ratio['median'], 2) if ratio else 'n/a'} | "
                f"{_fmt(delta['median'], 2) if delta else 'n/a'} | "
                f"{item['verdict']} | {interval(final)} |")
    lines += ["", "| regime | variant | privileged | task rates |",
              "|---|---|---|---|"]
    for entry in report["summary"]:
        rates = ", ".join(f"{key}={_fmt(value['median'], 3) if value else 'n/a'}"
                          for key, value in entry["task_rates"].items())
        lines.append(f"| {entry['regime']} | {entry['variant']} | "
                     f"{_fmt(entry['privileged'])} | {rates} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.mem_growth", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=DEFAULT_WORLDS)
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--regimes", default=",".join(REGIMES))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--lengths", default=",".join(str(x) for x in LIFE_LENGTHS))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--regime", default="", help=argparse.SUPPRESS)
    parser.add_argument("--world", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--variant", default="", help=argparse.SUPPRESS)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        if args.split != "val":
            raise ValueError("only val is allowed; train and test are refused")
        output = Path(args.out)
        if args.worker:
            job = (args.split, args.regime, args.world, args.seed, args.variant,
                   args.worlds, [int(x) for x in args.lengths.split(",") if x.strip()])
            payload = _run_one(job)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            return 0
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        regimes = [part.strip() for part in args.regimes.split(",") if part.strip()]
        variants = [part.strip() for part in args.variants.split(",") if part.strip()]
        lengths = [int(part) for part in args.lengths.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, seeds, regimes, variants, lengths,
                          args.jobs, True, args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.mem_growth: {error}", file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
