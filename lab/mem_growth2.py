"""MEM2 long-life memory limits, eviction policy, degradation and restore (val only).

Extends ``lab.mem_growth`` to 64x uninterrupted lives of the same existing I1e
resident (``minimal``; ``current`` strong control; marked privileged true-rule
``ceiling``).  Reuses the MEM1 runner/checkpoint helpers, measures cause/pair
limits, the existing latent-cause eviction policy, task effectiveness and
retention per cycle, late-life stabilization, and full-pickle restore state and
action hashes at each checkpoint.  Organism structure is separated from harness
stage bookkeeping.  No resident algorithm is changed; ``test`` is refused.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import platform
import random
import subprocess
import sys
import tempfile
import time
import types
from collections import deque
from pathlib import Path
from statistics import median

from lab import i1_env, i1_life, mem_growth, perf_life
from lab.env import SPLITS

REGIMES = ("cyclic", "variable")
AGENT_VARIANTS = ("minimal", "current")
CEILING = "ceiling"
VARIANTS = AGENT_VARIANTS + (CEILING,)
LENGTHS = (1, 4, 16, 64)
DEFAULT_WORLDS, CONTROL_WORLDS = 2, 1
DEFAULT_SEEDS = (0,)
PREDICT_PAIRS = 64
PAIR_LIMIT = 256 * 8  # finite 8-bit item * operation transition table per cause
TOTAL_PAIR_LIMIT = 4 * PAIR_LIMIT
RESTORE_PAIRS = 8
TASK_FIELDS = ("knowledge_accuracy", "stage2_solved_rate", "stage3_success",
               "stage4_success", "stage5_unchanged", "stage5_changed",
               "stage6_after", "stage6_fresh")
EXTRA_FIELDS = ("organism_state_bytes", "benchmark_state_bytes", "evictions",
                "max_cause_pairs", "organism_python_bytes",
                "benchmark_python_bytes", "world_state_bytes")
METRICS = mem_growth.SLOPE_FIELDS + EXTRA_FIELDS
REPORT_FIELDS = (
    "organism_state_bytes", "benchmark_state_bytes", "world_state_bytes",
    "state_bytes", "persistent_bytes", "planning_bytes", "contexts", "log",
    "model_entries", "model_pending", "cache", "plan_entries", "stage_log",
    "experiences", "updates", "replays", "max_cause_pairs",
    "cpu_resident_us_per_tick", "predict_cpu_us_mean", "rss_current_kib",
    "python_current_bytes", "organism_python_bytes", "benchmark_python_bytes")
STAB_FIELDS = ("organism_state_bytes", "benchmark_state_bytes",
               "persistent_bytes", "model_entries", "contexts",
               "max_cause_pairs", "planning_bytes",
               "cpu_resident_us_per_tick", "predict_cpu_us_mean",
               "rss_current_kib", "organism_python_bytes",
               "benchmark_python_bytes")
UNKNOWN = "unknown"


def _pair_count(model):
    return sum(len(v) for v in getattr(model, "_results", {}).values())


class _EvictionTrace:
    """Evaluate-only observer attached temporarily to ``LatentCauseAgent._append_cause``."""

    def __init__(self, model, cycle):
        self.model, self.cycle = model, cycle
        self.events = []
        self._original = model._append_cause

    def attach(self):
        self.model._append_cause = self

    def detach(self):
        if self.model.__dict__.get("_append_cause") is self:
            del self.model.__dict__["_append_cause"]

    def __call__(self):
        model = self.model
        before = [{"index": i, "cid": c.cid, "weight": c.weight, "last": c.last,
                   "version": c.version, "pairs": _pair_count(c.model)}
                  for i, c in enumerate(model.causes)]
        active, tick = getattr(model, "active", None), getattr(model, "tick", 0)
        result = self._original()
        after_ids = {c.cid for c in model.causes}
        before_ids = {entry["cid"] for entry in before}
        evicted = [entry for entry in before if entry["cid"] not in after_ids]
        created = [c.cid for c in model.causes if c.cid not in before_ids]
        choices = [entry for entry in before if entry["index"] != active] or before
        expected = (min(choices, key=lambda entry: (entry["last"], entry["index"]))
                    if choices else None)
        for entry in evicted:
            self.events.append({
                "cycle": self.cycle, "tick": int(tick),
                "evicted_cid": entry["cid"], "evicted_index": entry["index"],
                "evicted_weight": entry["weight"], "evicted_last": entry["last"],
                "evicted_version": entry["version"], "evicted_pairs": entry["pairs"],
                "age_at_eviction": int(tick) - entry["last"], "active_before": active,
                "lru_expected": bool(expected is not None
                                     and entry["cid"] == expected["cid"]),
                "created_cids": created})
        return result


def _cycle_rates(stages):
    s1, s2, s3 = stages.get("stage1", {}), stages.get("stage2", {}), stages.get("stage3", {})
    s4 = stages.get("stage4_r2", {}).get("policies", {}).get("resident_discover", {})
    s5, s6 = stages.get("stage5", {}), stages.get("stage6", {})
    return {
        "knowledge_accuracy": s1.get("knowledge_accuracy"),
        "stage2_solved_rate": s2.get("solved_rate"),
        "stage3_success": s3.get("success"),
        "stage4_success": s4.get("success"),
        "stage5_unchanged": s5.get("unchanged_accuracy"),
        "stage5_changed": s5.get("changed_accuracy"),
        "stage6_after": s6.get("after_solved_rate"),
        "stage6_fresh": s6.get("fresh_solved_rate"),
    }


def _rng_state(obj):
    rng = getattr(obj, "rng", None)
    return rng.getstate() if rng is not None and hasattr(rng, "getstate") else None


def _model_state(model):
    """Explicit organism model state: learned structures/counters, no world or caches."""
    if model is None:
        return None
    name = type(model).__name__
    if name == "TrueRules":
        return {"type": name}  # privileged oracle; its env is world state, not organism
    if hasattr(model, "causes"):
        causes = [{"model": _model_state(cause.model), "weight": int(cause.weight),
                   "last": int(cause.last), "cid": int(cause.cid),
                   "version": int(cause.version)}
                  for cause in model.causes]
        return {"type": name, "seed": int(getattr(model, "_seed", 0)),
                "alpha": float(getattr(model, "alpha", 0.0)),
                "noise_prior": float(getattr(model, "noise_prior", 0.0)),
                "odds": float(getattr(model, "odds", 0.0)),
                "min_evidence": int(getattr(model, "min_evidence", 0)),
                "capacity": int(getattr(model, "capacity", 0)),
                "weight_cap": getattr(model, "weight_cap", None),
                "active": int(getattr(model, "active", 0)),
                "pending": dict(getattr(model, "pending", {})),
                "tick": int(getattr(model, "tick", 0)),
                "creates": int(getattr(model, "creates", 0)),
                "switches": int(getattr(model, "switches", 0)),
                "evictions": int(getattr(model, "evictions", 0)),
                "rejected": int(getattr(model, "rejected", 0)),
                "_next_id": int(getattr(model, "_next_id", 0)),
                "causes": causes}
    if hasattr(model, "models"):
        return {"type": name,
                "models": [_model_state(member) for member in model.models],
                "log": list(getattr(model, "log", ())),
                "histories": [list(h) for h in getattr(model, "histories", ())],
                "starts": list(getattr(model, "starts", ())),
                "current": int(getattr(model, "current", 0))}
    if hasattr(model, "_results"):
        state = {"type": name,
                 "confidence": int(getattr(model, "confidence", 0) or 0),
                 "results": getattr(model, "_results", {}),
                 "flips": getattr(model, "_flips", {}),
                 "trees": getattr(model, "_trees", {}),
                 "dirty": sorted(getattr(model, "_dirty", ())),
                 "width": int(getattr(model, "_width", 0) or 0),
                 "schema": getattr(model, "_schema", None)}
        for extra in ("beliefs", "tick", "decays", "rejected"):
            if hasattr(model, extra):
                value = getattr(model, extra)
                state[extra] = dict(value) if extra == "beliefs" else int(value)
        return state
    return {"type": name}


def _voi_state(voi):
    if voi is None:
        return None
    state = {"type": type(voi).__name__}
    if getattr(voi, "privileged", False):
        return state  # exclude privileged hidden-episode truth
    if hasattr(voi, "counts"):
        state["counts"] = copy.deepcopy(voi.counts)
    if hasattr(voi, "updates"):
        state["updates"] = int(voi.updates)
    rng = getattr(voi, "_random", None)
    if rng is not None and hasattr(rng, "getstate"):
        state["rng"] = rng.getstate()
    return state


def _organism_snapshot(resident):
    """Explicit organism-only snapshot (world, harness, diagnostics and caches excluded)."""
    return {"model": _model_state(getattr(resident.transition, "model", None)),
            "voi": _voi_state(resident.voi),
            "transition_rng": _rng_state(resident.transition),
            "acquirer_rng": _rng_state(resident.acquirer)}


def _voi_python_state(voi):
    if voi is None:
        return None
    state = {"type": type(voi).__name__}
    if getattr(voi, "privileged", False):
        return state
    if hasattr(voi, "counts"):
        state["counts"] = voi.counts
    if hasattr(voi, "updates"):
        state["updates"] = int(voi.updates)
    rng = getattr(voi, "_random", None)
    if rng is not None:
        state["rng"] = rng
    return state


def _organism_python_view(resident):
    """Python-object view without RNG state tuples or new diagnostic copies."""
    return {"model": _model_state(getattr(resident.transition, "model", None)),
            "voi": _voi_python_state(resident.voi),
            "transition_rng": getattr(resident.transition, "rng", None),
            "acquirer_rng": getattr(resident.acquirer, "rng", None)}


def _organism_measure(resident):
    snapshot = _organism_snapshot(resident)
    python_view = _organism_python_view(resident)
    return len(pickle.dumps(snapshot)), mem_growth._python_bytes(python_view)


def _cause_fields(resident, record):
    model = getattr(resident.transition, "model", None)
    causes = list(getattr(model, "causes", ()) or ())
    capacity = getattr(model, "capacity", None)
    if causes:
        detail = [{"cid": c.cid, "weight": int(c.weight), "last": int(c.last),
                   "version": int(c.version), "pairs": _pair_count(c.model)}
                  for c in causes]
        maximum = max(entry["pairs"] for entry in detail)
        record["cause_capacity"] = int(capacity) if isinstance(capacity, int) else None
        record["context_limit_reached"] = bool(
            isinstance(capacity, int) and len(causes) >= capacity)
        record["cause_detail"] = detail
        record["max_cause_pairs"] = maximum
        record["rule_limit_reached"] = bool(maximum >= PAIR_LIMIT)
    else:
        record["cause_capacity"] = int(capacity) if isinstance(capacity, int) else None
        record["context_limit_reached"] = False
        record["cause_detail"] = []
        record["max_cause_pairs"] = 0
        record["rule_limit_reached"] = False
    return record


def _extra_checkpoint(resident, record):
    organism_bytes, organism_python = _organism_measure(resident)
    state_bytes = record.get("state_bytes")
    record["organism_state_bytes"] = organism_bytes
    record["organism_python_bytes"] = organism_python
    record["benchmark_state_bytes"] = (state_bytes - organism_bytes
                                       if isinstance(state_bytes, int) else None)
    full_python = record.get("python_current_bytes")
    record["benchmark_python_bytes"] = (full_python - organism_python
                                        if isinstance(full_python, int) else None)
    record["world_state_bytes"] = mem_growth._pickle_size(resident.env)
    record["organism_fields"] = ["model", "voi", "transition_rng", "acquirer_rng"]
    record["benchmark_fields"] = ["world_env", "harness_and_diagnostics", "stages",
                                  "privileged_hidden"]
    return _cause_fields(resident, record)


def _light_checkpoint(resident, cycle, ticks, baseline_rss, cycle_cpu_ms,
                      resident_cpu_ms, real_ticks, eviction_count):
    """Cheap per-cycle trace record; full save/predict probes only at checkpoints."""
    structures = mem_growth._structures(resident)
    model = getattr(resident.transition, "model", None)
    organism_bytes, organism_python = _organism_measure(resident)
    record = {
        "cycle": cycle, "ticks": ticks, "cycle_ticks": real_ticks,
        "cycle_cpu_ms": cycle_cpu_ms, "resident_cpu_ms": resident_cpu_ms,
        "cpu_resident_us_per_tick": (resident_cpu_ms * 1000.0 / real_ticks
                                     if real_ticks else None),
        "state_bytes": None, "organism_state_bytes": organism_bytes,
        "organism_python_bytes": organism_python, "benchmark_state_bytes": None,
        "benchmark_python_bytes": None, "world_state_bytes": None,
        "persistent_bytes": mem_growth.long_life._model_bytes(model),
        "planning_bytes": mem_growth.long_life._planning_bytes(resident.transition),
        "rss_current_kib": perf_life._rss()["rss_current_kib"],
        "python_current_bytes": None, "predict_cpu_us_mean": None,
        "state_save_cpu_ms": None, "state_restore_cpu_ms": None,
        "state_restore_ok": None, "evictions": eviction_count,
        **structures}
    return _cause_fields(resident, record)


def _canonical(value, seen=None):
    """Deterministic state encoding: sets sorted, mapping/object fields sorted by name."""
    if seen is None:
        seen = {}
    if isinstance(value, random.Random):
        return f"rng:{value.getstate()!r}"
    if isinstance(value, (str, int, float, bool, type(None))):
        return repr(value)
    if isinstance(value, (bytes, bytearray)):
        return "b" + bytes(value).hex()
    if isinstance(value, (types.FunctionType, types.MethodType, types.ModuleType,
                          types.BuiltinFunctionType, type)):
        return f"<{type(value).__name__}>"
    key = id(value)
    if key in seen:
        return f"@{seen[key]}"
    seen[key] = len(seen)
    if isinstance(value, tuple):
        return "(" + ",".join(_canonical(item, seen) for item in value) + ")"
    if isinstance(value, (list, deque)):
        return "[" + ",".join(_canonical(item, seen) for item in value) + "]"
    if isinstance(value, (set, frozenset)):
        return "{" + ",".join(sorted(_canonical(item, {}) for item in value)) + "}"
    if isinstance(value, dict):
        pairs = [(_canonical(k, {}), v) for k, v in value.items()]
        pairs.sort(key=lambda item: item[0])
        return "{" + ",".join(f"{k}:{_canonical(v, seen)}" for k, v in pairs) + "}"
    if hasattr(value, "__dict__"):
        fields = sorted((str(name), item) for name, item in vars(value).items())
        return type(value).__name__ + "(" + ",".join(
            f"{name}={_canonical(item, seen)}" for name, item in fields) + ")"
    if callable(value):
        return f"<callable:{type(value).__name__}>"
    return f"<{type(value).__name__}>"


def _state_hash(resident):
    return hashlib.sha256(_canonical(resident).encode()).hexdigest()


def _action_digest(resident, probes, env, task, reverse):
    snapshot = copy.deepcopy(resident)
    digest = hashlib.sha256()
    for item, op in probes:
        digest.update(repr(snapshot.transition.predict(item, op)).encode())
    try:
        observation = (-1, 0) + tuple(env.voi.costs)
        digest.update(repr(snapshot.voi.act(observation)).encode())
    except Exception:
        digest.update(b"voi-not-observed")
    if task is not None:
        one = i1_life._play_task(snapshot.transition, env, task, reverse, False, None)
        digest.update(repr((one["solved"], one["ticks"], one["actions"])).encode())
    return digest.hexdigest()


def _restore_check(resident, probes, env, task, reverse):
    data = pickle.dumps(resident)
    restored = pickle.loads(data)
    state_hash = _state_hash(resident)
    state_ok = state_hash == _state_hash(restored)
    left = _action_digest(resident, probes, env, task, reverse)
    right = _action_digest(restored, probes, env, task, reverse)
    return {"state_hash": state_hash, "state_hash_match": state_ok,
            "action_hash": left, "action_hash_match": left == right,
            "restore_ok": bool(state_ok and left == right),
            "state_bytes": len(data)}


def _run_one(job):
    split, regime, world, seed, variant, worlds, lengths = job
    lengths = tuple(sorted(set(int(length) for length in lengths)))
    cycles = lengths[-1]
    started_cpu = time.process_time_ns()
    perf_life._reset_peak()
    baseline_rss = perf_life._rss()["rss_current_kib"]
    index0 = mem_growth.world_index(regime, world, 0, worlds)
    resident = i1_life._i1e_resident(variant, i1_env.world(split, index0), seed)
    pairs = i1_env.knowledge_stream(split, index0, PREDICT_PAIRS)
    checkpoints, traces, rates_trace, eviction_events = [], [], [], []
    ticks, python_peak = 0, 0
    full_cycles = set(lengths) | {max(1, cycles // 2), max(1, (3 * cycles) // 4)}
    for cycle in range(1, cycles + 1):
        index = mem_growth.world_index(regime, world, cycle - 1, worlds)
        runner = perf_life._I1DRunner(split, index, seed, 0)
        runner.resident = resident
        if variant == CEILING:
            resident.transition.model.env = runner.env.rules
        model = getattr(resident.transition, "model", None)
        trace = (_EvictionTrace(model, cycle)
                 if model is not None and hasattr(model, "_append_cause") else None)
        if trace is not None:
            trace.attach()
        cycle_started = time.process_time_ns()
        try:
            samples = runner.run()
        finally:
            if trace is not None:
                trace.detach()
        cycle_cpu_ms = (time.process_time_ns() - cycle_started) / 1e6
        if trace is not None:
            eviction_events.extend(trace.events)
        real_ticks = int(getattr(runner, "real_ticks", 0) or 0)
        ticks += real_ticks
        resident_cpu_ms = int(getattr(runner, "resident_cpu_ns", 0) or 0) / 1e6
        rates_trace.append({"cycle": cycle, **_cycle_rates(runner.stages)})
        if cycle in full_cycles:
            entry = mem_growth._checkpoint(
                resident, pairs, cycle, ticks, baseline_rss, cycle_cpu_ms,
                resident_cpu_ms, real_ticks, samples, python_peak)
            python_peak = entry["python_peak_bytes"]
            _extra_checkpoint(resident, entry)
            entry["evictions"] = len(eviction_events)
            if cycle in lengths:
                probes = i1_env.heldout_pairs(split, index, RESTORE_PAIRS)
                tasks = getattr(runner, "life_tasks", None) or [None]
                entry["restore_check"] = _restore_check(
                    resident, probes, runner.env, tasks[0], runner.reverse)
        else:
            entry = _light_checkpoint(
                resident, cycle, ticks, baseline_rss, cycle_cpu_ms,
                resident_cpu_ms, real_ticks, len(eviction_events))
        traces.append(entry)
        if cycle in lengths:
            checkpoints.append(entry)
    selected = {str(entry["cycle"]): entry for entry in checkpoints
                if entry["cycle"] in lengths}
    trace_keys = ("cycle", "ticks", "experiences", "updates", "replays", "contexts",
                  "log", "model_entries", "model_pending", "cache", "plan_entries",
                  "stage_log", "organism_state_bytes", "benchmark_state_bytes",
                  "world_state_bytes", "persistent_bytes", "planning_bytes",
                  "max_cause_pairs", "evictions", "cpu_resident_us_per_tick",
                  "predict_cpu_us_mean", "rss_current_kib", "python_current_bytes",
                  "organism_python_bytes", "benchmark_python_bytes")
    trace = [{key: entry.get(key) for key in trace_keys} for entry in traces]
    slopes = mem_growth._slopes(traces, METRICS)
    final = traces[-1]
    restore_checks = {length: selected[str(length)].get("restore_check")
                      for length in lengths if str(length) in selected}
    row = {
        "split": split, "regime": regime, "world": world, "seed": seed,
        "variant": variant, "privileged": variant == CEILING,
        "cycles": cycles, "life_lengths": list(lengths), "ticks": ticks,
        "experiences": final["experiences"], "delivered": final["delivered"],
        "own": final["own"], "updates": final["updates"], "replays": final["replays"],
        "predictions": final["predictions"], "cpu_s": (time.process_time_ns() - started_cpu) / 1e9,
        "checkpoints": selected, "trace": trace, "slopes": slopes,
        "task_rates": _cycle_rates_last(rates_trace), "rates_trace": rates_trace,
        "evictions": len(eviction_events), "eviction_events": eviction_events,
        "eviction_policy_matches": sum(int(e["lru_expected"]) for e in eviction_events),
        "context_limit_reached": any(e.get("context_limit_reached") for e in traces),
        "rule_limit_reached": any(e.get("rule_limit_reached") for e in traces),
        "max_cause_pairs": final["max_cause_pairs"],
        "restore_checks": restore_checks,
        "restore_all_ok": bool(restore_checks
                               and all(item["restore_ok"] for item in restore_checks.values())
                               and all(e["state_restore_ok"] for e in checkpoints)),
    }
    return row


def _cycle_rates_last(rates_trace):
    return dict(rates_trace[-1]) if rates_trace else {}


def _med(values):
    values = [value for value in values
              if isinstance(value, (int, float)) and not isinstance(value, bool)]
    return median(values) if values else None


def _task_trends(rates_trace):
    if not rates_trace:
        return {}
    cycles = sorted({entry["cycle"] for entry in rates_trace})
    early = [cycle for cycle in cycles if cycle <= min(4, max(cycles))]
    late = cycles[-4:]
    out = {}
    for field in TASK_FIELDS:
        early_values = [entry.get(field) for entry in rates_trace
                        if entry["cycle"] in early]
        late_values = [entry.get(field) for entry in rates_trace
                       if entry["cycle"] in late]
        first, last = _med(early_values), _med(late_values)
        delta = (last - first if first is not None and last is not None else None)
        verdict = ("unmeasured" if delta is None else
                   "degraded" if delta <= -0.2 else
                   "improved" if delta >= 0.2 else "inconclusive")
        out[field] = {"early": first, "late": last, "delta": delta, "verdict": verdict}
    return out


def _world_stat(values):
    values = [value for value in values
              if isinstance(value, (int, float)) and not isinstance(value, bool)]
    if not values:
        return None
    return {"median": median(values), "min": min(values), "max": max(values),
            "n": len(values)}


def _summarize(rows, regimes, variants, lengths):
    cycles = max(lengths)
    summary = []
    for regime in regimes:
        for variant in variants:
            group = [row for row in rows
                     if row["regime"] == regime and row["variant"] == variant]
            if not group:
                continue
            final = {metric: _world_stat(
                [row["checkpoints"][str(cycles)].get(metric) for row in group
                 if str(cycles) in row["checkpoints"]]) for metric in REPORT_FIELDS}
            metrics = {}
            for metric in METRICS:
                per_world = {}
                for row in group:
                    slope = row["slopes"][metric]
                    per_world[str(row["world"])] = {
                        key: slope.get(key) for key in
                        ("slope_first", "slope_second", "ratio", "delta")}
                slopes1 = _world_stat([value["slope_first"] for value in per_world.values()])
                slopes2 = _world_stat([value["slope_second"] for value in per_world.values()])
                ratios = _world_stat([value["ratio"] for value in per_world.values()])
                classes = {}
                for value in per_world.values():
                    verdict = mem_growth._classify(value["slope_first"],
                                                   value["slope_second"],
                                                   value["ratio"])
                    classes[verdict] = classes.get(verdict, 0) + 1
                metrics[metric] = {
                    "slope_first": slopes1, "slope_second": slopes2, "ratio": ratios,
                    "verdict": mem_growth._classify(
                        slopes1["median"] if slopes1 else None,
                        slopes2["median"] if slopes2 else None,
                        ratios["median"] if ratios else None),
                    "world_classes": classes}
            trends = {}
            for field in TASK_FIELDS:
                per_world = {str(row["world"]): _task_trends(row["rates_trace"]).get(field)
                             for row in group}
                deltas = _world_stat(
                    [value["delta"] for value in per_world.values() if value])
                verdict = ("unmeasured" if deltas is None else
                           "degraded" if deltas["median"] <= -0.2 else
                           "improved" if deltas["median"] >= 0.2 else "inconclusive")
                trends[field] = {
                    "early": _world_stat([value["early"] for value in per_world.values()
                                          if value]), "late": _world_stat(
                        [value["late"] for value in per_world.values() if value]),
                    "delta": deltas, "verdict": verdict, "per_world": per_world}
            stabilization = {}
            for metric in STAB_FIELDS:
                per_world = {}
                for row in group:
                    per_world[str(row["world"])] = _tail_from_trace(
                        row["trace"], metric, cycles)
                s1 = _world_stat([value["slope_first"] for value in per_world.values()])
                st = _world_stat([value["slope_tail"] for value in per_world.values()])
                ratios = _world_stat([value["ratio"] for value in per_world.values()])
                world_verdicts = {}
                for value in per_world.values():
                    verdict = value["verdict"]
                    world_verdicts[verdict] = world_verdicts.get(verdict, 0) + 1
                stabilization[metric] = {
                    "slope_first": s1, "slope_tail": st,
                    "ratio": (ratios if len(world_verdicts) == 1 else None),
                    "verdict": _stab_summary_verdict(
                        [value["verdict"] for value in per_world.values()]),
                    "world_verdicts": world_verdicts,
                    "per_world": per_world}
            summary.append({
                "regime": regime, "variant": variant, "runs": len(group),
                "worlds": sorted({row["world"] for row in group}),
                "privileged": variant == CEILING, "final": final,
                "metrics": metrics, "task_trends": trends,
                "stabilization": stabilization,
                "evictions": {
                    "total": sum(row["evictions"] for row in group),
                    "policy_matches": sum(row["eviction_policy_matches"] for row in group),
                    "context_limit_reached": any(row["context_limit_reached"] for row in group),
                    "rule_limit_reached": any(row["rule_limit_reached"] for row in group),
                    "first_events": [event for row in group
                                     for event in row["eviction_events"][:4]],
                },
                "restore": {
                    "checks": sum(len(row["restore_checks"]) for row in group),
                    "all_ok": all(row["restore_all_ok"] for row in group),
                    "state_matches": sum(
                        int(check["state_hash_match"])
                        for row in group for check in row["restore_checks"].values()),
                    "action_matches": sum(
                        int(check["action_hash_match"])
                        for row in group for check in row["restore_checks"].values()),
                },
                "task_rates": {key: _world_stat([row["task_rates"].get(key)
                                                 for row in group])
                               for key in TASK_FIELDS},
            })
    return summary


def _stab_ratio(slope_first, slope_tail):
    """Ratio of tail to early slope, defined only for a positive early slope."""
    if slope_tail is None or slope_first is None or slope_first <= 0:
        return None
    return slope_tail / slope_first


def _stab_verdict(slope_first, slope_tail):
    if slope_tail is None:
        return "unmeasured"
    if slope_tail <= 0:
        return "stabilized"
    if slope_first is None or slope_first <= 0:
        return "not_stabilized"
    return "slowing" if slope_tail / slope_first < 0.5 else "not_stabilized"


def _stab_summary_verdict(verdicts):
    """Aggregate per-world verdicts without mixing ratios across worlds."""
    counts = {}
    for verdict in verdicts:
        counts[verdict] = counts.get(verdict, 0) + 1
    if not counts or set(counts) == {"unmeasured"}:
        return "unmeasured"
    if "not_stabilized" in counts:
        return "not_stabilized"
    if "unmeasured" in counts:
        return "unmeasured"
    if "slowing" in counts:
        return "slowing"
    return "stabilized"


def _tail_from_trace(trace, metric, cycles):
    half = cycles // 2
    points = []
    for entry in trace:
        value = entry.get(metric)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        x = (entry.get("experiences") or 0) / 1000.0
        points.append((entry["cycle"], x, value))
    first = [(x, y) for cycle, x, y in points if cycle <= half]
    tail = [(x, y) for cycle, x, y in points if cycle > half]
    slope_first = mem_growth._ols(first) if len(first) >= 2 else None
    slope_tail = mem_growth._ols(tail) if len(tail) >= 2 else None
    ratio = _stab_ratio(slope_first, slope_tail)
    return {"slope_first": slope_first, "slope_tail": slope_tail, "ratio": ratio,
            "ratio_defined": ratio is not None,
            "verdict": _stab_verdict(slope_first, slope_tail)}


def evaluate(split, worlds=DEFAULT_WORLDS, control_worlds=CONTROL_WORLDS,
             seeds=DEFAULT_SEEDS, regimes=REGIMES, variants=VARIANTS,
             lengths=LENGTHS, jobs=2, isolate=True, commit=UNKNOWN, dirty=UNKNOWN,
             image=UNKNOWN, control_regimes=None):
    if split != "val":
        raise ValueError("only val is allowed; train and test are refused")
    regimes, variants, seeds = tuple(regimes), tuple(variants), tuple(seeds)
    control_regimes = regimes if control_regimes is None else tuple(control_regimes)
    lengths = tuple(sorted(set(int(length) for length in lengths)))
    if (not isinstance(worlds, int) or worlds < 1
            or not isinstance(control_worlds, int) or control_worlds < 1
            or not seeds or any(not isinstance(seed, int) for seed in seeds)
            or not regimes or any(name not in REGIMES for name in regimes)
            or not control_regimes or any(name not in REGIMES for name in control_regimes)
            or not variants or any(name not in VARIANTS for name in variants)
            or not lengths or lengths[0] < 1 or lengths[-1] > 128
            or not isinstance(jobs, int) or jobs < 1
            or not isinstance(isolate, bool)):
        raise ValueError("invalid worlds, seeds, regimes, variants, lengths or jobs")
    jobs_list = []
    for variant in variants:
        variant_regimes = regimes if variant == "minimal" else control_regimes
        for regime in variant_regimes:
            count = worlds if variant == "minimal" else control_worlds
            for world in range(count):
                for seed in seeds:
                    jobs_list.append((split, regime, world, seed, variant,
                                      worlds, lengths))
    started = time.process_time_ns()
    wall_start = time.perf_counter()
    if isolate and jobs > 1 and len(jobs_list) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(jobs, len(jobs_list))) as pool:
            rows = list(pool.map(_isolated_run, jobs_list))
    else:
        rows = [_run_one(job) for job in jobs_list]
    return {
        "split": split, "worlds": worlds, "control_worlds": control_worlds,
        "seeds": list(seeds), "regimes": list(regimes),
        "control_regimes": list(control_regimes), "variants": list(variants),
        "agent_variants": [name for name in variants if name != CEILING],
        "ceiling_variant": CEILING if CEILING in variants else None,
        "life_lengths": list(lengths), "cycles": max(lengths),
        "privileged": [CEILING] if CEILING in variants else [],
        "limits": {"cause_capacity": 4, "pair_limit_per_cause": PAIR_LIMIT,
                   "total_pair_limit": TOTAL_PAIR_LIMIT},
        "settings": {
            "predict_pairs": PREDICT_PAIRS, "restore_pairs": RESTORE_PAIRS,
            "jobs": jobs, "control_regimes": list(control_regimes),
            "tail": "last half cycles > cycles//2",
            "degradation_rule": "task trend early cycles <=4 vs last 4; "
                                "delta <= -0.2 degraded, >= 0.2 improved, else inconclusive",
            "stabilization_rule": "per world tail slope per 1000 experiences <=0 "
                                  "stabilized; positive tail with early slope <=0 or "
                                  "missing -> not_stabilized (ratio undefined); positive "
                                  "tail and early slope >0: ratio=tail/early, <0.5 "
                                  "slowing else not_stabilized; summary verdict from "
                                  "per-world verdicts (any not_stabilized -> "
                                  "not_stabilized; all stabilized -> stabilized; "
                                  "slowing+stabilized -> slowing)",
            "eviction_policy": "existing LatentCauseAgent: evict minimum (last, index) "
                               "among non-active causes; traced externally",
            "organism_scope": "organism_state_bytes is an explicit snapshot of model "
                              "learned state/counters, VOI learned state/counters/RNG, "
                              "transition RNG and acquirer RNG only; excluded and reported "
                              "separately: world env (world_state_bytes), stages/harness, "
                              "transition.stats/diagnostic fields, planning caches, "
                              "privileged hidden truth; benchmark_state_bytes = full "
                              "state_bytes - organism; benchmark_python_bytes = full "
                              "python_current_bytes - organism_python_bytes",
            "cpu_note": "timings on shared host are non-citable"},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version(),
                     "platform": platform.platform()},
        "rows": rows,
        "summary": _summarize(rows, regimes, variants, lengths),
        "cpu_s": (time.process_time_ns() - started) / 1e9,
        "wall_s": time.perf_counter() - wall_start,
    }


def _isolated_run(job):
    split, regime, world, seed, variant, worlds, lengths = job
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "mem_growth2_run.json"
        command = [sys.executable, "-m", "lab.mem_growth2", "--worker",
                   "--split", split, "--regime", regime, "--world", str(world),
                   "--seed", str(seed), "--variant", variant,
                   "--worlds", str(worlds),
                   "--lengths", ",".join(str(x) for x in lengths),
                   "--out", str(output)]
        proc = subprocess.run(command, capture_output=True, text=True,
                              cwd=str(Path(__file__).resolve().parents[1]))
        if proc.returncode != 0:
            raise RuntimeError(f"mem_growth2 worker failed: {proc.stderr.strip()}")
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


def _interval(stat, digits=1):
    if stat is None:
        return "n/a"
    return f"{_fmt(stat['median'], digits)} [{_fmt(stat['min'], digits)}..{_fmt(stat['max'], digits)}]"


def render_report(report):
    lines = [f"split={report['split']} worlds={report['worlds']} "
             f"control_worlds={report['control_worlds']} seeds={report['seeds']} "
             f"regimes={report['regimes']} variants={report['variants']} "
             f"lengths={report['life_lengths']} cycles={report['cycles']}"]
    lines += [
        "| regime | variant | world | x | org B | bench B | world B | persist B | plan B | "
        "ctx | log | model | max pair | evict | exp | upd | repl | resid us/tick | "
        "predict us | org py | bench py | restore |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in report["rows"]:
        for length in report["life_lengths"]:
            entry = row["checkpoints"].get(str(length))
            if entry is None:
                continue
            restore = entry.get("restore_check") or {}
            lines.append(
                f"| {row['regime']} | {row['variant']} | {row['world']} | {length}x | "
                f"{_fmt(entry['organism_state_bytes'])} | "
                f"{_fmt(entry['benchmark_state_bytes'])} | "
                f"{_fmt(entry.get('world_state_bytes'))} | "
                f"{_fmt(entry['persistent_bytes'])} | {_fmt(entry['planning_bytes'])} | "
                f"{_fmt(entry['contexts'])} | {_fmt(entry['log'])} | "
                f"{_fmt(entry['model_entries'])} | {_fmt(entry['max_cause_pairs'])} | "
                f"{_fmt(entry['evictions'])} | {_fmt(entry['experiences'])} | "
                f"{_fmt(entry['updates'])} | {_fmt(entry['replays'])} | "
                f"{_fmt(entry['cpu_resident_us_per_tick'])} | "
                f"{_fmt(entry['predict_cpu_us_mean'], 2)} | "
                f"{_fmt(entry.get('organism_python_bytes'))} | "
                f"{_fmt(entry.get('benchmark_python_bytes'))} | "
                f"{_fmt(bool(restore.get('restore_ok')))} |")
    lines += ["", "| regime | variant | final metric | median [min..max] |", "|---|---|---|---|"]
    for entry in report["summary"]:
        for metric in ("organism_state_bytes", "benchmark_state_bytes",
                       "world_state_bytes", "state_bytes", "persistent_bytes",
                       "planning_bytes", "contexts", "log", "model_entries",
                       "max_cause_pairs", "cpu_resident_us_per_tick",
                       "predict_cpu_us_mean", "rss_current_kib",
                       "python_current_bytes", "organism_python_bytes",
                       "benchmark_python_bytes"):
            lines.append(f"| {entry['regime']} | {entry['variant']} | {metric} | "
                         f"{_interval(entry['final'].get(metric))} |")
    lines += ["", "| regime | variant | task field | early | late | delta | verdict |",
              "|---|---|---|---|---|---|---|"]
    for entry in report["summary"]:
        for field in TASK_FIELDS:
            item = entry["task_trends"][field]
            lines.append(
                f"| {entry['regime']} | {entry['variant']} | {field} | "
                f"{_interval(item['early'], 3)} | {_interval(item['late'], 3)} | "
                f"{_interval(item['delta'], 3)} | {item['verdict']} |")
    lines += ["", "| regime | variant | stab metric | slope first | slope tail | "
              "ratio | verdict | world verdicts |", "|---|---|---|---|---|---|---|---|"]
    for entry in report["summary"]:
        for metric in STAB_FIELDS:
            item = entry["stabilization"][metric]
            lines.append(
                f"| {entry['regime']} | {entry['variant']} | {metric} | "
                f"{_interval(item['slope_first'], 3)} | {_interval(item['slope_tail'], 3)} | "
                f"{_interval(item['ratio'], 2)} | {item['verdict']} | "
                f"{json.dumps(item.get('world_verdicts', {}), sort_keys=True)} |")
    lines += ["", "| regime | variant | limits/evictions | restore | last task rates |",
              "|---|---|---|---|---|"]
    for entry in report["summary"]:
        ev = entry["evictions"]
        rates = ", ".join(f"{key}={_fmt((value or {}).get('median'), 3)}"
                          for key, value in entry["task_rates"].items())
        restore = entry["restore"]
        lines.append(
            f"| {entry['regime']} | {entry['variant']} | "
            f"evictions={ev['total']} policy={ev['policy_matches']}/{ev['total']} "
            f"ctx_limit={_fmt(ev['context_limit_reached'])} "
            f"rule_limit={_fmt(ev['rule_limit_reached'])} | "
            f"checks={restore['checks']} all_ok={_fmt(restore['all_ok'])} "
            f"state={restore['state_matches']}/{restore['checks']} "
            f"action={restore['action_matches']}/{restore['checks']} | {rates} |")
    return "\n".join(lines)


def render_manifest(report, command, json_sha256):
    lines = [
        "MEM2 long-life memory limits, eviction, degradation, stabilization and restore "
        "on val (screening)",
        f"Status: val screening on dirty worktree (commit {report['manifest']['commit']}, "
        f"dirty: {report['manifest']['dirty']}); not final proof; shared-host timings "
        "NON-CITABLE.",
        "Module: lab/mem_growth2.py; tests: lab/tests/test_mem_growth2.py; "
        "doc: docs/experiments/mem-growth2.md.",
        f"Image: {report['manifest']['image']} (Python {report['manifest']['python']}); "
        f"split: {report['split']}; worlds: minimal 0..{report['worlds'] - 1}, "
        f"current/ceiling 0..{report['control_worlds'] - 1}; seeds: {report['seeds']}; "
        f"regimes: {report['regimes']}; variants: {report['variants']}; "
        f"life lengths: {report['life_lengths']}; jobs: {report['settings']['jobs']}.",
        "Cycle = existing perf_life._I1DRunner.run on one persistent Resident; "
        "ceiling env rebound evaluator-only per cycle; "
        "eviction trace is an evaluate-only temporary observer.",
        "Command: " + command,
        f"Report JSON sha256: {json_sha256} (wall {_fmt(report['wall_s'], 2)} s, "
        f"cpu {_fmt(report['cpu_s'], 2)} s).",
        "Limits: cause capacity 4; pair limit 2048 per cause (256 items x 8 ops, finite "
        "8-bit world table); total pair limit 8192; pair limit is not a code eviction cap.",
        "Registered rules: eviction policy = existing LatentCauseAgent minimum "
        "(last, index) among non-active causes; task early = cycles <=4, late = last 4, "
        "delta <= -0.2 degraded / >=0.2 improved / else inconclusive; stabilization per "
        "world: tail slope <=0 stabilized; positive tail with early slope <=0 or missing "
        "not_stabilized (ratio None); positive early/tail ratio <0.5 slowing else "
        "not_stabilized; summary from per-world verdicts; organism state explicit snapshot "
        "(model learned state/counters, VOI state/counters/RNG, transition/acquirer RNG); "
        "world env, stages/harness, diagnostics/caches and privileged truth excluded and "
        "reported in benchmark_state_bytes/benchmark_python_bytes/world_state_bytes; 128x "
        "skipped by cost decision (64x already 256 stage cycles).",
        f"Settings: {json.dumps(report['settings'], sort_keys=True)}",
        "Per-world final rows (organism/bench/world/state/persist/plan bytes, org/bench "
        "python bytes, contexts/log/model/max_pairs/evictions, experiences/updates/replays, "
        "resident us/tick, predict us, ctx_limit/rule_limit, restore_ok):",
    ]
    for row in report["rows"]:
        last = row["checkpoints"][str(report["cycles"])]
        restore = last.get("restore_check") or {}
        lines.append(
            f"row {row['regime']} {row['variant']} world={row['world']} seed={row['seed']} "
            f"ticks={row['ticks']} org={_fmt(last['organism_state_bytes'])} "
            f"bench={_fmt(last['benchmark_state_bytes'])} "
            f"world={_fmt(last.get('world_state_bytes'))} "
            f"state={_fmt(last['state_bytes'])} "
            f"persist={_fmt(last['persistent_bytes'])} plan={_fmt(last['planning_bytes'])} "
            f"org_py={_fmt(last.get('organism_python_bytes'))} "
            f"bench_py={_fmt(last.get('benchmark_python_bytes'))} "
            f"ctx={_fmt(last['contexts'])} log={_fmt(last['log'])} "
            f"model={_fmt(last['model_entries'])} maxpair={_fmt(last['max_cause_pairs'])} "
            f"evict={row['evictions']} exp={row['experiences']} upd={row['updates']} "
            f"repl={row['replays']} resid_us={_fmt(last['cpu_resident_us_per_tick'])} "
            f"predict_us={_fmt(last['predict_cpu_us_mean'], 2)} "
            f"ctx_limit={_fmt(row['context_limit_reached'])} "
            f"rule_limit={_fmt(row['rule_limit_reached'])} "
            f"restore_ok={_fmt(bool(restore.get('restore_ok')))} "
            f"restore_all_ok={_fmt(row['restore_all_ok'])}")
    lines.append("Summary medians/verdicts:")
    for entry in report["summary"]:
        final = {metric: entry["final"][metric]["median"]
                 if entry["final"].get(metric) else None
                 for metric in ("organism_state_bytes", "benchmark_state_bytes",
                                "world_state_bytes", "state_bytes", "persistent_bytes",
                                "contexts", "log", "model_entries", "max_cause_pairs",
                                "organism_python_bytes", "benchmark_python_bytes")}
        stab = {metric: entry["stabilization"][metric]["verdict"]
                for metric in STAB_FIELDS}
        trend = {field: entry["task_trends"][field]["verdict"] for field in TASK_FIELDS}
        lines.append(
            f"{entry['regime']} {entry['variant']} worlds={entry['worlds']} "
            f"final={json.dumps(final, sort_keys=True)} "
            f"evictions={entry['evictions']['total']} "
            f"policy={entry['evictions']['policy_matches']}/{entry['evictions']['total']} "
            f"ctx_limit={_fmt(entry['evictions']['context_limit_reached'])} "
            f"rule_limit={_fmt(entry['evictions']['rule_limit_reached'])} "
            f"restore_all_ok={_fmt(entry['restore']['all_ok'])} "
            f"stabilization={json.dumps(stab, sort_keys=True)} "
            f"task_trends={json.dumps(trend, sort_keys=True)}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.mem_growth2", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=DEFAULT_WORLDS)
    parser.add_argument("--control-worlds", type=int, default=CONTROL_WORLDS)
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--regimes", default=",".join(REGIMES))
    parser.add_argument("--control-regimes", default="")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--lengths", default=",".join(str(x) for x in LENGTHS))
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
        control_regimes = ([part.strip() for part in args.control_regimes.split(",")
                            if part.strip()] if args.control_regimes.strip() else None)
        variants = [part.strip() for part in args.variants.split(",") if part.strip()]
        lengths = [int(part) for part in args.lengths.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, args.control_worlds, seeds,
                          regimes, variants, lengths, args.jobs, True,
                          args.commit, args.dirty, args.image, control_regimes)
    except ValueError as error:
        print(f"lab.mem_growth2: {error}", file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
