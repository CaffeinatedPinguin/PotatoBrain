"""Perf-life reference measurement: CPU per tick, RSS, saved state, scaling (val only).

Reuses the existing resident life loops (``lab.long_life`` I0, full updated SF
``lab.skill_sf_i0`` SFI0Agent with BudgetSFJob over the TrackedContext cache, ``lab.i1_life``
all stages 1-6).  No resident algorithm is changed.  ``test`` is refused.  Timings on a
shared host are not citable; the reference run is not representative of the Dell Wyse 5070
target.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from statistics import median

from lab import long_life, skill_i0
from lab.env import SPLITS
from lab.skill_save import Resident, save

try:
    from lab import skill_sf_i0, skill_sf_dynamic
    _HAS_SF = True
except Exception:  # optional existing component
    skill_sf_i0 = skill_sf_dynamic = None
    _HAS_SF = False

try:
    from lab import e5a_voi, i1_env, i1_life
    _HAS_I1 = True
except Exception:  # optional existing component
    e5a_voi = i1_env = i1_life = None
    _HAS_I1 = False

_HAS_I1D = (_HAS_I1 and hasattr(i1_life, "I1D_VARIANTS")
            and hasattr(i1_life, "_i1d_resident"))
CONFIGS = (("i0",) + (("i0_sf",) if _HAS_SF else ())
           + (("i1",) if _HAS_I1 else ()) + (("i1d",) if _HAS_I1D else ()))
DEFAULT_TICKS = 2000
SF_MIN_TICKS = 13000  # initial budget job + mid-life model update + refreshed job
SF_UPDATE_AT = 6000  # after the first budget job has completed
DEFAULT_POPULATIONS = (1, 4, 16)
UNKNOWN = "unknown"


def _parse_cpuinfo(text):
    model, logical, physical = None, 0, set()
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key, value = key.strip().lower(), value.strip()
        if key == "processor":
            logical += 1
        elif key == "model name" and model is None:
            model = value
        elif key == "physical id":
            physical_id = value
        elif key == "core id":
            physical.add((locals().get("physical_id", ""), value))
    return {"cpu_model": model or platform.processor() or "unknown",
            "logical_cores": logical or (os.cpu_count() or 0),
            "physical_cores": len(physical) if physical else None}


def _parse_meminfo(text):
    fields = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        parts = value.split()
        if parts and parts[0].isdigit():
            fields[key.strip()] = int(parts[0])  # /proc/meminfo values are already KiB
    return fields


def _read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return ""


def _loadavg():
    return _read_text("/proc/loadavg").strip() or UNKNOWN


def _uptime():
    text = _read_text("/proc/uptime").strip()
    return text.split()[0] if text else UNKNOWN


def hardware_info():
    cpu = _parse_cpuinfo(_read_text("/proc/cpuinfo"))
    mem = _parse_meminfo(_read_text("/proc/meminfo"))
    return {
        "cpu_model": cpu["cpu_model"],
        "logical_cores": cpu["logical_cores"],
        "physical_cores": cpu["physical_cores"],
        "memory_total_kib": mem.get("MemTotal"),
        "memory_available_kib": mem.get("MemAvailable"),
        "memory_free_kib": mem.get("MemFree"),
        "proc_sources": ["/proc/cpuinfo", "/proc/meminfo"],
    }


def _status_kib(name):
    for line in _read_text("/proc/self/status").splitlines():
        if line.startswith(name + ":"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
    return None


def _rss():
    current, peak = _status_kib("VmRSS"), _status_kib("VmHWM")
    if current is None or peak is None:
        try:
            import resource
            peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except Exception:
            peak = peak or 0
        current = current or peak
    return {"rss_current_kib": int(current), "rss_peak_kib": int(peak),
            "peak_rss_kib": int(peak)}


def _reset_peak():
    try:
        Path("/proc/self/clear_refs").write_text("5\n", encoding="utf-8")
        return True
    except OSError:
        return False


def _cpu_stats(samples_ns):
    values = [int(value) for value in samples_ns]
    if not values:
        return {"samples": 0, "mean": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    ordered = sorted(values)

    def pct(q):
        index = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
        return ordered[index] / 1000.0

    return {"samples": len(values), "mean": sum(values) / len(values) / 1000.0,
            "p95": pct(0.95), "p99": pct(0.99), "max": ordered[-1] / 1000.0}


class _ResidentTimer:
    """Time calls on the resident's own components; deep-copied controls stay untimed."""

    def __init__(self, target, total_ns, clock=None):
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_total_ns", total_ns)
        object.__setattr__(self, "_clock", clock or time.process_time_ns)

    def __getattr__(self, name):
        target = object.__getattribute__(self, "_target")
        value = getattr(target, name)
        if not callable(value):
            return value
        total = object.__getattribute__(self, "_total_ns")
        clock = object.__getattribute__(self, "_clock")

        def timed(*args, **kwargs):
            started = clock()
            try:
                return value(*args, **kwargs)
            finally:
                total[0] += clock() - started

        timed.__name__ = getattr(value, "__name__", name)
        return timed

    def __setattr__(self, name, value):
        if name in ("_target", "_total_ns", "_clock"):
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_target"), name, value)

    def __deepcopy__(self, memo):
        import copy
        return copy.deepcopy(object.__getattribute__(self, "_target"), memo)


def _wrap_resident(resident, names, total_ns, clock=None):
    originals = {}
    for name in names:
        if hasattr(resident, name):
            original = getattr(resident, name)
            if original is not None:
                originals[name] = original
                setattr(resident, name, _ResidentTimer(original, total_ns, clock))
    return originals


def _restore_resident(resident, originals):
    for name, original in originals.items():
        setattr(resident, name, original)


class _WorldTimer:
    """Time world/session transitions separately from resident components.

    The wrapped methods are re-entrant: an outer session step that calls a world
    transition is counted once as world/simulation time.  Worker threads of the
    shared-tick population get per-thread totals when ``shared`` is set.
    """

    METHODS = (("lab.skill", "World", "apply"),
               ("lab.e5a_voi", "Session", "step"),
               ("lab.e5a", "Session", "step"),
               ("lab.i1_env", "CompositeSession", "step"),
               ("lab.i1_env", "InteractionSession", "step"))

    def __init__(self, clock=None, shared=False):
        self.clock = clock or time.process_time_ns
        self.shared = shared
        self.totals = {}
        self._local = threading.local()
        self._originals = []

    def _wrap(self, original):
        timer = self

        def wrapped(*args, **kwargs):
            depth = getattr(timer._local, "depth", 0)
            if depth == 0:
                started = timer.clock()
            timer._local.depth = depth + 1
            try:
                return original(*args, **kwargs)
            finally:
                timer._local.depth -= 1
                if depth == 0:
                    elapsed = timer.clock() - started
                    key = threading.get_ident() if timer.shared else "main"
                    timer.totals[key] = timer.totals.get(key, 0) + elapsed

        return wrapped

    def __enter__(self):
        import importlib
        for module_name, class_name, method in self.METHODS:
            try:
                cls = getattr(importlib.import_module(module_name), class_name)
            except (ImportError, AttributeError):
                continue
            original = cls.__dict__.get(method)
            if original is None:
                continue
            self._originals.append((cls, method, original))
            setattr(cls, method, self._wrap(original))
        return self

    def __exit__(self, exc_type, exc, tb):
        for cls, method, original in reversed(self._originals):
            setattr(cls, method, original)
        self._originals = []
        return False

    def total_ns(self):
        return int(sum(self.totals.values()))


_TICK_LOOP_FUNCS = frozenset((
    "_play_task_source", "_run_voi", "_needs_phase", "_self_acquire",
    "_c_episode", "_stage1", "_stage6"))


class _SharedTicks:
    """Gate one existing resident life step per active worker per outer tick.

    ``_I1DRunner`` reuses the stage functions of ``lab.i1_life`` and
    ``lab.skill_i0`` unchanged.  A thread-local proxy on both modules' ``time``
    detects the existing life tick loops (task ticks, VOI episodes, needs ticks
    in ``skill_i0._needs_phase``, acquisition, C episodes) and gates the
    start/end pair of each loop iteration.  Evaluator-only probe/checkpoint
    calls do not advance the shared tick; their CPU is still measured and
    classified as diagnostics.  The coordinator measures real process CPU
    between the moments the last active resident arrives, giving one sample per
    shared tick.  ``clock(caller=None)`` gates every call (used by tests).
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.registered = set()
        self.active = set()
        self.arrived = set()
        self.worker_ids = set()
        self.calls = {}
        self.gated_calls = {}
        self.round = 0

    def register(self):
        ident = threading.get_ident()
        with self.cond:
            self.registered.add(ident)
            self.active.add(ident)
            self.worker_ids.add(ident)
            self.cond.notify_all()

    def finish(self):
        ident = threading.get_ident()
        with self.cond:
            self.active.discard(ident)
            self.arrived.discard(ident)
            self.worker_ids.discard(ident)
            self.cond.notify_all()

    def gate(self):
        ident = threading.get_ident()
        with self.cond:
            self.arrived.add(ident)
            self.cond.notify_all()
            my_round = self.round
            while self.round == my_round and ident in self.active:
                self.cond.wait()

    def clock(self, caller=None):
        ident = threading.get_ident()
        worker = False
        gate = False
        with self.cond:
            if ident in self.worker_ids:
                worker = True
                if caller is None or caller in _TICK_LOOP_FUNCS:
                    number = self.calls.get(ident, 0) + 1
                    self.calls[ident] = number
                    if number % 2 == 1:
                        self.arrived.add(ident)
                        self.cond.notify_all()
                        my_round = self.round
                        while self.round == my_round and ident in self.active:
                            self.cond.wait()
                        gate = True
                        key = caller or "all"
                        self.gated_calls[key] = self.gated_calls.get(key, 0) + 1
        if worker:
            return time.thread_time_ns()
        return time.process_time_ns()

    def execute(self, targets):
        errors = []
        count = len(targets)

        def run_one(index):
            self.register()
            try:
                targets[index]()
            except BaseException as error:  # propagated to the caller below
                errors.append(error)
            finally:
                self.finish()

        threads = [threading.Thread(target=run_one, args=(index,), daemon=True)
                   for index in range(count)]
        wall_start = time.perf_counter()
        for thread in threads:
            thread.start()
        samples = []
        with self.cond:
            while len(self.registered) < count:
                self.cond.wait()
            while self.active and not self.active <= self.arrived:
                self.cond.wait()
            previous = time.process_time_ns()
            self.arrived.clear()
            self.round += 1
            self.cond.notify_all()
            while True:
                while self.active and not self.active <= self.arrived:
                    self.cond.wait()
                now = time.process_time_ns()
                samples.append(max(0, now - previous))
                previous = now
                if not self.active:
                    break
                self.arrived.clear()
                self.round += 1
                self.cond.notify_all()
        for thread in threads:
            thread.join()
        wall_s = time.perf_counter() - wall_start
        if errors:
            raise errors[0]
        return samples, wall_s


class _LifeTimeProxy:
    """Replace ``i1_life.time`` and ``skill_i0.time`` with thread CPU and the tick gate."""

    def __init__(self, coordinator):
        self.coordinator = coordinator

    def process_time_ns(self):
        caller = sys._getframe(1).f_code.co_name
        if caller in _TICK_LOOP_FUNCS:
            return self.coordinator.clock(caller)
        return time.thread_time_ns()

    def __getattr__(self, name):
        return getattr(time, name)


class _I0Runner:
    def __init__(self, split, index, seed, ticks):
        started = time.process_time_ns()
        self.ticks = int(ticks)
        self.real_ticks = 0
        self.plan = long_life._make_plan(
            split, index, long_life.CHECK_TASKS, long_life.NEW_LEARN, long_life.NEW_TASKS)
        self.resident = long_life._new_runner(split, index, seed, "context")
        self._resident_timer = [0]
        self._resident_originals = _wrap_resident(
            self.resident, ("agent",), self._resident_timer)
        self.resident_cpu_ns = 0
        self.setup_cpu_ns = time.process_time_ns() - started

    def step(self):
        started = time.process_time_ns()
        long_life._tick(self.resident, self.plan, True, long_life.PHASE_TICKS)
        elapsed = time.process_time_ns() - started
        self.real_ticks += 1
        return elapsed

    def run(self):
        samples = [self.step() for _ in range(self.ticks)]
        self.finish()
        return samples

    def finish(self):
        long_life._finish_task(self.resident)
        if self._resident_originals:
            _restore_resident(self.resident, self._resident_originals)
            self._resident_originals = {}
            self.resident_cpu_ns = self._resident_timer[0]

    def counts(self):
        agent = self.resident.agent
        model = agent.model
        experiences = agent.stats["delivered"]
        updates = agent.stats["updates"]
        predictions = agent.stats["predictions"]
        return {"experiences": experiences,
                "replays": int(getattr(model, "replays", 0)),
                "updates": updates,
                "predictions": predictions,
                "lived": agent.stats["lived"],
                "memory_contexts": getattr(model, "contexts", None),
                "memory_observations": skill_i0._memory_stats(agent)["observations"],
                "memory_log": len(getattr(model, "log", [])),
                "internal_ops": experiences + updates + predictions}

    def state_bytes(self):
        return _save_state_bytes(self.resident, "full_i0_resident")


class _I0SFRunner:
    """I0 + full updated SF: SFI0Agent with BudgetSFJob over the context-cache model.

    Life observes the same practice pairs in a changed world mid-life, so the benchmark
    includes model updates, SF invalidation, update-node charging and a refreshed job.
    """

    def __init__(self, split, index, seed, ticks):
        started = time.process_time_ns()
        from lab import skill_sf
        from lab.skill import world
        from lab.skill_belief import TrackedContext
        from lab.skill_needs import needs_task
        from lab.skill_tasks import practice
        self.split, self.index, self.seed = split, index, seed
        self.ticks = max(int(ticks), SF_MIN_TICKS)
        self.real_ticks = 0
        self.update_tick = min(SF_UPDATE_AT, max(1, self.ticks // 2))
        self.env = world(split, index)
        self.task = needs_task(split, index)
        self.changed_env = skill_sf.changed_world(self.env, self.task)
        model = TrackedContext(seed)
        self.agent = skill_sf_i0.SFI0Agent(model, seed=seed, budget=skill_i0.BUDGET)
        self.practice_stream = list(practice(split, index, skill_sf_i0.PRACTICE))
        for item, op in self.practice_stream:
            skill_i0._observe(self.agent, item, op, self.env.apply(item, op))
        model.prepare()
        self.setup_model_updates = self.agent.stats["updates"]
        self.model_updates = self.setup_model_updates
        self.setup_experiences = self.agent.stats["delivered"]
        self.life_experiences = 0
        max_level = skill_sf_i0.MAX_LEVEL
        self.max_level = max_level
        self.agent.prepare_sf_budget(self.task, weights=skill_sf_i0.W_BEFORE,
                                     max_level=max_level)
        change_tick = skill_sf_dynamic._change_tick(
            split, index, seed, self.ticks, skill_sf_i0.CHANGE_JITTER)
        self.source = skill_sf_i0.NeedsArmSource(
            "sf_budget", self.ticks, change_tick, max_level)
        self.source.bind(self.agent)
        self.resident_cpu_ns = 0
        self.setup_cpu_ns = time.process_time_ns() - started

    def _needs(self, env, count, meter, agent=None):
        return skill_i0._needs_phase(
            self.agent if agent is None else agent, env, self.split, self.index,
            self.seed, meter, self.path_meter, source=self.source, ticks=count,
            max_level=self.max_level)

    def run(self):
        meter = []
        self.path_meter = skill_i0._PathMeter()
        timer = [0]
        agent = _ResidentTimer(self.agent, timer)
        try:
            first = self._needs(self.env, self.update_tick, meter, agent)
            for item, op in self.practice_stream:
                skill_i0._observe(agent, item, op, self.changed_env.apply(item, op))
                self.life_experiences += 1
            second = self._needs(self.changed_env, self.ticks - self.update_tick,
                                 meter, agent)
        finally:
            self.resident_cpu_ns = timer[0]
        self.real_ticks = self.ticks
        self.result = {"first": first, "second": second}
        self.model_updates = self.agent.stats["updates"]
        return meter

    def counts(self):
        agent = self.agent
        stats = agent.stats
        breakdown = dict(getattr(agent, "sf_budget_breakdown", {}))
        job = getattr(agent, "sf_budget", None)
        predictions = stats["predictions"]
        updates = stats["updates"]
        experiences = stats["delivered"]
        return {"experiences": experiences,
                "replays": int(getattr(agent.model, "replays", 0)),
                "updates": updates,
                "predictions": predictions,
                "lived": stats["lived"],
                "setup_experiences": self.setup_experiences,
                "life_experiences": experiences - self.setup_experiences,
                "model_updates": updates,
                "setup_model_updates": self.setup_model_updates,
                "life_model_updates": updates - self.setup_model_updates,
                "memory_contexts": getattr(agent.model, "contexts", None),
                "memory_observations": skill_i0._memory_stats(agent)["observations"],
                "memory_log": len(getattr(agent.model, "log", [])),
                "sf_updates": getattr(agent, "sf_updates", 0),
                "sf_ready": bool(getattr(agent, "sf_ready", False)),
                "sf_invalidations": getattr(agent, "sf_invalidations", 0),
                "sf_job_generation": getattr(job, "generation", None),
                "sf_job_ticks": getattr(job, "ticks", None),
                "sf_update_nodes": breakdown.get("update", 0),
                "sf_fallback_ticks": getattr(self.source, "fallback_ticks", 0),
                "sf_budget_nodes": getattr(agent, "sf_budget_nodes", 0),
                "sf_budget_max_per_tick": getattr(agent, "sf_budget_max_per_tick", 0),
                "sf_budget_breakdown": breakdown,
                "sf_budget_cpu_us": dict(getattr(agent, "sf_budget_cpu_us", {})),
                "path_nodes_max": self.path_meter.fields()["nodes_max_per_tick"],
                "combined_nodes_max_per_tick": self.source.combined_nodes_max_per_tick,
                "internal_ops": (experiences + updates + predictions
                                 + getattr(agent, "sf_budget_nodes", 0))}

    def state_bytes(self):
        return _save_state_bytes_sf(self.agent, self.env, "full_i0_sf_budget_resident")


class _I1Runner:
    """I1 stages 1-6 life of one resident (current components: context + VOI)."""

    def __init__(self, split, index, seed, ticks):
        started = time.process_time_ns()
        from lab.skill import practice_items
        self.split, self.index, self.seed = split, index, seed
        self.requested_ticks = int(ticks)
        self.env = i1_env.world(split, index)
        self.stream = i1_env.knowledge_stream(split, index, i1_life.KNOWLEDGE)
        self.heldout = i1_env.heldout_pairs(split, index, i1_life.HELDOUT)
        pool = i1_env.a_tasks(split, index, i1_life.A_TASKS + i1_life.A_ASSESS,
                              self.env.rules)
        self.life_tasks = pool[:i1_life.A_TASKS]
        self.assess_tasks = pool[i1_life.A_TASKS:i1_life.A_TASKS + i1_life.A_ASSESS]
        self.reverse = skill_i0._reverse(self.env.rules)
        base_voi, stride = e5a_voi.E5aVoi("standard"), i1_life.B_EPISODES + i1_life.B_ASSESS
        self.life_b = i1_env.EpisodeSlice(base_voi, index * stride)
        self.assess_b = i1_env.EpisodeSlice(base_voi, index * stride + i1_life.B_EPISODES)
        pool_items = sorted(practice_items(split, index))
        self.start_item = pool_items[seed % len(pool_items)]
        self.probes = i1_env.heldout_pairs(split, index, i1_life.CHANGE_PROBES)
        self.changed_probes = [
            pair for pair in self.probes
            if self.env.rules.apply(*pair) != self.env.changed.apply(*pair)]
        self.detour_env = i1_env.new_problem_world(split, index)
        self.detour_tasks = i1_env.new_problem_tasks(split, index, i1_life.NEW_TASKS)
        self.detour_reverse = skill_i0._reverse(self.detour_env)
        self.resident = i1_life.Resident("current", self.env, seed,
                                         i1_life.DEFAULT_COMPONENTS)
        self.real_ticks = 0
        self.resident_cpu_ns = 0
        self.setup_cpu_ns = time.process_time_ns() - started

    def run(self, clock=None):
        samples = []
        r, env = self.resident, self.env
        timer = [0]
        originals = _wrap_resident(r, ("transition", "voi", "acquirer"), timer, clock)
        try:
            self.stages = {
                "stage1": i1_life._stage1(
                    r, env, self.stream, self.heldout, learn=True,
                    start_item=self.start_item, source="delivered",
                    cpu_samples=samples),
                "stage2": i1_life._stage2(
                    r, env, self.life_tasks, self.reverse, source="own",
                    cpu_samples=samples),
                "stage3": i1_life._stage3(
                    r, self.life_b, self.assess_b, self.split, i1_life.B_EPISODES,
                    i1_life.B_ASSESS, cpu_samples=samples),
                "stage4": i1_life._stage4(
                    r, env, self.split, self.index, self.seed, cpu_samples=samples),
                "stage5": i1_life._stage5(
                    r, env, self.split, self.index, self.seed, self.probes,
                    cpu_samples=samples),
                "stage6": i1_life._stage6(
                    r, env, self.split, self.index, self.seed, self.probes,
                    self.changed_probes, cpu_samples=samples),
            }
        finally:
            _restore_resident(r, originals)
            self.resident_cpu_ns = timer[0]
        s1, s2 = self.stages["stage1"], self.stages["stage2"]
        s3, s4 = self.stages["stage3"], self.stages["stage4"]
        s5, s6 = self.stages["stage5"], self.stages["stage6"]
        s4_ticks = sum(s4[family]["resident"].get("ticks", 0)
                       for family in i1_life.C_FAMILIES)
        self.real_ticks = int(s1.get("lived", 0) + s2.get("ticks", 0)
                              + s3.get("experiences", 0) + s4_ticks
                              + s5.get("ticks", 0) + s6.get("experiences", 0))
        return [sample * 1000.0 for sample in samples]  # i1 stage meters are us

    def counts(self):
        agent, voi = self.resident.transition, self.resident.voi
        stats = getattr(agent, "stats", {})
        stage4_voi = sum(self.stages["stage4"][family]["resident"]["voi_ticks"]
                         for family in i1_life.C_FAMILIES)
        voi_ticks = self.stages["stage3"]["experiences"] + stage4_voi
        memory = i1_life._memory_i1c(self.resident)
        experiences = stats.get("delivered", 0) + stats.get("own", 0) + voi_ticks
        updates = stats.get("updates", 0) + getattr(voi, "updates", 0)
        predictions = stats.get("predictions", 0)
        return {"experiences": experiences,
                "replays": int(getattr(agent.model, "replays", 0)),
                "updates": updates,
                "predictions": predictions,
                "lived": stats.get("lived", 0) + voi_ticks,
                "delivered": stats.get("delivered", 0),
                "own": stats.get("own", 0),
                "transition_updates": stats.get("updates", 0),
                "voi_updates": getattr(voi, "updates", 0),
                "memory_contexts": memory["transition"].get("contexts"),
                "memory_observations": memory["transition"].get("observations"),
                "voi_memory_size": (int(voi.memory_size())
                                    if hasattr(voi, "memory_size") else None),
                "stages": list(self.resident.stages),
                "internal_ops": experiences + updates + predictions}

    def state_bytes(self):
        return _save_state_bytes_i1(self.resident, self.env)


class _I1DRunner:
    """Actual integrated I1d life on one resident: LatentModel, per-cause SF, gap VOI, skills."""

    def __init__(self, split, index, seed, ticks):
        started = time.process_time_ns()
        from lab.skill import practice_items
        self.split, self.index, self.seed = split, index, seed
        self.requested_ticks = int(ticks)
        self.real_ticks = 0
        self.env = i1_env.world(split, index)
        self.stream = i1_env.knowledge_stream(split, index, i1_life.KNOWLEDGE)
        self.heldout = i1_env.heldout_pairs(split, index, i1_life.HELDOUT)
        pool = i1_env.a_tasks(split, index, i1_life.A_TASKS + i1_life.A_ASSESS,
                              self.env.rules)
        self.life_tasks = pool[:i1_life.A_TASKS]
        self.assess_tasks = pool[i1_life.A_TASKS:i1_life.A_TASKS + i1_life.A_ASSESS]
        self.reverse = skill_i0._reverse(self.env.rules)
        base_voi, stride = e5a_voi.E5aVoi("standard"), i1_life.B_EPISODES + i1_life.B_ASSESS
        self.life_b = i1_env.EpisodeSlice(base_voi, index * stride)
        self.assess_b = i1_env.EpisodeSlice(base_voi, index * stride + i1_life.B_EPISODES)
        pool_items = sorted(practice_items(split, index))
        self.start_item = pool_items[seed % len(pool_items)]
        self.probes = i1_env.heldout_pairs(split, index, i1_life.CHANGE_PROBES)
        self.changed_probes = [
            pair for pair in self.probes
            if self.env.rules.apply(*pair) != self.env.changed.apply(*pair)]
        self.detour_env = i1_env.new_problem_world(split, index)
        self.detour_tasks = i1_env.new_problem_tasks(split, index, i1_life.NEW_TASKS)
        self.detour_reverse = skill_i0._reverse(self.detour_env)
        self.resident = i1_life._i1d_resident("integrated", self.env, seed)
        self.stages = {}
        self.sf = {}
        self.skills_log = []
        self.resident_cpu_ns = 0
        self.sf_cpu_ns = 0
        self.setup_cpu_ns = time.process_time_ns() - started

    def run(self, clock=None):
        from lab.skill_needs import TICKS as NEEDS_TICKS
        samples = []
        r = self.resident
        st, sf = self.stages, self.sf
<<<<<<< ours
        timer, sf_timer = [0], [0]
        originals = _wrap_resident(r, ("transition", "voi", "acquirer"), timer)
        originals.update(_wrap_resident(r, ("sf",), sf_timer))
=======
        timer = [0]
        originals = _wrap_resident(r, ("transition", "voi", "acquirer", "sf"), timer,
                                   clock)
>>>>>>> theirs
        try:
            st["stage1"] = i1_life._stage1(
                r, self.env, self.stream, self.heldout, learn=True,
                start_item=self.start_item, source="delivered", cpu_samples=samples)
            sf["initial"] = i1_life._sf_stage(
                r, self.env.rules, self.split, self.index, self.seed, samples)
            sf["initial_reuse"] = i1_life._sf_stage(
                r, self.env.rules, self.split, self.index, self.seed, samples)
            trajectories = r.skill_trajectories if r.use_skills else None
            s2 = i1_life._stage2(
                r, self.env, self.life_tasks, self.reverse, source="own",
                cpu_samples=samples, diagnosis=[], trajectories=trajectories)
            s2["assess_tasks"] = len(self.assess_tasks)
            s2["assess_after"] = skill_i0._checkpoint(
                r.transition, self.env, self.assess_tasks, self.reverse)
            s2["assess_after_hits"] = int(round(
                s2["assess_after"] * len(self.assess_tasks)))
            s2["assess_fresh"] = skill_i0._checkpoint(
                i1_life._transition_agent(i1_life._fresh_name("integrated"), self.env,
                                          self.seed, r.components),
                self.env, self.assess_tasks, self.reverse)
            s2["assess_fresh_hits"] = int(round(
                s2["assess_fresh"] * len(self.assess_tasks)))
            st["stage2"] = s2
            self.skills_log.append(i1_life._learn_skills_stage(r, samples))
            st["stage3"] = i1_life._stage3(
                r, self.life_b, self.assess_b, self.split, i1_life.B_EPISODES,
                i1_life.B_ASSESS, cpu_samples=samples)
            st["stage4_r2"] = i1_life._stage4_r2(
                r, self.env, self.split, self.index, self.seed, cpu_samples=samples,
                diagnose=True)
            st["stage5"] = i1_life._stage5(
                r, self.env, self.split, self.index, self.seed, self.probes,
                cpu_samples=samples, diagnosis=[], trajectories=trajectories)
            self.skills_log.append(i1_life._learn_skills_stage(
                r, samples, env=(self.env.changed if r.use_skills else None)))
            sf["changed"] = i1_life._sf_stage(
                r, self.env.changed, self.split, self.index, self.seed, samples)
            st["stage6"] = i1_life._stage6(
                r, self.env, self.split, self.index, self.seed, self.probes,
                self.changed_probes, cpu_samples=samples, acquisition="gap_voi",
                diagnose=True)
            sf["detour"] = i1_life._sf_stage(
                r, self.detour_env, self.split, self.index, self.seed, samples)
        finally:
            _restore_resident(r, originals)
            self.sf_cpu_ns = sf_timer[0]
            self.resident_cpu_ns = timer[0] + sf_timer[0]
        s4_resident = st["stage4_r2"]["policies"]["resident_discover"]
        self.real_ticks = int(
            st["stage1"].get("lived", 0) + s2.get("ticks", 0)
            + st["stage3"].get("experiences", 0) + s4_resident.get("ticks", 0)
            + st["stage5"].get("ticks", 0) + st["stage6"].get("experiences", 0)
            + 4 * NEEDS_TICKS)
        return [sample * 1000.0 for sample in samples]  # i1d stage meters are us

    def counts(self):
        r = self.resident
        agent, voi = r.transition, r.voi
        stats = getattr(agent, "stats", {})
        s3 = self.stages["stage3"]
        s4_resident = self.stages["stage4_r2"]["policies"]["resident_discover"]
        voi_ticks = s3.get("experiences", 0) + s4_resident.get("voi_ticks", 0)
        voi_updates = s3.get("updates", 0)
        memory = i1_life._memory_i1c(r)
        model = getattr(agent, "model", agent)
        models = ([cause.model for cause in model.causes]
                  if hasattr(model, "causes") and model.causes else [model])
        mem_contexts = len(models)
        mem_observations = sum(
            sum(len(v) for v in getattr(member, "_results", {}).values())
            for member in models)
        sf = r.sf
        experiences = stats.get("delivered", 0) + stats.get("own", 0) + voi_ticks
        updates = stats.get("updates", 0) + voi_updates
        predictions = stats.get("predictions", 0)
        sf_cells = (sum(entry.get("cells", 0) for entry in sf._cache.values())
                    if sf is not None and hasattr(sf, "_cache") else 0)
        return {
            "experiences": experiences,
            "replays": int(getattr(agent.model, "replays", 0)),
            "updates": updates,
            "predictions": predictions,
            "lived": stats.get("lived", 0) + voi_ticks,
            "delivered": stats.get("delivered", 0),
            "own": stats.get("own", 0),
            "model_updates": stats.get("updates", 0),
            "voi_updates": voi_updates,
            "memory_contexts": mem_contexts,
            "memory_observations": mem_observations,
            "voi_memory_size": (int(voi.memory_size())
                                if hasattr(voi, "memory_size") else None),
            "latent_causes": memory.get("latent", {}).get("causes"),
            "latent_switches": memory.get("latent", {}).get("switches"),
            "sf_builds": getattr(sf, "builds", 0) if sf else 0,
            "sf_reuses": getattr(sf, "reuses", 0) if sf else 0,
            "sf_switches": getattr(sf, "switches", 0) if sf else 0,
            "sf_prunes": getattr(sf, "prunes", 0) if sf else 0,
            "sf_knowledge_changes": getattr(sf, "knowledge_changes", 0) if sf else 0,
            "sf_consequence_builds": (getattr(sf, "consequence_builds", 0)
                                      if sf else 0),
            "sf_cells": sf_cells,
            "skill_library": len(getattr(agent, "skills", ())),
            "skill_uses": getattr(agent, "skill_uses", 0),
            "stages": list(r.stages),
            "internal_ops": (experiences + updates + predictions
                             + (getattr(sf, "advance_nodes", 0) if sf else 0))
        }

    def state_bytes(self):
        return _save_state_bytes_i1d(self.resident)


def _save_state_bytes_i1d(resident):
    import pickle
    started = time.process_time_ns()
    wall = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resident.pickle"
            data = pickle.dumps(resident)
            path.write_bytes(data)
            size = path.stat().st_size
            save_cpu_ms = (time.process_time_ns() - started) / 1e6
            save_wall_s = time.perf_counter() - wall
            restore_started = time.process_time_ns()
            restore_wall = time.perf_counter()
            restored = pickle.loads(path.read_bytes())
            restore_cpu_ms = (time.process_time_ns() - restore_started) / 1e6
            restore_wall_s = time.perf_counter() - restore_wall
            restore_ok = hasattr(restored, "transition") and hasattr(restored, "voi")
            del restored
        return {"state_size_bytes": int(size),
                "state_save_cpu_ms": save_cpu_ms,
                "state_save_wall_s": save_wall_s,
                "state_restore_cpu_ms": restore_cpu_ms,
                "state_restore_wall_s": restore_wall_s,
                "state_restore_ok": bool(restore_ok),
                "state_scope": "full_i1d_resident_pickle"}
    except Exception as error:
        return {"state_size_bytes": None,
                "state_save_cpu_ms": (time.process_time_ns() - started) / 1e6,
                "state_save_wall_s": time.perf_counter() - wall,
                "state_restore_cpu_ms": 0.0,
                "state_restore_wall_s": 0.0,
                "state_restore_ok": False,
                "state_scope": f"unavailable ({type(error).__name__})"}


def _save_state_bytes_sf(agent, env, scope):
    """Save the full SF resident; the budget job's bound predict fields are restored after."""
    from lab import skill_save, skill_sf
    from lab.skill_sf_i0 import BudgetSFJob
    added = {cls.__name__: cls for cls in (
        BudgetSFJob, skill_sf.TransitionJob, skill_sf.StateTableJob,
        skill_sf.BaseActionJob, skill_sf.GPISolve)}
    missing = {k: v for k, v in added.items() if k not in skill_save._CLASSES}
    skill_save._CLASSES.update(missing)
    job = getattr(agent, "sf_budget", None)
    detached = []
    for obj in (job, getattr(job, "transitions", None)):
        if obj is not None and hasattr(obj, "predict"):
            detached.append((obj, obj.predict))
            obj.predict = None
    try:
        return _save_state_bytes(Resident(agent, env), scope)
    finally:
        for obj, predict in detached:
            obj.predict = predict
        for name in missing:
            skill_save._CLASSES.pop(name, None)


def _save_state_bytes_i1(resident, env):
    """Save the I1 resident with the existing skill_save format plus its two class tags."""
    from lab import skill_save
    from lab.e5a_voi import LearnedVoiAgent
    from lab.skill_belief import TrackedContext
    added = {"TrackedContext": TrackedContext, "LearnedVoiAgent": LearnedVoiAgent}
    missing = {k: v for k, v in added.items() if k not in skill_save._CLASSES}
    skill_save._CLASSES.update(missing)
    try:
        started = time.process_time_ns()
        wall = time.perf_counter()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resident.json"
            wrapper = Resident(resident.transition, env.rules, needs=resident.voi)
            save(path, wrapper)
            size = path.stat().st_size
            save_cpu_ms = (time.process_time_ns() - started) / 1e6
            save_wall_s = time.perf_counter() - wall
            restore_started = time.process_time_ns()
            restore_wall = time.perf_counter()
            from lab import skill_save
            restored = skill_save.load(path)
            restore_cpu_ms = (time.process_time_ns() - restore_started) / 1e6
            restore_wall_s = time.perf_counter() - restore_wall
            restore_ok = bool(restored is not None)
        return {"state_size_bytes": int(size),
                "state_save_cpu_ms": save_cpu_ms,
                "state_save_wall_s": save_wall_s,
                "state_restore_cpu_ms": restore_cpu_ms,
                "state_restore_wall_s": restore_wall_s,
                "state_restore_ok": restore_ok,
                "state_scope": "full_i1_components_via_skill_save_tags"}
    except Exception as error:
        return {"state_size_bytes": None, "state_save_cpu_ms": 0.0,
                "state_save_wall_s": 0.0,
                "state_restore_cpu_ms": 0.0,
                "state_restore_wall_s": 0.0,
                "state_restore_ok": False,
                "state_scope": f"unavailable ({type(error).__name__})"}
    finally:
        for name in missing:
            skill_save._CLASSES.pop(name, None)


def _save_state_bytes(resident, scope):
    from lab import skill_save
    started = time.process_time_ns()
    wall = time.perf_counter()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "resident.json"
        save(path, resident)
        size = path.stat().st_size
        save_cpu_ms = (time.process_time_ns() - started) / 1e6
        save_wall_s = time.perf_counter() - wall
        restore_started = time.process_time_ns()
        restore_wall = time.perf_counter()
        restored = skill_save.load(path)
        restore_cpu_ms = (time.process_time_ns() - restore_started) / 1e6
        restore_wall_s = time.perf_counter() - restore_wall
    return {"state_size_bytes": int(size),
            "state_save_cpu_ms": save_cpu_ms,
            "state_save_wall_s": save_wall_s,
            "state_restore_cpu_ms": restore_cpu_ms,
            "state_restore_wall_s": restore_wall_s,
            "state_restore_ok": bool(restored is not None),
            "state_scope": scope}


def _make_runner(name, split, index, seed, ticks):
    if name == "i0":
        return _I0Runner(split, index, seed, ticks)
    if name == "i0_sf" and _HAS_SF:
        return _I0SFRunner(split, index, seed, ticks)
    if name == "i1" and _HAS_I1:
        return _I1Runner(split, index, seed, ticks)
    if name == "i1d" and _HAS_I1D:
        return _I1DRunner(split, index, seed, ticks)
    raise ValueError(f"unknown or unavailable configuration {name!r}; available: {', '.join(CONFIGS)}")


def _median(values):
    values = [value for value in values if value is not None]
    return median(values) if values else None


def _row_metrics(row):
    return {key: row.get(key) for key in (
        "ticks", "ticks_requested", "measurement_samples", "samples", "internal_ops",
        "cpu_us_mean", "cpu_us_p95", "cpu_us_p99", "cpu_us_max", "cpu_total_ms",
        "process_cpu_total_ms", "process_cpu_ms", "resident_cpu_ms", "sf_cpu_ms",
        "sample_cpu_ms", "cpu_ticks_total_ms", "cpu_unmeasured_ms",
        "cpu_unmeasured_fraction", "process_cpu_us_per_real_tick",
        "resident_cpu_us_per_real_tick", "sample_cpu_us_per_real_tick",
        "resident_cpu_share_of_process", "sample_cpu_share_of_process",
        "setup_cpu_ms", "wall_s",
        "throughput_ticks_s", "rss_current_kib", "rss_peak_kib", "rss_delta_kib",
        "state_size_bytes", "experiences", "replays", "updates", "predictions", "lived",
        "life_experiences", "model_updates", "life_model_updates", "sf_invalidations",
        "sf_builds", "sf_reuses", "sf_knowledge_changes", "state_save_cpu_ms",
        "state_save_wall_s", "state_restore_cpu_ms", "state_restore_wall_s",
        "state_restore_ok", "run_cpu_ms", "organism_cpu_ms", "world_cpu_ms",
        "diagnostics_cpu_ms")}


def _measure_row(config, split, seed, ticks):
    process_start = time.process_time_ns()
    reset_ok = _reset_peak()
    baseline = _rss()["rss_current_kib"]
    runner = _make_runner(config, split, 0, seed, ticks)
    wall_start = time.perf_counter()
    run_start = time.process_time_ns()
    world_timer = _WorldTimer()
    with world_timer:
        samples = runner.run()
    run_cpu_ms = (time.process_time_ns() - run_start) / 1e6
    world_ms = world_timer.total_ns() / 1e6
    wall_s = time.perf_counter() - wall_start
    rss_after = _rss()
    state = runner.state_bytes()
    process_ns = time.process_time_ns() - process_start
    sample_ns = int(sum(samples))
    resident_ns = int(getattr(runner, "resident_cpu_ns", 0))
    process_ms = process_ns / 1e6
    sample_ms = sample_ns / 1e6
    resident_ms = resident_ns / 1e6
    unmeasured_ms = max(0.0, process_ms - sample_ms)
    cpu = _cpu_stats(samples)
    counts = runner.counts()
    ticks_real = int(getattr(runner, "real_ticks", len(samples)))
    samples_count = len(samples)
    setup_ms = runner.setup_cpu_ns / 1e6
    save_ms = state.get("state_save_cpu_ms") or 0.0
    row = {
        "config": config, "world": 0, "split": split, "seed": seed,
        "ticks": ticks_real, "ticks_requested": int(ticks),
        "measurement_samples": samples_count, "samples": samples_count,
        "cpu_samples": samples_count, "privileged": False,
        "cpu_us_mean": cpu["mean"], "cpu_us_p95": cpu["p95"],
        "cpu_us_p99": cpu["p99"], "cpu_us_max": cpu["max"],
        "cpu_per_tick_us": cpu,
        "cpu_ticks_total_ms": sample_ms,
        "cpu_samples_total_ms": sample_ms,
        "sample_cpu_ms": sample_ms,
        "resident_cpu_ms": resident_ms,
        "resident_cpu_ns": resident_ns,
<<<<<<< ours
        "sf_cpu_ms": int(getattr(runner, "sf_cpu_ns", 0)) / 1e6,
=======
        "run_cpu_ms": run_cpu_ms,
        "organism_cpu_ms": resident_ms,
        "world_cpu_ms": world_ms,
        "diagnostics_cpu_ms": max(0.0, run_cpu_ms - resident_ms - world_ms),
>>>>>>> theirs
        "process_cpu_total_ms": process_ms,
        "process_cpu_ms": process_ms,
        "cpu_total_ms": process_ms,
        "cpu_unmeasured_ms": unmeasured_ms,
        "cpu_unmeasured_fraction": (unmeasured_ms / process_ms) if process_ms > 0 else None,
        "resident_cpu_share_of_process": (resident_ms / process_ms
                                          if process_ms > 0 else None),
        "sample_cpu_share_of_process": (sample_ms / process_ms
                                        if process_ms > 0 else None),
        "cpu_beyond_setup_save_ms": max(0.0, process_ms - sample_ms - setup_ms - save_ms),
        "process_cpu_us_per_real_tick": (process_ms * 1000.0 / ticks_real
                                         if ticks_real > 0 else None),
        "resident_cpu_us_per_real_tick": (resident_ms * 1000.0 / ticks_real
                                          if ticks_real > 0 else None),
        "sample_cpu_us_per_real_tick": (sample_ms * 1000.0 / ticks_real
                                        if ticks_real > 0 else None),
        "process_cpu_us_per_sample": (process_ms * 1000.0 / samples_count
                                      if samples_count > 0 else None),
        "setup_cpu_ms": setup_ms,
        "wall_s": wall_s,
        "throughput_ticks_s": (ticks_real / wall_s) if wall_s > 0 else None,
        "throughput_samples_s": (samples_count / wall_s) if wall_s > 0 else None,
        "rss_baseline_kib": baseline,
        "rss_current_kib": rss_after["rss_current_kib"],
        "rss_peak_kib": rss_after["rss_peak_kib"],
        "peak_rss_kib": rss_after["rss_peak_kib"],
        "rss_delta_kib": max(0, rss_after["rss_peak_kib"] - baseline),
        "rss_peak_reset": reset_ok,
        **state,
    }
    for key, value in counts.items():
        row.setdefault(key, value)
    return row


_COUNT_SUM_KEYS = (
    "experiences", "replays", "updates", "predictions", "lived", "delivered", "own",
    "model_updates", "voi_updates", "sf_builds", "sf_reuses", "sf_switches",
    "sf_prunes", "sf_knowledge_changes", "sf_consequence_builds", "sf_cells",
    "skill_library", "skill_uses", "memory_contexts", "memory_observations",
    "latent_causes", "latent_switches", "internal_ops")


def _measure_scaling_i1d(config, split, seed, ticks, population):
    """I1d population in one shared tick loop over the existing stage life.

    Each resident runs its unchanged ``_I1DRunner`` stage life in a worker
    thread; the shared coordinator releases one existing life-loop step per
    active resident per outer tick.  Organism CPU is timed on the original
    resident components (per-thread CPU), world CPU on world/session steps,
    diagnostics is the remaining measured loop CPU, and save/restore are
    measured separately per resident.
    """
    process_start = time.process_time_ns()
    reset_ok = _reset_peak()
    baseline = _rss()["rss_current_kib"]
    runners = [_I1DRunner(split, 0, seed + position, ticks)
               for position in range(population)]
    setup_ns = sum(runner.setup_cpu_ns for runner in runners)
    coordinator = _SharedTicks()
    proxy = _LifeTimeProxy(coordinator)
    thread_cpu_ns = [0] * population

    def target(index):
        started = time.thread_time_ns()
        try:
            runners[index].run(clock=time.thread_time_ns)
        finally:
            thread_cpu_ns[index] = time.thread_time_ns() - started

    world_timer = _WorldTimer(clock=time.thread_time_ns, shared=True)
    old_i1_time, old_i0_time = i1_life.time, skill_i0.time
    try:
        with world_timer:
            i1_life.time = proxy
            skill_i0.time = proxy
            samples, wall_s = coordinator.execute(
                [lambda position=position: target(position)
                 for position in range(population)])
    finally:
        i1_life.time = old_i1_time
        skill_i0.time = old_i0_time
    states = [runner.state_bytes() for runner in runners]
    rss_after = _rss()
    process_ns = time.process_time_ns() - process_start
    cpu = _cpu_stats(samples)
    loop_ms = sum(samples) / 1e6
    process_ms = process_ns / 1e6
    organism_ms = sum(int(getattr(runner, "resident_cpu_ns", 0))
                       for runner in runners) / 1e6
    world_ms = world_timer.total_ns() / 1e6
    diagnostics_ms = max(0.0, loop_ms - organism_ms - world_ms)
    delta = max(0, rss_after["rss_peak_kib"] - baseline)
    real_ticks = [int(getattr(runner, "real_ticks", 0)) for runner in runners]
    total_ticks = sum(real_ticks)
    shared_ticks = len(samples)
    ticks_per_resident = int(round(median(real_ticks))) if real_ticks else 0
    state_bytes_total = sum(state.get("state_size_bytes") or 0 for state in states)
    save_ms_total = sum(state.get("state_save_cpu_ms") or 0.0 for state in states)
    restore_ms_total = sum(state.get("state_restore_cpu_ms") or 0.0
                           for state in states)
    save_wall_total = sum(state.get("state_save_wall_s") or 0.0 for state in states)
    restore_wall_total = sum(state.get("state_restore_wall_s") or 0.0
                             for state in states)
    counts_rows = [runner.counts() for runner in runners]
    counts = {}
    for key in _COUNT_SUM_KEYS:
        values = [row.get(key) for row in counts_rows
                  if isinstance(row.get(key), (int, float))]
        if values:
            counts[key] = sum(values)
    row = {
        "config": config, "population": population, "residents": population,
        "world": 0, "ticks_per_resident": ticks_per_resident,
        "real_ticks_per_resident": real_ticks,
        "shared_loop": True, "shared_tick_loop": True, "shared_world": True,
        "shared_ticks": shared_ticks, "total_ticks": total_ticks,
        "measurement_samples": len(samples), "samples": len(samples),
        "privileged": False,
        "cpu_us_mean": cpu["mean"], "cpu_us_p95": cpu["p95"],
        "cpu_us_p99": cpu["p99"], "cpu_us_max": cpu["max"],
        "cpu_per_tick_us": cpu,
        "cpu_us_mean_per_resident": cpu["mean"] / population,
        "cpu_us_per_tick_per_resident": (
            sum(samples) / total_ticks / 1000.0 if total_ticks else 0.0),
        "cpu_total_ms": process_ms,
        "process_cpu_total_ms": process_ms,
        "process_cpu_ms": process_ms,
        "cpu_samples_total_ms": loop_ms,
        "sample_cpu_ms": loop_ms,
        "shared_loop_cpu_ms_total": loop_ms,
        "shared_loop_cpu_us_per_real_tick": (
            loop_ms * 1000.0 / total_ticks if total_ticks else None),
        "loop_process_cpu_ms_total": loop_ms,
        "loop_process_cpu_ms_per_resident": loop_ms / population,
        "gated_tick_calls_by_function": dict(sorted(coordinator.gated_calls.items())),
        "organism_cpu_ms_total": organism_ms,
        "organism_cpu_ms_per_resident": organism_ms / population,
        "world_cpu_ms_total": world_ms,
        "world_cpu_ms_per_resident": world_ms / population,
        "diagnostics_cpu_ms_total": diagnostics_ms,
        "diagnostics_cpu_ms_per_resident": diagnostics_ms / population,
        "thread_cpu_ms_total": sum(thread_cpu_ns) / 1e6,
        "thread_cpu_ms_per_resident": sum(thread_cpu_ns) / 1e6 / population,
        "resident_cpu_ms_total": organism_ms,
        "resident_cpu_ms_per_resident": organism_ms / population,
        "resident_cpu_ns_total": int(organism_ms * 1e6),
        "resident_cpu_share_of_process": (organism_ms / process_ms
                                          if process_ms > 0 else None),
        "sample_cpu_share_of_process": (loop_ms / process_ms
                                        if process_ms > 0 else None),
        "diagnostics_cpu_share_of_process": (diagnostics_ms / process_ms
                                             if process_ms > 0 else None),
        "cpu_unmeasured_ms": max(0.0, process_ms - loop_ms),
        "setup_cpu_ms": setup_ns / 1e6,
        "setup_cpu_ms_per_resident": setup_ns / 1e6 / population,
        "state_size_bytes_total": int(state_bytes_total),
        "state_size_bytes_per_resident": int(state_bytes_total / population),
        "state_save_cpu_ms_total": save_ms_total,
        "state_save_cpu_ms_per_resident": save_ms_total / population,
        "state_save_wall_s": save_wall_total,
        "state_save_wall_s_per_resident": save_wall_total / population,
        "state_restore_cpu_ms_total": restore_ms_total,
        "state_restore_cpu_ms_per_resident": restore_ms_total / population,
        "state_restore_wall_s": restore_wall_total,
        "state_restore_wall_s_per_resident": restore_wall_total / population,
        "state_restore_ok": all(state.get("state_restore_ok")
                                for state in states),
        "state_save_cpu_ms": save_ms_total,
        "state_restore_cpu_ms": restore_ms_total,
        "state_size_bytes": int(state_bytes_total / population),
        "wall_s": wall_s, "wall_s_per_resident": wall_s / population,
        "throughput_ticks_s": (total_ticks / wall_s) if wall_s > 0 else None,
        "throughput_shared_ticks_s": (shared_ticks / wall_s) if wall_s > 0 else None,
        "throughput_ticks_s_per_resident": (
            total_ticks / wall_s / population if wall_s > 0 else None),
        "rss_baseline_kib": baseline,
        "rss_current_kib": rss_after["rss_current_kib"],
        "rss_peak_kib": rss_after["rss_peak_kib"],
        "peak_rss_kib": rss_after["rss_peak_kib"],
        "rss_delta_kib": delta,
        "rss_current_per_resident_kib": rss_after["rss_current_kib"] / population,
        "rss_delta_per_resident_kib": delta / population,
        "rss_peak_reset": reset_ok,
    }
    row.update(counts)
    if counts:
        row.setdefault("experiences_per_resident",
                       counts.get("experiences", 0) / population)
        row.setdefault("updates_per_resident",
                       counts.get("updates", 0) / population)
    return row


def _measure_life_growth(config, split, seed, ticks, lengths=(1, 2, 4)):
    """Checkpoints of one uninterrupted resident life at 1x/2x/4x stage cycles.

    No reset between cycles: the same resident object keeps its memory, skills
    and SF tables.  Each checkpoint records cumulative ticks/counters, state
    save/restore cost and bytes, RSS and separated CPU for that cycle.
    """
    lengths = tuple(sorted(set(int(length) for length in lengths)))
    if not lengths or lengths[0] < 1:
        raise ValueError("life-growth lengths must be positive integers")
    reset_ok = _reset_peak()
    baseline = _rss()["rss_current_kib"]
    started_cpu = time.process_time_ns()
    runner = _make_runner(config, split, 0, seed, ticks)
    cumulative_ticks = 0
    cumulative_cpu_ms = 0.0
    cumulative_organism_ms = 0.0
    cumulative_world_ms = 0.0
    cumulative_diagnostics_ms = 0.0
    checkpoints = []
    for cycle in range(1, lengths[-1] + 1):
        world_timer = _WorldTimer()
        cycle_start = time.process_time_ns()
        with world_timer:
            runner.run()
        cycle_cpu_ms = (time.process_time_ns() - cycle_start) / 1e6
        organism_ms = int(getattr(runner, "resident_cpu_ns", 0)) / 1e6
        world_ms = world_timer.total_ns() / 1e6
        diagnostics_ms = max(0.0, cycle_cpu_ms - organism_ms - world_ms)
        cycle_ticks = int(getattr(runner, "real_ticks", 0))
        cumulative_ticks += cycle_ticks
        cumulative_cpu_ms += cycle_cpu_ms
        cumulative_organism_ms += organism_ms
        cumulative_world_ms += world_ms
        cumulative_diagnostics_ms += diagnostics_ms
        if cycle not in lengths:
            continue
        state = runner.state_bytes()
        counts = runner.counts()
        numeric = {key: value for key, value in counts.items()
                   if isinstance(value, (int, float))}
        rss = _rss()
        checkpoints.append({
            "config": config, "world": 0, "split": split, "seed": seed,
            "length_x": cycle, "cycles": cycle, "cycle_ticks": cycle_ticks,
            "ticks": cumulative_ticks,
            "cycle_cpu_ms": cycle_cpu_ms, "cumulative_cpu_ms": cumulative_cpu_ms,
            "cycle_organism_cpu_ms": organism_ms,
            "cumulative_organism_cpu_ms": cumulative_organism_ms,
            "cycle_world_cpu_ms": world_ms,
            "cumulative_world_cpu_ms": cumulative_world_ms,
            "cycle_diagnostics_cpu_ms": diagnostics_ms,
            "cumulative_diagnostics_cpu_ms": cumulative_diagnostics_ms,
            "rss_baseline_kib": baseline,
            "rss_current_kib": rss["rss_current_kib"],
            "rss_peak_kib": rss["rss_peak_kib"],
            "rss_delta_kib": max(0, rss["rss_peak_kib"] - baseline),
            "rss_peak_reset": reset_ok,
            **state,
            **numeric,
        })
    return checkpoints


def population_cost_load(scaling_rows, hardware, tick_rate=10.0):
    """Actual measured population CPU against the 30-40% target and 50% hard limit.

    Uses measured population rows only (not an I0 extrapolation and not a linear
    formula from N=1).  ``process`` is the real whole-process CPU (setup +
    shared loop + final state save/restore); ``shared_loop`` is the measured
    sum of shared-loop tick samples; organism/world/diagnostics are measured
    inside that loop.  CPU per clock second is
    ``tick_rate * population * cpu_s_per_resident_tick`` where the per-tick
    term is the measured category CPU divided by the measured total real ticks.
    """
    if tick_rate <= 0:
        raise ValueError("tick_rate must be positive")
    cores = max(1, int(hardware.get("logical_cores") or 1))
    rows_out = []
    for row in scaling_rows:
        population = int(row.get("population") or row.get("residents") or 1)
        total_ticks = int(row.get("total_ticks") or 0)
        base = {
            "process": row.get("process_cpu_total_ms",
                               row.get("loop_process_cpu_ms_total",
                                       row.get("sample_cpu_ms"))),
            "shared_loop": row.get("loop_process_cpu_ms_total",
                                   row.get("sample_cpu_ms")),
            "organism": row.get("organism_cpu_ms_total",
                                row.get("resident_cpu_ms_total")),
            "world": row.get("world_cpu_ms_total"),
            "diagnostics": row.get("diagnostics_cpu_ms_total"),
        }
        categories = {}
        for name, ms in base.items():
            if ms is None or total_ticks <= 0:
                categories[name] = None
                continue
            per_tick_s = (float(ms) / 1000.0) / total_ticks
            cpu_s = float(tick_rate) * population * per_tick_s
            frac_all = cpu_s / cores
            categories[name] = {
                "cpu_ms_total": float(ms),
                "cpu_us_per_real_tick": per_tick_s * 1e6,
                "cpu_s_per_clock_s": cpu_s,
                "one_core_percent": 100.0 * cpu_s,
                "all_cores_percent": 100.0 * frac_all,
                "fraction_of_hard_limit": frac_all / 0.5,
                "within_mean_target_30_40": frac_all <= 0.4,
                "meets_hard_limit_50": frac_all <= 0.5,
            }
        process = categories.get("process") or {}
        rows_out.append({
            "config": row.get("config"), "population": population,
            "residents": population, "total_ticks": total_ticks,
            "categories": categories,
            "cpu_s_per_clock_s": process.get("cpu_s_per_clock_s"),
            "one_core_percent": process.get("one_core_percent"),
            "all_cores_percent": process.get("all_cores_percent"),
            "fraction_of_hard_limit": process.get("fraction_of_hard_limit"),
            "within_mean_target_30_40": process.get("within_mean_target_30_40"),
            "meets_hard_limit_50": process.get("meets_hard_limit_50"),
        })
    return {
        "tick_rate_hz": float(tick_rate), "logical_cores": cores,
        "load_limits": {"mean_target_range": [0.30, 0.40], "hard_limit": 0.50,
                        "basis": "measured whole-process CPU per real resident tick "
                                 "times resident count and clock rate, fraction of "
                                 "declared logical-core CPU"},
        "assumptions": [
            "measured population CPU rows only; no extrapolation from I0 or N=1",
            "per-tick CPU = measured category CPU / measured total real ticks",
            "process category is real whole-process CPU including setup, shared loop "
            "and final state save/restore",
            "shared_loop category is the measured sum of shared-loop tick samples; "
            "organism/world/diagnostics are measured inside that loop",
            "world term uses measured world/session steps, not a full future world cost",
            "one logical core = 1 CPU-second per clock second; tick_rate is an input",
            "results are not a Dell Wyse 5070 capacity proof"],
        "rows": rows_out,
    }


def _measure_scaling(config, split, seed, ticks, population):
    """Population scaling in one shared tick loop (outer tick, inner residents)."""
    if config == "i1d":
        return _measure_scaling_i1d(config, split, seed, ticks, population)
    process_start = time.process_time_ns()
    reset_ok = _reset_peak()
    baseline = _rss()["rss_current_kib"]
    runners, setup_ns = [], 0
    for position in range(population):
        runner = _make_runner(config, split, 0, seed + position, ticks)
        setup_ns += runner.setup_cpu_ns
        runners.append(runner)
    if config != "i0" and population > 1:
        raise ValueError("shared-tick population scaling supports config 'i0' only")
    wall_start = time.perf_counter()
    samples = []
    if config == "i0":
        shared_ticks = int(ticks)
        for _ in range(shared_ticks):
            started = time.process_time_ns()
            for runner in runners:
                runner.step()
            samples.append(time.process_time_ns() - started)
        for runner in runners:
            runner.finish()
    else:
        runner = runners[0]
        samples = runner.run()
        shared_ticks = int(getattr(runner, "real_ticks", len(samples)))
    wall_s = time.perf_counter() - wall_start
    states = [runner.state_bytes() for runner in runners]
    rss_after = _rss()
    process_ns = time.process_time_ns() - process_start
    cpu = _cpu_stats(samples)
    sample_ms = sum(samples) / 1e6
    process_ms = process_ns / 1e6
    resident_ms = sum(getattr(runner, "resident_cpu_ns", 0)
                      for runner in runners) / 1e6
    delta = max(0, rss_after["rss_peak_kib"] - baseline)
    total_ticks = population * shared_ticks
    state_bytes_total = sum(state.get("state_size_bytes") or 0 for state in states)
    state_save_ms_total = sum(state.get("state_save_cpu_ms") or 0.0 for state in states)
    return {
        "config": config, "population": population, "residents": population,
        "world": 0, "ticks_per_resident": shared_ticks,
        "shared_loop": True, "shared_tick_loop": True, "shared_world": True,
        "shared_ticks": shared_ticks, "total_ticks": total_ticks,
        "measurement_samples": len(samples), "samples": len(samples),
        "privileged": False,
        "cpu_us_mean": cpu["mean"], "cpu_us_p95": cpu["p95"],
        "cpu_us_p99": cpu["p99"], "cpu_us_max": cpu["max"],
        "cpu_per_tick_us": cpu,
        "cpu_us_mean_per_resident": cpu["mean"] / population,
        "cpu_us_per_tick_per_resident": (
            sum(samples) / total_ticks / 1000.0 if total_ticks else 0.0),
        "cpu_total_ms": process_ms,
        "process_cpu_total_ms": process_ms,
        "process_cpu_ms": process_ms,
        "cpu_samples_total_ms": sample_ms,
        "sample_cpu_ms": sample_ms,
        "resident_cpu_ms_total": resident_ms,
        "resident_cpu_ms_per_resident": resident_ms / population,
        "resident_cpu_share_of_process": (resident_ms / process_ms
                                          if process_ms > 0 else None),
        "sample_cpu_share_of_process": (sample_ms / process_ms
                                        if process_ms > 0 else None),
        "cpu_unmeasured_ms": max(0.0, process_ms - sample_ms),
        "setup_cpu_ms": setup_ns / 1e6,
        "state_size_bytes_total": int(state_bytes_total),
        "state_size_bytes_per_resident": int(state_bytes_total / population),
        "state_save_cpu_ms_total": state_save_ms_total,
        "state_save_cpu_ms_per_resident": state_save_ms_total / population,
        "state_save_cpu_ms": state_save_ms_total,
        "state_size_bytes": int(state_bytes_total / population),
        "wall_s": wall_s, "wall_s_per_resident": wall_s / population,
        "throughput_ticks_s": (total_ticks / wall_s) if wall_s > 0 else None,
        "throughput_shared_ticks_s": (shared_ticks / wall_s) if wall_s > 0 else None,
        "throughput_ticks_s_per_resident": (
            total_ticks / wall_s / population if wall_s > 0 else None),
        "rss_baseline_kib": baseline,
        "rss_current_kib": rss_after["rss_current_kib"],
        "rss_peak_kib": rss_after["rss_peak_kib"],
        "peak_rss_kib": rss_after["rss_peak_kib"],
        "rss_delta_kib": delta,
        "rss_current_per_resident_kib": rss_after["rss_current_kib"] / population,
        "rss_delta_per_resident_kib": delta / population,
        "rss_peak_reset": reset_ok,
    }


def _measure_world_tick(split, index, ticks):
    """Measure the world-only cost: one environment transition per tick on the same world."""
    from lab.skill import world
    from lab.skill_tasks import practice
    pairs = practice(split, index, 96)
    env = world(split, index)
    ticks = max(1, int(ticks))
    started = time.process_time_ns()
    for tick in range(ticks):
        item, op = pairs[tick % len(pairs)]
        env.apply(item, op)
    elapsed = time.process_time_ns() - started
    return {"ticks": ticks, "world_tick_cpu_us_mean": elapsed / 1000.0 / ticks,
            "world_tick_cpu_us_total": elapsed / 1000.0,
            "full_world_simulation_cost": False,
            "scope": "one skill.World.apply transition per tick only; NOT the full future "
                     "world simulation cost (no shared world loop, observations, I/O, "
                     "spawning or population bookkeeping)"}


def world_cost(entry, hardware, world_tick_us, tick_rate, populations=(1,),
               shares=(0.3, 0.4, 0.5), measured_populations=None):
    """Resident CPU against the 30-40 % target and 50 % hard limit on a declared hardware.

    Resident tick cost uses resident-only CPU divided by REAL simulated ticks when present
    (never sample count).  The world term is one transition per tick, a lower bound, not
    full world simulation cost.  Populations not in ``measured_populations`` are labelled
    unmeasured and never treated as extrapolated from another configuration.
    """
    if tick_rate <= 0:
        raise ValueError("tick_rate must be positive")
    resident_us = entry.get("resident_cpu_us_per_real_tick")
    if resident_us is None:
        resident_us = entry["cpu_us_mean"]
        source = "cpu_us_mean (legacy fallback; sample mean, not real-tick resident CPU)"
    else:
        source = "resident_cpu_us_per_real_tick (resident-only CPU / real ticks)"
    resident_s = float(resident_us) / 1e6
    world_s = float(world_tick_us) / 1e6
    cores = max(1, int(hardware.get("logical_cores") or 1))
    measured = (set(int(pop) for pop in populations)
                if measured_populations is None
                else set(int(pop) for pop in measured_populations))
    cases = []
    for population in populations:
        population = int(population)
        cpu_s = tick_rate * (population * resident_s + world_s)
        frac = cpu_s / cores
        is_measured = population in measured
        cases.append({
            "residents": population,
            "populations_measured": is_measured,
            "population_measured": is_measured,
            "measurement_status": ("measured resident population" if is_measured
                                   else "not measured for this config; no extrapolation "
                                        "from another config"),
            "cpu_s_per_clock_s": cpu_s,
            "one_core_percent": 100.0 * cpu_s,
            "all_cores_percent": 100.0 * cpu_s / cores,
            "fraction_all_cores": frac,
            "fraction_of_hard_limit": frac / 0.5,
            "within_mean_target_30_40": frac <= 0.4,
            "meets_hard_limit_50": frac <= 0.5})
    fit = {}
    for share in shares:
        key = f"{int(round(share * 100))}%"
        budget = float(share) * cores
        all_cores = (math.floor((budget / tick_rate - world_s) / resident_s)
                     if resident_s > 0 else None)
        one_core = (math.floor((float(share) / tick_rate - world_s) / resident_s)
                    if resident_s > 0 else None)
        fit[key] = {
            "budget_cpu_s_per_clock_s": budget,
            "all_cores_residents": max(0, all_cores) if all_cores is not None else None,
            "one_core_residents": max(0, one_core) if one_core is not None else None}
    return {
        "config": entry.get("config"),
        "tick_rate_hz": float(tick_rate),
        "resident_cpu_s_per_tick": resident_s,
        "resident_cpu_source": source,
        "world_tick_cpu_s_per_tick": world_s,
        "hardware_logical_cores": cores,
        "measured_populations": sorted(measured),
        "unmeasured_populations": sorted(set(int(pop) for pop in populations) - measured),
        "full_world_cost_measured": False,
        "world_cost_scope": "lower_bound_from_single_transition_not_full_world; "
                            "unmeasured populations flagged population_measured=false",
        "world_cost_is_lower_bound": True,
        "load_limits": {
            "mean_target_range": [0.30, 0.40],
            "hard_limit": 0.50,
            "basis": "CPU-only fraction of total declared logical-core CPU seconds per "
                     "clock second; whole-simulation average target 30-40%, hard limit 50%",
            "hardware_relative": True,
            "p1_p6_status": "proposals, not requirements"},
        "assumptions": [
            "tick_rate is world clock ticks per second (input, not a measured Wyse value)",
            "resident tick cost is resident-only CPU per REAL simulated tick (not per sample)",
            "the world term is one transition per tick only, a lower bound, NOT the full "
            "future world cost (explicitly unmeasured)",
            "CPU cost scales linearly with residents; one thread per resident; CPU-only",
            "one logical core provides 1.0 CPU-second per clock second",
            "unmeasured populations are not extrapolated from another configuration",
            "results are relative to the declared logical-core count and are not a Wyse "
            "hardware capacity proof; P1-P6 are proposals"],
        "formula": ("resident_cpu_s_per_tick = resident_cpu_us_per_real_tick / 1e6; "
                    "cpu_s_per_clock_s(N) = tick_rate * (N * resident_cpu_s_per_tick "
                    "+ world_tick_cpu_s_per_tick_lower_bound); all_cores_percent = 100 * "
                    "cpu_s_per_clock_s / logical_cores; fit(S) = floor((S * "
                    "logical_cores / tick_rate - world_tick_cpu_s_per_tick) / "
                    "resident_cpu_s_per_tick)"),
        "cases": cases,
        "fit": fit}


def render_world_costs(report):
    lines = ["| config | tick rate Hz | residents | CPU s/s clock | % one core | "
             "% all cores | 30% fit (all cores) | 40% fit (all cores) | "
             "50% fit (all cores) | within 50% limit |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for entry in report.get("world_costs", []):
        for case in entry["cases"]:
            fit30 = entry.get("fit", {}).get("30%", {}).get("all_cores_residents", "n/a")
            lines.append(
                f"| {entry['config']} | {entry['tick_rate_hz']:g} | {case['residents']} | "
                f"{case['cpu_s_per_clock_s']:.3f} | {case['one_core_percent']:.1f} | "
                f"{case['all_cores_percent']:.1f} | {fit30} | "
                f"{entry['fit']['40%']['all_cores_residents']} | "
                f"{entry['fit']['50%']['all_cores_residents']} | "
                f"{'yes' if case.get('meets_hard_limit_50') else 'no'} |")
    return "\n".join(lines)


def _isolated_measure(worker, config, split, seed, ticks, index):
    """Run one measurement in a clean process so /proc peak RSS is not an earlier test's."""
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "worker.json"
        command = [sys.executable, "-m", "lab.perf_life", "--worker", worker,
                   "--split", split, "--worker-config", config, "--seeds", str(seed),
                   "--ticks", str(ticks), "--worker-index", str(index),
                   "--out", str(output)]
        proc = subprocess.run(command, capture_output=True, text=True,
                              cwd=str(Path(__file__).resolve().parents[1]))
        if proc.returncode != 0:
            raise RuntimeError(f"perf_life worker failed: {proc.stderr.strip()}")
        return json.loads(output.read_text(encoding="utf-8"))


def evaluate(split, configs=CONFIGS, ticks=DEFAULT_TICKS, seeds=(0,),
             populations=DEFAULT_POPULATIONS, scale_config=None, machine=UNKNOWN,
             commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN, tick_rate=10.0,
             life_growth=True):
    if split != "val":
        raise ValueError("only val is allowed; train and test are refused")
    configs, seeds, populations = tuple(configs), tuple(seeds), tuple(populations)
    if (not configs or any(name not in CONFIGS for name in configs)
            or not seeds or any(not isinstance(seed, int) for seed in seeds)
            or not isinstance(ticks, int) or ticks < 1
            or not populations
            or any(not isinstance(pop, int) or pop < 1 for pop in populations)
            or not isinstance(tick_rate, (int, float)) or tick_rate <= 0
            or not isinstance(life_growth, bool)):
        raise ValueError("invalid configs, seeds, ticks, populations or tick_rate")
    if scale_config is None:
        scale_config = "i0" if "i0" in configs else configs[0]
    if scale_config not in configs:
        raise ValueError("scale_config must be one of the selected configs")
    started = time.process_time_ns()
    load_before = _loadavg()
    uptime_before = _uptime()
    rows = []
    for seed in seeds:
        for name in configs:
            rows.append(_isolated_measure("row", name, split, seed, ticks, 0))
    scaling = []
    base_seed = seeds[0]
    for population in populations:
        scaling.append(_isolated_measure(
            "scaling", scale_config, split, base_seed, ticks, population))
    growth_rows = []
    if life_growth and "i1d" in configs and _HAS_I1D:
        for seed in seeds:
            growth_rows.extend(_isolated_measure(
                "life", "i1d", split, seed, ticks, 0))
    load_after = _loadavg()
    uptime_after = _uptime()
    world_tick = _measure_world_tick(split, 0, ticks)
    hardware = hardware_info()
    summary = []
    for name in configs:
        data = [row for row in rows if row["config"] == name]
        if not data:
            continue
        entry = {"config": name, "runs": len(data),
                 "per_seed": {str(row["seed"]): _row_metrics(row) for row in data}}
        for key in _row_metrics(data[0]):
            entry[key] = _median([row.get(key) for row in data])
        summary.append(entry)
    world_costs = []
    for entry in summary:
        name = entry["config"]
        measured = (list(populations) if name == scale_config
                    else [pop for pop in populations if pop == 1])
        item = world_cost(entry, hardware, world_tick["world_tick_cpu_us_mean"],
                          tick_rate, populations, measured_populations=measured)
        item["shared_population_measured"] = name == scale_config
        item["shared_population_measurement_config"] = scale_config
        if name != scale_config:
            item["shared_population_note"] = (
                "multi-resident shared-tick population not measured for this config; "
                "not extrapolated from another config")
        world_costs.append(item)
    population_costs = population_cost_load(scaling, hardware, tick_rate)

    return {
        "split": split, "configs": list(configs), "available_configs": list(CONFIGS),
        "ticks": int(ticks), "seeds": list(seeds), "populations": list(populations),
        "scale_config": scale_config, "privileged": [],
        "resident_algorithm_changes": False,
        "ceiling_oracle": None,
        "world_tick": world_tick, "world_costs": world_costs,
        "population_costs": population_costs,
        "life_growth": growth_rows,
        "full_world_cost_measured": False,
        "world_cost_scope": "lower_bound_from_single_transition_not_full_world",
        "shared_population": {
            "measured_config": scale_config,
            "measured_populations": list(populations),
            "unmeasured_configs": [name for name in configs if name != scale_config],
            "rule": "multi-resident shared-tick population is measured only for the "
                    "scaling config; other configs are flagged population_measured=false "
                    "and never extrapolated from another config",
            "no_extrapolation_from_other_config": True},
        "cpu_columns": {
            "process_cpu_total_ms": "real process_time from before setup through run+save",
            "organism_cpu_ms": "resident component calls on the original resident "
                               "(deep-copied controls/fresh/ceiling stay untimed)",
            "resident_cpu_ms": "alias of organism_cpu_ms (resident-only CPU)",
            "world_cpu_ms": "world transition and session step CPU (re-entrant, outer only)",
            "diagnostics_cpu_ms": "measured run CPU outside organism components and "
                                  "world/session steps (evaluator assessments, controls, "
                                  "fresh/diagnostic copies and stage-loop overhead)",
            "sample_cpu_ms": "sum of internal timing samples",
            "state_save_cpu_ms": "state save CPU on disk; state_restore_cpu_ms reloads it",
            "resident_cpu_us_per_real_tick": "organism CPU / real simulated ticks",
            "note": "world_cost uses resident_cpu_us_per_real_tick when present"},
        "target": {"platform": "Dell Wyse 5070", "cpu_only": True,
                   "mean_load_target": [0.30, 0.40], "hard_load_limit": 0.50,
                   "basis": "whole-simulation CPU fraction under explicit assumptions; "
                            "P1-P6 are proposals, not requirements",
                   "hardware_relative": True},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version(), "machine": machine,
                     "platform": platform.platform(),
                     "loadavg_before": load_before, "loadavg_after": load_after,
                     "uptime_before": uptime_before, "uptime_after": uptime_after,
                     "measurement_sequential": True,
                     "shared_tick_population": True,
                     "tick_rate_hz": float(tick_rate),
                     "logical_cores": max(1, int(hardware.get("logical_cores") or 1)),
                     "hardware": {key: hardware.get(key) for key in (
                         "cpu_model", "logical_cores", "physical_cores",
                         "memory_total_kib")}},
        "hardware": hardware,
        "rows": rows, "scaling": scaling, "summary": summary,
        "cpu_s": (time.process_time_ns() - started) / 1e9,
        "peak_rss_kib": max([row["rss_peak_kib"] for row in rows + scaling] or [0]),
        "notes": ["reference only; not representative of the Dell Wyse 5070",
                  "timings on a shared host are not citable",
                  "no oracle or ceiling arm; cost protocol only",
                  "process, organism/resident, world, diagnostics, sample and save/restore "
                  "CPU are separate columns",
                  "world_cost uses resident_cpu_us_per_real_tick (real ticks, not samples)",
                  "I1d shared population is measured directly in one outer tick loop; "
                  "other non-scaling configs are flagged, never extrapolated from I0",
                  "population_costs uses measured shared-loop rows, not a linear I0 formula",
                  "life_growth checkpoints repeat existing i1d stage cycles on one resident "
                  "without reset at 1x/2x/4x",
                  "a single World.apply transition is a lower bound, not full world cost",
                  "target: Wyse 5070 CPU-only, 30-40% mean, hard limit 50% under explicit "
                  "hardware-relative assumptions; P1-P6 are proposals, not requirements"],
    }


def render_comparison(reports):
    lines = [
        "| machine | hardware | commit | config | ticks | samples | ops | "
        "CPU mean/p95/p99/max us | resident CPU ms | sample CPU ms | process CPU ms | "
        "peak RSS MiB | state MiB | save ms | ticks/s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for report in reports:
        manifest = report.get("manifest", {})
        hardware = report.get("hardware", {})
        machine = manifest.get("machine") or UNKNOWN
        hw = (f"{hardware.get('cpu_model', UNKNOWN)}; "
              f"{hardware.get('logical_cores', '?')} cores; "
              f"{(hardware.get('memory_total_kib') or 0) / 1024 / 1024:.1f} GiB")
        commit = manifest.get("commit", UNKNOWN)
        dirty = manifest.get("dirty", UNKNOWN)
        version = f"{commit} (dirty={dirty})"
        for row in report.get("summary", []):
            def num(key, digits=2):
                value = row.get(key)
                return "n/a" if value is None else f"{value:.{digits}f}"
            def count(key):
                value = row.get(key)
                return "n/a" if value is None else f"{value:g}" if isinstance(
                    value, float) else str(value)
            rss = row.get("rss_peak_kib")
            state = row.get("state_size_bytes")
            ticks = row.get("ticks")
            ticks_text = "n/a" if ticks is None else (
                f"{ticks:g}" if isinstance(ticks, float) else str(ticks))
            cpu = (f"{num('cpu_us_mean')}/{num('cpu_us_p95')}/"
                   f"{num('cpu_us_p99')}/{num('cpu_us_max')}")
            lines.append(
                f"| {machine} | {hw} | {version} | {row.get('config')} | "
                f"{ticks_text} | {count('measurement_samples')} | "
                f"{count('internal_ops')} | {cpu} | {num('resident_cpu_ms')} | "
                f"{num('sample_cpu_ms')} | {num('process_cpu_total_ms')} | "
                f"{'n/a' if rss is None else f'{rss / 1024:.1f}'} | "
                f"{'n/a' if state is None else f'{state / 1048576:.2f}'} | "
                f"{num('state_save_cpu_ms')} | "
                f"{num('throughput_ticks_s', 1)} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.perf_life", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--ticks", type=int, default=DEFAULT_TICKS)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--populations", default="1,4,16")
    parser.add_argument("--scale-config", default=None)
    parser.add_argument("--machine", default=UNKNOWN)
    parser.add_argument("--tick-rate", type=float, default=10.0)
    for flag in ("--commit", "--dirty", "--image"):
        parser.add_argument(flag, default=UNKNOWN)
    parser.add_argument("--no-life-growth", dest="life_growth", action="store_false",
                        help="skip the i1d 1x/2x/4x life-growth checkpoints")
    parser.set_defaults(life_growth=True)
    parser.add_argument("--worker", choices=("row", "scaling", "life"),
                        help=argparse.SUPPRESS)
    parser.add_argument("--worker-config", default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-index", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--out", required=True, help="output JSON report")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        if args.split != "val":
            raise ValueError("only val is allowed; train and test are refused")
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        if args.worker is not None:
            seed = seeds[0] if seeds else 0
            if args.worker == "row":
                payload = _measure_row(args.worker_config, args.split, seed, args.ticks)
            elif args.worker == "scaling":
                payload = _measure_scaling(
                    args.worker_config, args.split, seed, args.ticks, args.worker_index)
            else:
                payload = _measure_life_growth(
                    args.worker_config, args.split, seed, args.ticks)
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            return 0
        populations = [int(part) for part in args.populations.split(",") if part.strip()]
        configs = [part.strip() for part in args.configs.split(",") if part.strip()]
        report = evaluate(args.split, configs, args.ticks, seeds, populations,
                          args.scale_config, args.machine, args.commit, args.dirty,
                          args.image, args.tick_rate, args.life_growth)
    except ValueError as error:
        print(f"lab.perf_life: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
