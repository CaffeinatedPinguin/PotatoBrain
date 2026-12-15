"""I0 screening: one minimal resident stream without resets or phase labels.

Learning -> tasks -> A/B/A rule change -> needs fixed rotation; context/overwrite/random/ceiling
variants share stream and budget. ``test`` is refused.
"""
from __future__ import annotations
import argparse, copy, json, platform, random, sys, time
from pathlib import Path
from lab.env import SPLITS
from lab.skill import OPS, detour_world, items, world
from lab.skill_agents import ModelAgent, RandomAgent
from lab.skill_context import ContextAgent, _streams, memory
from lab.skill_eval import _median
from lab.skill_needs import (MAX_LEVEL, TICKS as NEEDS_TICKS, PlanCache, _turn, needs_task,
                             select_need)
from lab.skill_tasks import detour_tasks, practice, tasks
from lab.skill_thinking import Rules, Thinker
from lab.skill_transfer import target_world
DEPTH, BUDGET, LEARN, TASKS, CHECK = 4, 16, 32, 2, 4
TASK_ACTIONS, TASK_TICKS = 2 * DEPTH, 4 * DEPTH
CHANGED, NEW_LEARN, NEW_TASKS = 2, 96, 2
VARIANTS = ("i0_context", "i0_overwrite", "random", "ceiling")
PATHS = ("direct", "resumed", "new", "needs")
INVALIDATION_CAUSES = ("contradiction", "context", "predictions")
UNKNOWN = "unknown"

class _Counted:
    """Count every model prediction made by the planner without changing behaviour."""
    def __init__(self, model, stats):
        self.model, self.stats = model, stats
        self.tried = getattr(model, "tried", ())
    def predict(self, item, op):
        self.stats["predictions"] += 1
        return self.model.predict(item, op)

class _PathMeter:
    """CPU/nodes per planning path (direct/resumed/new/needs) and prediction verification."""
    def __init__(self):
        self.cpu_ns = {path: [] for path in PATHS}
        self.ticks = {path: 0 for path in PATHS}
        self.nodes = {path: 0 for path in PATHS}
        self.nodes_max = {path: 0 for path in PATHS}
        self.verify_nodes = 0
        self.verify_max = 0
        self.verify_cpu_ns = []
        self.nodes_max_per_tick = 0
    def add(self, path, elapsed_ns, per_path_nodes, verify_nodes=0, verify_ns=0,
            verify_included=False):
        path = path if path in self.cpu_ns else "direct"
        self.cpu_ns[path].append(elapsed_ns)
        self.ticks[path] += 1
        total = 0
        for name in PATHS:
            value = int(per_path_nodes.get(name, 0))
            self.nodes[name] += value
            self.nodes_max[name] = max(self.nodes_max[name], value)
            total += value
        verify_nodes = int(verify_nodes)
        self.verify_nodes += verify_nodes
        self.verify_max = max(self.verify_max, verify_nodes)
        if verify_nodes or verify_ns:
            self.verify_cpu_ns.append(int(verify_ns))
        if not verify_included:
            total += verify_nodes
        self.nodes_max_per_tick = max(self.nodes_max_per_tick, total)
    def fields(self):
        out = {"nodes_max_per_tick": self.nodes_max_per_tick,
               "nodes_verify": self.verify_nodes,
               "nodes_verify_max": self.verify_max,
               "cpu_verify_us_mean": (sum(self.verify_cpu_ns) / len(self.verify_cpu_ns) / 1000.0
                                      if self.verify_cpu_ns else 0.0),
               "cpu_verify_us_max": (max(self.verify_cpu_ns) / 1000.0
                                     if self.verify_cpu_ns else 0.0)}
        for path in PATHS:
            values = self.cpu_ns[path]
            out[f"cpu_{path}_us_mean"] = (sum(values) / len(values) / 1000.0
                                          if values else 0.0)
            out[f"cpu_{path}_us_max"] = max(values) / 1000.0 if values else 0.0
            out[f"ticks_{path}"] = self.ticks[path]
            out[f"nodes_{path}"] = self.nodes[path]
            out[f"nodes_{path}_max"] = self.nodes_max[path]
        return out

class TrueRules(Rules):
    """Perfect predictor for the ceiling control; it never observes or learns."""
    def observe(self, item, op, result):
        pass

class I0Agent:
    """Memory model plus resumable planning with a fixed node budget per tick."""
    def __init__(self, model, seed=0, budget=BUDGET):
        self.model, self.seed, self.budget = model, seed, budget
        self.rng, self.thinker = random.Random(seed), None
        self.last_path, self.last_nodes = "direct", 0
        self.last_path_nodes = {path: 0 for path in PATHS}
        self.invalidations = 0
        self.invalidation_causes = {cause: 0 for cause in INVALIDATION_CAUSES}
        self.stats = {"lived": 0, "delivered": 0, "updates": 0, "predictions": 0}
        self.last_verify_nodes = self.last_verify_ns = self._tick_nodes = 0
    def start_task(self):
        self.thinker = Thinker(_Counted(self.model, self.stats), self.budget, "resume",
                               self.seed)
        self.thinker.rng = self.rng  # persistent, no phase-dependent seed
        self.last_path, self.last_nodes = "direct", 0
        self.last_path_nodes = {path: 0 for path in PATHS}
        self.last_verify_nodes = self.last_verify_ns = self._tick_nodes = 0
    def end_task(self):
        self.thinker = None
        self.last_path, self.last_nodes = "direct", 0
        self.last_path_nodes = {path: 0 for path in PATHS}
        self.last_verify_nodes = self.last_verify_ns = self._tick_nodes = 0
    def _knowledge(self, item, op):
        model = self.model
        current = getattr(model, "current", None)
        models = getattr(model, "models", ())
        selected = (models[current] if isinstance(current, int)
                    and 0 <= current < len(models) else model)
        results = getattr(selected, "_results", None)
        old = results.get(op, {}).get(item) if isinstance(results, dict) else None
        return current, len(models), old
    def _invalidate(self, cause):
        thinker = self.thinker
        if thinker is None:
            return
        search = thinker.search
        live = bool(thinker.plan or (search is not None and
                                     (search.plan is not None or search.queue)))
        if live:
            self.invalidations += 1
            self.invalidation_causes[cause] += 1
        thinker.plan, thinker.expected, thinker.search = (), None, None
        thinker.plan_predictions = ()
        thinker.pending_verify = ()
    def _before_search(self, budget):
        """Hook: optionally spend part of the shared per-tick budget before Thinker search."""
        return budget
    def _verify_steps(self, steps, available):
        """Check at most ``available`` predicted transitions; report (changed, checked, rest)."""
        changed, checked = False, 0
        while checked < len(steps) and checked < available:
            state, op, expected = steps[checked]
            checked += 1
            if self.predict(state, op) != expected:
                changed = True
                break
        return changed, checked, tuple(steps[checked:])
    def decide(self, item, goal):
        if self.thinker is None:
            self.start_task()
        thinker = self.thinker
        thinker.last_nodes = 0
        self.last_path_nodes = {path: 0 for path in PATHS}
        self.last_verify_nodes = self.last_verify_ns = self._tick_nodes = 0
        pending = getattr(thinker, "pending_verify", ())
        if pending:
            started = time.process_time_ns()
            changed, checked, remaining_steps = self._verify_steps(
                pending, self.budget - self._tick_nodes)
            self.last_verify_ns += time.process_time_ns() - started
            self.last_verify_nodes += checked
            self._tick_nodes += checked
            if changed:
                self._invalidate("predictions")
            else:
                thinker.pending_verify = remaining_steps
                if remaining_steps:
                    self.last_path, self.last_nodes = "direct", 0
                    return None
        available = self.budget - self._tick_nodes
        remaining = self._before_search(available)
        self._tick_nodes += max(0, available - remaining)
        if thinker.plan and item == thinker.expected:
            self.last_path, self.last_nodes = "direct", 0
            return thinker._act(item)
        if thinker.plan:
            thinker.mismatches += 1
            thinker._restart(item, goal)
            path = "new"
        elif thinker.search is None:
            thinker._restart(item, goal)
            path = "new"
        elif thinker.search.root != item:
            thinker.mismatches += 1
            thinker._restart(item, goal)
            path = "new"
        else:
            path = "resumed"
        remaining = self.budget - self._tick_nodes
        step_budget = remaining - 1 if path == "resumed" and remaining > 1 else remaining
        if thinker.search.plan is None and step_budget > 0:
            thinker.search.step(step_budget)  # every path spends from the same tick budget
            used = thinker.search.last_nodes
            thinker.last_nodes = used
            self.last_path_nodes[path] += used
            self._tick_nodes += used
            remaining -= used
        self.last_path = path
        self.last_nodes = sum(self.last_path_nodes.values())
        search = thinker.search
        if search is None or search.plan is None:
            if search is not None and not search.queue:
                return thinker._explore(item)  # only when the model leaves no plan possible
            return None
        thinker._set_plan(item, search.plan)
        return thinker._act(item)
    def _predictions_changed(self):
        thinker = self.thinker
        if thinker is None:
            return False
        steps = getattr(thinker, "plan_predictions", ())
        available = max(0, self.budget - self._tick_nodes)
        if steps:
            started = time.process_time_ns()
            changed, checked, remaining = self._verify_steps(steps, available)
            self.last_verify_ns += time.process_time_ns() - started
            self.last_verify_nodes += checked
            self._tick_nodes += checked
            if changed:
                return True
            thinker.pending_verify = remaining
            available -= checked
        search = getattr(thinker, "search", None)
        if (not thinker.plan and search is not None and search.plan is None
                and search.queue):
            # An unfinished ordinary search also depends on its recorded predictions.
            started = time.process_time_ns()
            changed, checked, incomplete = search.verify(available)
            self.last_verify_ns += time.process_time_ns() - started
            self.last_verify_nodes += checked
            self._tick_nodes += checked
            return changed or incomplete
        return False

    def observe(self, item, op, result):
        before_current, before_models, old = self._knowledge(item, op)
        self.model.observe(item, op, result)
        after_current, after_models, _ = self._knowledge(item, op)
        if before_current != after_current or before_models != after_models:
            self._invalidate("context")
        elif old is not None and old != result:
            self._invalidate("contradiction")
        elif self._predictions_changed():
            self._invalidate("predictions")
    def predict(self, item, op):
        self.stats["predictions"] += 1
        return self.model.predict(item, op)

class RandomI0:
    """Uniform random operations, no model, no planning."""
    def __init__(self, seed=0):
        self.agent = RandomAgent(seed)
        self.stats = {"lived": 0, "delivered": 0, "updates": 0, "predictions": 0}
    def start_task(self):
        pass
    def decide(self, item, goal):
        return self.agent.act(item, goal)
    def observe(self, item, op, result):
        pass
    def predict(self, item, op):
        self.stats["predictions"] += 1
        return None

STAT_KEYS = ("lived", "delivered", "updates", "predictions")

def _active(model):
    while hasattr(model, "models"):
        model = model.models[model.current]
    return model

def _exact(model, item, op):
    return getattr(_active(model), "_results", {}).get(op, {}).get(item)

def _observe(agent, item, op, result):
    model = getattr(agent, "model", None)
    before, context = _exact(model, item, op), getattr(model, "current", None)
    agent.observe(item, op, result)
    stats = getattr(agent, "stats", None)
    if stats is not None:
        stats["delivered"] += 1
        after = _exact(model, item, op)
        if after != before or (context is not None
                               and getattr(model, "current", None) != context):
            stats["updates"] += 1

def _phase_start(agent, meter):
    return len(meter), {key: getattr(agent, "stats", {}).get(key, 0) for key in STAT_KEYS}

def _phase_done(agent, meter, mark):
    index, before = mark
    now = getattr(agent, "stats", {})
    out = {key: now.get(key, 0) - before[key] for key in STAT_KEYS}
    out["cpu_us"] = sum(meter[index:]) / 1000.0
    return out

def _new_model(name, env, seed):
    if name in ("i0_context", "i0_overwrite"):
        model = ContextAgent(seed) if name == "i0_context" else ModelAgent(seed)
        return I0Agent(model, seed)
    if name == "random":
        return RandomI0(seed)
    if name == "ceiling":
        return I0Agent(TrueRules(env), seed)
    raise ValueError(f"unknown variant {name!r}")

def _set_env(agent, env):
    if isinstance(agent, I0Agent) and isinstance(agent.model, TrueRules):
        agent.model.env = env

def _reverse(env):
    pred = {}
    for node in items():
        for op in range(OPS):
            pred.setdefault(env.apply(node, op), []).append(node)
    return pred

def _distances(pred, goal):
    dist, queue = {goal: 0}, [goal]
    for node in queue:
        for prev in pred.get(node, ()):
            if prev not in dist:
                dist[prev] = dist[node] + 1
                queue.append(prev)
    return dist

def _play_task(agent, env, task, reverse, learn, meter, path_meter=None):
    agent.start_task()
    item, dist = task.start, _distances(reverse, task.goal)
    actions = ticks = experiences = 0
    first_drop = None
    solved = item == task.goal
    while not solved and actions < TASK_ACTIONS and ticks < TASK_TICKS:
        started = time.process_time_ns()
        op = agent.decide(item, task.goal)
        decided = time.process_time_ns()
        if op is not None:
            result = env.apply(item, op)
            stats = getattr(agent, "stats", None)
            if meter is not None and stats is not None:
                stats["lived"] += 1
            if learn:
                _observe(agent, item, op, result)
                experiences += 1
            if first_drop is None and dist.get(result, 99) < dist.get(item, 99):
                first_drop = ticks + 1
            item, actions = result, actions + 1
        if meter is not None:
            meter.append(time.process_time_ns() - started)
        if path_meter is not None and hasattr(agent, "last_path"):
            path = agent.last_path
            nodes = getattr(agent, "last_path_nodes",
                            {path: getattr(agent, "last_nodes", 0)})
            path_meter.add(path, decided - started, nodes,
                           getattr(agent, "last_verify_nodes", 0),
                           getattr(agent, "last_verify_ns", 0))
        ticks += 1
        solved = item == task.goal
    end = getattr(agent, "end_task", None)
    if end is not None:
        end()
    return {"solved": solved, "ticks": ticks, "actions": actions, "experiences": experiences,
            "first_drop": first_drop}

def _play_tasks(agent, env, task_list, reverse, learn, meter, path_meter=None):
    out = {"tasks": len(task_list), "solved": 0, "experiences": 0, "ticks": 0,
           "first_drops": [], "solve_ticks": []}
    for task in task_list:
        one = _play_task(agent, env, task, reverse, learn, meter, path_meter)
        out["solved"] += int(one["solved"])
        out["experiences"] += one["experiences"]
        out["ticks"] += one["ticks"]
        out["first_drops"].append(TASK_TICKS if one["first_drop"] is None else one["first_drop"])
        out["solve_ticks"].append(one["ticks"] if one["solved"] else TASK_TICKS)
    n = out["tasks"]
    return {"tasks": n, "solved": out["solved"], "ticks": out["ticks"],
            "solved_rate": out["solved"] / n if n else None,
            "experiences": out["experiences"],
            "exp_per_task": out["experiences"] / n if n else None,
            "first_drop_mean": sum(out["first_drops"]) / n if n else None,
            "solve_ticks_mean": sum(out["solve_ticks"]) / n if n else None}

def _observe_stream(agent, env, stream, meter):
    for item, op in stream:
        started = time.process_time_ns()
        result = env.apply(item, op)
        stats = getattr(agent, "stats", None)
        if stats is not None:
            stats["lived"] += 1
        _observe(agent, item, op, result)
        meter.append(time.process_time_ns() - started)

def _checkpoint(agent, env, held, reverse):
    snapshot = copy.deepcopy(agent)
    _set_env(snapshot, env)
    solved = sum(int(_play_task(snapshot, env, task, reverse, False, None)["solved"])
                 for task in held)
    return solved / len(held) if held else None

def _needs_phase(agent, env, split, index, seed, meter, path_meter=None,
                 source=None, ticks=NEEDS_TICKS, max_level=MAX_LEVEL, cache=None):
    task = needs_task(split, index)
    # Needs planning spends from the same per-tick node budget as the Thinker paths. The
    # selected need is planned first; if its search is deferred, the item is kept until the
    # same pending Searcher finishes on a later tick, so no budget is spent on abandoned work.
    cache = PlanCache(agent.predict, task.bits) if cache is None else cache
    budget = getattr(agent, "budget", BUDGET)
    item, turn, rng = task.start, 0, random.Random(seed)
    levels, failed, satisfied = [max_level] * 2, [False] * 2, [
        item[bit] == 1 for bit in task.bits]
    alive = failures = refills = unknown = deferred = 0
    for tick in range(ticks):
        started = time.process_time_ns()
        pre_levels = list(levels)
        for i in range(2):
            if levels[i] > 0:
                levels[i] -= 1
                if levels[i] == 0 and not failed[i]:
                    failures, failed[i] = failures + 1, True
        alive += int(levels[0] > 0 and levels[1] > 0)
        stats = getattr(agent, "stats", None)
        if stats is not None:
            stats["lived"] += 1
        nodes_before = cache.nodes
        verify_before = cache.verify_nodes
        planning = time.process_time_ns()
        overhead = 0
        if source is None:
            target = select_need("fixed", levels, [None, None], rng, turn)
            key = (task.bits[target], item)
            path = cache.path(item, target, limit=budget)
            planning = time.process_time_ns() - planning
        else:
            paths, spent = [], 0
            for i in range(2):
                before_i = cache.nodes
                paths.append(cache.path(item, i, limit=max(0, budget - spent)))
                spent += cache.nodes - before_i
            used_path_nodes = cache.nodes - nodes_before
            lengths = [None if p is None else len(p) for p in paths]
            target = source.choose(agent, task, item, levels, pre_levels, lengths, paths,
                                   rng, turn, tick, path_nodes=used_path_nodes)
            overhead = getattr(source, "last_revalue_ns", 0)
            planning = max(0, time.process_time_ns() - planning - overhead)
            key = (task.bits[target], item)
            path = paths[target]
        wait = path is None and key in cache.pending
        if wait:
            deferred += 1
        else:
            if path is None:
                unknown += 1
            item = env.apply(item, path[0] if path else rng.randrange(OPS))
            refilled = [False, False]
            for i, bit in enumerate(task.bits):
                on = item[bit] == 1
                if on and not satisfied[i]:
                    levels[i], failed[i], refilled[i] = max_level, False, True
                satisfied[i] = on
            refills, turn = refills + sum(refilled), _turn(turn, target, refilled)
        elapsed = time.process_time_ns() - started
        if source is not None:
            elapsed = max(0, elapsed - overhead)
        meter.append(elapsed)
        if path_meter is not None:
            verify_delta = cache.verify_nodes - verify_before
            path_meter.add("needs", planning, {"needs": cache.nodes - nodes_before},
                           verify_delta, getattr(cache, "last_verify_ns", 0),
                           verify_included=True)
    return {"alive": alive / ticks if ticks else 0.0, "failures": failures,
            "refills": refills, "unknown": unknown, "deferred": deferred}

def _further(agent, name, seed, new_env, new_pairs, new_tasks, reverse):
    """After life vs fresh on another family (detour depth 4) after equal new experiences."""
    if name not in ("i0_context", "i0_overwrite"):
        return None
    if not new_tasks:
        return {"tasks": 0}
    fresh = _new_model(name, new_env, seed)
    after = I0Agent(copy.deepcopy(agent.model), seed)
    for model in (fresh, after):
        for item, op in new_pairs:
            model.observe(item, op, new_env.apply(item, op))
    n = len(new_tasks)
    solved = [sum(int(_play_task(m, new_env, t, reverse, False, None)["solved"])
                  for t in new_tasks) for m in (fresh, after)]
    return {"tasks": n, "fresh": solved[0] / n, "after": solved[1] / n,
            "new_experiences": NEW_LEARN}

def _memory_stats(agent):
    model = getattr(agent, "model", None)
    empty = {"contexts": 0, "observations": 0, "rules": 0, "log": 0}
    return empty if model is None or isinstance(model, (RandomI0, TrueRules)) else memory(model)

def _invalidation_causes(agent):
    return dict(getattr(agent, "invalidation_causes",
                        {cause: 0 for cause in INVALIDATION_CAUSES}))

def evaluate(split, worlds, seeds=(0, 1, 2), variants=VARIANTS,
             commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, variants = tuple(seeds), tuple(variants)
    if (worlds < 1 or not seeds or any(not isinstance(s, int) for s in seeds)
            or not variants or any(name not in VARIANTS for name in variants)):
        raise ValueError("worlds must be positive, seeds integers and variants known")
    streams = {index: _streams(split, index, LEARN, 3) for index in range(worlds)}
    rows = []
    for index in range(worlds):
        env_a, env_b = world(split, index), target_world(split, index, CHANGED)
        pool_a = tasks(split, index, DEPTH, 2 * TASKS + CHECK, env=env_a)
        pool_b = tasks(split, index, DEPTH, TASKS + CHECK, env=env_b)
        a_tasks, a2_tasks = pool_a[:TASKS], pool_a[TASKS:2 * TASKS]
        held_a = pool_a[2 * TASKS:2 * TASKS + CHECK]
        b_tasks, held_b = pool_b[:TASKS], pool_b[TASKS:TASKS + CHECK]
        rev_a, rev_b = _reverse(env_a), _reverse(env_b)
        new_env = detour_world(split, index, DEPTH)
        new_pairs = practice(split, index, NEW_LEARN)
        new_tasks = detour_tasks(split, index, DEPTH, NEW_TASKS)
        new_rev = _reverse(new_env) if new_tasks else None
        for seed in seeds:
            for name in variants:
                agent, meter = _new_model(name, env_a, seed), []
                path_meter = _PathMeter()
                _set_env(agent, env_a)
                accounting = {}
                mark = _phase_start(agent, meter)
                _observe_stream(agent, env_a, streams[index][0], meter)
                accounting["learn_A"] = _phase_done(agent, meter, mark)
                checks = {"A_after_learn": _checkpoint(agent, env_a, held_a, rev_a)}
                mark = _phase_start(agent, meter)
                phases = {"A1": _play_tasks(agent, env_a, a_tasks, rev_a, True, meter,
                                            path_meter)}
                accounting["A1"] = _phase_done(agent, meter, mark)
                checks["before_B"] = _checkpoint(agent, env_a, held_a, rev_a)
                _set_env(agent, env_b)
                mark = _phase_start(agent, meter)
                _observe_stream(agent, env_b, streams[index][1], meter)
                accounting["learn_B"] = _phase_done(agent, meter, mark)
                mark = _phase_start(agent, meter)
                phases["B"] = _play_tasks(agent, env_b, b_tasks, rev_b, True, meter,
                                          path_meter)
                accounting["B"] = _phase_done(agent, meter, mark)
                checks["after_B"] = _checkpoint(agent, env_b, held_b, rev_b)
                checks["A_after_B"] = _checkpoint(agent, env_a, held_a, rev_a)
                _set_env(agent, env_a)
                mark = _phase_start(agent, meter)
                _observe_stream(agent, env_a, streams[index][2], meter)
                accounting["learn_A2"] = _phase_done(agent, meter, mark)
                mark = _phase_start(agent, meter)
                phases["A2"] = _play_tasks(agent, env_a, a2_tasks, rev_a, True, meter,
                                           path_meter)
                accounting["A2"] = _phase_done(agent, meter, mark)
                checks["A_after_return"] = _checkpoint(agent, env_a, held_a, rev_a)
                mark = _phase_start(agent, meter)
                needs = _needs_phase(agent, env_a, split, index, seed, meter, path_meter)
                accounting["needs"] = _phase_done(agent, meter, mark)
                checks["A_after_needs"] = _checkpoint(agent, env_a, held_a, rev_a)
                further = _further(agent, name, seed, new_env, new_pairs, new_tasks, new_rev)
                cpu = meter
                rows.append({
                    "variant": name, "seed": seed, "world": index, "phases": phases,
                    "checkpoints": checks, "needs": needs, "further": further,
                    "accounting": accounting,
                    "memory": _memory_stats(agent), "ticks": len(cpu),
                    "invalidations": getattr(agent, "invalidations", 0),
                    "invalidation_causes": _invalidation_causes(agent),
                    "real_experiences": 3 * LEARN + sum(p["experiences"] for p in phases.values()),
                    "cpu_us_mean": sum(cpu) / len(cpu) / 1000.0 if cpu else 0.0,
                    "cpu_us_max": max(cpu) / 1000.0 if cpu else 0.0,
                    **path_meter.fields()})
    summary = []
    for name in variants:
        data = [row for row in rows if row["variant"] == name]
        def med(path):
            return _median([v for v in (path(row) for row in data) if v is not None])
        def phase(k):
            return med(lambda r: _median([p[k] for p in r["phases"].values()
                                          if p[k] is not None]))
        def field(group, k):
            return med(lambda r: r[group][k] if group != "further"
                       or (r[group] and r[group].get("tasks")) else None)
        summary_row = {
            "variant": name, "runs": len(data),
            "solved_A1": med(lambda r: r["phases"]["A1"]["solved_rate"]),
            "solved_B": med(lambda r: r["phases"]["B"]["solved_rate"]),
            "solved_A2": med(lambda r: r["phases"]["A2"]["solved_rate"]),
            "exp_per_task": phase("exp_per_task"), "first_drop": phase("first_drop_mean"),
            "solve_ticks": phase("solve_ticks_mean"),
            "check_A_after_learn": field("checkpoints", "A_after_learn"),
            "check_before_B": field("checkpoints", "before_B"),
            "check_after_B": field("checkpoints", "after_B"),
            "check_A_after_B": field("checkpoints", "A_after_B"),
            "check_A_after_return": field("checkpoints", "A_after_return"),
            "check_A_after_needs": field("checkpoints", "A_after_needs"),
            "needs_alive": field("needs", "alive"), "needs_failures": field("needs", "failures"),
            "needs_unknown": field("needs", "unknown"),
            "needs_deferred": field("needs", "deferred"),
            "further_fresh": field("further", "fresh"), "further_after": field("further", "after"),
            "cpu_us_mean": med(lambda r: r["cpu_us_mean"]), "cpu_us_max": med(lambda r: r["cpu_us_max"]),
            "memory_contexts": field("memory", "contexts"), "memory_observations": field("memory", "observations"),
            "memory_log": field("memory", "log"),
            "invalidations": med(lambda r: r["invalidations"]),
            "invalidation_causes": {
                cause: med(lambda r, cause=cause: r["invalidation_causes"][cause])
                for cause in INVALIDATION_CAUSES}}
        for path in PATHS:
            for key in (f"cpu_{path}_us_mean", f"cpu_{path}_us_max",
                        f"ticks_{path}", f"nodes_{path}", f"nodes_{path}_max"):
                summary_row[key] = med(lambda r, key=key: r[key])
        for key in ("nodes_verify", "nodes_verify_max",
                    "cpu_verify_us_mean", "cpu_verify_us_max"):
            summary_row[key] = med(lambda r, key=key: r[key])
        summary_row["nodes_max_per_tick"] = med(lambda r: r["nodes_max_per_tick"])
        summary_row["accounting"] = {
            phase: {key: med(lambda r, p=phase, k=key: r["accounting"][p][k])
                    for key in (*STAT_KEYS, "cpu_us")}
            for phase in (data[0]["accounting"] if data else {})}
        summary.append(summary_row)
    return {"split": split, "worlds": worlds, "seeds": list(seeds), "variants": list(variants),
            "paths": list(PATHS),
            "depth": DEPTH, "budget": BUDGET, "learn": LEARN, "tasks": TASKS,
            "check_tasks": CHECK, "task_actions": TASK_ACTIONS, "task_ticks": TASK_TICKS,
            "needs_ticks": NEEDS_TICKS, "changed": CHANGED, "new_learn": NEW_LEARN,
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "rows": rows, "summary": summary}

def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.skill_i0")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    for flag in ("--commit", "--dirty", "--image"):
        parser.add_argument(flag, default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    args = parser.parse_args(argv)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        variants = [part.strip() for part in args.variants.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, seeds, variants,
                          args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.skill_i0: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
