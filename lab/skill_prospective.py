"""pg1 pilot: prospective needs, bounded planning and unfinished intentions (val only).

Two decaying needs on the S0 world (as in N1). The need refill semantics supplies the two
stage conditions (leave need bit 0, return it to 1); the planner derives the intermediate
subgoal state and both paths from the learned model's predicted consequences. The prospective
resident spends a fixed node budget per tick: it plans for the active need, executes ready plan
steps, and uses leftover budget to prepare a refill plan for the next need from the predicted
end state of the current plan (background thinking). Breaks are short other-activity blocks;
with prospective memory the unfinished plan/search survives a break and resumes, while ``no_pm``
forgets old intentions at break start and plans fresh during the break with the same budget.
``reactive`` plans only when a need is urgent, ``random_prep`` picks a random background target,
``current`` is the existing N1 ``plan`` + eager ``PlanCache`` control and ``ceiling`` is a
marked exact true-rules finite-horizon DP ceiling on the same dynamics and breaks. ``test`` and
``train`` are refused.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from collections import deque
from pathlib import Path
from statistics import median

from lab.env import derive_seed
from lab.skill import BITS, OPS, items, world
from lab.skill_needs import (MAX_LEVEL, PRACTICE, TICKS, PlanCache, _check, needs_task,
                             select_need)
from lab.skill_model import FeatureModelAgent
from lab.skill_tasks import practice

BUDGET, URGENT = 16, 2
VARIANTS = ("reactive", "random_prep", "no_pm", "prospective", "current", "ceiling")
MARKED = ("ceiling",)
LEARNED = ("reactive", "random_prep", "no_pm", "prospective", "current")
NUMERIC = ("alive", "failures", "refills", "actions", "practice_experiences",
           "life_experiences", "replays", "updates", "nodes", "nodes_per_tick",
           "prep_nodes", "prep_ticks", "prep_cpu_us", "adopted_intentions",
           "resumed_intentions", "forgotten_intentions", "interruptions", "recovery_ticks",
           "recovery_nodes", "mismatches", "subgoals", "memory_cells_max",
           "memory_cells_end", "intentions_max", "cpu_us_per_tick")


def breaks_for(split: str, world_index: int, seed: int, ticks: int = TICKS) -> frozenset[int]:
    """Seeded other-activity blocks shared by all variants for a (world, seed)."""
    rng = random.Random(derive_seed("prospective-breaks", split, world_index, seed))
    offset, period, length = 8 + rng.randrange(8), rng.choice((20, 24, 28)), rng.choice((2, 3))
    result = set()
    start = offset
    while start < ticks:
        result.update(range(start, min(ticks, start + length)))
        start += period
    return frozenset(result)


class RefillPlanner:
    """Resumable two-stage BFS: leave the need bit (0), then return it (1).

    The need semantics supplies the two stage conditions; the intermediate subgoal state and
    the paths are chosen from the predictor's consequences. ``step`` expands at most ``budget``
    nodes and keeps the queue and paths for the next call.
    """

    def __init__(self, predict, item, bit: int):
        self.predict, self.bit = predict, bit
        self.base = item
        self.stage = "leave" if item[bit] == 1 else "return"
        self.prefix: tuple[int, ...] = ()
        self.paths = {item: ()}
        self.queue = deque([item])
        self.plan: tuple[int, ...] | None = None
        self.expanded = self.subgoals = 0

    def step(self, budget: int) -> int:
        used = 0
        while used < budget and self.plan is None:
            if not self.queue:
                return used
            node = self.queue.popleft()
            self.expanded += 1
            used += 1
            goal = 0 if self.stage == "leave" else 1
            for op in range(OPS):
                nxt = self.predict(node, op)
                if nxt is None or nxt in self.paths:
                    continue
                self.paths[nxt] = self.paths[node] + (op,)
                if nxt[self.bit] != goal:
                    self.queue.append(nxt)
                    continue
                found, self.subgoals = self.paths[nxt], self.subgoals + 1
                if self.stage == "leave":
                    self.prefix += found
                    self.stage, self.paths, self.queue = "return", {nxt: ()}, deque([nxt])
                    break
                self.plan = self.prefix + found
                return used
        return used

    def cells(self) -> int:
        return len(self.paths) + len(self.prefix)


class Intention:
    """An unfinished or ready refill intention for one need."""

    def __init__(self, predict, item, need: int, bit: int):
        self.need, self.bit, self.base, self.predict = need, bit, item, predict
        self.planner: RefillPlanner | None = RefillPlanner(predict, item, bit)
        self.plan: tuple[int, ...] | None = None
        self.expected = None
        self.subgoals = 0

    def think(self, budget: int) -> int:
        if self.plan is not None or self.planner is None:
            return 0
        before, used = self.planner.subgoals, self.planner.step(budget)
        self.subgoals += self.planner.subgoals - before
        if self.planner.plan is not None:
            self.plan, self.expected, self.planner = self.planner.plan, self.base, None
        return used

    def advance(self, item) -> int:
        op, self.plan = self.plan[0], self.plan[1:]
        self.expected = self.predict(item, op)
        return op

    def pending(self) -> bool:
        return bool(self.plan) or bool(self.planner is not None and self.planner.expanded)

    def cells(self) -> int:
        if self.planner is not None:
            return self.planner.cells() + 1
        return len(self.plan or ()) + 1


class ProspectiveResident:
    """Budgeted planner with background preparation and optional prospective memory."""

    def __init__(self, predict, bits, variant: str, seed: int, budget: int = BUDGET,
                 urgent: int = URGENT):
        if variant not in ("reactive", "random_prep", "no_pm", "prospective"):
            raise ValueError(f"unknown resident variant {variant!r}")
        self.predict, self.bits, self.variant = predict, tuple(bits), variant
        self.budget, self.urgent = budget, urgent
        self.rng = random.Random(seed)
        self.prepare = variant in ("prospective", "no_pm", "random_prep")
        self.memory = variant in ("prospective", "random_prep")
        self.active: int | None = None
        self.active_intention: Intention | None = None
        self.prepared: Intention | None = None
        self.nodes = self.prep_nodes = self.subgoals = 0
        self.prep_ticks = self.prep_cpu_ns = 0
        self.adopted = self.resumed = self.forgotten = self.mismatches = 0
        self.discarded = 0
        self.memory_cells_max = self.intentions_max = 0
        self.last_nodes = self.last_prep_nodes = 0

    def pending(self) -> bool:
        return bool(self.active_intention is not None and self.active_intention.pending())

    def _cells(self) -> int:
        cells = int(self.active_intention is not None) + int(self.prepared is not None)
        if self.active_intention is not None:
            cells += self.active_intention.cells()
        if self.prepared is not None:
            cells += self.prepared.cells()
        return cells

    def _record_memory(self) -> None:
        self.memory_cells_max = max(self.memory_cells_max, self._cells())
        self.intentions_max = max(self.intentions_max, int(self.active_intention is not None)
                                  + int(self.prepared is not None))

    def _think(self, intention: Intention, budget: int, prep: bool = False) -> int:
        before = intention.subgoals
        if prep:
            started = time.process_time_ns()
        used = intention.think(budget)
        if prep:
            self.prep_cpu_ns += time.process_time_ns() - started
            self.prep_nodes += used
            self.last_prep_nodes += used
        self.nodes += used
        self.subgoals += intention.subgoals - before
        return used

    def _choice(self, levels) -> int | None:
        if self.variant == "reactive" and min(levels) > self.urgent:
            return None
        return select_need("greedy", levels, None, self.rng, 0)

    def _start(self, item, target: int) -> None:
        self.active = target
        if (self.prepared is not None and self.prepared.need == target
                and self.prepared.base == item):
            self.active_intention = self.prepared
            self.prepared = None
            if self.active_intention.pending():
                self.adopted += 1
        else:
            if self.prepared is not None and self.prepared.need == target:
                self.discarded += 1
            self.active_intention = Intention(self.predict, item, target, self.bits[target])

    def _future_state(self, item, plan):
        state = item
        for op in plan:
            state = self.predict(state, op)
            if state is None:
                return None
        return state

    def _prepare(self, future_state, budget: int, active: int) -> int:
        if not self.prepare or future_state is None or budget <= 0:
            return budget
        if self.variant == "random_prep":
            valid = (self.prepared is not None and self.prepared.base == future_state)
            if not valid:
                if self.prepared is not None and self.prepared.pending():
                    self.discarded += 1
                need = self.rng.randrange(2)
                self.prepared = Intention(self.predict, future_state, need, self.bits[need])
        else:
            need = 1 - active
            if not (self.prepared is not None and self.prepared.need == need
                    and self.prepared.base == future_state):
                if self.prepared is not None and self.prepared.pending():
                    self.discarded += 1
                self.prepared = Intention(self.predict, future_state, need, self.bits[need])
        return budget - self._think(self.prepared, budget, prep=True)

    def on_break_start(self) -> None:
        """Forget unfinished intentions when prospective memory is disabled."""
        if self.memory:
            return
        for intention in (self.active_intention, self.prepared):
            if intention is not None and intention.pending():
                self.forgotten += 1
        self.active_intention, self.prepared = None, None
        if self.variant == "reactive":
            self.active = None

    def decide(self, item, levels, tick: int = 0, in_break: bool = False) -> int | None:
        before_nodes = self.nodes
        self.last_prep_nodes = 0
        try:
            if in_break:
                if not self.prepare:
                    return None
                if self.active_intention is None and self.active is not None:
                    self.active_intention = Intention(self.predict, item, self.active,
                                                      self.bits[self.active])
                if self.active_intention is not None:
                    if self.active_intention.plan is None:
                        self._think(self.active_intention, self.budget)
                    else:
                        future = self._future_state(item, self.active_intention.plan)
                        self._prepare(future, self.budget,
                                      self.active if self.active is not None else 0)
                return None
            if (self.active_intention is not None and self.active_intention.plan is not None
                    and self.active_intention.expected is not None
                    and item != self.active_intention.expected):
                self.mismatches += 1
                self.active_intention = None
            if self.active is not None and self.active_intention is None:
                self.active = None
            if self.active is None:
                target = self._choice(levels)
                if target is None:
                    return None
                self._start(item, target)
            intention = self.active_intention
            if intention.plan is None and intention.planner is not None and intention.base != item:
                self.mismatches += 1
                intention = Intention(self.predict, item, self.active, self.bits[self.active])
                self.active_intention = intention
            budget = self.budget
            if intention.plan is None:
                budget -= self._think(intention, budget)
            if not intention.plan:
                return None
            op = intention.advance(item)
            if self.prepare and intention.expected is not None:
                future = self._future_state(intention.expected, intention.plan)
                self._prepare(future, budget, self.active)
            return op
        finally:
            self.last_nodes = self.nodes - before_nodes
            self._record_memory()

    def observe(self, op, item, refilled) -> None:
        if (op is not None and self.active_intention is not None
                and self.active_intention.expected is not None
                and item != self.active_intention.expected):
            self.mismatches += 1
            self.active_intention = None
        if self.active is not None and refilled[self.active]:
            self.active_intention, self.active = None, None
        if self.prepared is not None and refilled[self.prepared.need]:
            if self.prepared.pending():
                self.discarded += 1
            self.prepared = None

    def current_cells(self) -> int:
        return self._cells()


def _update(levels, failed, satisfied, item, bits, max_level):
    refilled = [False, False]
    for i, bit in enumerate(bits):
        on = item[bit] == 1
        if on and not satisfied[i]:
            levels[i], failed[i], refilled[i] = max_level, False, True
        satisfied[i] = on
    return refilled


def _decay_and_alive(levels, failed, alive):
    new_failures = 0
    for i in range(2):
        if levels[i] > 0:
            levels[i] -= 1
            if levels[i] == 0 and not failed[i]:
                failed[i], new_failures = True, new_failures + 1
    return alive + int(levels[0] > 0 and levels[1] > 0), new_failures


def _run_resident(env, task, predict, variant, seed, ticks, max_level, budget, urgent,
                  breaks, practice_pairs):
    resident = ProspectiveResident(predict, task.bits, variant, seed, budget, urgent)
    item, levels = task.start, [max_level, max_level]
    failed, satisfied = [False, False], [item[bit] == 1 for bit in task.bits]
    alive = failures = refills = actions = interruptions = 0
    recovery_ticks = recovery_nodes = cpu_ns = 0
    recovering = interrupted = False
    for tick in range(ticks):
        alive, new_failures = _decay_and_alive(levels, failed, alive)
        failures += new_failures
        in_break = tick in breaks
        break_start = in_break and (tick == 0 or tick - 1 not in breaks)
        break_end = tick > 0 and tick - 1 in breaks and not in_break
        if break_start:
            interrupted = resident.pending()
            if interrupted:
                interruptions += 1
            resident.on_break_start()
        if break_end and interrupted:
            recovering = True
            if resident.memory and resident.pending():
                resident.resumed += 1
            interrupted = False
        started = time.process_time_ns()
        op = resident.decide(item, levels, tick, in_break)
        cpu_ns += time.process_time_ns() - started
        if resident.last_prep_nodes:
            resident.prep_ticks += 1
        if recovering:
            recovery_nodes += resident.last_nodes - resident.last_prep_nodes
            if op is None:
                recovery_ticks += 1
            else:
                recovering = False
        if op is not None:
            item = env.apply(item, op)
            actions += 1
        refilled = _update(levels, failed, satisfied, item, task.bits, max_level)
        refills += sum(refilled)
        resident.observe(op, item, refilled)
    return _row(variant, seed, practice_pairs, alive / ticks, failures, refills, actions,
                resident, cpu_ns, ticks, recovery_ticks, recovery_nodes, interruptions,
                resident.current_cells())


def _run_cached(env, task, predict, variant, seed, ticks, max_level, breaks, practice_pairs):
    cache, rng = PlanCache(predict, task.bits), random.Random(seed)
    item, levels = task.start, [max_level, max_level]
    failed, satisfied = [False, False], [item[bit] == 1 for bit in task.bits]
    alive = failures = refills = actions = nodes = mismatches = cpu_ns = 0
    for tick in range(ticks):
        alive, new_failures = _decay_and_alive(levels, failed, alive)
        failures += new_failures
        if tick in breaks:
            continue
        started, before = time.process_time_ns(), cache.nodes
        paths = [cache.path(item, i) for i in range(2)]
        lengths = [None if path is None else len(path) for path in paths]
        target = select_need("plan", levels, lengths, rng, 0)
        op = paths[target][0] if paths[target] else rng.randrange(OPS)
        cpu_ns += time.process_time_ns() - started
        nodes += cache.nodes - before
        actual = env.apply(item, op)
        if predict(item, op) != actual:
            mismatches += 1
        item = actual
        actions += 1
        refilled = _update(levels, failed, satisfied, item, task.bits, max_level)
        refills += sum(refilled)
    row = _row(variant, seed, practice_pairs, alive / ticks, failures, refills, actions,
               None, cpu_ns, ticks, 0, 0, 0, len(cache.cache))
    row.update({"nodes": nodes, "nodes_per_tick": nodes / ticks,
                "memory_cells_max": len(cache.cache), "memory_cells_end": len(cache.cache),
                "intentions_max": 0, "mismatches": mismatches})
    return row


def _row(variant, seed, practice_pairs, alive, failures, refills, actions, resident,
         cpu_ns, ticks, recovery_ticks, recovery_nodes, interruptions, cells_end):
    row = {
        "variant": variant, "seed": seed, "alive": alive, "failures": failures,
        "refills": refills, "actions": actions, "practice_experiences": practice_pairs,
        "life_experiences": actions, "replays": 0, "updates": 0,
        "interruptions": interruptions, "recovery_ticks": recovery_ticks,
        "recovery_nodes": recovery_nodes,
        "memory_unit": "intention_cells" if resident is not None else "plan_cache_entries",
    }
    if resident is None:
        row.update({"nodes": 0, "nodes_per_tick": 0.0, "prep_nodes": 0, "prep_ticks": 0,
                    "prep_cpu_us": 0.0, "adopted_intentions": 0, "resumed_intentions": 0,
                    "forgotten_intentions": 0, "mismatches": 0, "subgoals": 0,
                    "memory_cells_max": 0, "memory_cells_end": cells_end,
                    "intentions_max": 0})
    else:
        row.update({
            "nodes": resident.nodes, "nodes_per_tick": resident.nodes / ticks,
            "prep_nodes": resident.prep_nodes, "prep_ticks": resident.prep_ticks,
            "prep_cpu_us": resident.prep_cpu_ns / 1000.0,
            "adopted_intentions": resident.adopted,
            "resumed_intentions": resident.resumed,
            "forgotten_intentions": resident.forgotten,
            "mismatches": resident.mismatches, "subgoals": resident.subgoals,
            "memory_cells_max": resident.memory_cells_max,
            "memory_cells_end": cells_end, "intentions_max": resident.intentions_max})
    row["cpu_ns"] = cpu_ns
    row["cpu_us_per_tick"] = cpu_ns / 1000.0 / ticks
    return row


def _code(item) -> int:
    return sum(bit << position for position, bit in enumerate(item))


def _item_of(code: int):
    return tuple((code >> position) & 1 for position in range(BITS))


def _world_table(env):
    """True-rule transition codes for every item and operation (privileged ceiling only)."""
    return tuple(tuple(_code(env.apply(_item_of(code), op)) for op in range(OPS))
                 for code in range(1 << BITS))


def _dp_tables(task, trans, max_level):
    levels, level2 = max_level + 1, (max_level + 1) ** 2
    states = (1 << BITS) * level2
    reward, break_next = bytearray(states), [0] * states
    nexts = [0] * (states * OPS)
    first, second = task.bits
    for code in range(1 << BITS):
        old0, old1 = (code >> first) & 1, (code >> second) & 1
        for l0 in range(levels):
            d0 = max(l0 - 1, 0)
            for l1 in range(levels):
                d1 = max(l1 - 1, 0)
                state = code * level2 + l0 * levels + l1
                reward[state] = int(d0 > 0 and d1 > 0)
                break_next[state] = code * level2 + d0 * levels + d1
                base = state * OPS
                for op, ncode in enumerate(trans[code]):
                    n0 = max_level if old0 == 0 and ((ncode >> first) & 1) == 1 else d0
                    n1 = max_level if old1 == 0 and ((ncode >> second) & 1) == 1 else d1
                    nexts[base + op] = ncode * level2 + n0 * levels + n1
    return reward, nexts, break_next, levels, level2


def _solve_dp(task, reward, nexts, break_next, levels, level2, ticks, max_level, breaks):
    states = len(reward)
    old, layers = [0] * states, []
    for tick in range(ticks - 1, -1, -1):
        new, act = [0] * states, bytearray(states)
        if tick in breaks:
            for state in range(states):
                new[state] = reward[state] + old[break_next[state]]
        else:
            for state in range(states):
                base = state * OPS
                best, choice = old[nexts[base]], 0
                for op in range(1, OPS):
                    value = old[nexts[base + op]]
                    if value > best:
                        best, choice = value, op
                new[state] = reward[state] + best
                act[state] = choice
        old = new
        layers.append(act)
    initial = _code(task.start) * level2 + max_level * levels + max_level
    return old[initial] / ticks, layers


def optimal_ceiling(env, task, ticks, max_level, breaks, trans=None):
    """Exact finite-horizon DP upper bound with the same breaks and true rules (privileged)."""
    trans = _world_table(env) if trans is None else trans
    reward, nexts, break_next, levels, level2 = _dp_tables(task, trans, max_level)
    predicted, layers = _solve_dp(task, reward, nexts, break_next, levels, level2, ticks,
                                  max_level, breaks)
    item, levels_state = task.start, [max_level, max_level]
    failed = [False, False]
    satisfied = [item[bit] == 1 for bit in task.bits]
    alive = failures = refills = actions = 0
    for tick in range(ticks):
        choice = None
        if tick not in breaks:
            state = _code(item) * level2 + levels_state[0] * levels + levels_state[1]
            choice = layers[ticks - 1 - tick][state]
        alive, new_failures = _decay_and_alive(levels_state, failed, alive)
        failures += new_failures
        if choice is not None:
            item = env.apply(item, choice)
            actions += 1
            refilled = _update(levels_state, failed, satisfied, item, task.bits, max_level)
            refills += sum(refilled)
    row = _row("ceiling", 0, 0, alive / ticks, failures, refills, actions, None, 0, ticks,
               0, 0, 0, 0)
    row.update({"nodes": 0, "nodes_per_tick": 0.0, "memory_cells_max": 0,
                "memory_cells_end": 0, "intentions_max": 0, "memory_unit": "not_applicable",
                "mismatches": 0, "exact_dp_alive": predicted})
    return row


def _aggregate(rows, variants, seeds):
    per_seed = []
    for variant in variants:
        for seed in seeds:
            data = [row for row in rows if row["variant"] == variant and row["seed"] == seed]
            entry = {"variant": variant, "seed": seed, "worlds": len(data),
                     "memory_unit": data[0]["memory_unit"] if data else ""}
            entry.update({key: sum(row[key] for row in data) / len(data) for key in NUMERIC})
            per_seed.append(entry)
    summary = []
    for variant in variants:
        cells = [entry for entry in per_seed if entry["variant"] == variant]
        data = [row for row in rows if row["variant"] == variant]
        entry = {"variant": variant, "seeds": len(seeds), "worlds": len(data),
                 "marked_ceiling": variant in MARKED,
                 "memory_unit": data[0]["memory_unit"] if data else ""}
        for key in NUMERIC:
            entry[key] = median(entry_[key] for entry_ in cells)
        entry["alive_min"] = min(row["alive"] for row in data)
        entry["alive_max"] = max(row["alive"] for row in data)
        summary.append(entry)
    return per_seed, summary


def evaluate(split: str = "val", worlds: int = 30, seeds=(0, 1, 2),
             practice_pairs: int = PRACTICE, ticks: int = TICKS, max_level: int = MAX_LEVEL,
             budget: int = BUDGET, urgent: int = URGENT, variants=VARIANTS,
             commit: str = "local", dirty: str = "yes",
             image: str = "python:3.13.18-slim") -> dict:
    """Run every variant on the same worlds, task, stream, breaks and frozen model."""
    if split != "val":
        raise ValueError("only val is allowed; the screening does not use train or test")
    _check(split, 0)
    if (worlds < 1 or ticks < 1 or practice_pairs < 0 or max_level < 1 or budget < 1
            or urgent < 1):
        raise ValueError("need positive worlds/ticks/level/budget/urgency and non-negative practice")
    seeds = tuple(seeds)
    variants = tuple(variants)
    if not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of integers")
    if not variants or any(variant not in VARIANTS for variant in variants):
        raise ValueError("unknown variant")
    started, rows = time.process_time(), []
    model_mismatches = 0
    for index in range(worlds):
        env, task = world(split, index), needs_task(split, index)
        model = FeatureModelAgent(0)
        for item, op in practice(split, index, practice_pairs):
            model.observe(item, op, env.apply(item, op))
        model.prepare()
        model_mismatches += sum(model.predict(item, op) != env.apply(item, op)
                                for item in items() for op in range(OPS))
        trans = _world_table(env)
        for seed in seeds:
            breaks = breaks_for(split, index, seed, ticks)
            for variant in variants:
                if variant == "current":
                    row = _run_cached(env, task, model.predict, variant, seed, ticks,
                                      max_level, breaks, practice_pairs)
                elif variant == "ceiling":
                    row = optimal_ceiling(env, task, ticks, max_level, breaks, trans)
                    row["seed"] = seed
                else:
                    row = _run_resident(env, task, model.predict, variant, seed, ticks,
                                        max_level, budget, urgent, breaks, practice_pairs)
                row["world"] = index
                rows.append(row)
    per_seed, summary = _aggregate(rows, variants, seeds)
    rates = {entry["variant"]: entry["alive"] for entry in summary}
    pairs = (("prospective", "reactive"), ("prospective", "random_prep"),
             ("prospective", "no_pm"), ("current", "prospective"), ("ceiling", "current"),
             ("ceiling", "reactive"))
    gaps = {f"{left}_minus_{right}": rates.get(left, 0.0) - rates.get(right, 0.0)
            for left, right in pairs if left in rates and right in rates}
    calibration = {"rates": rates, "gaps": gaps,
                   "ceiling_below_one": rates.get("ceiling", 1.0) < 1.0,
                   "model_mismatches": model_mismatches,
                   "prediction_pairs": worlds * (1 << BITS) * OPS,
                   "inconclusive": {key: abs(value) < 0.2 for key, value in gaps.items()}}
    return {"split": split, "worlds": worlds, "seeds": list(seeds),
            "practice": practice_pairs, "ticks": ticks, "max_level": max_level,
            "budget": budget, "urgent": urgent, "variants": list(variants),
            "commit": commit, "dirty": dirty,
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "cpu_s": time.process_time() - started, "model_mismatches": model_mismatches,
            "prediction_pairs": worlds * (1 << BITS) * OPS,
            "results": rows, "per_seed": per_seed, "summary": summary,
            "calibration": calibration}


FUTURE_VARIANTS = ("none", "random_prep", "prepare", "current", "ceiling")
FUTURE_CALM, FUTURE_URGENT, FUTURE_MAX_LEVEL = 12, 24, 10
FUTURE_NUMERIC = ("success", "staged", "urgent_ticks", "urgent_actions", "calm_actions",
                  "life_experiences", "practice_experiences", "replays", "updates",
                  "nodes", "prep_nodes", "prep_actions", "memory_cells_max",
                  "mismatches", "cpu_us")


def future_levels(split: str, world_index: int, seed: int) -> list[int]:
    """Observable need levels; the lower need is the predicted near future demand."""
    rng = random.Random(derive_seed("prospective-future-levels", split, world_index, seed))
    deficit = rng.choice((4, 5))
    low, high = FUTURE_MAX_LEVEL - deficit, FUTURE_MAX_LEVEL
    return [low, high] if rng.randrange(2) == 0 else [high, low]


def _leave_prefix(predict, item, bit: int, limit: int = 600):
    """Model-derived ops that leave ``bit`` at 0 (or already empty when bit is 0)."""
    planner = RefillPlanner(predict, item, bit)
    used = 0
    if planner.stage == "return":
        return (), 0
    while planner.stage == "leave" and used < limit:
        step = planner.step(1)
        if step == 0:
            break
        used += step
    return (tuple(planner.prefix) if planner.stage == "return" else None), used


def _full_plan(predict, item, bit: int, limit: int = 600):
    planner = RefillPlanner(predict, item, bit)
    used = 0
    while planner.plan is None and used < limit:
        step = planner.step(64)
        if step == 0:
            break
        used += step
    return (None if planner.plan is None else tuple(planner.plan)), used


class FutureResident:
    """Calm-phase staging followed by an urgent refill, with observation-only controls."""

    def __init__(self, predict, bits, variant: str, seed: int, true_predict=None):
        if variant not in FUTURE_VARIANTS:
            raise ValueError(f"unknown future variant {variant!r}")
        self.model_predict, self.bits, self.variant = predict, tuple(bits), variant
        self.predict = true_predict if variant == "ceiling" and true_predict else predict
        self.true_predict = variant == "ceiling"
        self.rng = random.Random(seed)
        self.cache = PlanCache(self.predict, self.bits) if variant == "current" else None
        self.target = None
        self.plan: tuple[int, ...] = ()
        self.expected = None
        self.nodes = self.prep_nodes = self.prep_actions = self.memory_max = 0
        self.mismatches = 0

    @staticmethod
    def _target_need(levels) -> int:
        return 0 if levels[0] <= levels[1] else 1

    def _current_act(self, item, levels) -> int:
        before = self.cache.nodes
        paths = [self.cache.path(item, i) for i in range(2)]
        self.nodes += self.cache.nodes - before
        lengths = [None if path is None else len(path) for path in paths]
        target = select_need("plan", levels, lengths, self.rng, 0)
        self.memory_max = max(self.memory_max, len(self.cache.cache))
        return paths[target][0] if paths[target] else self.rng.randrange(OPS)

    def calm_act(self, item, levels):
        if self.variant == "none":
            return None
        if self.variant == "current":
            return self._current_act(item, levels)
        if self.target is None:
            self.target = (self.rng.randrange(2) if self.variant == "random_prep"
                           else self._target_need(levels))
        if self.plan and self.expected is not None and item != self.expected:
            self.mismatches += 1
            self.plan = ()
        bit = self.bits[self.target]
        if not self.plan:
            if item[bit] == 0:
                return None
            prefix, used = _leave_prefix(self.predict, item, bit)
            self.nodes += used
            self.prep_nodes += used
            if not prefix:
                return None
            self.plan = prefix
        op, self.plan = self.plan[0], self.plan[1:]
        self.expected = self.predict(item, op)
        self.prep_actions += 1
        self.memory_max = max(self.memory_max, len(self.plan) + 1)
        return op

    def urgent_act(self, item, levels):
        if self.variant == "current":
            return self._current_act(item, levels)
        target = self._target_need(levels)
        if self.plan and self.expected is not None and item != self.expected:
            self.mismatches += 1
            self.plan = ()
        if not self.plan:
            plan, used = _full_plan(self.predict, item, self.bits[target])
            self.nodes += used
            if plan is None:
                return None
            self.plan = plan
        op, self.plan = self.plan[0], self.plan[1:]
        self.expected = self.predict(item, op)
        self.memory_max = max(self.memory_max, len(self.plan) + 1)
        return op


def _run_future(env, task, predict, variant, seed, levels, calm, urgent, practice_pairs):
    resident = FutureResident(predict, task.bits, variant, seed,
                              env.apply if variant == "ceiling" else None)
    item, calm_actions, urgent_actions, cpu_ns = task.start, 0, 0, 0
    target_need = 0 if levels[0] <= levels[1] else 1
    target_bit = task.bits[target_need]
    for _ in range(calm):
        started = time.process_time_ns()
        op = resident.calm_act(item, list(levels))
        cpu_ns += time.process_time_ns() - started
        if op is not None:
            item = env.apply(item, op)
            calm_actions += 1
    staged = int(item[target_bit] == 0)
    lv, failed = list(levels), [False, False]
    satisfied = [item[bit] == 1 for bit in task.bits]
    alive = failures = success = urgent_ticks = 0
    for tick in range(urgent):
        alive, new_failures = _decay_and_alive(lv, failed, alive)
        failures += new_failures
        urgent_ticks = tick + 1
        if lv[target_need] == 0:
            break
        started = time.process_time_ns()
        op = resident.urgent_act(item, list(lv))
        cpu_ns += time.process_time_ns() - started
        if op is not None:
            item = env.apply(item, op)
            urgent_actions += 1
        refilled = _update(lv, failed, satisfied, item, task.bits, FUTURE_MAX_LEVEL)
        if refilled[target_need]:
            success = 1
            break
    return {
        "variant": variant, "seed": seed, "target_need": target_need,
        "target_bit": target_bit, "staged": staged, "success": success,
        "urgent_ticks": urgent_ticks, "calm_actions": calm_actions,
        "urgent_actions": urgent_actions,
        "life_experiences": calm_actions + urgent_actions,
        "practice_experiences": 0 if variant == "ceiling" else practice_pairs,
        "replays": 0, "updates": 0, "nodes": resident.nodes,
        "prep_nodes": resident.prep_nodes, "prep_actions": resident.prep_actions,
        "memory_cells_max": resident.memory_max, "mismatches": resident.mismatches,
        "memory_unit": "not_applicable" if variant == "ceiling" else "plan_cells",
        "cpu_us": cpu_ns / 1000.0,
    }


def _aggregate_future(rows, seeds):
    per_seed = []
    for variant in FUTURE_VARIANTS:
        for seed in seeds:
            data = [row for row in rows if row["variant"] == variant and row["seed"] == seed]
            entry = {"variant": variant, "seed": seed, "worlds": len(data),
                     "memory_unit": data[0]["memory_unit"] if data else ""}
            entry.update({key: sum(row[key] for row in data) / len(data)
                          for key in FUTURE_NUMERIC})
            per_seed.append(entry)
    summary = []
    for variant in FUTURE_VARIANTS:
        cells = [entry for entry in per_seed if entry["variant"] == variant]
        data = [row for row in rows if row["variant"] == variant]
        entry = {"variant": variant, "seeds": len(seeds), "worlds": len(data),
                 "marked_ceiling": variant == "ceiling",
                 "memory_unit": data[0]["memory_unit"] if data else ""}
        for key in FUTURE_NUMERIC:
            entry[key] = median(entry_[key] for entry_ in cells)
        entry["success_min"] = min(row["success"] for row in data)
        entry["success_max"] = max(row["success"] for row in data)
        ticks = [row["urgent_ticks"] for row in data if row["success"]]
        entry["success_ticks_median"] = median(ticks) if ticks else None
        summary.append(entry)
    return per_seed, summary


def evaluate_future(split: str = "val", worlds: int = 30, seeds=(0, 1, 2),
                    practice_pairs: int = PRACTICE, calm: int = FUTURE_CALM,
                    urgent: int = FUTURE_URGENT, commit: str = "local",
                    dirty: str = "yes", image: str = "python:3.13.18-slim") -> dict:
    """Future preparation pilot: staging a need before urgency vs controls, val only."""
    if split != "val":
        raise ValueError("only val is allowed; the future preparation screening does not use test")
    _check(split, 0)
    if worlds < 1 or calm < 1 or urgent < 1 or practice_pairs < 0:
        raise ValueError("need positive worlds/calm/urgent and non-negative practice")
    seeds = tuple(seeds)
    if not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of integers")
    started, rows, model_mismatches = time.process_time(), [], 0
    for index in range(worlds):
        env, task = world(split, index), needs_task(split, index)
        model = FeatureModelAgent(0)
        for item, op in practice(split, index, practice_pairs):
            model.observe(item, op, env.apply(item, op))
        model.prepare()
        model_mismatches += sum(model.predict(item, op) != env.apply(item, op)
                                for item in items() for op in range(OPS))
        for seed in seeds:
            levels = future_levels(split, index, seed)
            for variant in FUTURE_VARIANTS:
                row = _run_future(env, task, model.predict, variant, seed, levels,
                                  calm, urgent, practice_pairs)
                row["world"] = index
                rows.append(row)
    per_seed, summary = _aggregate_future(rows, seeds)
    rates = {entry["variant"]: entry["success"] for entry in summary}
    gaps = {}
    for left, right in (("prepare", "none"), ("prepare", "random_prep"),
                        ("prepare", "current"), ("ceiling", "prepare"),
                        ("ceiling", "none"), ("current", "none")):
        gaps[f"{left}_minus_{right}"] = rates.get(left, 0.0) - rates.get(right, 0.0)
    latencies = {}
    for variant in FUTURE_VARIANTS:
        ticks = [row["urgent_ticks"] for row in rows if row["variant"] == variant
                 and row["success"]]
        latencies[variant] = median(ticks) if ticks else None
    latency_reduction = None
    if latencies["none"] and latencies["prepare"]:
        latency_reduction = (latencies["none"] - latencies["prepare"]) / latencies["none"]
    success_material = (gaps["prepare_minus_none"] >= 0.2
                        and gaps["prepare_minus_random_prep"] >= 0.2)
    latency_material = latency_reduction is not None and latency_reduction >= 0.25
    return {
        "protocol": "future", "split": split, "worlds": worlds, "seeds": list(seeds),
        "practice": practice_pairs, "calm": calm, "urgent": urgent,
        "max_level": FUTURE_MAX_LEVEL, "variants": list(FUTURE_VARIANTS),
        "commit": commit, "dirty": dirty,
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "cpu_s": time.process_time() - started,
        "model_mismatches": model_mismatches,
        "prediction_pairs": worlds * (1 << BITS) * OPS,
        "criteria": {"success_gap_min": 0.2, "latency_relative_reduction_min": 0.25,
                     "inconclusive_below": 0.2},
        "results": rows, "per_seed": per_seed, "summary": summary,
        "calibration": {
            "rates": rates, "success_gaps": gaps,
            "latency_medians": latencies, "latency_reduction": latency_reduction,
            "success_material": bool(success_material),
            "latency_material": bool(latency_material),
            "prep_material": bool(success_material and latency_material),
            "ceiling_marked": True,
            "inconclusive": {key: abs(value) < 0.2 for key, value in gaps.items()}},
    }


def _parser():
    parser = argparse.ArgumentParser(prog="python -m lab.skill_prospective", description=__doc__)
    parser.add_argument("--protocol", choices=("prospective", "future"), default="prospective")
    parser.add_argument("--split", choices=("val",), default="val")
    parser.add_argument("--worlds", type=int, default=30)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--practice", type=int, default=PRACTICE)
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--max-level", type=int, default=MAX_LEVEL)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--urgent", type=int, default=URGENT)
    parser.add_argument("--calm", type=int, default=FUTURE_CALM)
    parser.add_argument("--future-urgent", type=int, default=FUTURE_URGENT)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--commit", default="local")
    parser.add_argument("--dirty", default="yes")
    parser.add_argument("--image", default="python:3.13.18-slim")
    parser.add_argument("--out", required=True)
    return parser


def main(argv=None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        variants = [part for part in args.variants.split(",") if part.strip()]
        if args.protocol == "future":
            report = evaluate_future(args.split, args.worlds, seeds, args.practice, args.calm,
                                     args.future_urgent, args.commit, args.dirty, args.image)
        else:
            report = evaluate(args.split, args.worlds, seeds, args.practice, args.ticks,
                              args.max_level, args.budget, args.urgent, variants, args.commit,
                              args.dirty, args.image)
    except ValueError as error:
        print(f"lab.skill_prospective: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
