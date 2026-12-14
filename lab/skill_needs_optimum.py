"""N1 optimum: exact DP over need dynamics and a 2x2 order x model table.

Same dynamics as ``lab.skill_needs.run``: decay before one operation per tick, refill on
bit 0 -> 1, state ``(item, level0, level1)`` (satisfied equals ``item[bit] == 1``). The
full policy may choose any operation; the constrained policy may only choose a need and
take the first step of its cached refill plan. An unknown prediction means no change.
True rules give the full-information ceiling, not resident-reachable; the learned-model
versions are resident-reachable using the same frozen model.
"""

import time
from statistics import median

from lab.skill import BITS, OPS, items, world
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import (MAX_LEVEL, PRACTICE, TICKS, PlanCache, _check, needs_task, run)
from lab.skill_tasks import practice

EXISTING = ("fixed", "greedy", "plan", "random")
ORDERS = ("full", "constrained") + EXISTING
MODELS = ("true", "learned")


def _code(item) -> int:
    return sum(bit << position for position, bit in enumerate(item))


def _item(code: int) -> tuple[int, ...]:
    return tuple((code >> bit) & 1 for bit in range(BITS))


def _transitions(predict, task, constrained):
    if constrained:
        cache, rows = PlanCache(predict, task.bits), []
        for code in range(1 << BITS):
            item, row = _item(code), []
            for need in range(2):
                path = cache.path(item, need)
                nxt = predict(item, path[0] if path else 0)
                row.append(code if nxt is None else _code(nxt))
            rows.append(row)
        return rows
    return [[code if (nxt := predict(_item(code), op)) is None else _code(nxt)
             for op in range(OPS)] for code in range(1 << BITS)]


def solve(predict, task, ticks: int = TICKS, max_level: int = MAX_LEVEL,
          constrained: bool = False):
    """Exact DP under ``predict``; returns ``(predicted_alive, actions, L, L2)``."""
    levels = max_level + 1
    level2 = levels * levels
    states = (1 << BITS) * level2
    trans = _transitions(predict, task, constrained)
    choices = len(trans[0])
    first, second = task.bits
    nexts, reward = [0] * (states * choices), [0] * states
    for code in range(1 << BITS):
        for l0 in range(levels):
            d0 = max(l0 - 1, 0)
            for l1 in range(levels):
                d1 = max(l1 - 1, 0)
                state = code * level2 + l0 * levels + l1
                reward[state] = int(d0 > 0 and d1 > 0)
                base = state * choices
                for choice in range(choices):
                    ncode = trans[code][choice]
                    n0 = max_level if ((code >> first) & 1) == 0 and ((ncode >> first) & 1) else d0
                    n1 = (max_level if ((code >> second) & 1) == 0
                          and ((ncode >> second) & 1) else d1)
                    nexts[base + choice] = ncode * level2 + n0 * levels + n1
    old, layers = [0] * states, []
    for _ in range(ticks):
        new, act = [0] * states, bytearray(states)
        for state in range(states):
            base = state * choices
            best, best_choice = old[nexts[base]], 0
            for choice in range(1, choices):
                value = old[nexts[base + choice]]
                if value > best:
                    best, best_choice = value, choice
            new[state] = reward[state] + best
            act[state] = best_choice
        old = new
        layers.append(act)
    initial = _code(task.start) * level2 + max_level * levels + max_level
    return old[initial] / ticks, layers, levels, level2


def run_optimal(env, task, predict, ticks: int = TICKS, max_level: int = MAX_LEVEL,
                constrained: bool = False) -> dict:
    """Solve the DP with ``predict``, then execute its policy in the real ``env``."""
    predicted, layers, levels, level2 = solve(predict, task, ticks, max_level, constrained)
    cache = PlanCache(predict, task.bits) if constrained else None
    code, l0, l1, alive = _code(task.start), max_level, max_level, 0
    for remaining in range(ticks, 0, -1):
        choice = layers[remaining - 1][code * level2 + l0 * levels + l1]
        op = choice
        if constrained:
            path = cache.path(_item(code), choice)
            op = path[0] if path else 0
        l0, l1 = max(l0 - 1, 0), max(l1 - 1, 0)
        alive += l0 > 0 and l1 > 0
        ncode = _code(env.apply(_item(code), op))
        for position, bit in enumerate(task.bits):
            if ((code >> bit) & 1) == 0 and ((ncode >> bit) & 1) == 1:
                l0, l1 = (max_level, l1) if position == 0 else (l0, max_level)
        code = ncode
    return {"alive": alive / ticks, "predicted": predicted}


def evaluate_optimum(split: str, worlds: int, seeds=(0, 1, 2), practice_pairs: int = PRACTICE,
                     ticks: int = TICKS, max_level: int = MAX_LEVEL) -> dict:
    """Run the 2x2 (plus constrained) table on the same worlds, streams and frozen models."""
    _check(split, 0)
    if worlds < 1 or ticks < 1 or practice_pairs < 0 or max_level < 1:
        raise ValueError("need positive worlds/ticks/level and non-negative practice")
    seeds = tuple(seeds)
    if not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of integers")
    started, rows, optimum, mismatches = time.process_time(), [], [], 0
    for index in range(worlds):
        env, task = world(split, index), needs_task(split, index)
        model = FeatureModelAgent(0)
        for item, op in practice(split, index, practice_pairs):
            model.observe(item, op, env.apply(item, op))
        model.prepare()
        mismatches += sum(model.predict(item, op) != env.apply(item, op)
                          for item in items() for op in range(OPS))
        caches = {"true": PlanCache(env.apply, task.bits),
                  "learned": PlanCache(model.predict, task.bits)}
        for seed in seeds:
            for name in MODELS:
                for strategy in EXISTING:
                    row = run(env, task, caches[name], strategy, seed, ticks, max_level)
                    row.update({"world": index, "model": name, "strategy": strategy})
                    rows.append(row)
        for kind, constrained in (("full", False), ("constrained", True)):
            for name, predict in (("true", env.apply), ("learned", model.predict)):
                optimum.append({"world": index, "model": name, "kind": kind,
                                **run_optimal(env, task, predict, ticks, max_level,
                                              constrained)})
    alive = {}
    for strategy in EXISTING:
        for name in MODELS:
            data = [row for row in rows if row["strategy"] == strategy and row["model"] == name]
            per_seed = [sum(row["alive"] for row in data if row["seed"] == seed)
                        / sum(row["seed"] == seed for row in data) for seed in seeds]
            alive[(strategy, name)] = median(per_seed)
    for kind in ("full", "constrained"):
        for name in MODELS:
            values = [row["alive"] for row in optimum
                      if row["kind"] == kind and row["model"] == name]
            alive[(kind, name)] = sum(values) / len(values)
    top, constrained_true = alive[("full", "true")], alive[("constrained", "true")]
    table = [{"order": order, "model": name, "alive": alive[(order, name)],
              "loss": top - alive[(order, name)]} for order in ORDERS for name in MODELS]
    model_loss = top - alive[("full", "learned")]
    decomposition = []
    for strategy in EXISTING:
        total = top - alive[(strategy, "learned")]
        order_loss = constrained_true - alive[(strategy, "true")]
        execution_loss = top - constrained_true
        decomposition.append({"order": strategy, "total": total, "order_loss": order_loss,
                              "execution_loss": execution_loss, "model_loss": model_loss,
                              "rest": total - order_loss - execution_loss - model_loss})
    best = max(alive[(strategy, "learned")] for strategy in EXISTING)
    best_true = max(alive[(strategy, "true")] for strategy in EXISTING)
    return {"split": split, "worlds": worlds, "seeds": list(seeds),
            "practice": practice_pairs, "ticks": ticks, "max_level": max_level,
            "cpu_s": time.process_time() - started, "results": rows, "optimal": optimum,
            "table": table, "decomposition": decomposition,
            "model_mismatches": mismatches, "prediction_pairs": worlds * (1 << BITS) * OPS,
            "calibration": {"optimum_true": top, "optimum_learned": alive[("full", "learned")],
                            "constrained_true": constrained_true,
                            "constrained_learned": alive[("constrained", "learned")],
                            "best_learned": best, "best_true": best_true,
                            "best_learned_gap": top - best, "best_true_gap": top - best_true,
                            "inconclusive": abs(top - best) < 0.2}}
