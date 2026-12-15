"""SF integration ablations on the N1 needs world (val only, not citable).

Four small, separate integrations of successor features with existing resident components:
(a) source of truth when the learned transition model and SF policy disagree;
(b) contextual vs overwrite memory before/after a rule change;
(c) belief confidence/age gating which SF consequences to trust or refresh;
(d) SF need choice under the shared per-tick planning budget of I0.
The agent sees only items, levels, actions and results; ``oracle`` is a marked ceiling
(true rules, evaluation only) and ``test`` is refused.
"""
from __future__ import annotations
import argparse, json, platform, random, resource, sys, time
from collections import deque
from pathlib import Path
from statistics import median

from lab.env import SPLITS, derive_seed
from lab.skill import BITS, OPS, World, world
from lab.skill_context import ContextAgent
from lab.skill_i0 import BUDGET
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import PlanCache, _turn, needs_task, select_need
from lab.skill_tasks import practice
from lab import skill_sf

GAMMA = skill_sf.GAMMA
WEIGHT_NAME, WEIGHTS = "mix", (0.5, 1.0, 2.0)
PRACTICE, TICKS, MAX_LEVEL = 96, 120, skill_sf.PILOT_MAX_LEVEL
ADAPT, RETURN = PRACTICE, 2
CONF_MIN, AGE_MAX = 0.5, 12
BASES = skill_sf.BASES
GROUP_ARMS = {
    "a": ("a_model_truth", "a_sf_truth", "a_exact_model"),
    "b": ("b_context", "b_overwrite", "b_no_adapt"),
    "c": ("c_stale", "c_refresh_all", "c_belief"),
    "d": ("d_plan_budget", "d_greedy_budget", "d_sf_budget"),
    "control": ("fixed", "greedy", "random", "value_scratch", "oracle"),
}
ARMS = tuple(name for names in GROUP_ARMS.values() for name in names)
METRICS = ("score", "alive", "experiences", "replays", "updates", "shared_updates",
           "memory_cells", "solve_cpu_us", "act_cpu_us", "plan_nodes", "nodes_per_tick",
           "nodes_max_per_tick", "disagreements", "refreshed_states", "exact_states",
           "retention", "contexts", "peak_rss_kib")


def _check(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test":
        raise ValueError("the test split is refused; only val is screened")


def _peak_rss_kib() -> int:
    """Current process high-water RSS; /proc avoids a forked parent's ru_maxrss floor."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _shifted(env: World) -> World:
    return World(tuple(reversed(env.rules)))


def _fit(env: World, stream) -> FeatureModelAgent:
    model = FeatureModelAgent(0)
    for item, op in stream:
        model.observe(item, op, env.apply(item, op))
    model.prepare()
    return model


def _adapt_stream(split: str, index: int, count: int) -> list[tuple]:
    stream = list(practice(split, index, count))
    random.Random(derive_seed("sf-integration-adapt", split, index)).shuffle(stream)
    return stream


def _memo_predict(predict):
    """Cache frozen model predictions during a successor solve (no observation interleaves)."""
    memo = {}

    def call(item, op):
        key = (item, op)
        if key not in memo:
            memo[key] = predict(item, op)
        return memo[key]
    return call


def _transitions(predict, task, max_level):
    started = time.process_time()
    item_next, cache = skill_sf.model_transitions(_memo_predict(predict), task)
    nexts, features = skill_sf.state_tables(item_next, task, max_level)
    actions = skill_sf.base_actions(nexts, cache, max_level)
    return {"cache": cache, "nexts": nexts, "features": features, "actions": actions,
            "states": len(nexts), "transitions_cpu_us": (time.process_time() - started) * 1e6}


def _bundle(predict, task, max_level):
    started = time.process_time()
    base = _transitions(predict, task, max_level)
    table, times = skill_sf.successors(base["nexts"], base["actions"], base["features"])
    return {**base, "table": table, "psi_times": times,
            "solve_cpu_us": (time.process_time() - started) * 1e6,
            "shared_updates": len(BASES) * base["states"] * skill_sf.FEATURES,
            "memory_cells": sum(len(v) for v in table.values()) * skill_sf.FEATURES
                            + base["states"]}


def _sf_policy(bundle, weights=WEIGHTS, bases=BASES):
    started = time.process_time()
    policy = skill_sf.gpi_policy(bundle["nexts"], bundle["table"], bases, weights)
    return policy, (time.process_time() - started) * 1e6


def resolve_source(model_action, sf_action, source: str):
    """Choose model or SF on disagreement; return action map and disagreement count."""
    if source not in ("model", "sf") or len(model_action) != len(sf_action):
        raise ValueError("source must be model or sf with equal policy lengths")
    out, disagreements = bytearray(len(model_action)), 0
    for state, (model_need, sf_need) in enumerate(zip(model_action, sf_action)):
        if model_need != sf_need:
            disagreements += 1
        out[state] = sf_need if model_need != sf_need and source == "sf" else model_need
    return out, disagreements


def _exact_seen(model, item, op: int) -> bool:
    results = getattr(model, "_results", {})
    return isinstance(results, dict) and item in results.get(op, {})


def arbitrate_exact(model_action, sf_action, model, cache, max_level: int = MAX_LEVEL):
    """Per-state: model wins only where its path starts with an exact observed pair."""
    if len(model_action) != len(sf_action):
        raise ValueError("policies must have equal length")
    count, level2 = max_level + 1, (max_level + 1) ** 2
    out, disagreements, exact_states = bytearray(len(model_action)), 0, 0
    for state, (model_need, sf_need) in enumerate(zip(model_action, sf_action)):
        disagreements += int(model_need != sf_need)
        code, _ = divmod(state, level2)
        item = skill_sf._item(code)
        path = cache.path(item, model_need)
        exact = bool(path) and _exact_seen(model, item, path[0])
        out[state] = model_need if exact else sf_need
        exact_states += int(exact)
    return out, disagreements, exact_states


class BeliefTracker:
    """Per-operation belief confidence and age from observed consequence checks."""
    def __init__(self):
        self.step, self.support, self.contradictions, self.last = 0, {}, {}, {}

    def observe(self, op: int, predicted, result) -> None:
        if not isinstance(op, int) or not 0 <= op < OPS:
            raise ValueError("operation index out of range")
        self.step += 1
        if predicted is not None and predicted != result:
            self.contradictions[op] = self.contradictions.get(op, 0) + 1
            self.support[op] = 0
        else:
            self.support[op] = self.support.get(op, 0) + 1
        self.last[op] = self.step

    def confidence(self, op: int) -> float:
        support = self.support.get(op, 0)
        return support / (support + 1) if support else 0.0

    def age(self, op: int) -> int:
        return self.step - self.last[op] if op in self.last else self.step

    def trusted(self, op: int, confidence: float = CONF_MIN, age: int = AGE_MAX) -> bool:
        return self.confidence(op) >= confidence and self.age(op) <= age


def hybrid_policy(old, new, beliefs: BeliefTracker, weights=WEIGHTS, max_level=MAX_LEVEL):
    """Mix old and refreshed SF tables: trust refreshed SF where belief is confident/recent."""
    old_sf, _ = _sf_policy(old, weights)
    new_sf, _ = _sf_policy(new, weights)
    out = bytearray(old_sf)
    disagreements = sum(int(a != b) for a, b in zip(old_sf, new_sf))
    refreshed = 0
    count, level2 = max_level + 1, (max_level + 1) ** 2
    for state, (old_need, new_need) in enumerate(zip(old_sf, new_sf)):
        code, _ = divmod(state, level2)
        item = skill_sf._item(code)
        path = old["cache"].path(item, old_need)
        if path is None:
            path = new["cache"].path(item, old_need)
        if path and beliefs.trusted(path[0]):
            out[state] = new_need
            refreshed += int(new_need != old_need)
        else:
            out[state] = old_need
    return out, disagreements, refreshed


def bounded_path(predict, item, bit: int, limit: int):
    """Refill path in at most ``limit`` expanded nodes (leave and return to bit 1)."""
    if limit < 1:
        return None, 0
    start = (item, item[bit] == 0)
    paths, queue, expanded = {start: ()}, deque([start]), 0
    while queue and expanded < limit:
        node, left = queue.popleft()
        expanded += 1
        for op in range(OPS):
            nxt = predict(node, op)
            if nxt is None:
                continue
            state = (nxt, left or nxt[bit] == 0)
            if state in paths:
                continue
            paths[state] = paths[(node, left)] + (op,)
            if state[1] and nxt[bit] == 1:
                return paths[state], expanded
            queue.append(state)
    return None, expanded


def budgeted_needs(predict, env, task, weights=WEIGHTS, seed=0, ticks=TICKS,
                   max_level=MAX_LEVEL, budget=BUDGET, action_map=None, strategy=None):
    """Needs rollout with one shared per-tick node budget for paths and need choice."""
    count, level2 = max_level + 1, (max_level + 1) ** 2
    item, turn, rng = task.start, 0, random.Random(seed)
    levels, failed = [max_level] * 2, [False] * 2
    satisfied = [item[bit] == 1 for bit in task.bits]
    alive = failures = refills = unknown = nodes = nodes_max = 0
    sums = [0, 0, 0]
    for _ in range(ticks):
        code = skill_sf._code(item)
        state = code * level2 + levels[0] * count + levels[1]
        for i in range(2):
            if levels[i] > 0:
                levels[i] -= 1
                if levels[i] == 0 and not failed[i]:
                    failures, failed[i] = failures + 1, True
        sums[0] += int(levels[0] > 0 and levels[1] > 0)
        sums[1], sums[2] = sums[1] + int(levels[0] > 0), sums[2] + int(levels[1] > 0)
        used = 0
        if action_map is not None:
            target = action_map[state]
            path, spent = bounded_path(predict, item, task.bits[target], budget)
            used += spent
        elif strategy is not None:
            target = select_need(strategy, levels, [None, None], rng, turn)
            path, spent = bounded_path(predict, item, task.bits[target], budget)
            used += spent
        else:
            half = budget // 2
            paths, lengths = [None, None], [None, None]
            for i in range(2):
                limit = half if i == 0 else budget - half
                paths[i], spent = bounded_path(predict, item, task.bits[i], limit)
                used += spent
                lengths[i] = None if paths[i] is None else len(paths[i])
            target = select_need("plan", levels, lengths, rng, turn)
            path = paths[target]
        nodes, nodes_max = nodes + used, max(nodes_max, used)
        unknown += int(path is None)
        item = env.apply(item, path[0] if path else rng.randrange(OPS))
        refilled = [False, False]
        for i, bit in enumerate(task.bits):
            on = item[bit] == 1
            if on and not satisfied[i]:
                levels[i], failed[i], refilled[i] = max_level, False, True
            satisfied[i] = on
        refills, turn = refills + sum(refilled), _turn(turn, target, refilled)
    w0, w1, w2 = weights
    score = (w0 * sums[0] + w1 * sums[1] + w2 * sums[2]) / (ticks * sum(weights))
    return {"score": score, "alive": sums[0] / ticks, "failures": failures, "refills": refills,
            "unknown": unknown, "plan_nodes": nodes,
            "nodes_per_tick": nodes / ticks, "nodes_max_per_tick": nodes_max}


def _rollout(env, task, cache, weights, seed, ticks, max_level, action_map=None,
             strategy=None, layers=None):
    return skill_sf.rollout(env, task, cache, weights, strategy=strategy,
                            action_map=action_map, layers=layers, seed=seed,
                            ticks=ticks, max_level=max_level)


def _row(arm, group, world_index, seed, out, *, experiences, updates, shared_updates,
         memory_cells, solve_cpu_us, act_cpu_us, privileged=False, retention=None,
         contexts=None, disagreements=0, refreshed_states=0, exact_states=0, plan_nodes=0,
         nodes_per_tick=0.0, nodes_max_per_tick=0):
    return {"arm": arm, "group": group, "world": world_index, "seed": seed,
            "score": out["score"], "alive": out["alive"], "experiences": experiences,
            "replays": 0, "updates": updates, "shared_updates": shared_updates,
            "memory_cells": memory_cells, "solve_cpu_us": solve_cpu_us,
            "act_cpu_us": act_cpu_us, "plan_nodes": plan_nodes,
            "nodes_per_tick": nodes_per_tick, "nodes_max_per_tick": nodes_max_per_tick,
            "disagreements": disagreements, "refreshed_states": refreshed_states,
            "exact_states": exact_states, "retention": retention, "contexts": contexts,
            "privileged": privileged, "peak_rss_kib": _peak_rss_kib()}


def _world_rows(split, index, practice_pairs, ticks, max_level, arms, seeds):
    env_a = world(split, index)
    env_b = _shifted(env_a)
    task = needs_task(split, index)
    stream_a = list(practice(split, index, practice_pairs))
    adapt = _adapt_stream(split, index, practice_pairs)
    model_a = _fit(env_a, stream_a)
    rows = []
    bundle_a = None
    if any(a in arms for a in ("a_model_truth", "a_sf_truth", "a_exact_model", "d_sf_budget",
                               "b_no_adapt", "c_stale", "c_belief") + GROUP_ARMS["control"]):
        bundle_a = _bundle(model_a.predict, task, max_level)

    def add(arm, group, *, cache, policy=None, strategy=None, env=env_a, layers=None,
            experiences, updates, shared_updates, memory_cells, solve_cpu_us, privileged=False,
            retention=None, contexts=None, disagreements=0, refreshed_states=0,
            exact_states=0, plan_nodes=0, nodes_per_tick=0.0, nodes_max_per_tick=0,
            extra_act_cpu=0.0):
        for seed in seeds:
            started = time.process_time()
            out = _rollout(env, task, cache, WEIGHTS, seed, ticks, max_level,
                           action_map=policy, strategy=strategy, layers=layers)
            act_cpu = (time.process_time() - started) * 1e6 + extra_act_cpu
            rows.append(_row(arm, group, index, seed, out, experiences=experiences,
                             updates=updates, shared_updates=shared_updates,
                             memory_cells=memory_cells, solve_cpu_us=solve_cpu_us,
                             act_cpu_us=act_cpu, privileged=privileged, retention=retention,
                             contexts=contexts, disagreements=disagreements,
                             refreshed_states=refreshed_states, exact_states=exact_states,
                             plan_nodes=plan_nodes, nodes_per_tick=nodes_per_tick,
                             nodes_max_per_tick=nodes_max_per_tick))

    if any(a in arms for a in ("a_model_truth", "a_sf_truth", "a_exact_model")):
        model_plan, sf_plan = bundle_a["actions"]["plan"], _sf_policy(bundle_a)
        sf_policy, sf_cpu = sf_plan
        if "a_exact_model" in arms:
            policy, disagreements, exact_states = arbitrate_exact(
                model_plan, sf_policy, model_a, bundle_a["cache"], max_level)
            add("a_exact_model", "a", cache=bundle_a["cache"], policy=policy,
                experiences=practice_pairs, updates=bundle_a["states"],
                shared_updates=bundle_a["shared_updates"], memory_cells=bundle_a["memory_cells"],
                solve_cpu_us=bundle_a["solve_cpu_us"] + sf_cpu, disagreements=disagreements,
                exact_states=exact_states)
        for arm, source in (("a_model_truth", "model"), ("a_sf_truth", "sf")):
            if arm not in arms:
                continue
            policy, disagreements = resolve_source(model_plan, sf_policy, source)
            add(arm, "a", cache=bundle_a["cache"], policy=policy,
                experiences=practice_pairs, updates=bundle_a["states"],
                shared_updates=bundle_a["shared_updates"], memory_cells=bundle_a["memory_cells"],
                solve_cpu_us=bundle_a["solve_cpu_us"] + sf_cpu, disagreements=disagreements)

    if any(a in arms for a in ("b_context", "b_overwrite", "b_no_adapt")):
        return_stream = stream_a[:RETURN]
        for arm in GROUP_ARMS["b"]:
            if arm not in arms:
                continue
            if arm == "b_context":
                predictor = ContextAgent(0)
                for item, op in stream_a:
                    predictor.observe(item, op, env_a.apply(item, op))
                for item, op in adapt:
                    predictor.observe(item, op, env_b.apply(item, op))
                predictor.prepare()
                contexts = predictor.contexts
            elif arm == "b_overwrite":
                predictor = _fit(env_a, stream_a)
                for item, op in adapt:
                    predictor.observe(item, op, env_b.apply(item, op))
                predictor.prepare()
                contexts = 1
            else:
                predictor, contexts = model_a, 1
            if arm == "b_no_adapt":
                bundle_b = bundle_a
                policy_b, policy_cpu = _sf_policy(bundle_b)
            else:
                bundle_b = _bundle(predictor.predict, task, max_level)
                policy_b, policy_cpu = _sf_policy(bundle_b)
            retention, solve_extra, act_extra, shared_extra, cells_extra = None, 0.0, 0.0, 0, 0
            updates = bundle_b["states"]
            if arm != "b_no_adapt":
                for item, op in return_stream:
                    predictor.observe(item, op, env_a.apply(item, op))
                predictor.prepare()
                contexts = predictor.contexts if isinstance(predictor, ContextAgent) else contexts
                bundle_back = _bundle(predictor.predict, task, max_level)
                policy_back, cpu_back = _sf_policy(bundle_back)
                started = time.process_time()
                out_a = _rollout(env_a, task, bundle_back["cache"], WEIGHTS, 0, ticks, max_level,
                                 action_map=policy_back)
                act_extra = (time.process_time() - started) * 1e6
                retention = out_a["score"]
                solve_extra = bundle_back["solve_cpu_us"] + cpu_back
                shared_extra = bundle_back["shared_updates"]
                cells_extra = bundle_back["memory_cells"]
                updates += bundle_back["states"]
            experiences = practice_pairs + (len(adapt) if arm != "b_no_adapt" else 0) + (
                len(return_stream) if arm != "b_no_adapt" else 0)
            add(arm, "b", cache=bundle_b["cache"], policy=policy_b, env=env_b,
                experiences=experiences, updates=updates,
                shared_updates=bundle_b["shared_updates"] + shared_extra,
                memory_cells=bundle_b["memory_cells"] + cells_extra,
                solve_cpu_us=bundle_b["solve_cpu_us"] + policy_cpu + solve_extra,
                retention=retention, contexts=contexts, extra_act_cpu=act_extra)

    if any(a in arms for a in ("c_stale", "c_refresh_all", "c_belief")):
        c_adapt = adapt[:min(ADAPT, len(adapt))]
        model_c, beliefs = _fit(env_a, stream_a), BeliefTracker()
        for item, op in c_adapt:
            result = env_b.apply(item, op)
            beliefs.observe(op, model_c.predict(item, op), result)
            model_c.observe(item, op, result)
        model_c.prepare()
        if "c_stale" in arms:
            policy, cpu = _sf_policy(bundle_a)
            add("c_stale", "c", cache=bundle_a["cache"], policy=policy, env=env_b,
                experiences=practice_pairs, updates=bundle_a["states"],
                shared_updates=bundle_a["shared_updates"], memory_cells=bundle_a["memory_cells"],
                solve_cpu_us=bundle_a["solve_cpu_us"] + cpu)
        if "c_refresh_all" in arms or "c_belief" in arms:
            new_bundle = _bundle(model_c.predict, task, max_level)
        if "c_refresh_all" in arms:
            policy, cpu = _sf_policy(new_bundle)
            add("c_refresh_all", "c", cache=new_bundle["cache"], policy=policy, env=env_b,
                experiences=practice_pairs + len(c_adapt), updates=new_bundle["states"],
                shared_updates=new_bundle["shared_updates"],
                memory_cells=new_bundle["memory_cells"],
                solve_cpu_us=new_bundle["solve_cpu_us"] + cpu)
        if "c_belief" in arms:
            new_policy, new_cpu = _sf_policy(new_bundle)
            mixed, disagreements, refreshed = hybrid_policy(
                bundle_a, new_bundle, beliefs, WEIGHTS, max_level)
            add("c_belief", "c", cache=new_bundle["cache"], policy=mixed, env=env_b,
                experiences=practice_pairs + len(c_adapt),
                updates=bundle_a["states"] + new_bundle["states"],
                shared_updates=bundle_a["shared_updates"] + new_bundle["shared_updates"],
                memory_cells=bundle_a["memory_cells"] + new_bundle["memory_cells"],
                solve_cpu_us=bundle_a["solve_cpu_us"] + new_bundle["solve_cpu_us"]
                + new_cpu + _sf_policy(bundle_a)[1],
                refreshed_states=refreshed, disagreements=disagreements)

    if any(a in arms for a in GROUP_ARMS["d"]):
        for seed in seeds:
            if "d_plan_budget" in arms:
                started = time.process_time()
                out = budgeted_needs(model_a.predict, env_a, task, WEIGHTS, seed, ticks,
                                     max_level, BUDGET, None)
                act_cpu = (time.process_time() - started) * 1e6
                rows.append(_row("d_plan_budget", "d", index, seed, out,
                                 experiences=practice_pairs, updates=0, shared_updates=0,
                                 memory_cells=0, solve_cpu_us=0.0, act_cpu_us=act_cpu,
                                 plan_nodes=out["plan_nodes"],
                                 nodes_per_tick=out["nodes_per_tick"],
                                 nodes_max_per_tick=out["nodes_max_per_tick"]))
            if "d_greedy_budget" in arms:
                started = time.process_time()
                out = budgeted_needs(model_a.predict, env_a, task, WEIGHTS, seed, ticks,
                                     max_level, BUDGET, None, "greedy")
                act_cpu = (time.process_time() - started) * 1e6
                rows.append(_row("d_greedy_budget", "d", index, seed, out,
                                 experiences=practice_pairs, updates=0, shared_updates=0,
                                 memory_cells=0, solve_cpu_us=0.0, act_cpu_us=act_cpu,
                                 plan_nodes=out["plan_nodes"],
                                 nodes_per_tick=out["nodes_per_tick"],
                                 nodes_max_per_tick=out["nodes_max_per_tick"]))
            if "d_sf_budget" in arms:
                policy, sf_cpu = _sf_policy(bundle_a)
                started = time.process_time()
                out = budgeted_needs(model_a.predict, env_a, task, WEIGHTS, seed, ticks,
                                     max_level, BUDGET, policy)
                act_cpu = (time.process_time() - started) * 1e6
                rows.append(_row("d_sf_budget", "d", index, seed, out,
                                 experiences=practice_pairs, updates=bundle_a["states"],
                                 shared_updates=bundle_a["shared_updates"],
                                 memory_cells=bundle_a["memory_cells"],
                                 solve_cpu_us=bundle_a["solve_cpu_us"] + sf_cpu,
                                 act_cpu_us=act_cpu, plan_nodes=out["plan_nodes"],
                                 nodes_per_tick=out["nodes_per_tick"],
                                 nodes_max_per_tick=out["nodes_max_per_tick"]))

    for arm in GROUP_ARMS["control"]:
        if arm not in arms:
            continue
        if arm in ("fixed", "greedy", "random"):
            add(arm, "control", cache=bundle_a["cache"], strategy=arm,
                experiences=practice_pairs, updates=0, shared_updates=0, memory_cells=0,
                solve_cpu_us=0.0)
        elif arm == "value_scratch":
            for seed in seeds:
                started = time.process_time()
                q_policy, q_updates = skill_sf.q_learning(
                    env_a, task, bundle_a["cache"], WEIGHTS, index * 1009 + seed * 17,
                    ticks, max_level)
                solve_cpu = (time.process_time() - started) * 1e6
                started = time.process_time()
                out = _rollout(env_a, task, bundle_a["cache"], WEIGHTS, seed, ticks, max_level,
                               action_map=q_policy)
                act_cpu = (time.process_time() - started) * 1e6
                rows.append(_row(arm, "control", index, seed, out,
                                 experiences=practice_pairs + q_updates, updates=q_updates,
                                 shared_updates=0, memory_cells=2 * bundle_a["states"],
                                 solve_cpu_us=solve_cpu, act_cpu_us=act_cpu))
        elif arm == "oracle":
            true_next, true_cache = skill_sf.model_transitions(env_a.apply, task)
            true_nexts, features = skill_sf.state_tables(true_next, task, max_level)
            started = time.process_time()
            layers = skill_sf.value_layers(true_nexts, features, WEIGHTS, ticks)
            solve_cpu = (time.process_time() - started) * 1e6
            add(arm, "control", cache=true_cache, layers=layers, experiences=0,
                updates=ticks * len(true_nexts), shared_updates=0,
                memory_cells=ticks * len(true_nexts), solve_cpu_us=solve_cpu,
                privileged=True)
    return rows


def _median(values):
    values = [value for value in values if value is not None]
    return median(values) if values else None


def summarize(rows, seeds):
    summary = []
    for group, arms in GROUP_ARMS.items():
        for arm in arms:
            data = [row for row in rows if row["arm"] == arm]
            if not data:
                continue
            per_seed = {}
            for seed in seeds:
                runs = [row for row in data if row["seed"] == seed]
                if not runs:
                    continue
                per_seed[str(seed)] = {}
                for key in METRICS:
                    values = [row[key] for row in runs if row[key] is not None]
                    per_seed[str(seed)][key] = sum(values) / len(values) if values else None
            entry = {"group": group, "arm": arm, "runs": len(data),
                     "privileged": arm == "oracle"}
            for key in METRICS:
                entry[key] = _median([p[key] for p in per_seed.values()])
            entry["per_seed"] = per_seed
            summary.append(entry)
    return summary


def calibration(summary):
    """Key gaps and the registered 0.2 inconclusive rule."""
    cells = {(row["group"], row["arm"]): row for row in summary}
    pairs = (("a_sf_truth", "a_model_truth", "score"),
             ("a_exact_model", "a_model_truth", "score"),
             ("b_context", "b_overwrite", "retention"),
             ("c_belief", "c_refresh_all", "score"),
             ("c_belief", "c_stale", "score"),
             ("c_refresh_all", "c_stale", "score"),
             ("d_sf_budget", "d_plan_budget", "score"),
             ("d_sf_budget", "d_greedy_budget", "score"),
             ("d_sf_budget", "d_plan_budget", "nodes_per_tick"),
             ("d_sf_budget", "d_greedy_budget", "nodes_per_tick"))
    out = {}
    for left, right, key in pairs:
        lg = next((g for g, arms in GROUP_ARMS.items() if left in arms), None)
        rg = next((g for g, arms in GROUP_ARMS.items() if right in arms), None)
        lrow, rrow = cells.get((lg, left)), cells.get((rg, right))
        if not lrow or not rrow or lrow.get(key) is None or rrow.get(key) is None:
            continue
        gap = lrow[key] - rrow[key]
        out[f"{left}_minus_{right}_{key}"] = {
            "left": lrow[key], "right": rrow[key], "gap": gap,
            "inconclusive": abs(gap) < 0.2 if key in ("score", "retention") else None}
    return out


def evaluate(split, worlds=10, seeds=(0, 1, 2), practice_pairs=PRACTICE, ticks=TICKS,
             max_level=MAX_LEVEL, arms=ARMS, commit="unknown", dirty="unknown",
             image="unknown"):
    _check(split)
    seeds, arms = tuple(seeds), tuple(arms)
    if worlds < 1 or practice_pairs < 0 or ticks < 1 or max_level < 1:
        raise ValueError("need positive worlds/ticks/level and non-negative practice")
    if not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty list of integers")
    if not arms or any(name not in ARMS for name in arms):
        raise ValueError(f"unknown arms; available: {', '.join(ARMS)}")
    if practice_pairs < 1 or (any(a in arms for a in GROUP_ARMS["b"])
                              and practice_pairs < RETURN):
        raise ValueError("practice must cover the return stream")
    started, rows = time.process_time(), []
    for index in range(worlds):
        rows.extend(_world_rows(split, index, practice_pairs, ticks, max_level, arms, seeds))
    summary = summarize(rows, seeds)
    return {"split": split, "worlds": worlds, "seeds": list(seeds),
            "practice": practice_pairs, "ticks": ticks, "max_level": max_level,
            "gamma": GAMMA, "weight": WEIGHT_NAME, "weights": list(WEIGHTS), "bases": list(BASES),
            "adapt": ADAPT, "return": RETURN, "confidence_min": CONF_MIN, "age_max": AGE_MAX,
            "budget": BUDGET, "arms": list(arms), "replays": 0,
            "peak_rss_kib": _peak_rss_kib(),
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "cpu_s": time.process_time() - started, "results": rows,
            "summary": summary, "calibration": calibration(summary)}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.skill_sf_integration",
                                     description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--practice", type=int, default=PRACTICE)
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--max-level", type=int, default=MAX_LEVEL)
    parser.add_argument("--arms", default=",".join(ARMS))
    for flag in ("--commit", "--dirty", "--image"):
        parser.add_argument(flag, default="unknown")
    parser.add_argument("--out", required=True, help="output JSON report")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        arms = [part.strip() for part in args.arms.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, seeds, args.practice, args.ticks,
                          args.max_level, arms, args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.skill_sf_integration: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
