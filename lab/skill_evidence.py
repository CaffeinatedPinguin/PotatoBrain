"""W12: context memory with evidence accumulation under noisy actions.

``EvidenceAgent`` needs EVIDENCE repeated contradictions of one pair before opening or restoring
a W1 context. One shared stream compares evidence, majority, overwrite, unchanged W1 context and
the true-rules ideal through A -> B -> A and a new-pairs phase on unseen items.
"""
from __future__ import annotations
import argparse
import copy
import json
import platform
import random
import sys
import time
from pathlib import Path
from lab.env import SPLITS, derive_seed
from lab.skill import OPS, Item, items, practice_items, world
from lab.skill_agents import IdealAgent, ModelAgent
from lab.skill_context import ContextAgent, _exact
from lab.skill_eval import _median, _run_tasks
from lab.skill_noise import MajorityAgent, SwitchContextAgent
from lab.skill_tasks import practice
from lab.skill_transfer import target_tasks, target_world

EVIDENCE, NOISES = 4, (0.0, 0.2, 0.35)
AGENTS = ("evidence", "majority", "overwrite", "context", "ideal")
CHANGED, PHASES = 4, ("A1", "B", "A2", "N")
PAIRS, VISITS, NEW_VISITS = 64, 8, 2
CHUNKS = (32, 64, 128, 256, 384, 512)
TASKS, DEPTH, TARGET, UNKNOWN = 4, 4, 0.8, "unknown"


class EvidenceAgent(ContextAgent):
    """W1 contexts, but contradictions must accumulate before a switch or new context."""
    def __init__(self, seed: int = 0, evidence: int = EVIDENCE) -> None:
        super().__init__(seed)
        self.need, self.switches, self._pending = evidence, 0, {}
    def _switch(self, index: int) -> None:
        self.switches += 1; self._pending.clear(); super()._switch(index)
    def observe(self, item: Item, op: int, result: Item) -> None:
        key, stored = (op, item), _exact(self.models[self.current], item, op)
        if stored is None or stored == result:
            self._pending.pop(key, None); return super().observe(item, op, result)
        self._pending[key] = self._pending.get(key, 0) + 1
        if self._pending[key] >= self.need:
            self._pending.pop(key, None); super().observe(item, op, result)


def _model(name: str, seed: int, env):
    classes = {"evidence": EvidenceAgent, "majority": MajorityAgent,
               "overwrite": ModelAgent, "context": SwitchContextAgent}
    if name == "ideal": return IdealAgent(env, seed)
    if name not in classes: raise ValueError(f"unknown agent {name!r}")
    return classes[name](seed)


def contexts(agent) -> int:
    return agent.contexts if isinstance(agent, ContextAgent) else 1


def switches(agent) -> int: return getattr(agent, "switches", 0)


def memory(agent) -> dict[str, int]:
    """Contexts, exact pairs, majority counters, log and pending contradictions held."""
    models = agent.models if isinstance(agent, ContextAgent) else [agent]
    return {"contexts": contexts(agent),
            "pairs": sum(sum(len(v) for v in getattr(m, "_results", {}).values()) for m in models),
            "extra": sum(len(getattr(m, "counts", {})) for m in models),
            "log": len(agent.log) if isinstance(agent, ContextAgent) else 0,
            "pending": len(getattr(agent, "_pending", {}))}


def fresh_probes(split: str, index: int, pairs: int = PAIRS) -> list[tuple[Item, int]]:
    """Pairs on items outside the practice set, never observed in the stream."""
    seen, rng = practice_items(split, index), random.Random(
        derive_seed("skill-evidence-fresh", split, index))
    unseen = [item for item in items() if item not in seen]
    rng.shuffle(unseen)
    return [(item, position % OPS) for position, item in enumerate(unseen[:pairs])]


def stream(split: str, index: int, noise: float, change: bool, pairs: int = PAIRS,
           visits: int = VISITS, new_visits: int = NEW_VISITS) -> list:
    """Four phases: A1, B (or A), A2, then new pairs on unseen items."""
    base, new = practice(split, index, pairs), practice(split, index, 2 * pairs)[pairs:]
    env_a = world(split, index)
    env_b = target_world(split, index, CHANGED) if change else env_a
    envs, phases = (env_a, env_b, env_a, env_a), []
    for position, phase in enumerate(PHASES):
        source = base if position < 3 else new
        count = pairs * (visits if position < 3 else new_visits)
        order = [source[k % pairs] for k in range(count)]
        random.Random(derive_seed("skill-evidence-order", split, index, change, position)
                      ).shuffle(order)
        rng = random.Random(derive_seed("skill-evidence-noise", split, index, noise, change, position))
        env = envs[position]
        phases.append((phase, env, [(item, op, item if rng.random() < noise else env.apply(item, op))
                                    for item, op in order]))
    return phases


def _prepare(agent) -> None:
    prepare = getattr(agent, "prepare", None)
    if prepare is not None: prepare()


def prediction(agent, env, pairs) -> float:
    if not pairs: return None
    if isinstance(agent, IdealAgent): agent = IdealAgent(env)
    _prepare(agent)
    return sum(agent.predict(item, op) == env.apply(item, op) for item, op in pairs) / len(pairs)


def task_rate(agent, env, held, limit: int) -> float:
    if not held: return None
    snapshot = copy.deepcopy(agent)
    if isinstance(snapshot, IdealAgent): snapshot.env = env  # true rules of the checked world
    _prepare(snapshot)
    return _run_tasks(env, snapshot, held, limit, learn=False)[0] / len(held)


def evaluate(split: str, worlds: int, seeds=(0, 1, 2), noises=NOISES, pairs: int = PAIRS,
             visits: int = VISITS, chunks=CHUNKS, tasks: int = TASKS, depth: int = DEPTH,
             agents=AGENTS, changed: int = CHANGED, commit: str = UNKNOWN,
             dirty: str = UNKNOWN, image: str = UNKNOWN, evidence: int = EVIDENCE) -> dict:
    """Run steady and A -> B -> A -> N streams; return rows, summary and thresholds."""
    if split not in SPLITS or split == "test": raise ValueError("split must be train or val; test refused")
    seeds, noises, agents, chunks = tuple(seeds), tuple(noises), tuple(agents), tuple(chunks)
    if worlds < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("worlds must be positive and seeds integers")
    if not noises or any(not 0.0 <= noise <= 1.0 for noise in noises):
        raise ValueError("noises must be probabilities in [0, 1]")
    if pairs < 1 or visits < 1 or NEW_VISITS < 1 or tasks < 0 or depth < 1 or evidence < 1:
        raise ValueError("pairs, visits, evidence and depth must be positive")
    if not chunks or any(not 0 < chunk <= pairs * visits for chunk in chunks):
        raise ValueError("chunks must be positive and not above a phase length")
    if changed not in (2, 4): raise ValueError("changed must be 2 or 4")
    if not agents or any(name not in AGENTS for name in agents):
        raise ValueError(f"unknown agents; available: {', '.join(AGENTS)}")
    chunks, rows, curves = tuple(sorted(set(chunks))), [], {}
    for index in range(worlds):
        env_a, env_b = world(split, index), target_world(split, index, changed)
        base, fresh = practice(split, index, pairs), fresh_probes(split, index, pairs)
        held_a = target_tasks(split, index, 0, depth, tasks)
        held_b = target_tasks(split, index, changed, depth, tasks)
        streams = {(s, n): stream(split, index, n, s == "change", pairs, visits)
                   for s in ("steady", "change") for n in noises}
        for scenario in ("steady", "change"):
            for noise in noises:
                for seed in seeds:
                    for name in agents:
                        agent, learn_ns, step_ns = _model(name, seed, env_a), 0, 0
                        if name == "evidence": agent.need = evidence
                        row = {"scenario": scenario, "noise": noise, "world": index,
                               "seed": seed, "agent": name}
                        pred_a = fresh_before = fresh_after = None
                        tasks_b = tasks_a_b = tasks_a = tasks_n = None
                        for position, (phase, env, observations) in enumerate(streams[scenario, noise]):
                            if name == "ideal": agent.env = env
                            for count, (item, op, result) in enumerate(observations, 1):
                                started = time.process_time_ns()
                                agent.observe(item, op, result)
                                spent = time.process_time_ns() - started
                                learn_ns, step_ns = learn_ns + spent, max(step_ns, spent)
                                if scenario == "change" and position < 3 and count in chunks:
                                    for kind, target in (("a", env_a), ("cur", env)):
                                        curves.setdefault((noise, name, phase, count, kind),
                                                          []).append(prediction(agent, target, base))
                            if scenario == "steady": continue
                            if position == 1:
                                tasks_b = task_rate(agent, env_b, held_b, 2 * depth)
                                tasks_a_b = task_rate(agent, env_a, held_a, 2 * depth)
                            elif position == 2:
                                pred_a = prediction(agent, env_a, base)
                                fresh_before = prediction(agent, env_a, fresh)
                                tasks_a = task_rate(agent, env_a, held_a, 2 * depth)
                            elif position == 3:
                                fresh_after = prediction(agent, env_a, fresh)
                                tasks_n = task_rate(agent, env_a, held_a, 2 * depth)
                        state = memory(agent)
                        row.update({"contexts": contexts(agent), "switches": switches(agent),
                                    "prediction_a": pred_a, "fresh_before_n": fresh_before,
                                    "fresh_after_n": fresh_after, "tasks_b": tasks_b,
                                    "tasks_a_in_b": tasks_a_b, "tasks_a": tasks_a, "tasks_n": tasks_n,
                                    "learn_ms": learn_ns / 1e6, "step_us_max": step_ns / 1000.0,
                                    "pairs_held": state["pairs"], "extra_held": state["extra"],
                                    "log_held": state["log"], "pending_held": state["pending"]})
                        rows.append(row)

    def med(selected, key):
        return _median([r[key] for r in selected if r[key] is not None])

    summary = []
    for scenario in ("steady", "change"):
        for noise in noises:
            for name in agents:
                selected = [r for r in rows if r["scenario"] == scenario
                            and r["noise"] == noise and r["agent"] == name]
                seen, held = [r["switches"] for r in selected], [r["contexts"] for r in selected]
                row = {"scenario": scenario, "noise": noise, "agent": name,
                       "contexts_median": _median(held), "contexts_max": max(held, default=0),
                       "extra_contexts_median": _median([c - 1 for c in held]),
                       "extra_contexts_max": max((c - 1 for c in held), default=0),
                       "switches_median": _median(seen), "switches_max": max(seen, default=0),
                       "learn_ms_mean": sum(r["learn_ms"] for r in selected) / len(selected),
                       "learn_ms_max": max(r["learn_ms"] for r in selected),
                       "step_us_max": max(r["step_us_max"] for r in selected),
                       "pairs_held": med(selected, "pairs_held"), "extra_held": med(selected, "extra_held"),
                       "log_held": med(selected, "log_held")}
                for key in ("prediction_a", "fresh_before_n", "fresh_after_n", "tasks_b",
                            "tasks_a_in_b", "tasks_a", "tasks_n"):
                    row[key] = med(selected, key)
                summary.append(row)
    thresholds = []
    for noise in noises:
        for name in agents:
            a2 = {c: _median(curves.get((noise, name, "A2", c, "a"), [])) for c in chunks}
            b_cur = {c: _median(curves.get((noise, name, "B", c, "cur"), [])) for c in chunks}
            b_a = {c: _median(curves.get((noise, name, "B", c, "a"), [])) for c in chunks}
            reached = next((c for c in chunks if a2[c] is not None and a2[c] >= TARGET), None)
            thresholds.append({"noise": noise, "agent": name, "recover_a_experiences": reached,
                               "recover_a_total": 2 * pairs * visits + reached if reached is not None else None,
                               "a_at_end": a2[chunks[-1]], "current_b_end": b_cur[chunks[-1]],
                               "current_b_worst": min((v for v in b_cur.values() if v is not None), default=None),
                               "a_retained_in_b_end": b_a[chunks[-1]]})
    curve_rows = [{"noise": noise, "agent": name, "phase": phase, "chunk": chunk, "kind": kind,
                   "median": _median(values)}
                  for (noise, name, phase, chunk, kind), values in sorted(curves.items())]
    return {"split": split, "worlds": worlds, "seeds": list(seeds), "noises": list(noises),
            "pairs": pairs, "visits": visits, "new_visits": NEW_VISITS, "phase": pairs * visits,
            "chunks": list(chunks), "tasks": tasks, "depth": depth, "changed": changed,
            "agents": list(agents), "evidence": evidence, "target": TARGET,
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "summary": summary, "thresholds": thresholds, "curves": curve_rows, "rows": rows}


def main(argv=None):
    """Run the CLI and return an exit code; refusals never write the output file."""
    parser = argparse.ArgumentParser(prog="python -m lab.skill_evidence")
    parser.add_argument("--split", choices=SPLITS, default="val")
    for flag, kind, default in (
            ("worlds", int, 12), ("seeds", str, "0,1,2"), ("noises", str, "0,0.2,0.35"),
            ("pairs", int, PAIRS), ("visits", int, VISITS), ("chunks", str, "32,64,128,256,384,512"),
            ("tasks", int, TASKS), ("depth", int, DEPTH), ("changed", int, CHANGED),
            ("agents", str, ",".join(AGENTS)), ("evidence", int, EVIDENCE),
            ("commit", str, UNKNOWN), ("dirty", str, UNKNOWN), ("image", str, UNKNOWN)):
        parser.add_argument(f"--{flag}", type=kind, default=default)
    parser.add_argument("--out", required=True, help="output JSON report")
    args = parser.parse_args(argv)
    try:
        report = evaluate(args.split, args.worlds,
                          [int(p) for p in args.seeds.split(",") if p.strip()],
                          [float(p) for p in args.noises.split(",") if p.strip()],
                          args.pairs, args.visits, [int(p) for p in args.chunks.split(",") if p.strip()],
                          args.tasks, args.depth, [n.strip() for n in args.agents.split(",") if n.strip()],
                          args.changed, args.commit, args.dirty, args.image, args.evidence)
    except ValueError as error:
        print(f"lab.skill_evidence: {error}", file=sys.stderr); return 2
    output = Path(args.out); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
