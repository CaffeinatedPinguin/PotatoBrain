"""W1: A -> B -> A with no reset and no change label.

The same (item, operation) pairs replay in each phase, so a changed rule contradicts the stored
result; agents see items and results only (``reset`` is the named control). Every chunk is checked
frozen on the current world and on A tasks; ``ContextAgent`` opens a context on an exact
contradiction or returns to one that stores the result; ``ideal`` is the true-rules ceiling.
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
from lab.skill import BITS, Item, World, world
from lab.skill_agent import PlanningAgent
from lab.skill_agents import HistoryAgent, IdealAgent, ModelAgent
from lab.skill_eval import _median, _run_tasks
from lab.skill_tasks import Task, practice
from lab.skill_transfer import target_tasks, target_world

CHANGED = (2, 4)
PHASES = ("A1", "B", "A2")
AGENTS = ("overwrite", "history", "context", "reset")
UNKNOWN, TARGET = "unknown", 0.8


def _model(seed: int, name: str):
    if name == "context":
        return ContextAgent(seed)
    if name == "history":
        return HistoryAgent(seed)
    return ModelAgent(seed)  # overwrite and reset share the one-model learner


def _exact(agent, item: Item, op: int):
    """Exact observed result of a pair, or None (model internals, used for detection)."""
    return getattr(agent, "_results", {}).get(op, {}).get(item)


def memory(agent) -> dict[str, int]:
    """Contexts, exact results, candidate rules and log entries held; diagnostics only."""
    models = agent.models if isinstance(agent, ContextAgent) else [agent]
    return {"contexts": len(models),
            "observations": sum(sum(len(v) for v in getattr(model, "_results", {}).values())
                                for model in models),
            "rules": sum(sum(len(v) for v in getattr(model, "_rules", {}).values())
                         for model in models),
            "log": len(agent.log) if isinstance(agent, ContextAgent) else 0}


class ContextAgent(PlanningAgent):
    """One model per context; a contradiction opens or restores a context and repairs the old one.

    Every observation is kept in ``log`` and ``histories[i]`` lists the log indices of context i.
    On a contradiction at pair p, an old context that stores the observed result is selected; the
    observations made since the current context was selected that the old context also explains are
    moved to it and the current model is rebuilt without them (so A results do not stay in B).
    Without such an old context a new one is opened. A generalization error is not a change.
    """

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self._seed = seed
        self.models = [ModelAgent(seed)]
        self.log: list[tuple[Item, int, Item]] = []
        self.histories: list[list[int]] = [[]]
        self.starts = [0]
        self.current = 0

    @property
    def contexts(self) -> int:
        return len(self.models)

    def predict(self, item: Item, op: int) -> Item | None:
        return self.models[self.current].predict(item, op)

    def prepare(self) -> None:
        for model in self.models:
            model.prepare()

    def observe(self, item: Item, op: int, result: Item) -> None:
        index = len(self.log)
        self.log.append((item, op, result))
        agent = self.models[self.current]
        stored = _exact(agent, item, op)
        if stored is not None and stored != result:
            self._switch(index)
            agent = self.models[self.current]
        agent.observe(item, op, result)
        self.histories[self.current].append(index)
        super().observe(item, op, result)

    def _switch(self, index: int) -> None:
        item, op, result = self.log[index]
        source = self.current
        target = next((i for i, model in enumerate(self.models)
                       if i != source and _exact(model, item, op) == result), None)
        if target is None:
            self.models.append(ModelAgent(self._seed + len(self.models)))
            self.histories.append([])
            self.starts.append(index)
            self.current = len(self.models) - 1
            return
        moved = [j for j in range(self.starts[source], index)
                 if _exact(self.models[target], self.log[j][0], self.log[j][1]) == self.log[j][2]]
        if moved:
            drop = set(moved)
            self.histories[source] = [j for j in self.histories[source] if j not in drop]
            self.models[source] = ModelAgent(self._seed + source)
            for j in self.histories[source]:
                self.models[source].observe(*self.log[j])
            self.histories[target].extend(moved)
            for j in moved:
                self.models[target].observe(*self.log[j])
        self.current = target
        self.starts[target] = index


def _check(agent, env: World, tasks: list[Task], env_a: World, tasks_a: list[Task],
           limit: int) -> tuple[int, int, int]:
    """Frozen check on one copy: current-world tasks and A tasks, no learning, no state change."""
    snapshot = copy.deepcopy(agent)
    prepare = getattr(snapshot, "prepare", None)
    if prepare is not None:
        prepare()
    started = time.process_time_ns()
    solved = _run_tasks(env, snapshot, tasks, limit, learn=False)[0]
    solved_a = (solved if tasks is tasks_a
                else _run_tasks(env_a, snapshot, tasks_a, limit, learn=False)[0])
    return solved, solved_a, time.process_time_ns() - started


def _streams(split: str, index: int, phase: int, count: int = len(PHASES)
             ) -> list[list[tuple[Item, int]]]:
    """The same pairs in a different order in each phase (seed depends on the phase)."""
    base = practice(split, index, phase)
    streams = []
    for position in range(count):
        stream = list(base)
        random.Random(derive_seed("skill-context-phase", split, index, position)).shuffle(stream)
        streams.append(stream)
    return streams


def evaluate(split: str, worlds: int, seeds=(0, 1, 2), changed=CHANGED, phase: int = 64,
             chunks=(8, 16, 32, 48, 64), tasks: int = 4, depth: int = 4, agents=AGENTS,
             commit: str = UNKNOWN, dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    """Run the stream; return per-seed medians, thresholds and memory of the final agents."""
    if split not in SPLITS or split == "test":
        raise ValueError("split must be train or val; the test split is refused")
    seeds, changed, agents = tuple(seeds), tuple(changed), tuple(agents)
    if worlds < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("worlds must be positive and seeds integers")
    if not changed or any(k not in CHANGED for k in changed):
        raise ValueError(f"changed must be a non-empty subset of {CHANGED}")
    if phase < 1 or tasks < 0 or depth < 1:
        raise ValueError("phase, tasks and depth must be non-negative integers")
    if not chunks or any(not 0 < chunk <= phase for chunk in chunks):
        raise ValueError("chunks must be positive and not above the phase length")
    if not agents or any(name not in AGENTS for name in agents):
        raise ValueError(f"unknown agents; available: {', '.join(AGENTS)}")
    chunks = tuple(sorted(set(chunks)))
    pairs = {index: _streams(split, index, phase) for index in range(worlds)}
    tasks_a = {index: target_tasks(split, index, 0, depth, tasks) for index in range(worlds)}
    tasks_b = {(index, k): target_tasks(split, index, k, depth, tasks)
               for index in range(worlds) for k in changed}
    buckets, finished, ceiling = {}, {}, []
    for index in range(worlds):
        env_a = world(split, index)
        for k in changed:
            env_b = target_world(split, index, k)
            held_a, held_b = tasks_a[index], tasks_b[index, k]
            for seed in seeds:
                for name in agents:
                    agent, learn_ns = _model(seed, name), 0
                    for position, phase_name in enumerate(PHASES):
                        env = env_b if phase_name == "B" else env_a
                        held = held_b if phase_name == "B" else held_a
                        if name == "reset" and position:
                            agent = _model(seed, name)  # control: reset signal at the phase
                        for count, (item, op) in enumerate(pairs[index][position], 1):
                            started = time.process_time_ns()
                            agent.observe(item, op, env.apply(item, op))
                            learn_ns += time.process_time_ns() - started
                            if count not in chunks:
                                continue
                            solved, solved_a, spent = _check(agent, env, held,
                                                             env_a, held_a, 2 * depth)
                            bucket = buckets.setdefault((k, name, phase_name, count, seed),
                                                        [0, 0, 0, 0, 0.0, 0.0, {}])
                            bucket[0] += solved
                            bucket[1] += len(held)
                            bucket[2] += solved_a
                            bucket[3] += len(held_a)
                            bucket[4] += learn_ns / 1000.0
                            bucket[5] += spent / 1000.0
                            context = getattr(agent, "current", 0)
                            bucket[6][context] = bucket[6].get(context, 0) + 1
                    finished.setdefault((k, name, seed), []).append(memory(agent))
                solved_b = _run_tasks(env_b, IdealAgent(env_b, seed), held_b,
                                      2 * depth, learn=False)[0]
                solved_a = _run_tasks(env_a, IdealAgent(env_a, seed), held_a,
                                      2 * depth, learn=False)[0]
                ceiling.append({"changed": k, "seed": seed,
                                "b": solved_b / len(held_b) if held_b else None,
                                "a": solved_a / len(held_a) if held_a else None,
                                "tasks_b": len(held_b), "tasks_a": len(held_a)})
    summary = [_summary_row(k, name, phase_name, chunk, phase,
                            [buckets.get((k, name, phase_name, chunk, seed)) for seed in seeds])
               for k in changed for name in agents
               for phase_name in PHASES for chunk in chunks]
    thresholds = []
    for k in changed:
        for name in agents:
            for phase_name in ("B", "A2"):
                by_chunk = {chunk: _median(
                    [buckets[(k, name, phase_name, chunk, seed)][0]
                     / buckets[(k, name, phase_name, chunk, seed)][1]
                     for seed in seeds if buckets[(k, name, phase_name, chunk, seed)][1]])
                    for chunk in chunks}
                reached = next((chunk for chunk in chunks
                                if by_chunk[chunk] is not None and by_chunk[chunk] >= TARGET),
                               None)
                offset = phase if phase_name == "B" else 2 * phase
                thresholds.append({
                    "changed": k, "agent": name, "phase": phase_name,
                    "experiences_in_phase": reached,
                    "experiences_total": offset + reached if reached is not None else None,
                    "rate_at_chunk": by_chunk.get(reached),
                    "rate_at_end": by_chunk[chunks[-1]]})
            retention = {chunk: _median(
                [buckets[(k, name, "B", chunk, seed)][2]
                 / buckets[(k, name, "B", chunk, seed)][3]
                 for seed in seeds if buckets[(k, name, "B", chunk, seed)][3]])
                for chunk in chunks}
            thresholds.append({"changed": k, "agent": name, "phase": "retention",
                               "worst": min((value for value in retention.values()
                                             if value is not None), default=None),
                               "at_end": retention[chunks[-1]]})
    memory_rows = []
    for k in changed:
        for name in agents:
            for seed in seeds:
                states = finished.get((k, name, seed), [])
                memory_rows.append({
                    "changed": k, "agent": name, "seed": seed,
                    "contexts": _median([state["contexts"] for state in states]),
                    "contexts_max": max((state["contexts"] for state in states), default=0),
                    "observations": _median([state["observations"] for state in states]),
                    "rules": _median([state["rules"] for state in states]),
                    "log": _median([state["log"] for state in states])})
    return {"split": split, "worlds": worlds, "seeds": list(seeds), "changed": list(changed),
            "phase": phase, "chunks": list(chunks), "tasks": tasks, "depth": depth,
            "agents": list(agents), "target": TARGET,
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "summary": summary, "thresholds": thresholds, "memory": memory_rows,
            "ceiling": ceiling, "no_change": no_change(split, worlds, seeds, phase)}


def _summary_row(k, name, phase_name, chunk, phase, per_seed) -> dict:
    usable = [value for value in per_seed if value is not None]
    rates = [value[0] / value[1] if value[1] else None for value in usable]
    rates_a = [value[2] / value[3] if value[3] else None for value in usable]
    offset = 0 if phase_name == "A1" else phase if phase_name == "B" else 2 * phase
    current = {}
    for value in usable:
        for context, count in value[6].items():
            current[context] = current.get(context, 0) + count
    return {"changed": k, "agent": name, "phase": phase_name, "chunk": chunk,
            "experiences": offset + chunk,
            "tasks": _median([value[1] for value in usable]),
            "tasks_a": _median([value[3] for value in usable]),
            "solved_by_seed": rates, "solved_a_by_seed": rates_a,
            "solved_median": _median([rate for rate in rates if rate is not None]),
            "solved_a_median": _median([rate for rate in rates_a if rate is not None]),
            "learn_cpu_us_median": _median([value[4] for value in usable]),
            "eval_cpu_us_median": _median([value[5] for value in usable]),
            "current": {str(context): count for context, count in current.items()}}


def no_change(split: str, worlds: int, seeds, phase: int) -> dict:
    """A -> A -> A: three shuffled copies of the same stream must not multiply contexts."""
    contexts = []
    for index in range(worlds):
        env, streams = world(split, index), _streams(split, index, phase)
        for seed in seeds:
            agent = ContextAgent(seed)
            for stream in streams:
                for item, op in stream:
                    agent.observe(item, op, env.apply(item, op))
            contexts.append(agent.contexts)
    return {"agents": ["context"], "worlds": worlds, "seeds": list(seeds),
            "contexts_median": _median(contexts), "max_contexts": max(contexts, default=0),
            "worlds_over_one": sum(count > 1 for count in contexts)}


def main(argv=None):
    """Run the CLI and return an exit code; refusals never write the output file."""
    parser = argparse.ArgumentParser(prog="python -m lab.skill_context")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=30)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--changed", default="2,4")
    parser.add_argument("--phase", type=int, default=64)
    parser.add_argument("--chunks", default="8,16,32,48,64")
    parser.add_argument("--tasks", type=int, default=4)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--agents", default=",".join(AGENTS))
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    args = parser.parse_args(argv)
    try:
        report = evaluate(args.split, args.worlds,
                          [int(part) for part in args.seeds.split(",") if part.strip()],
                          [int(part) for part in args.changed.split(",") if part.strip()],
                          args.phase, [int(part) for part in args.chunks.split(",") if part.strip()],
                          args.tasks, args.depth,
                          [name.strip() for name in args.agents.split(",") if name.strip()],
                          args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.skill_context: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
