"""W2: noisy observations and real rule change; which belief update rule should a resident use?

An operation fails (returns the item unchanged) with probability ``e``. A separate scenario swaps
``CHANGED`` rules at the phase boundary at the same noise. Every variant receives the same
pre-generated stream (same pairs, order and observations): ``last`` (last result wins, ModelAgent),
``majority`` (counters per pair, ties go to the newest result), ``window`` (majority plus a change
window: three equal new results reset that pair), ``context`` (W1 ContextAgent unchanged, wrapped
only to count switches) and ``ideal`` (true rules, ceiling). Probes and frozen tasks use the true
rules to measure knowledge.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
from collections import Counter, deque
from pathlib import Path

from lab.env import SPLITS, derive_seed
from lab.skill import Item, World, world
from lab.skill_agents import IdealAgent, ModelAgent
from lab.skill_context import ContextAgent
from lab.skill_eval import _median, _run_tasks
from lab.skill_tasks import practice
from lab.skill_transfer import target_tasks, target_world

NOISES = (0.0, 0.25, 0.4)
AGENTS = ("last", "majority", "window", "context", "ideal")
WINDOW, CHANGED = 3, 4
PHASE, PAIRS = 256, 64
CHUNKS = (16, 32, 64, 96, 128, 160, 192, 224, 256)
TARGET, UNKNOWN = 0.8, "unknown"

class MajorityAgent(ModelAgent):
    """Count every observed result per (item, operation); the majority wins, ties go newest."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.counts: dict[tuple[int, Item], Counter] = {}
        self.newest: dict[tuple[int, Item], Item] = {}
        self.chosen: dict[tuple[int, Item], Item] = {}
        self.changes = 0

    def _pick(self, key, result: Item) -> Item:
        counts = self.counts.setdefault(key, Counter())
        counts[result] += 1
        self.newest[key] = result
        return max(counts, key=lambda value: (counts[value], value == result))

    def observe(self, item: Item, op: int, result: Item) -> None:
        key = (op, item)
        self.chosen[key] = self._pick(key, result)
        ModelAgent.observe(self, item, op, self.chosen[key])

class WindowAgent(MajorityAgent):
    """Majority counters with the simplest change window: three equal new results reset the pair."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.window: dict[tuple[int, Item], deque] = {}

    def observe(self, item: Item, op: int, result: Item) -> None:
        key = (op, item)
        seen = self.window.setdefault(key, deque(maxlen=WINDOW))
        seen.append(result)
        previous = self.chosen.get(key)
        if len(seen) == WINDOW and len(set(seen)) == 1 and result != previous:
            self.changes += 1
            self.counts[key] = Counter({result: WINDOW})
            self.newest[key] = result
            self.chosen[key] = result
        else:
            self.chosen[key] = self._pick(key, result)
        ModelAgent.observe(self, item, op, self.chosen[key])

class SwitchContextAgent(ContextAgent):
    """W1 ContextAgent with a switch counter; learning behaviour is unchanged."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.switches = 0

    def _switch(self, index: int) -> None:
        self.switches += 1
        super()._switch(index)

def _model(name: str, seed: int, env: World):
    if name == "last":
        return ModelAgent(seed)
    if name == "majority":
        return MajorityAgent(seed)
    if name == "window":
        return WindowAgent(seed)
    if name == "context":
        return SwitchContextAgent(seed)
    if name == "ideal":
        return IdealAgent(env, seed)
    raise ValueError(f"unknown agent {name!r}")

def stream(split: str, index: int, noise: float, change: bool,
           phase: int = PHASE, pairs: int = PAIRS) -> list[tuple[Item, int, Item]]:
    """One shared observation stream: two shuffled phases of ``pairs`` repeated ``phase`` times."""
    base = practice(split, index, pairs)
    env_a = world(split, index)
    env_b = target_world(split, index, CHANGED) if change else env_a
    observations = []
    for position, env in enumerate((env_a, env_b)):
        rng = random.Random(derive_seed("skill-noise", split, index, noise, change, position))
        order = [base[k % pairs] for k in range(phase)]
        random.Random(derive_seed("skill-noise-order", split, index, position)).shuffle(order)
        for item, op in order:
            result = item if rng.random() < noise else env.apply(item, op)
            observations.append((item, op, result))
    return observations

def run_stream(agent, observations, checkpoints=(), on_checkpoint=None) -> None:
    """Feed one observation stream to ``agent`` and call ``on_checkpoint(count, agent)``."""
    for count, (item, op, result) in enumerate(observations, 1):
        agent.observe(item, op, result)
        if count in checkpoints and on_checkpoint is not None:
            on_checkpoint(count, agent)

def false_changes(agent) -> int:
    """False changes: context switches (context) or window resets (window); zero for the rest."""
    if isinstance(agent, ContextAgent):
        return getattr(agent, "switches", 0)
    return getattr(agent, "changes", 0)

def contexts(agent) -> int:
    return agent.contexts if isinstance(agent, ContextAgent) else 1

def _accuracy(agent, env: World, pairs) -> float:
    hits = sum(agent.predict(item, op) == env.apply(item, op) for item, op in pairs)
    return hits / len(pairs) if pairs else None

def evaluate(split: str, worlds: int, seeds=(0, 1, 2), noises=NOISES, phase: int = PHASE,
             pairs: int = PAIRS, chunks=CHUNKS, tasks: int = 4, depth: int = 4,
             agents=AGENTS, commit: str = UNKNOWN, dirty: str = UNKNOWN,
             image: str = UNKNOWN) -> dict:
    """Run both scenarios at every noise level and return per-run rows and medians."""
    if split not in SPLITS or split == "test":
        raise ValueError("split must be train or val; the test split is refused")
    seeds, noises, agents = tuple(seeds), tuple(noises), tuple(agents)
    if worlds < 1 or not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("worlds must be positive and seeds integers")
    if not noises or any(not 0.0 <= e <= 1.0 for e in noises):
        raise ValueError("noises must be probabilities in [0, 1]")
    if phase < 1 or pairs < 1 or tasks < 0 or depth < 1:
        raise ValueError("phase and pairs must be positive, tasks non-negative, depth positive")
    if not chunks or any(not 0 < chunk <= phase for chunk in chunks):
        raise ValueError("chunks must be positive and not above the phase length")
    if not agents or any(name not in AGENTS for name in agents):
        raise ValueError(f"unknown agents; available: {', '.join(AGENTS)}")
    chunks = tuple(sorted(set(chunks)))
    rows, curves = [], {}
    for index in range(worlds):
        env_a, env_b = world(split, index), target_world(split, index, CHANGED)
        probes = practice(split, index, pairs)
        for scenario in ("steady", "change"):
            change = scenario == "change"
            env_cur = env_b if change else env_a
            held = target_tasks(split, index, CHANGED if change else 0, depth, tasks)
            marks = {phase + chunk: chunk for chunk in chunks} if change else {}
            for noise in noises:
                observations = stream(split, index, noise, change, phase, pairs)
                for seed in seeds:
                    for name in agents:
                        agent = _model(name, seed, env_cur)
                        curve = {}

                        def check(count, current, curve=curve):
                            curve[marks[count]] = _accuracy(current, env_cur, probes)

                        run_stream(agent, observations, marks, check)
                        accuracy = _accuracy(agent, env_cur, probes)
                        solved = (_run_tasks(env_cur, agent, held, 2 * depth, learn=False)[0]
                                  if held else 0)
                        rows.append({
                            "world": index, "scenario": scenario, "noise": noise,
                            "seed": seed, "agent": name,
                            "prediction": accuracy,
                            "tasks": len(held),
                            "task_rate": solved / len(held) if held else None,
                            "false_changes": false_changes(agent),
                            "contexts": contexts(agent)})
                        for chunk, value in curve.items():
                            curves.setdefault((scenario, noise, name, chunk), []).append(value)
    summary, curve_rows = [], []
    for scenario in ("steady", "change"):
        for noise in noises:
            for name in agents:
                selected = [row for row in rows if row["scenario"] == scenario
                            and row["noise"] == noise and row["agent"] == name]
                changes = [row["false_changes"] for row in selected]
                held_contexts = [row["contexts"] for row in selected]
                adapt = None
                if scenario == "change":
                    medians = {chunk: _median(curves.get(("change", noise, name, chunk), []))
                               for chunk in chunks}
                    curve_rows.extend({"noise": noise, "agent": name, "chunk": chunk,
                                       "prediction_median": value}
                                      for chunk, value in medians.items())
                    adapt = next((chunk for chunk in chunks
                                  if medians[chunk] is not None
                                  and medians[chunk] >= TARGET), None)
                summary.append({
                    "scenario": scenario, "noise": noise, "agent": name,
                    "prediction_median": _median([row["prediction"] for row in selected]),
                    "task_median": _median([row["task_rate"] for row in selected
                                            if row["task_rate"] is not None]),
                    "false_changes_median": _median(changes),
                    "false_changes_max": max(changes, default=0),
                    "contexts_median": _median(held_contexts),
                    "contexts_max": max(held_contexts, default=0),
                    "adapt_experiences": adapt})
    return {"split": split, "worlds": worlds, "seeds": list(seeds), "noises": list(noises),
            "phase": phase, "pairs": pairs, "chunks": list(chunks), "tasks": tasks,
            "depth": depth, "agents": list(agents), "changed": CHANGED, "window": WINDOW,
            "target": TARGET,
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "summary": summary, "curves": curve_rows, "rows": rows}

def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.skill_noise")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=12)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--noises", default="0,0.25,0.4")
    parser.add_argument("--phase", type=int, default=PHASE)
    parser.add_argument("--pairs", type=int, default=PAIRS)
    parser.add_argument("--chunks", default="16,32,64,96,128,160,192,224,256")
    parser.add_argument("--tasks", type=int, default=4)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--agents", default=",".join(AGENTS))
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    args = parser.parse_args(argv)
    try:
        report = evaluate(
            args.split, args.worlds,
            [int(part) for part in args.seeds.split(",") if part.strip()],
            [float(part) for part in args.noises.split(",") if part.strip()],
            args.phase, args.pairs,
            [int(part) for part in args.chunks.split(",") if part.strip()],
            args.tasks, args.depth,
            [name.strip() for name in args.agents.split(",") if name.strip()],
            args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.skill_noise: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
