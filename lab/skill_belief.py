"""Belief-currency pilot: confidence update and selective decay of stale beliefs.

One resident stream per ``(split, index, scenario)``: a learning phase (A) followed by a test phase
(``steady`` A -> A or ``change`` A -> B with two partially changed rules), both containing the same
practice pairs under observation noise. Agents see only ``(item, operation, result)``; the ceiling
uses the true rules for evaluation only. ``test`` is refused.

Variants: ``overwrite`` (ModelAgent, last result wins), ``context`` (W1 ContextAgent), ``evidence``
(W2 MajorityAgent evidence counts; the spec's lab/skill_evidence.py is absent in this tree),
``belief`` (per-pair confidence with contradiction penalty and age decay) and ``ceiling``.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

from lab.env import SPLITS, derive_seed
from lab.skill import Item, world
from lab.skill_agents import IdealAgent, ModelAgent
from lab.skill_context import ContextAgent, memory
from lab.skill_eval import _median
from lab.skill_noise import MajorityAgent, WindowAgent
from lab.skill_tasks import practice
from lab.skill_transfer import CHANGED as TRANSFER_CHANGED, target_world

CAPACITY, START, STALE_AGE = 4, 2, 64
PAIRS, A_EXPERIENCES, B_EXPERIENCES = 32, 128, 128
NOISE, CHANGED, SEEDS = 0.2, 2, (0,)
SCENARIOS = ("steady", "change")
AGENTS = ("overwrite", "context", "evidence", "window", "belief", "ceiling")
UNKNOWN = "unknown"


class BeliefAgent(ModelAgent):
    """Per-pair belief with confidence; contradicts decay it, age lowers confidence faster.

    A new pair starts at ``START`` confidence. A matching result raises it to ``CAPACITY`` and
    refreshes its support time. A different result subtracts 1, or 2 when the belief has not been
    supported for more than ``stale_age`` ticks; only when confidence reaches zero is the old belief
    decayed and replaced by the new result. Thus one noisy observation does not destroy a current
    belief, while repeated or stale contradictions decay it. No rule list or environment is read.
    """

    def __init__(self, seed: int = 0, capacity: int = CAPACITY, start: int = START,
                 stale_age: int = STALE_AGE) -> None:
        super().__init__(seed)
        self.capacity, self.start, self.stale_age = capacity, start, stale_age
        self.beliefs: dict[tuple[int, Item], list] = {}
        self.tick = self.decays = self.rejected = 0

    def observe(self, item: Item, op: int, result: Item) -> None:
        self.tick += 1
        key = (op, item)
        entry = self.beliefs.get(key)
        if entry is None:
            self.beliefs[key] = [result, self.start, self.tick]
            chosen = result
        else:
            value, confidence, last = entry
            if result == value:
                entry[1], entry[2] = min(self.capacity, confidence + 1), self.tick
                chosen = value
            else:
                penalty = 1 + int(self.tick - last > self.stale_age)
                confidence -= penalty
                if confidence <= 0:
                    self.decays += 1
                    self.beliefs[key] = [result, self.start, self.tick]
                    chosen = result
                else:
                    entry[1] = confidence
                    self.rejected += 1
                    chosen = value
        ModelAgent.observe(self, item, op, chosen)


def _stored(model, item: Item, op: int):
    return getattr(model, "_results", {}).get(op, {}).get(item)


class TrackedContext(ContextAgent):
    """W1 ContextAgent with switch and replay counters (learning behaviour unchanged)."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.switches = self.replays = 0

    def _switch(self, index: int) -> None:
        self.switches += 1
        source = self.current
        item, op, result = self.log[index]
        target = next((i for i, model in enumerate(self.models)
                       if i != source and _stored(model, item, op) == result), None)
        if target is not None:
            moved = any(_stored(self.models[target], self.log[j][0], self.log[j][1]) == self.log[j][2]
                        for j in range(self.starts[source], index))
            if moved:
                self.replays += len(self.histories[source])
        super()._switch(index)


def _new_agent(name: str, seed: int, env):
    if name == "overwrite":
        return ModelAgent(seed)
    if name == "context":
        return TrackedContext(seed)
    if name == "evidence":
        return MajorityAgent(seed)
    if name == "window":
        return WindowAgent(seed)
    if name == "belief":
        return BeliefAgent(seed)
    if name == "ceiling":
        return IdealAgent(env, seed)  # marked oracle, evaluation only
    raise ValueError(f"unknown agent {name!r}")


def stream(split: str, index: int, scenario: str, noise: float = NOISE,
           pairs: int = PAIRS, phase_a: int = A_EXPERIENCES, phase_b: int = B_EXPERIENCES,
           changed: int = CHANGED) -> tuple[list[list[tuple[Item, int, Item]]], object, object]:
    """Shared observations for every variant/seed: two phases, noise, partial rule change."""
    base = practice(split, index, pairs)
    env_a = world(split, index)
    env_b = target_world(split, index, changed) if scenario == "change" else env_a
    phases = []
    for position, (count, env) in enumerate(((phase_a, env_a), (phase_b, env_b))):
        order = [base[step % len(base)] for step in range(count)]
        random.Random(derive_seed("skill-belief-order", split, index, scenario, position)).shuffle(order)
        rng = random.Random(derive_seed("skill-belief-noise", split, index, scenario, noise, position))
        observations = []
        for item, op in order:
            result = item if rng.random() < noise else env.apply(item, op)
            observations.append((item, op, result))
        phases.append(observations)
    return phases, env_a, env_b


def _memory(agent) -> dict:
    if isinstance(agent, ContextAgent):
        stats = dict(memory(agent))
    elif hasattr(agent, "_results"):
        results = getattr(agent, "_results", {})
        stats = {"contexts": 1,
                 "observations": sum(len(values) for values in results.values()),
                 "rules": 0, "log": 0}
    else:
        stats = {"contexts": 0, "observations": 0, "rules": 0, "log": 0}
    if hasattr(agent, "beliefs"):
        stats["beliefs"] = len(agent.beliefs)
    return stats


def _accuracy(agent, env, pairs) -> float | None:
    return (sum(agent.predict(item, op) == env.apply(item, op) for item, op in pairs) / len(pairs)
            if pairs else None)


def evaluate(split: str, worlds: int = 30, seeds=SEEDS, scenarios=SCENARIOS, noise: float = NOISE,
             pairs: int = PAIRS, phase_a: int = A_EXPERIENCES, phase_b: int = B_EXPERIENCES,
             changed: int = CHANGED, agents=AGENTS, commit: str = UNKNOWN, dirty: str = UNKNOWN,
             image: str = UNKNOWN) -> dict:
    """Run both scenarios; return per-world-seed rows and per-variant medians."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, scenarios, agents = tuple(seeds), tuple(scenarios), tuple(agents)
    if (worlds < 1 or pairs < 1 or phase_a < 1 or phase_b < 1
            or not seeds or any(not isinstance(seed, int) for seed in seeds)):
        raise ValueError("worlds, pairs and phases must be positive; seeds must be integers")
    if not 0.0 <= noise <= 1.0:
        raise ValueError("noise must be a probability in [0, 1]")
    if changed not in TRANSFER_CHANGED:
        raise ValueError(f"changed must be one of {TRANSFER_CHANGED}")
    if not scenarios or any(name not in SCENARIOS for name in scenarios):
        raise ValueError(f"unknown scenario; available: {', '.join(SCENARIOS)}")
    if not agents or any(name not in AGENTS for name in agents):
        raise ValueError(f"unknown agent; available: {', '.join(AGENTS)}")
    rows = []
    for scenario in scenarios:
        for index in range(worlds):
            phases, env_a, env_b = stream(split, index, scenario, noise, pairs, phase_a,
                                          phase_b, changed)
            env_cur = env_b if scenario == "change" else env_a
            base = practice(split, index, pairs)
            affected = {pair for pair in base
                        if env_a.apply(*pair) != env_b.apply(*pair)}
            affected_truth = {pair: env_cur.apply(*pair) for pair in affected}
            unaffected = [pair for pair in base if pair not in affected]
            for seed in seeds:
                for name in agents:
                    agent = _new_agent(name, seed, env_cur)
                    cpu, updates = [], 0
                    false_decays, first_hit = 0, {}
                    for position, observations in enumerate(phases):
                        if position == 1:
                            for pair, truth in affected_truth.items():
                                if agent.predict(*pair) == truth:
                                    first_hit[pair] = 0
                        for step, (item, op, result) in enumerate(observations, 1):
                            before = agent.predict(item, op)
                            started = time.process_time_ns()
                            agent.observe(item, op, result)
                            cpu.append(time.process_time_ns() - started)
                            after = agent.predict(item, op)
                            updates += int(before != after)
                            if position == 1:
                                truth = env_cur.apply(item, op)
                                false_decays += int(before == truth and after != truth)
                                if len(first_hit) < len(affected):
                                    for pair, target in affected_truth.items():
                                        if pair not in first_hit and agent.predict(*pair) == target:
                                            first_hit[pair] = step
                    lags = [first_hit.get(pair, phase_b) for pair in affected]
                    rows.append({
                        "scenario": scenario, "world": index, "seed": seed, "agent": name,
                        "experiences": phase_a + phase_b, "updates": updates,
                        "replays": getattr(agent, "replays", 0),
                        "false_decays": false_decays,
                        "decays": getattr(agent, "decays", 0),
                        "rejected": getattr(agent, "rejected", 0),
                        "switches": getattr(agent, "switches", 0),
                        "window_resets": getattr(agent, "changes", 0),
                        "retention": _accuracy(agent, env_cur, unaffected),
                        "adoption": _accuracy(agent, env_cur, list(affected)),
                        "prediction": _accuracy(agent, env_cur, base),
                        "detection_lag": sum(lags) / len(lags) if lags else None,
                        "detected": sum(pair in first_hit for pair in affected),
                        "affected_pairs": len(affected), "unaffected_pairs": len(unaffected),
                        "cpu_us_mean": sum(cpu) / len(cpu) / 1000.0 if cpu else 0.0,
                        "cpu_us_max": max(cpu) / 1000.0 if cpu else 0.0,
                        "memory": _memory(agent)})
    summary = []
    for scenario in scenarios:
        for name in agents:
            selected = [row for row in rows
                        if row["scenario"] == scenario and row["agent"] == name]
            def med(key, selected=selected):
                values = [row[key] for row in selected if row.get(key) is not None]
                return _median(values)
            def mem(key, selected=selected):
                values = [row["memory"].get(key) for row in selected
                          if row["memory"].get(key) is not None]
                return _median(values)
            summary.append({
                "scenario": scenario, "agent": name, "runs": len(selected),
                "retention": med("retention"), "adoption": med("adoption"),
                "prediction": med("prediction"), "false_decays": med("false_decays"),
                "detection_lag": med("detection_lag"), "detected": med("detected"),
                "updates": med("updates"), "replays": med("replays"),
                "decays": med("decays"), "rejected": med("rejected"),
                "window_resets": med("window_resets"),
                "cpu_us_mean": med("cpu_us_mean"), "cpu_us_max": med("cpu_us_max"),
                "memory_contexts": mem("contexts"), "memory_observations": mem("observations"),
                "memory_log": mem("log"), "memory_beliefs": mem("beliefs")})
    return {"split": split, "worlds": worlds, "seeds": list(seeds),
            "scenarios": list(scenarios), "agents": list(agents), "noise": noise,
            "pairs": pairs, "phase_a": phase_a, "phase_b": phase_b, "changed": changed,
            "capacity": CAPACITY, "start": START, "stale_age": STALE_AGE,
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "rows": rows, "summary": summary}


def main(argv=None):
    """Run the CLI and return an exit code; refusals never write the output file."""
    parser = argparse.ArgumentParser(prog="python -m lab.skill_belief")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=30)
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--noise", type=float, default=NOISE)
    parser.add_argument("--pairs", type=int, default=PAIRS)
    parser.add_argument("--phase-a", type=int, default=A_EXPERIENCES)
    parser.add_argument("--phase-b", type=int, default=B_EXPERIENCES)
    parser.add_argument("--changed", type=int, default=CHANGED)
    parser.add_argument("--agents", default=",".join(AGENTS))
    for flag in ("--commit", "--dirty", "--image"):
        parser.add_argument(flag, default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    args = parser.parse_args(argv)
    try:
        report = evaluate(
            args.split, args.worlds,
            [int(part) for part in args.seeds.split(",") if part.strip()],
            [part.strip() for part in args.scenarios.split(",") if part.strip()],
            args.noise, args.pairs, args.phase_a, args.phase_b, args.changed,
            [part.strip() for part in args.agents.split(",") if part.strip()],
            args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.skill_belief: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
