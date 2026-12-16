"""Latent-cause memory pilot on W1/W2/W3: recover old beliefs without full log replay.

A bounded-capacity Chinese Restaurant Process (CRP) latent-cause agent keeps compact per-cause
models (no observation log and no replay).  Each cause has a weight (assigned observations) and a
noisy-rule likelihood; a mismatching pair accumulates evidence and switches to an existing cause
or opens a new cause when the CRP prior times the likelihood odds exceeds ``DECISION_ODDS``
(after ``MIN_EVIDENCE`` contradictions).  Old causes survive, so A is recovered after A -> B -> A
by evidence for the old cause, not by replaying a history.  Controls: overwrite, W1 context, W12
evidence, W2 window, p20b belief and bounded-archive uniform replay (existing W3 selector), plus
a marked true-rule ceiling.  Only ``val`` is allowed; ``test`` is refused.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import platform
import random
import sys
import time
from pathlib import Path

from lab.env import SPLITS, derive_seed
from lab.skill import Item, world
from lab.skill_agents import IdealAgent, ModelAgent
from lab.skill_belief import BeliefAgent, TrackedContext, unseen_pairs
from lab.skill_consolidation import Archive, select
from lab.skill_context import _exact
from lab.skill_evidence import EvidenceAgent
from lab.skill_eval import _median
from lab.skill_noise import WindowAgent
from lab.skill_tasks import practice
from lab.skill_transfer import CHANGED as TRANSFER_CHANGED, target_world

ALPHA, NOISE_PRIOR, DECISION_ODDS = 4.0, 0.1, 9.0
MIN_EVIDENCE, CAUSE_CAP = 2, 4
PAIRS, PHASE, NOISE, CHANGED = 32, 128, 0.2, 2
ARCHIVE_CAPACITY, REPLAY_BUDGET, REPLAY_EVERY = 160, 32, 64
SCENARIOS = ("steady", "return")
AGENTS = ("overwrite", "context", "evidence", "window", "belief", "latent",
          "replay_uniform", "ceiling")
SEEDS, UNKNOWN = (0, 1, 2), "unknown"


class Cause:
    """One latent cause: compact pair table via ModelAgent, CRP weight, id and version."""

    def __init__(self, seed: int, cid: int = 0) -> None:
        self.model = ModelAgent(seed)
        self.weight = 0
        self.last = 0
        self.cid = cid
        self.version = 0

    def observe(self, item: Item, op: int, result: Item) -> None:
        old = self.model._results.get(op, {}).get(item)
        self.model.observe(item, op, result)
        if old != result:
            self.version += 1


class LatentCauseAgent:
    """Bounded CRP mixture: switch or create a cause only after likelihood/CRP evidence.

    A match refreshes the active cause and clears the pair's mismatch evidence.  A mismatch adds
    one pending contradiction; existing causes that already predict the result (or a new cause
    under the CRP prior ``alpha / weight``) compete by
    ``log(prior ratio) + m * log(p_match / p_miss)``.  Only when ``m >= MIN_EVIDENCE`` and the
    best log-odds exceeds ``log(DECISION_ODDS)`` does the active cause change.  Otherwise the
    observation is rejected as observation noise.  No environment, phase or change label is read.
    """

    def __init__(self, seed: int = 0, alpha: float = ALPHA,
                 noise_prior: float = NOISE_PRIOR, odds: float = DECISION_ODDS,
                 min_evidence: int = MIN_EVIDENCE, capacity: int = CAUSE_CAP,
                 weight_cap: int | None = None) -> None:
        if alpha <= 0 or not 0.0 < noise_prior < 1.0 or odds <= 1.0:
            raise ValueError("alpha, noise_prior and odds must be positive probabilities")
        if not isinstance(min_evidence, int) or min_evidence < 1:
            raise ValueError("min_evidence must be a positive integer")
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("cause capacity must be a positive integer")
        if weight_cap is not None and (not isinstance(weight_cap, int) or weight_cap < 1):
            raise ValueError("weight_cap must be a positive integer or None")
        self._seed, self.alpha, self.noise_prior = seed, alpha, noise_prior
        self.odds, self.min_evidence, self.capacity = odds, min_evidence, capacity
        self.weight_cap = weight_cap
        self.causes: list[Cause] = []
        self.active, self.pending = 0, {}
        self.tick = self.creates = self.switches = self.evictions = self.rejected = 0
        self._next_id = 0

    def _touch(self, cause: Cause) -> None:
        cause.weight = (min(cause.weight + 1, self.weight_cap) if self.weight_cap
                        else cause.weight + 1)
        cause.last = self.tick

    def predict(self, item: Item, op: int) -> Item | None:
        if not self.causes:
            return None
        return self.causes[self.active].model.predict(item, op)

    def _append_cause(self) -> Cause:
        if len(self.causes) >= self.capacity:
            choices = [i for i in range(len(self.causes)) if i != self.active]
            drop = min(choices or [self.active],
                       key=lambda i: (self.causes[i].last, i))
            self.causes.pop(drop)
            self.evictions += 1
        cause = Cause(self._seed + 101 * self._next_id, self._next_id)
        self._next_id += 1
        self.causes.append(cause)
        self.active = len(self.causes) - 1
        return cause

    def observe(self, item: Item, op: int, result: Item) -> None:
        self.tick += 1
        key = (op, item)
        if not self.causes:
            cause = self._append_cause()
            cause.observe(item, op, result)
            cause.weight, cause.last = 1, self.tick
            return
        active = self.causes[self.active]
        stored = _exact(active.model, item, op)
        if stored is None or stored == result:
            active.observe(item, op, result)
            self._touch(active)
            self.pending.pop(key, None)
            return
        m = self.pending.get(key, 0) + 1
        self.pending[key] = m
        ratio = math.log((1.0 - self.noise_prior) / self.noise_prior)
        best_log, choice = -math.inf, None
        for index, cause in enumerate(self.causes):
            if index == self.active or _exact(cause.model, item, op) != result:
                continue
            score = math.log(cause.weight / max(1, active.weight)) + m * ratio
            if score > best_log:
                best_log, choice = score, index
        new_score = math.log(self.alpha / max(1, active.weight)) + m * ratio
        if new_score > best_log:
            best_log, choice = new_score, "new"
        if m >= self.min_evidence and best_log > math.log(self.odds):
            if choice == "new":
                target = self._append_cause()
                self.creates += 1
            else:
                self.active = choice
                target = self.causes[choice]
            self.switches += 1
            self.pending.clear()
            target.observe(item, op, result)
            self._touch(target)
        else:
            self._touch(active)
            self.rejected += 1


class TrackedEvidence(EvidenceAgent):
    """W12 EvidenceAgent with the W1 replay cost counted (learning behaviour unchanged)."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.replays = 0

    def _switch(self, index: int) -> None:
        source = self.current
        item, op, result = self.log[index]
        target = next((i for i, model in enumerate(self.models)
                       if i != source and _exact(model, item, op) == result), None)
        if target is not None:
            moved = any(_exact(self.models[target], self.log[j][0], self.log[j][1])
                        == self.log[j][2] for j in range(self.starts[source], index))
            if moved:
                self.replays += len(self.histories[source])
        super()._switch(index)


class ReplayUniformAgent(ModelAgent):
    """Bounded observed archive with existing W3 uniform replay every ``every`` experiences.

    All archived entries are lived observations (``origin='source'`` only marks them eligible
    for the existing ``select('uniform', ...)`` sampler); there is no phase or source label.
    """

    def __init__(self, seed: int = 0, capacity: int = ARCHIVE_CAPACITY,
                 budget: int = REPLAY_BUDGET, every: int = REPLAY_EVERY) -> None:
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("archive capacity must be a positive integer")
        if not isinstance(budget, int) or budget < 0 or not isinstance(every, int) or every < 1:
            raise ValueError("budget must be non-negative and every positive")
        super().__init__(seed)
        self.rng = random.Random(seed)
        self.archive = Archive(capacity)
        self.budget, self.every = budget, every
        self.lived = self.replays = self.replay_ns = 0

    def observe(self, item: Item, op: int, result: Item) -> None:
        self.lived += 1
        self.archive.add(item, op, result, "source", 0)
        ModelAgent.observe(self, item, op, result)
        if self.lived % self.every == 0 and self.budget:
            started = time.process_time_ns()
            chosen = select("uniform", self.archive, self, self.budget, self.rng)
            for entry in chosen:
                ModelAgent.observe(self, entry.item, entry.op, entry.result)
                self.replays += 1
            self.replay_ns += time.process_time_ns() - started


def _new_agent(name: str, seed: int, env):
    if name == "overwrite":
        return ModelAgent(seed)
    if name == "context":
        return TrackedContext(seed)
    if name == "evidence":
        return TrackedEvidence(seed)
    if name == "window":
        return WindowAgent(seed)
    if name == "belief":
        return BeliefAgent(seed)
    if name == "latent":
        return LatentCauseAgent(seed)
    if name == "replay_uniform":
        return ReplayUniformAgent(seed)
    if name == "ceiling":
        return IdealAgent(env, seed)  # marked oracle, evaluation only
    raise ValueError(f"unknown agent {name!r}")


def stream(split: str, index: int, scenario: str, noise: float = NOISE,
           pairs: int = PAIRS, phase: int = PHASE, changed: int = CHANGED):
    """Shared observations for every variant: A -> A -> A steady or A -> B -> A return."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario; available: {', '.join(SCENARIOS)}")
    base, env_a = practice(split, index, pairs), world(split, index)
    env_b = target_world(split, index, changed) if scenario == "return" else env_a
    tags = ("A", "A", "A") if scenario == "steady" else ("A", "B", "A")
    phases = []
    for position, tag in enumerate(tags):
        env = env_b if tag == "B" else env_a
        order = [base[step % len(base)] for step in range(phase)]
        random.Random(derive_seed("skill-latent-order", split, index, scenario,
                                  position)).shuffle(order)
        rng = random.Random(derive_seed("skill-latent-noise", split, index, scenario,
                                        noise, position))
        phases.append([(item, op, item if rng.random() < noise else env.apply(item, op))
                       for item, op in order])
    return phases, env_a, env_b


def _memory(agent) -> dict:
    if hasattr(agent, "causes"):
        models = [cause.model for cause in agent.causes]
        contexts, log = len(agent.causes), 0
    elif hasattr(agent, "models"):
        models, contexts, log = agent.models, len(agent.models), len(agent.log)
    else:
        models, contexts, log = [agent], 1, 0
    extra = len(getattr(agent, "_pending", getattr(agent, "pending",
                                          getattr(agent, "beliefs", {}))))
    stats = {"contexts": contexts, "causes": contexts,
             "pairs": sum(sum(len(v) for v in getattr(model, "_results", {}).values())
                          for model in models),
             "log": log, "extra": extra, "state_bytes": len(pickle.dumps(agent)),
             "archive_capacity": 0, "archive_stored": 0, "archive_dropped": 0,
             "archive_bytes": 0}
    if hasattr(agent, "archive"):
        stats.update({"archive_capacity": agent.archive.capacity,
                      "archive_stored": len(agent.archive.entries),
                      "archive_dropped": agent.archive.dropped,
                      "archive_bytes": agent.archive.bytes()})
    if hasattr(agent, "beliefs"):
        stats["beliefs"] = len(agent.beliefs)
    return stats


def _accuracy(agent, env, pairs) -> float | None:
    return (sum(agent.predict(item, op) == env.apply(item, op) for item, op in pairs) / len(pairs)
            if pairs else None)


def _hits(agent, truth, found, step) -> None:
    for pair, target in truth.items():
        if pair not in found and agent.predict(*pair) == target:
            found[pair] = step


def _lag(found, affected, default) -> float | None:
    if not affected:
        return None
    return sum(found.get(pair, default) for pair in affected) / len(affected)


def evaluate(split: str, worlds: int = 30, seeds=SEEDS, scenarios=SCENARIOS,
             noise: float = NOISE, pairs: int = PAIRS, phase: int = PHASE,
             changed: int = CHANGED, agents=AGENTS, commit: str = UNKNOWN,
             dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    """Run the latent-cause pilot on val and return per-world-seed rows and medians."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds, scenarios, agents = tuple(seeds), tuple(scenarios), tuple(agents)
    if (worlds < 1 or pairs < 1 or phase < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)):
        raise ValueError("worlds, pairs and phase must be positive; seeds must be integers")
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
        tags = ("A", "A", "A") if scenario == "steady" else ("A", "B", "A")
        for index in range(worlds):
            base = practice(split, index, pairs)
            phases, env_a, env_b = stream(split, index, scenario, noise, pairs, phase, changed)
            probe_pairs = unseen_pairs(split, index, base, pairs)
            affected = {pair for pair in base if env_a.apply(*pair) != env_b.apply(*pair)}
            unaffected = [pair for pair in base if pair not in affected]
            truth_b = {pair: env_b.apply(*pair) for pair in affected}
            truth_a = {pair: env_a.apply(*pair) for pair in affected}
            is_return = scenario == "return"
            for seed in seeds:
                for name in agents:
                    agent_seed = (derive_seed("skill-latent-agent", split, index, scenario, seed)
                                  if name == "replay_uniform" else seed)
                    agent = _new_agent(name, agent_seed, env_a)
                    cpu, updates, false_changes = [], 0, 0
                    b_hit, return_hit = {}, {}
                    b_retention = b_adoption = None
                    for position, observations in enumerate(phases):
                        tag = tags[position]
                        env_phase = env_b if tag == "B" else env_a
                        if isinstance(agent, IdealAgent):
                            agent.env = env_phase  # marked oracle only
                        if is_return and tag == "B":
                            _hits(agent, truth_b, b_hit, 0)
                        if is_return and position == 2:
                            _hits(agent, truth_a, return_hit, 0)
                        for step, (item, op, result) in enumerate(observations, 1):
                            before = agent.predict(item, op)
                            started = time.process_time_ns()
                            agent.observe(item, op, result)
                            cpu.append(time.process_time_ns() - started)
                            after = agent.predict(item, op)
                            updates += int(before != after)
                            truth = env_phase.apply(item, op)
                            false_changes += int(before == truth and after != truth)
                            if is_return and tag == "B":
                                _hits(agent, truth_b, b_hit, step)
                            if is_return and position == 2:
                                _hits(agent, truth_a, return_hit, step)
                        if is_return and position == 1:
                            b_retention = _accuracy(agent, env_b, unaffected)
                            b_adoption = _accuracy(agent, env_b, list(affected))
                    rows.append({
                        "scenario": scenario, "world": index, "seed": seed, "agent": name,
                        "experiences": sum(len(obs) for obs in phases),
                        "replays": int(getattr(agent, "replays", 0)),
                        "updates": updates, "false_changes": false_changes,
                        "detection_lag": _lag(b_hit, affected, phase) if is_return else None,
                        "detected": (sum(pair in b_hit for pair in affected)
                                     if is_return else None),
                        "recovery_lag": (_lag(return_hit, affected, phase)
                                         if is_return else None),
                        "recovered": (sum(pair in return_hit for pair in affected)
                                      if is_return else None),
                        "b_retention": b_retention, "b_adoption": b_adoption,
                        "retention": _accuracy(agent, env_a, unaffected),
                        "recovery_rate": _accuracy(agent, env_a, list(affected)),
                        "prediction": _accuracy(agent, env_a, base),
                        "unseen": _accuracy(agent, env_a, probe_pairs),
                        "affected_pairs": len(affected), "unaffected_pairs": len(unaffected),
                        "switches": getattr(agent, "switches", 0),
                        "window_resets": getattr(agent, "changes", 0),
                        "decays": getattr(agent, "decays", 0),
                        "rejected": getattr(agent, "rejected", 0),
                        "creates": getattr(agent, "creates", 0),
                        "evictions": getattr(agent, "evictions", 0),
                        "cpu_us_mean": sum(cpu) / len(cpu) / 1000.0 if cpu else 0.0,
                        "cpu_us_max": max(cpu) / 1000.0 if cpu else 0.0,
                        "cpu_us_total": sum(cpu) / 1000.0,
                        "replay_cpu_us": getattr(agent, "replay_ns", 0) / 1000.0,
                        "memory": _memory(agent),
                        "ceiling": name == "ceiling"})
    def med(rows, key):
        return _median([row[key] for row in rows if row.get(key) is not None])
    def mem_med(rows, key):
        return _median([row["memory"].get(key) for row in rows
                        if row["memory"].get(key) is not None])
    summary = []
    for scenario in scenarios:
        for name in agents:
            selected = [row for row in rows
                        if row["scenario"] == scenario and row["agent"] == name]
            row = {"scenario": scenario, "agent": name, "runs": len(selected),
                   "ceiling": name == "ceiling"}
            for key in ("experiences", "replays", "updates", "false_changes",
                        "detection_lag", "detected", "recovery_lag", "recovered",
                        "b_retention", "b_adoption", "retention", "recovery_rate",
                        "prediction", "unseen", "affected_pairs", "unaffected_pairs",
                        "switches", "window_resets", "decays",
                        "rejected", "creates", "evictions", "cpu_us_mean", "cpu_us_max",
                        "cpu_us_total", "replay_cpu_us"):
                row[key] = med(selected, key)
            for key in ("contexts", "causes", "pairs", "log", "extra", "beliefs",
                        "state_bytes", "archive_capacity", "archive_stored",
                        "archive_dropped", "archive_bytes"):
                row["memory_" + key] = mem_med(selected, key)
            row["per_seed"] = {}
            for seed in seeds:
                sub = [item for item in selected if item["seed"] == seed]
                row["per_seed"][str(seed)] = {
                    "runs": len(sub),
                    **{key: med(sub, key) for key in (
                        "replays", "updates", "false_changes", "detection_lag",
                        "recovery_lag", "retention", "recovery_rate", "b_adoption",
                        "unseen", "cpu_us_mean", "replay_cpu_us")},
                    "state_bytes": mem_med(sub, "state_bytes")}
            summary.append(row)
    return {"split": split, "worlds": worlds, "seeds": list(seeds),
            "scenarios": list(scenarios), "agents": list(agents), "noise": noise,
            "pairs": pairs, "phase": phase, "changed": changed,
            "alpha": ALPHA, "noise_prior": NOISE_PRIOR, "decision_odds": DECISION_ODDS,
            "min_evidence": MIN_EVIDENCE, "cause_cap": CAUSE_CAP,
            "archive_capacity": ARCHIVE_CAPACITY, "replay_budget": REPLAY_BUDGET,
            "replay_every": REPLAY_EVERY,
            "manifest": {"commit": commit, "dirty": dirty, "image": image,
                         "python": platform.python_version()},
            "rows": rows, "summary": summary}


def main(argv=None):
    """Run the CLI and return an exit code; refusals never write the output file."""
    parser = argparse.ArgumentParser(prog="python -m lab.skill_latent")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=30)
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--noise", type=float, default=NOISE)
    parser.add_argument("--pairs", type=int, default=PAIRS)
    parser.add_argument("--phase", type=int, default=PHASE)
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
            args.noise, args.pairs, args.phase, args.changed,
            [part.strip() for part in args.agents.split(",") if part.strip()],
            args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.skill_latent: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
