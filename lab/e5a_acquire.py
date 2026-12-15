"""E5a3: uncertainty-driven information actions with persistent life memory.

The environment is free ``E5a(delivered=False)``.  ``AcquireAgent`` is not given a
probe schedule or a global probe mode: before the need it decides at each unseen
appearance whether to perform the information action (``MANIPULATE``), using a
context-conditioned Bernoulli policy indexed by its uncertainty about observed
appearances.  The policy logits, baseline and counters persist across episodes
(no reset of the whole state); only the episodic map and feature memory are
cleared.  ``reset_each=True`` is the reset control.  Existing E5a2 controls are
kept on identical worlds; ``FreePrivilegedAgent`` is a marked oracle ceiling.
"""
from __future__ import annotations
import argparse
import json
import math
import platform
import random
import sys
import time
from pathlib import Path
from lab import e5a, e5a_agents, e5a_learn, grid
from lab.env import SPLITS

MANIPULATE = e5a_agents.MANIPULATE
NEED_ACTIVE, NEED_PROPERTY = e5a_agents.NEED_ACTIVE, e5a_agents.NEED_PROPERTY
UNKNOWN = "unknown"


class AcquireAgent(e5a_learn.LearnedProbeAgent):
    """Contextual pre-need information policy carried across episodes.

    Built in: map/planner navigation, per-appearance property memory, binary
    property schema and the uncertainty bucket (number of seen appearances whose
    property is still unknown, capped).  Learned in life: one policy logit per
    uncertainty bucket, updated from the terminal task reward; no exploration
    reward, no delivered probing schedule and no episode/seed access.
    """
    learning = True
    buckets = 3  # eligible unprobed appearances 1, 2, >=3 -> buckets 0, 1, 2

    def __init__(self, seed=0, reset_each=False, lr=0.5):
        self._random = random.Random(seed)
        self._reset_each = reset_each
        self._lr = lr
        self.weights = [0.0] * self.buckets
        self.baseline = 0.0
        self.updates = 0
        self.train_ns = 0
        self.decision_count = 0
        self.bucket_decisions = [0] * self.buckets
        self.bucket_probes = [0] * self.buckets
        self._decisions = []
        self._declined = set()
        self._pending = None
        self._updated = False
        self._was_active = False
        self.reset()

    def reset(self):
        e5a_agents.FeaturePlannerAgent.reset(self)
        if self._reset_each:
            self.weights = [0.0] * self.buckets
            self.baseline = 0.0
            self.updates = 0
        self._decisions, self._declined = [], set()
        self._pending = None
        self._updated, self._was_active = False, False

    @staticmethod
    def _sigmoid(value):
        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))
        scaled = math.exp(value)
        return scaled / (1.0 + scaled)

    def _uncertainty_bucket(self):
        unknown = {a for a in self.objects.values()
                   if a not in self.features and a not in self._declined}
        return max(0, min(len(unknown), self.buckets) - 1)

    def _choose_probe(self):
        bucket = self._uncertainty_bucket()
        probability = self._sigmoid(self.weights[bucket])
        decision = int(self._random.random() < probability)
        self._decisions.append((bucket, decision, probability))
        self.decision_count += 1
        self.bucket_decisions[bucket] += 1
        self.bucket_probes[bucket] += decision
        return bucket, bool(decision)

    def _next_unknown(self):
        cells = [cell for cell, appearance in self.objects.items()
                 if appearance not in self.features and appearance not in self._declined
                 and appearance != self._pending]
        return self._nearest(cells) if cells else None

    def _pending_target(self, appearance):
        cells = [cell for cell, seen in self.objects.items() if seen == appearance]
        return self._nearest(cells) if cells else None

    def act(self, observation):
        self._sync(observation)
        self._record(observation)
        if self._pending is not None:
            if self._pending in self.features:
                self._pending = None
            elif observation[e5a_agents.LAST_ACTION] == MANIPULATE:
                self._declined.add(self._pending)
                self._pending = None
        active = bool(observation[NEED_ACTIVE])
        if active and not self._was_active:
            self._was_active, self._plan = True, []
        if not self._plan:
            if active:
                target = self._matching(observation[NEED_PROPERTY])
                self._plan = self._plan_to(target) if target is not None else []
            else:
                if self._pending is not None:
                    target = self._pending_target(self._pending)
                    self._plan = self._plan_to(target) if target is not None else []
                    if not self._plan:
                        self._declined.add(self._pending)
                        self._pending = None
                if self._pending is None:
                    target = self._next_unknown()
                    if target is not None:
                        appearance = self.objects[target]
                        _, probe = self._choose_probe()
                        if probe:
                            self._pending = appearance
                            self._plan = self._plan_to(target)
                            if not self._plan:
                                self._declined.add(appearance)
                                self._pending = None
                        else:
                            self._declined.add(appearance)
            if not self._plan:
                self._plan = self._explore() or []
        if self._plan:
            return self._plan.pop(0)
        return grid.TURN_LEFT

    def observe(self, reward, done):
        if not (self.learning and not self._reset_each and done and not self._updated):
            return
        started = time.process_time_ns()
        advantage = reward - self.baseline
        for bucket, decision, probability in self._decisions:
            weight = self.weights[bucket] + self._lr * advantage * (decision - probability)
            self.weights[bucket] = max(-4.0, min(4.0, weight))
        self.updates += len(self._decisions)
        self.baseline += 0.1 * (reward - self.baseline)
        self._updated = True
        self.train_ns += time.process_time_ns() - started

    def memory_size(self):
        return (e5a_agents.FeaturePlannerAgent.memory_size(self)
                + len(self.weights) + 2 + len(self._decisions) + len(self._declined)
                + len(self.bucket_decisions) + len(self.bucket_probes))


AGENT_FACTORIES = {
    "acquire": lambda seed: AcquireAgent(seed),
    "acquire_reset": lambda seed: AcquireAgent(seed, reset_each=True),
    "learner": lambda seed: e5a_learn.LearnedProbeAgent(seed),
    "learner_reset": lambda seed: e5a_learn.LearnedProbeAgent(seed, reset_each=True),
    "retry_planner": lambda seed: e5a_agents.RetryPlannerAgent(),
    "cheap_automaton": lambda seed: e5a_agents.CheaperFirstAutomaton(),
    "random": lambda seed: e5a_agents.RandomAgent(seed),
    "probe_reference": lambda seed: e5a_learn.ScriptedProbeAgent(),
    "privileged": lambda seed: e5a_learn.FreePrivilegedAgent(),
}
AGENT_NAMES = tuple(AGENT_FACTORIES)
PAIRS = (("acquire", "learner"), ("acquire", "acquire_reset"), ("acquire", "learner_reset"))
PAIR_KEYS = ("success", "out_of_view", "probes_before_need")


def _check_split(split):
    if split not in SPLITS or split == "test":
        raise ValueError("split must be train or val; test is refused")


def run(environment, agents, split, episodes, seeds, block=None, lives=1):
    _check_split(split)
    agents, seeds = tuple(agents), tuple(seeds)
    if episodes < 1 or lives < 1 or not seeds or any(not isinstance(s, int) for s in seeds):
        raise ValueError("episodes, lives and seeds must be positive")
    if any(name not in AGENT_FACTORIES for name in agents):
        raise ValueError(f"unknown agent; available: {', '.join(AGENT_NAMES)}")
    rows = []
    for name in agents:
        for seed in seeds:
            agent = AGENT_FACTORIES[name](seed)
            result = e5a_learn.evaluate_free(environment, agent, split, episodes, lives=lives)
            rows.append({
                "agent": name, "seed": seed, "success": result.success,
                "ticks": result.ticks, "out_of_view": result.out_of_view,
                "probes_before_need": result.probes_before_need,
                "probes_after_need": result.probes_after_need,
                "experiences": result.ticks, "replays": 0.0, "updates": result.updates,
                "cpu_us_per_tick": result.cpu_us_per_tick,
                "train_cpu_us": result.train_cpu_us, "memory_size": result.memory_size,
                "trace_sha256": result.trace_sha256,
                "weight": getattr(agent, "weight", None),
                "baseline": getattr(agent, "baseline", None),
                "weights": list(agent.weights) if isinstance(getattr(agent, "weights", None), list)
                           else None,
                "decisions": getattr(agent, "decision_count", 0),
                "bucket_decisions": list(agent.bucket_decisions)
                                    if isinstance(getattr(agent, "bucket_decisions", None), list)
                                    else None,
                "bucket_probes": list(agent.bucket_probes)
                                 if isinstance(getattr(agent, "bucket_probes", None), list)
                                 else None,
                "episodes": episodes, "lives": lives, "worlds": result.worlds,
                "curve": e5a_learn.learning_curve(result, episodes if block is None else block),
            })
    return rows


def medians(rows):
    out = e5a_learn.medians(rows)
    for entry in out:
        group = [row for row in rows if row["agent"] == entry["agent"]]
        for key in ("experiences", "replays"):
            values = sorted(float(row[key]) for row in group)
            mid = len(values) // 2
            entry[key] = values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2
    return out


def paired(rows):
    names = {row["agent"] for row in rows}
    out = {}
    for first, second in PAIRS:
        if first in names and second in names:
            out[f"{first}-{second}"] = {
                key: e5a_learn.paired_ci(rows, first, second, key) for key in PAIR_KEYS}
    return out


def evaluate(split, episodes=100, seeds=(0, 1, 2), agents=AGENT_NAMES, lives=1,
             family="maze", causal=False, commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    _check_split(split)
    if family not in e5a.FAMILIES:
        raise ValueError(f"unknown geometry family: {family!r}")
    agents, seeds = tuple(agents), tuple(seeds)
    if episodes < 1 or lives < 1 or not seeds or any(not isinstance(s, int) for s in seeds):
        raise ValueError("episodes, lives and seeds must be positive")
    environment = e5a.E5a(9, family=family, causal=causal, delivered=False)
    rows = run(environment, agents, split, episodes, seeds, block=20, lives=lives)
    return {
        "split": split, "episodes": episodes, "seeds": list(seeds), "lives": lives,
        "family": family, "causal": bool(causal), "agents": list(agents),
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "medians": medians(rows), "spread": e5a_learn.spread(rows),
        "curves": e5a_learn.curve_medians(rows), "paired": paired(rows), "rows": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.e5a_acquire", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--lives", type=int, default=1)
    parser.add_argument("--agents", default=",".join(AGENT_NAMES))
    parser.add_argument("--family", choices=e5a.FAMILIES, default="maze")
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    args = parser.parse_args(argv)
    try:
        report = evaluate(args.split, args.episodes,
                          [int(p) for p in args.seeds.split(",") if p.strip()],
                          [n.strip() for n in args.agents.split(",") if n.strip()],
                          args.lives, args.family, args.causal,
                          args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.e5a_acquire: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
