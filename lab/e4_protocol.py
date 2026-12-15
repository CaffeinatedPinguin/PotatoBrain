"""E4 adaptation protocol: unannounced changes and reversals with a predeclared threshold.

Each 2500-tick episode has hidden A -> B -> A blocks; the agent sees only ``(0,)`` and reward.
``TARGET = 0.8`` and ``WINDOW = 25`` are fixed before the run.  ``feedback=False`` never calls
``observe`` (isolated evaluation); ``continue_state`` keeps state across episodes and the
``from_scratch`` arm resets weights at every change.  Recovery is N/A for an event where the
agent's pre-event action already equals the new rule (no adaptation was required).
"""
from __future__ import annotations

import hashlib
import random
import struct
import sys
import time

from lab.agents import AdaptiveAgent, FrozenAgent
from lab.e4 import TICKS, E4
from lab.env import derive_seed
from lab.protocols import (UNKNOWN, Tally, ints, manifest, median, peak_rss_kib, require_split,
                           run_cli)

TARGET, WINDOW, SEGMENTS = 0.8, 25, (500, 1000, 1000)
OFFSETS, AGENTS = (0, 25, 50, 100, 200), ("learning", "frozen", "reference", "from_scratch")


class BanditAgent:
    """Online action-value learner on the constant observation; reward is its only signal."""

    def __init__(self, k=8, seed=0, lr=0.5):
        if k < 2 or not 0 < lr <= 1:
            raise ValueError("k must be at least 2 and lr in (0, 1]")
        self.k, self.lr, self.rng = k, lr, random.Random(seed)
        self.values, self.updates, self._last = [0.0] * k, 0, None

    def reset(self): self._last = None  # episode-local only; learned values continue

    def reset_weights(self): self.values, self._last = [0.0] * self.k, None

    def act(self, observation):
        best = max(self.values)
        self._last = self.rng.choice([a for a, v in enumerate(self.values) if v == best])
        return self._last

    def observe(self, reward, done):
        if self._last is None: return
        step = self.lr if reward else -self.lr
        self.values[self._last] = max(-1.0, min(1.0, self.values[self._last] + step))
        self.updates += 1
        if done: self._last = None

    def state(self):
        return {"values": [round(v, 6) for v in self.values], "updates": self.updates}


def make_agent(name, k=8, seed=0):
    if name in ("learning", "from_scratch"): return BanditAgent(k, seed)
    if name == "frozen": return FrozenAgent(k=k)
    if name == "reference": return AdaptiveAgent(k=k)
    raise ValueError(f"unknown agent {name!r}; available: {', '.join(AGENTS)}")


def _state(agent):
    if hasattr(agent, "state"): return agent.state()
    if isinstance(agent, FrozenAgent): return {"action": agent._action, "latched": agent._latched}
    return {"action": agent._action} if isinstance(agent, AdaptiveAgent) else {}


def scheduled_episode(split, index, segments=SEGMENTS, k=8):
    """Hidden A -> B -> A ... blocks of ``segments`` ticks; returns ``(episode, changes)``."""
    require_split(split)
    if not isinstance(k, int) or k < 2 or not segments or any(not isinstance(s, int) or s < 1 for s in segments):
        raise ValueError("k must be at least 2 and segments positive integers")
    if sum(segments) != TICKS: raise ValueError(f"segments must sum to {TICKS}")
    base = E4(0.0, k=k).episode(split, index)
    first = base.rules[0]
    second = (first + 1 + random.Random(derive_seed(base.seed, "e4-protocol")).randrange(k - 1)) % k
    rules, changes, cursor = [], [], 0
    for position, length in enumerate(segments):
        rule = first if position % 2 == 0 else second
        if position: changes.append((cursor, "reversal" if rule == first else "change"))
        rules.extend([rule] * length); cursor += length
    return E4(0.0, k=k).episode(split, index, rules=tuple(rules)), tuple(changes)


def recovery_ticks(rewards, change, end=None, threshold=TARGET, window=WINDOW):
    """Ticks after ``change`` until the trailing ``window`` reward rate reaches ``threshold``."""
    end = len(rewards) if end is None else end
    return next((stop - change for stop in range(change + window, end + 1)
                 if sum(rewards[stop - window:stop]) / window >= threshold), None)


ticks_to_threshold = recovery_ticks


def play(agent, episode, changes=(), *, feedback=True, reset_at_changes=False, actions=None):
    """Run one episode; ``feedback=False`` never calls ``observe`` (isolated evaluation)."""
    tally, rewards, trace = Tally(), [], hashlib.sha256()
    change_ticks, resets = {tick for tick, _ in changes}, 0
    for tick in range(episode.length):
        if reset_at_changes and tick in change_ticks:
            reset = getattr(agent, "reset_weights", None) or getattr(agent, "reset", None)
            if reset is not None: reset(); resets += 1
        started = time.process_time_ns()
        action = agent.act(episode.observation(tick))
        tally.act_ns += time.process_time_ns() - started
        tally.decisions += 1
        reward = episode.reward(tick, action); tally.lived += 1
        if feedback:
            started = time.process_time_ns()
            agent.observe(reward, tick == episode.length - 1)
            tally.learn_ns += time.process_time_ns() - started; tally.updates += 1
        rewards.append(reward); trace.update(struct.pack("<ii", action, reward))
        if actions is not None: actions.append(action)
    return rewards, tally, trace.hexdigest(), resets


def _rate(rewards, start, end):
    low, high = max(0, start), min(len(rewards), end)
    return sum(rewards[low:high]) / (high - low) if high > low else None


def evaluate(split="val", episodes=10, agents=AGENTS, seed=0, segments=SEGMENTS, k=8,
             feedback=True, continue_state=False, commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    """Measure adaptation/recovery curves, threshold ticks, state, CPU and failures on val."""
    require_split(split)
    if episodes < 1 or not isinstance(seed, int): raise ValueError("episodes must be positive and seed an integer")
    if not agents or any(name not in AGENTS for name in agents):
        raise ValueError(f"unknown agents; available: {', '.join(AGENTS)}")
    if sum(segments) != TICKS: raise ValueError(f"segments must sum to {TICKS}")
    rows, curves, recovery, not_applicable = [], {}, {}, {}
    shared = {name: make_agent(name, k, seed) for name in agents} if continue_state else {}
    for index in range(episodes):
        episode, changes = scheduled_episode(split, index, segments, k)
        bounds = [tick for tick, _ in changes] + [episode.length]
        for name in agents:
            agent = shared[name] if continue_state and name != "from_scratch" else make_agent(name, k, seed)
            actions = []
            rewards, tally, trace, resets = play(
                agent, episode, changes, feedback=feedback,
                reset_at_changes=name == "from_scratch", actions=actions)
            events = []
            for position, (tick, kind) in enumerate(changes):
                points = [{"offset": o, "rate": _rate(rewards, tick + o, tick + o + WINDOW)} for o in OFFSETS]
                if tick > 0 and actions[tick - 1] == episode.rules[tick]:
                    wait, status = None, "not_applicable"
                    not_applicable[(name, kind)] = not_applicable.get((name, kind), 0) + 1
                else:
                    wait = recovery_ticks(rewards, tick, bounds[position + 1])
                    status = "failed" if wait is None else "recovered"
                    recovery.setdefault((name, kind), []).append(wait)
                events.append({"tick": tick, "kind": kind, "status": status, "recovery_ticks": wait,
                               "rate_before": _rate(rewards, tick - WINDOW, tick), "curves": points})
                for point in points:
                    if point["rate"] is not None:
                        curves.setdefault((name, kind, point["offset"]), []).append(point["rate"])
            rows.append({"episode": index, "agent": name, "seed": seed,
                         "accuracy": sum(rewards) / len(rewards), "events": events,
                         "model_state": _state(agent), "resets": resets, "trace_sha256": trace,
                         "failures": [e for e in events if e["status"] == "failed"], **tally.row()})
    summary = []
    for name in agents:
        sel = [r for r in rows if r["agent"] == name]
        summary.append({
            "agent": name, "episodes": len(sel), "accuracy_median": median([r["accuracy"] for r in sel]),
            "recovery_median": {kind: median([x for x in recovery.get((name, kind), []) if x is not None])
                                for kind in ("change", "reversal")},
            "never_recovered": {kind: sum(x is None for x in recovery.get((name, kind), []))
                                for kind in ("change", "reversal")},
            "applicable": {kind: len(recovery.get((name, kind), [])) for kind in ("change", "reversal")},
            "not_applicable": {kind: not_applicable.get((name, kind), 0) for kind in ("change", "reversal")},
            "failure_rows": sum(bool(r["failures"]) for r in sel),
            "lived_median": median([r["lived"] for r in sel]),
            "updates_median": median([r["updates"] for r in sel]),
            "resets_median": median([r["resets"] for r in sel]),
            "cpu_us_per_act": median([r["cpu_us_per_act"] for r in sel]),
            "learn_cpu_us_median": median([r["learn_cpu_us"] for r in sel]),
            "final_state": sel[-1]["model_state"] if sel else None})
    curve_rows = [{"agent": name, "kind": kind, "offset": offset,
                   "rate_median": median(curves.get((name, kind, offset), []))}
                  for name in agents for kind in ("change", "reversal") for offset in OFFSETS]
    return {"protocol": "e4-adaptation", "split": split, "episodes": episodes, "seed": seed,
            "segments": list(segments), "k": k, "feedback": feedback, "continue_state": continue_state,
            "target": TARGET, "window": WINDOW, "offsets": list(OFFSETS), "agents": list(agents),
            "manifest": manifest(commit, dirty, image), "peak_rss_kib": peak_rss_kib(),
            "rows": rows, "summary": summary, "curves": curve_rows}


def main(argv=None):
    """CLI for the E4 adaptation protocol; refusals never write the output file."""
    defaults = {"--split": "val", "--episodes": 10, "--agents": ",".join(AGENTS), "--seed": 0,
                "--segments": "500,1000,1000", "--k": 8, "--feedback": "yes",
                "--continue-state": "no", "--commit": UNKNOWN, "--dirty": UNKNOWN, "--image": UNKNOWN}
    return run_cli("python -m lab.e4_protocol", defaults, lambda a: evaluate(
        a.split, a.episodes, [n.strip() for n in a.agents.split(",") if n.strip()], a.seed,
        tuple(ints(a.segments)), a.k, a.feedback == "yes", a.continue_state == "yes",
        a.commit, a.dirty, a.image), argv)


if __name__ == "__main__":
    raise SystemExit(main())
