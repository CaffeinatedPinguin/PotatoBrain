"""Evaluation loop for E5a: identical delivered history, per-seed rows and cost columns."""
from __future__ import annotations
import hashlib
import struct
import time
from dataclasses import dataclass
from . import e5a_agents, grid
from .env import SPLITS
AGENT_FACTORIES = {
    "random": lambda seed: e5a_agents.RandomAgent(seed),
    "reactive": lambda seed: e5a_agents.ReactiveAgent(),
    "last_result": lambda seed: e5a_agents.LastResultAgent(),
    "decaying": lambda seed: e5a_agents.DecayingCounterAgent(),
    "feature": lambda seed: e5a_agents.FeatureMemoryAgent(),
    "cheap_automaton": lambda seed: e5a_agents.CheaperFirstAutomaton(),
    "feature_planner": lambda seed: e5a_agents.FeaturePlannerAgent(),
    "map_planner": lambda seed: e5a_agents.MapPlannerAgent(),
    "retry_planner": lambda seed: e5a_agents.RetryPlannerAgent(),
    "privileged": lambda seed: e5a_agents.PrivilegedPlannerAgent(),
}
AGENT_NAMES = tuple(AGENT_FACTORIES)
@dataclass(frozen=True)
class Result:
    success: float
    ticks: float
    out_of_view: float
    cpu_us_per_tick: float
    memory_size: float
    trace_sha256: str
def evaluate(environment, agent, split, episodes, allow_test=False):
    if split not in SPLITS or (split == "test" and not allow_test) or episodes < 1:
        raise ValueError("unsupported split or episode count")
    trace = hashlib.sha256(split.encode("ascii"))
    wins = information = ticks_total = cpu_ns = memory = 0
    for index in range(episodes):
        episode = environment.episode(split, index)
        session = episode.begin()
        if getattr(agent, "privileged", False):
            agent.set_episode(episode)
        agent.reset()
        trace.update(b"episode" + struct.pack("<Q", index))
        matching = {o.appearance for o in episode.objects if o.prop == episode.need_property}
        hidden, free_probes, reward, done, tick, peak = None, 0, 0, False, 0, 0
        observed, win_appearance = {}, None
        while not done:
            observation = session.observation()
            forced = session.forced
            active = bool(observation[e5a_agents.NEED_ACTIVE])
            front_code = observation[grid.VIEW_INDEX[(1, 0)]]
            front = front_code - e5a_agents.OBJECT_BASE if front_code >= e5a_agents.OBJECT_BASE else None
            if observation[e5a_agents.REACTION] and front is not None:
                observed[front] = observation[e5a_agents.REACTION] - 1
            if active and hidden is None:
                hidden = not any(code >= e5a_agents.OBJECT_BASE
                                 and code - e5a_agents.OBJECT_BASE in matching for code in observation[:17])
            started = time.process_time_ns()
            action = agent.act(observation)
            cpu_ns += time.process_time_ns() - started
            reward, done = session.step(action)
            executed = session.performed
            agent.observe(reward, done)
            tick += 1
            if hasattr(agent, "memory_size"):
                peak = max(peak, int(agent.memory_size()))
            if active and executed == e5a_agents.MANIPULATE and reward == 0:
                free_probes += 1
            if reward == 1:
                win_appearance = front
            trace.update(bytes(observation) + struct.pack("<ii", executed, reward))
        ticks_total, memory = ticks_total + tick, memory + peak
        if reward == 1:
            wins += 1
            information += int(bool(hidden) and free_probes == 0
                               and win_appearance is not None
                               and observed.get(win_appearance) == episode.need_property)
    return Result(wins / episodes, ticks_total / episodes, information / episodes,
                  cpu_ns / max(ticks_total, 1) / 1000.0, memory / episodes, trace.hexdigest())
def run(environment, agents, split, episodes, seeds):
    rows = []
    for name in agents:
        for seed in seeds:
            r = evaluate(environment, AGENT_FACTORIES[name](seed), split, episodes)
            rows.append({"agent": name, "seed": seed, "success": r.success, "ticks": r.ticks,
                         "out_of_view": r.out_of_view, "cpu_us_per_tick": r.cpu_us_per_tick,
                         "memory_size": r.memory_size, "trace_sha256": r.trace_sha256})
    return rows
def medians(rows):
    out = []
    for name in dict.fromkeys(row["agent"] for row in rows):
        group = [row for row in rows if row["agent"] == name]
        entry = {"agent": name, "seeds": len(group)}
        for key in ("success", "ticks", "out_of_view", "cpu_us_per_tick", "memory_size"):
            values = sorted(float(row[key]) for row in group)
            mid = len(values) // 2
            entry[key] = values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2
        out.append(entry)
    return out
