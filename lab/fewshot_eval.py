"""Evaluation of observation-only agents on the few-shot stream task."""

from __future__ import annotations

import copy

from lab.fewshot import ACTIONS, choice_obs, consequence_obs, object_obs, recall_obs
from lab.mem_eval import _check

METRICS = ("acquisition", "retention", "choice", "unseen", "updated",
           "unchanged_before", "unchanged_after", "bound_history", "bound_optimal")

def _optimal(experiences):
    return {0: 0.25, 1: 0.5, 2: 0.75}.get(experiences, 1.0)

def evaluate(task, agent_factory, split, episodes, experiment=None, *, experiments_dir=None,
             probes=True):
    """Effectiveness on ``episodes`` streams; every question runs on a deep copy of the agent."""
    _check(split, episodes, experiment, experiments_dir)
    hits = dict.fromkeys(METRICS, 0)
    counts = dict.fromkeys(METRICS, 0)
    bound_sum = optimal_sum = 0.0
    bound_count = 0
    for index in range(episodes):
        stream = task.stream(split, index)
        agent = agent_factory(index)
        reset = getattr(agent, "reset", None)
        if reset is not None:
            reset()
        history = {}

        def record(metric, ok):
            hits[metric] += int(ok)
            counts[metric] += 1

        for event in stream.events:
            if event.kind == "distractor":
                agent.act(object_obs(event.code))
            elif event.kind == "experience":
                action = agent.act(object_obs(event.code))
                if task.mode == "reward":
                    reward = int(action == event.action)
                    history.setdefault(event.code, []).append((action, reward))
                    shown = action
                else:
                    reward, shown = 1, event.shown
                agent.act(consequence_obs(event.code, shown, reward))
            elif probes and event.kind == "recall":
                probe = copy.deepcopy(agent)
                record(event.metric, probe.act(recall_obs(event.code)) == event.expected)
            elif probes and event.kind == "choice":
                probe = copy.deepcopy(agent)
                for observation in choice_obs(event.code, event.second, event.action):
                    answer = probe.act(observation)
                record("choice", answer == event.expected)
        if probes and task.mode == "reward":
            for code in stream.codes:
                outcomes = history.get(code, [])
                rewarded = any(reward == 1 for _, reward in outcomes)
                tried = len({action for action, _ in outcomes})
                bound_sum += 1.0 if rewarded else 1.0 / max(1, ACTIONS - tried)
                optimal_sum += _optimal(stream.repetitions)
                bound_count += 1
    if not probes:
        return dict.fromkeys(METRICS, None)
    result = dict.fromkeys(METRICS, None)
    for metric in METRICS:
        if metric not in ("bound_history", "bound_optimal") and counts[metric]:
            result[metric] = hits[metric] / counts[metric]
    if task.mode == "reward" and bound_count:
        result["bound_history"] = bound_sum / bound_count
        result["bound_optimal"] = optimal_sum / bound_count
    return result
