"""Evaluation of observation-only agents on the few-shot stream task."""

from __future__ import annotations

import copy

from lab.fewshot import ACTIONS, choice_obs, consequence_obs, object_obs, recall_obs
from lab.mem_eval import _check

METRICS = ("acquisition", "retention", "choice", "unseen", "updated",
           "unchanged_before", "unchanged_after", "bound_history", "bound_optimal")
REPORTED = tuple(metric for metric in METRICS
                 if metric not in ("bound_history", "bound_optimal"))

def _optimal(experiences):
    return {0: 0.25, 1: 0.5, 2: 0.75}.get(experiences, 1.0)

def best_bound(history, code):
    """Best hit rate possible from the outcomes of ``code`` known so far.

    The reward mode never changes an object's good action, so one reward is enough.
    The generator always rewards one of the actions, so a valid history cannot exhaust
    all of them. The exhausted case returns 0.0 as a defensive answer for histories
    from another caller; ``_normalized`` then yields None for such a bound.
    """
    outcomes = history.get(code, ())
    if any(reward == 1 for _, reward in outcomes):
        return 1.0
    tried = {action for action, _ in outcomes}
    if len(tried) >= ACTIONS:
        return 0.0
    return 1.0 / (ACTIONS - len(tried))

def question_bound(history, code, metric, mode):
    """Unseen is at chance. The shuffled bound is not computed: the random 0.25 ceiling is
    wrong for streams with update, so shuffled is treated as shown (a known limitation).
    """
    if metric == "unseen":
        return 1.0 / ACTIONS
    return best_bound(history, code) if mode == "reward" else 1.0

def _normalized(metric, value, bound):
    if value is None or bound is None or metric in ("unseen", "bound_history", "bound_optimal"):
        return None
    if metric == "choice":
        return (value - 0.5) / 0.5
    return None if bound - 0.25 < 0.2 else (value - 0.25) / (bound - 0.25)

def evaluate(task, agent_factory, split, episodes, experiment=None, *, experiments_dir=None,
             probes=True):
    """Effectiveness on ``episodes`` streams; every question runs on a deep copy of the agent."""
    _check(split, episodes, experiment, experiments_dir)
    hits = dict.fromkeys(METRICS, 0)
    counts = dict.fromkeys(METRICS, 0)
    bounds = dict.fromkeys(METRICS, 0.0)
    bound_counts = dict.fromkeys(METRICS, 0)
    bound_sum = optimal_sum = 0.0
    bound_count = 0
    for index in range(episodes):
        stream = task.stream(split, index)
        agent = agent_factory(index)
        reset = getattr(agent, "reset", None)
        if reset is not None:
            reset()
        history = {}

        def record(metric, ok, bound):
            hits[metric] += int(ok)
            counts[metric] += 1
            bounds[metric] += bound
            bound_counts[metric] += 1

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
                record(event.metric, probe.act(recall_obs(event.code)) == event.expected,
                       question_bound(history, event.code, event.metric, task.mode))
            elif probes and event.kind == "choice":
                probe = copy.deepcopy(agent)
                for observation in choice_obs(event.code, event.second, event.action):
                    answer = probe.act(observation)
                record("choice", answer == event.expected,
                       question_bound(history, event.code, "choice", task.mode))
        if probes and task.mode == "reward":
            for code in stream.codes:
                bound_sum += best_bound(history, code)
                optimal_sum += _optimal(stream.repetitions)
                bound_count += 1
    if not probes:
        return {**dict.fromkeys(METRICS), "bound": dict.fromkeys(REPORTED),
                "normalized": dict.fromkeys(REPORTED)}
    result = {metric: (hits[metric] / counts[metric] if counts[metric] else None)
              for metric in REPORTED}
    result["bound"] = {metric: (bounds[metric] / bound_counts[metric]
                                if bound_counts[metric] else None) for metric in REPORTED}
    result["normalized"] = {metric: _normalized(metric, result[metric], result["bound"][metric])
                            for metric in REPORTED}
    result["bound_history"] = result["bound_optimal"] = None
    if task.mode == "reward" and bound_count:
        result["bound_history"] = bound_sum / bound_count
        result["bound_optimal"] = optimal_sum / bound_count
    return result
