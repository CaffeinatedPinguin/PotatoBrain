"""Per-stream play for the few-shot pilot: copied questions, online SGD and memory replays."""

from __future__ import annotations

import copy, random, time

import numpy as np
import torch
import torch.nn.functional as functional

from lab.fewshot import ACTIONS, CODE, consequence_obs, recall_obs
from lab.fewshot_eval import question_bound
from training import fs_data, fs_model

METRICS = ("acquisition", "retention", "choice", "unseen", "updated", "unchanged_before",
           "unchanged_after")
ONLINE, WITH_MEMORY = ("o", "hw", "h"), ("zm", "hw", "h", "m")


def _code(question):
    observation = np.asarray(question.observations, np.float32)
    return tuple(int(bit) for bit in observation.reshape(-1, observation.shape[-1])[0, :CODE])


def in_memory(memory, question, position):
    code = np.asarray(_code(question), np.float32)
    occupied = (memory.tick[0] >= 0) & (memory.tick[0] < position)
    return bool((occupied & (memory.codes[0] == code).all(-1)).any())


def replay_target(values, mode):
    """``(action, reward)`` pairs of one stored place; nothing else may become a target."""
    values = np.asarray(values, np.float32)
    if mode == "shown":
        return [(int(action), 1.0) for action in np.flatnonzero(values[:ACTIONS] > 0)]
    return [(action, 1.0 if values[action] > 0 else 0.0) for action in range(ACTIONS)
            if values[action] > 0 or values[ACTIONS + action] > 0]


def _record(question, answer, hits, counts, groups, inside=None):
    hits[question.metric] = hits.get(question.metric, 0) + int(answer == question.expected)
    counts[question.metric] = counts.get(question.metric, 0) + 1
    if inside is not None:
        group = groups["memory" if inside else "evicted"]
        group[0] += int(answer == question.expected)
        group[1] += 1


def _positions(layout):
    positions = {}
    for question in layout.questions:
        positions.setdefault(question.position, []).append(question)
    return positions


def _update(optimizer, net, memory, state, code, pairs, mode, tick):
    (logits, _), _ = net.step(np.asarray(recall_obs(code), np.float32)[None], state.detach(),
                              memory.view(tick) if memory is not None else None)
    if mode == "shown":
        loss = functional.cross_entropy(logits, torch.tensor([pairs[0][0]]))
    else:
        loss = torch.stack([functional.binary_cross_entropy_with_logits(
            logits[0, action], torch.tensor(float(reward))) for action, reward in pairs]).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def play(net, layout, mode, *, lr=None, replays=0, replay_rng=None, clock=None):
    """Play one stream on ``net``; returns metrics, counters, history, state and memory."""
    clock = time.process_time if clock is None else clock
    ticks = len(layout.observations)
    memory = fs_data.Memory(1, net.slots) if net.memory else None
    optimizer = torch.optim.SGD(net.parameters(), lr=lr) if lr is not None else None
    rng = replay_rng if replay_rng is not None else random.Random(0)
    state, hits, counts = torch.zeros(1, fs_model.HIDDEN), {}, {}
    groups, history, by_position = {"memory": [0, 0], "evicted": [0, 0]}, {}, _positions(layout)
    bound_sums = dict.fromkeys(METRICS, 0.0)
    bound_counts = dict.fromkeys(METRICS, 0)
    at = {event.object_tick: event for event in layout.experiences}
    snapshots = {}
    pending, replayed, updated, life, evaluation = None, 0, 0, 0.0, 0.0

    def ask(position):
        for question in by_position.get(position, ()):
            hidden = state.detach().clone()
            with torch.no_grad():
                for observation in np.asarray(question.observations, np.float32):
                    (action, choice), hidden = net.step(
                        observation[None], hidden,
                        memory.view(position) if memory is not None else None)
            answer = int((choice if question.kind == "choice" else action)[0].argmax())
            inside = (in_memory(memory, question, position)
                      if memory is not None and question.metric == "retention" else None)
            _record(question, answer, hits, counts, groups, inside)
            bound = question_bound(history, _code(question), question.metric, mode)
            bound_sums[question.metric] += bound
            bound_counts[question.metric] += 1

    for tick in range(ticks + 1):
        if by_position.get(tick):
            started = clock()
            ask(tick)
            evaluation += clock() - started
        if tick == ticks:
            break
        started = clock()
        before = state.detach().clone() if optimizer is not None else None
        with torch.no_grad():
            (action, _), state = net.step(
                layout.observations[tick][None], state,
                memory.view(tick) if memory is not None else None)
        event = at.get(tick)
        if event is not None:
            chosen = int(action[0].argmax()) if mode == "reward" else int(event.shown)
            reward = int(chosen == event.action) if mode == "reward" else 1
            if mode == "reward":
                layout.observations[event.consequence_tick] = np.asarray(
                    consequence_obs(event.code, chosen, reward), np.float32)
                history.setdefault(event.code, []).append((chosen, reward))
            pending = (event, before, chosen, reward)
        if layout.write[tick] and pending is not None:
            event, before, chosen, reward = pending
            if memory is not None:
                memory.write(np.array([True]), np.asarray(event.code)[None],
                             np.array([chosen]), np.array([float(reward)]), tick)
                snapshots[tick] = before
            if optimizer is not None:
                _update(optimizer, net, memory, before, event.code, [(chosen, reward)], mode,
                        tick)
                updated += 1
                for _ in range(replays if memory is not None else 0):
                    occupied = np.flatnonzero(memory.tick[0] >= 0)
                    if not occupied.size:
                        continue
                    slot = int(rng.choice(occupied.tolist()))
                    stored = int(memory.tick[0, slot])
                    pairs = replay_target(memory.values[0, slot], mode)
                    if pairs:
                        # Replay with the memory and state of that stored experience, so the
                        # state that just saw an experience cannot answer for the weights.
                        _update(optimizer, net, memory, snapshots[stored],
                                memory.codes[0, slot], pairs, mode, stored)
                        replayed += 1
                        updated += 1
            pending = None
        life += clock() - started
    return {"hits": hits, "counts": counts, "groups": groups, "history": history,
            "state": state, "memory": memory, "experiences": len(layout.experiences),
            "replays": replayed, "updates": updated, "ticks": ticks,
            "bound_sums": bound_sums, "bound_counts": bound_counts,
            "cpu_life": life, "cpu_eval": evaluation}


def play_store(agent, layout, mode, *, clock=None):
    """Play one stream with the hand-written slot memory (variant ``m``)."""
    clock = time.process_time if clock is None else clock
    ticks = len(layout.observations)
    hits, counts = {}, {}
    groups, history, by_position = {"memory": [0, 0], "evicted": [0, 0]}, {}, _positions(layout)
    bound_sums = dict.fromkeys(METRICS, 0.0)
    bound_counts = dict.fromkeys(METRICS, 0)
    at = {event.object_tick: event for event in layout.experiences}
    life = evaluation = 0.0

    def ask(position):
        for question in by_position.get(position, ()):
            probe, answer = copy.deepcopy(agent), 0
            for observation in np.asarray(question.observations, np.float32):
                answer = probe.act(tuple(int(round(float(value))) for value in observation))
            inside = (_code(question) in agent._order
                      if question.metric == "retention" else None)
            _record(question, int(answer), hits, counts, groups, inside)
            bound = question_bound(history, _code(question), question.metric, mode)
            bound_sums[question.metric] += bound
            bound_counts[question.metric] += 1

    for tick in range(ticks + 1):
        if by_position.get(tick):
            started = clock()
            ask(tick)
            evaluation += clock() - started
        if tick == ticks:
            break
        started = clock()
        action = agent.act(tuple(int(round(float(value)))
                                 for value in layout.observations[tick]))
        event = at.get(tick)
        if event is not None and mode == "reward":
            reward = int(action == event.action)
            layout.observations[event.consequence_tick] = np.asarray(
                consequence_obs(event.code, action, reward), np.float32)
            history.setdefault(event.code, []).append((action, reward))
        life += clock() - started
    return {"hits": hits, "counts": counts, "groups": groups, "history": history,
            "experiences": len(layout.experiences), "replays": 0, "updates": 0,
            "ticks": ticks, "bound_sums": bound_sums, "bound_counts": bound_counts,
            "cpu_life": life, "cpu_eval": evaluation}
