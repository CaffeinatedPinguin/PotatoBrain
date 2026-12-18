"""W7: probabilistic E4/LAB-008 adaptation, trained GRU modes and simple controls.

Only ``train``/``val`` are accepted; ``test`` is refused by the API and CLI. The environment reuses
``lab.e4_protocol.scheduled_episode`` (hidden A -> B -> A blocks) with a shared seeded chance stream
(p=0.8 reward on the matching action). A GRU is trained on ``train`` split episodes (pre-life,
reported separately); at life arms see only the constant observation, their own last action and the
scalar reward. The marked ``ceiling`` is evaluator-only and never an agent arm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import platform
import resource
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np

from lab.agents import AdaptiveAgent, FrozenAgent, RandomAgent
from lab.e4_protocol import recovery_ticks, scheduled_episode
from lab.env import derive_seed

K = 8
TICKS = 2500
SEGMENTS = (500, 1000, 1000)
P = 0.8
INPUTS = K + 2
HIDDEN = 32
WINDOW = 64
PLASTIC_EVERY = 4
PLASTIC_LR = 0.01
PROBE_EVERY = 50
PROBE_LEN = 100
TRAIN_EPISODES = 8
TRAIN_START = 2
TRAIN_WINDOW = 60
TRAIN_BATCH = 16
TRAIN_UPDATES = 60
TRAIN_LR = 0.01
MARGIN = 0.2
GRU_ARMS = ("gru_frozen", "gru_reset", "gru_plastic", "gru_plastic_reset_weights")
SIMPLE_ARMS = ("random", "frozen", "wsls", "counter", "window", "overwrite")
ARMS = GRU_ARMS + SIMPLE_ARMS + ("ceiling",)
SPLITS = ("train", "val")


def require_split(split: str) -> None:
    if split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")


@dataclass(frozen=True)
class W7Episode:
    split: str
    index: int
    k: int
    p: float
    rules: tuple[int, ...]
    chance: tuple[float, ...]
    changes: tuple[tuple[int, str], ...]
    seed: int

    @property
    def length(self) -> int:
        return len(self.rules)

    def reward(self, tick: int, action: int) -> int:
        return int(action == self.rules[tick] and self.chance[tick] < self.p)


def make_episode(split="val", index=0, k=K, segments=SEGMENTS, p=P):
    require_split(split)
    if not isinstance(k, int) or k < 2:
        raise ValueError("k must be an integer of at least 2")
    if not math.isfinite(p) or not 0.0 < p < 1.0:
        raise ValueError("p must be finite and in (0, 1)")
    base, changes = scheduled_episode(split, index, tuple(segments), k)
    rng = random_stream(base.seed)
    chance = tuple(rng.random() for _ in range(TICKS))
    return W7Episode(split, index, k, float(p), base.rules, chance, changes, base.seed)


def random_stream(seed: int):
    import random

    return random.Random(derive_seed(seed, "w7-chance"))


class CounterAgent:
    """Simple event-count table with UCB1 exploration over actions."""

    def __init__(self, k=K):
        self.k, self.wins, self.pulls, self.total, self.updates = k, [0.0] * k, [0] * k, 0, 0
        self._last = 0

    def act(self, observation):
        self.total += 1
        log_total = math.log(max(self.total, 1))
        best, best_score = 0, -1.0
        for action in range(self.k):
            if self.pulls[action] == 0:
                score = float("inf")
            else:
                score = self.wins[action] / self.pulls[action] + math.sqrt(
                    2.0 * log_total / self.pulls[action])
            if score > best_score:
                best, best_score = action, score
        self._last = best
        return best

    def observe(self, reward, done):
        self.pulls[self._last] += 1
        self.wins[self._last] += float(reward)
        self.updates += 1


class WindowAgent:
    """Sliding reward window per action with Beta(1,1) prior."""

    def __init__(self, k=K, window=WINDOW):
        self.k, self.window = k, window
        self.history = [deque(maxlen=window) for _ in range(k)]
        self.updates, self._last = 0, 0

    def act(self, observation):
        best, best_score = 0, -1.0
        for action in range(self.k):
            history = self.history[action]
            score = (sum(history) + 1.0) / (len(history) + 2.0)
            if score > best_score:
                best, best_score = action, score
        self._last = best
        return best

    def observe(self, reward, done):
        self.history[self._last].append(int(reward))
        self.updates += 1


class OverwriteAgent:
    """Last-result-wins overwrite per action; ties choose the lowest action."""

    def __init__(self, k=K):
        self.k, self.value, self.updates, self._last = k, [0.5] * k, 0, 0

    def act(self, observation):
        best, best_score = 0, -1.0
        for action, value in enumerate(self.value):
            if value > best_score:
                best, best_score = action, value
        self._last = best
        return best

    def observe(self, reward, done):
        self.value[self._last] = float(int(reward))
        self.updates += 1


class CeilingAgent:
    """Marked evaluator-only oracle that always names the current hidden rule."""

    def __init__(self, rules):
        self.rules, self._tick = rules, 0

    def act(self, observation):
        action = self.rules[self._tick]
        self._tick += 1
        return action

    def observe(self, reward, done):
        pass


def _state_bytes(agent) -> int:
    return len(pickle.dumps(getattr(agent, "__dict__", agent), protocol=4))


def _recovery(episode: W7Episode, actions, matches):
    bounds = [tick for tick, _ in episode.changes] + [episode.length]
    events = []
    for position, (tick, kind) in enumerate(episode.changes):
        if tick > 0 and actions[tick - 1] == episode.rules[tick]:
            events.append({"tick": tick, "kind": kind, "status": "not_applicable",
                           "recovery_ticks": None})
        else:
            wait = recovery_ticks(matches, tick, bounds[position + 1])
            events.append({"tick": tick, "kind": kind,
                           "status": "failed" if wait is None else "recovered",
                           "recovery_ticks": wait})
    return events


def run_control(name: str, episode: W7Episode, seed: int = 0):
    if name == "ceiling":
        agent = CeilingAgent(episode.rules)
    elif name == "random":
        agent = RandomAgent(seed=seed, k=episode.k)
    elif name == "wsls":
        agent = AdaptiveAgent(k=episode.k)
    elif name == "frozen":
        agent = FrozenAgent(k=episode.k)
    elif name == "counter":
        agent = CounterAgent(episode.k)
    elif name == "window":
        agent = WindowAgent(episode.k, WINDOW)
    elif name == "overwrite":
        agent = OverwriteAgent(episode.k)
    else:
        raise ValueError(f"unknown control {name!r}")
    actions, rewards, matches = [], [], []
    cpu_ns = 0
    for tick in range(episode.length):
        started = time.process_time_ns()
        action = agent.act((0,))
        reward = episode.reward(tick, action)
        agent.observe(reward, tick == episode.length - 1)
        cpu_ns += time.process_time_ns() - started
        actions.append(action)
        rewards.append(reward)
        matches.append(int(action == episode.rules[tick]))
    updates = getattr(agent, "updates", 0)
    if name not in ("random", "ceiling") and updates == 0:
        updates = episode.length
    return {"actions": actions, "rewards": rewards, "matches": matches, "cpu_us": cpu_ns / 1000.0,
            "updates": updates, "state_bytes": 0 if name == "ceiling" else _state_bytes(agent)}


def _weights_sha256(weights) -> str:
    digest = hashlib.sha256()
    for key in sorted(weights):
        array = np.asarray(weights[key])
        digest.update(f"{key}:{array.shape}:{array.dtype}:".encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _weight_l2(first, second) -> float:
    return float(math.sqrt(sum(float(np.sum((np.asarray(first[key], dtype=np.float64)
                                               - np.asarray(second[key], dtype=np.float64)) ** 2))
                               for key in first)))


def train_gru(model_seed: int, train_episodes=TRAIN_EPISODES, train_start=TRAIN_START,
              updates=TRAIN_UPDATES, batch=TRAIN_BATCH, window=TRAIN_WINDOW,
              hidden=HIDDEN, lr=TRAIN_LR, p=P, k=K, segments=SEGMENTS):
    import torch
    from training import init, model

    torch.set_num_threads(1)
    started_cpu, started_wall = time.process_time_ns(), time.perf_counter_ns()
    episodes = [make_episode("train", train_start + i, k=k, segments=segments, p=p)
                for i in range(train_episodes)]
    trajectories = []
    for episode in episodes:
        agent = AdaptiveAgent(k=k)
        xs = np.zeros((episode.length, INPUTS), dtype=np.float32)
        previous_action, previous_reward = -1, 0.0
        for tick in range(episode.length):
            if previous_action >= 0:
                xs[tick, previous_action] = 1.0
            xs[tick, k] = previous_reward
            xs[tick, k + 1] = 1.0
            action = agent.act((0,))
            reward = episode.reward(tick, action)
            agent.observe(reward, tick == episode.length - 1)
            previous_action, previous_reward = action, float(reward)
        trajectories.append((xs, np.asarray(episode.rules, dtype=np.int64)))
    init_weights = init.init_weights(model_seed, INPUTS, k, hidden)
    net = model.from_weights(init_weights)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng(model_seed + 7919)
    losses = []
    last_logits = last_target = None
    for _ in range(updates):
        xb = np.zeros((window, batch, INPUTS), dtype=np.float32)
        yb = np.zeros((window, batch), dtype=np.int64)
        for column in range(batch):
            xs, targets = trajectories[int(rng.integers(0, len(trajectories)))]
            start = int(rng.integers(0, xs.shape[0] - window + 1))
            xb[:, column, :] = xs[start:start + window]
            yb[:, column] = targets[start:start + window]
        logits, _ = net(torch.from_numpy(xb))
        target = torch.from_numpy(yb)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, k), target.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        last_logits, last_target = logits.detach(), target
    with torch.no_grad():
        accuracy = float((last_logits.argmax(dim=-1) == last_target).float().mean().item())
    weights = model.to_weights(net)
    return weights, {
        "model_seed": model_seed, "train_episodes": train_episodes,
        "train_indices": [train_start + i for i in range(train_episodes)],
        "lived_experiences": train_episodes * episodes[0].length,
        "updates": updates, "window": window, "batch": batch, "hidden": hidden,
        "loss_first": losses[0], "loss_last": losses[-1], "sample_accuracy": accuracy,
        "parameters": int(sum(array.size for array in weights.values())),
        "weight_sha256": _weights_sha256(weights),
        "cpu_s": (time.process_time_ns() - started_cpu) / 1e9,
        "wall_s": (time.perf_counter_ns() - started_wall) / 1e9,
    }


def _input_rows(prev_action, prev_reward, k):
    import torch

    rows = torch.zeros((prev_action.shape[0], k + 2), dtype=torch.float32)
    mask = prev_action >= 0
    if bool(mask.any()):
        rows[mask, prev_action[mask]] = 1.0
    rows[:, k] = prev_reward
    rows[:, k + 1] = 1.0
    return rows


def _reset_probe(episodes, start_tick, h_snapshot, prev_action, prev_reward, net_pre, net_zero,
                 probe_len, k):
    """Counterfactual reset-state vs reset-weights probe from the same snapshot (evaluator only)."""
    import torch

    batch = len(episodes)
    results = []
    for condition in ("keep", "reset_state", "reset_weights", "reset_both"):
        net = net_pre if condition in ("keep", "reset_state") else net_zero
        hidden = (h_snapshot.clone() if condition in ("keep", "reset_weights")
                  else torch.zeros_like(h_snapshot))
        action_in, reward_in = prev_action.clone(), prev_reward.clone()
        totals = np.zeros(batch, dtype=np.float64)
        matches = np.zeros(batch, dtype=np.float64)
        with torch.no_grad():
            for tick in range(start_tick, min(start_tick + probe_len, TICKS)):
                x = _input_rows(action_in, reward_in, k)
                logits, hidden = net(x.unsqueeze(0), hidden)
                chosen = logits[0].argmax(dim=-1)
                action_in = chosen
                reward_values = torch.tensor(
                    [episodes[b].reward(tick, int(chosen[b])) for b in range(batch)],
                    dtype=torch.float32)
                for b, episode in enumerate(episodes):
                    totals[b] += float(reward_values[b])
                    matches[b] += float(int(chosen[b]) == episode.rules[tick])
                reward_in = reward_values
        for b in range(batch):
            results.append((condition, totals[b], matches[b]))
    grouped = []
    for b in range(batch):
        row = {}
        for index, condition in enumerate(("keep", "reset_state", "reset_weights", "reset_both")):
            _name, total, match = results[index * batch + b]
            row[condition] = {"reward_rate": total / min(probe_len, TICKS - start_tick),
                              "action_accuracy": match / min(probe_len, TICKS - start_tick)}
        grouped.append(row)
    return grouped


def run_gru_arm(arm, weights0, model_seed, episodes, plastic_every=PLASTIC_EVERY,
                plastic_lr=PLASTIC_LR, probe_every=PROBE_EVERY, probe_len=PROBE_LEN):
    import torch
    from training import model

    if arm not in GRU_ARMS:
        raise ValueError(f"unknown GRU arm {arm!r}")
    torch.set_num_threads(1)
    hidden = int(weights0["weight_hh"].shape[1])
    k = int(weights0["weight_out"].shape[0])
    net = model.from_weights(weights0)
    plastic = arm in ("gru_plastic", "gru_plastic_reset_weights")
    optimizer = torch.optim.SGD(net.parameters(), lr=plastic_lr) if plastic else None
    saved = ({name: parameter.detach().clone() for name, parameter in net.named_parameters()}
             if arm == "gru_plastic_reset_weights" else None)
    net_frozen = model.from_weights(weights0) if arm == "gru_plastic" else None
    batch = len(episodes)
    h = torch.zeros(1, batch, hidden, dtype=torch.float32)
    prev_action = torch.full((batch,), -1, dtype=torch.long)
    prev_reward = torch.zeros(batch, dtype=torch.float32)
    baseline = torch.full((batch,), 0.1, dtype=torch.float32)
    actions = np.zeros((batch, TICKS), dtype=np.int64)
    rewards = np.zeros((batch, TICKS), dtype=np.float32)
    probes = [{"n": 0, "agree": 0, "frozen_rule": 0, "plastic_rule": 0} for _ in range(batch)]
    reset_probes = [None for _ in range(batch)]
    change_ticks = sorted({tick for episode in episodes for tick, _ in episode.changes})
    first_change = change_ticks[0] if change_ticks else None
    probe_ticks = set(range(0, TICKS, probe_every))
    weight_updates = 0
    cpu_ns = 0
    for tick in range(TICKS):
        if tick in change_ticks and arm == "gru_reset":
            h.zero_()
        if tick in change_ticks and arm == "gru_plastic_reset_weights":
            with torch.no_grad():
                for name, parameter in net.named_parameters():
                    parameter.copy_(saved[name])
        if tick == first_change and arm == "gru_plastic":
            with torch.no_grad():
                weights_pre = model.to_weights(net)
            net_pre = model.from_weights(weights_pre)
            net_zero = model.from_weights(weights0)
            reset_probes = _reset_probe(episodes, tick, h.detach().clone(),
                                        prev_action.clone(), prev_reward.clone(),
                                        net_pre, net_zero, probe_len, k)
        x = _input_rows(prev_action, prev_reward, k)
        h_in = h.detach()
        started = time.process_time_ns()
        if plastic:
            logits, h_new = net(x.unsqueeze(0), h_in)
            logits = logits[0]
        else:
            with torch.no_grad():
                logits, h_new = net(x.unsqueeze(0), h_in)
                logits = logits[0]
        chosen = logits.argmax(dim=-1)
        cpu_ns += time.process_time_ns() - started
        if arm == "gru_plastic" and tick in probe_ticks:
            with torch.no_grad():
                frozen_logits, _ = net_frozen(x.unsqueeze(0), h_in)
                frozen_actions = frozen_logits[0].argmax(dim=-1)
            for b, episode in enumerate(episodes):
                rule = episode.rules[tick]
                probe = probes[b]
                probe["n"] += 1
                probe["agree"] += int(int(frozen_actions[b]) == int(chosen[b]))
                probe["frozen_rule"] += int(int(frozen_actions[b]) == rule)
                probe["plastic_rule"] += int(int(chosen[b]) == rule)
        chosen_np = chosen.detach().numpy()
        actions[:, tick] = chosen_np
        for b, episode in enumerate(episodes):
            rewards[b, tick] = episode.reward(tick, int(chosen_np[b]))
        if plastic and (tick + 1) % plastic_every == 0:
            reward_tensor = torch.from_numpy(rewards[:, tick].copy())
            advantage = reward_tensor - baseline
            log_probs = torch.log_softmax(logits, dim=-1)
            chosen_log = log_probs.gather(1, chosen.unsqueeze(1)).squeeze(1)
            loss = -(advantage.detach() * chosen_log).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            weight_updates += 1
            baseline = 0.9 * baseline + 0.1 * reward_tensor.detach()
        h = h_new.detach()
        prev_action = chosen.detach()
        prev_reward = torch.from_numpy(rewards[:, tick].copy())
    weights = model.to_weights(net)
    delta = _weight_l2(weights, weights0)
    parameters = int(sum(array.size for array in weights0.values()))
    rows = []
    per_row_cpu_us = cpu_ns / 1000.0 / batch
    for b, episode in enumerate(episodes):
        row_rewards = rewards[b].astype(int).tolist()
        row_actions = actions[b].astype(int).tolist()
        row_matches = [int(row_actions[t] == episode.rules[t]) for t in range(TICKS)]
        rows.append({
            "protocol": "w7-e4-adaptation", "split": episode.split, "model_seed": model_seed,
            "episode": episode.index, "arm": arm, "agent": True, "oracle": False,
            "experiences": TICKS, "replays": 0,
            "updates": weight_updates if plastic else 0, "weight_updates": weight_updates,
            "weight_delta": delta, "hidden_bytes": hidden * 4,
            "weights_bytes": parameters * 4 if plastic else 0,
            "state_bytes": hidden * 4 + (parameters * 4 if plastic else 0),
            "cpu_us": per_row_cpu_us, "cpu_us_per_act": per_row_cpu_us / TICKS,
            "reward_rate": float(np.mean(row_rewards)),
            "action_accuracy": float(np.mean(row_matches)),
            "recovery": _recovery(episode, row_actions, row_matches),
            "probe": probes[b] if arm == "gru_plastic" else None,
            "reset_probe": reset_probes[b] if arm == "gru_plastic" else None,
        })
    return rows


def _control_row(arm, episode, seed, result):
    row_matches = result["matches"]
    row_actions = result["actions"]
    return {
        "protocol": "w7-e4-adaptation", "split": episode.split, "model_seed": seed,
        "episode": episode.index, "arm": arm, "agent": arm != "ceiling",
        "oracle": arm == "ceiling", "experiences": episode.length, "replays": 0,
        "updates": result["updates"], "weight_updates": 0, "weight_delta": 0.0,
        "hidden_bytes": 0, "weights_bytes": 0, "state_bytes": result["state_bytes"],
        "cpu_us": result["cpu_us"], "cpu_us_per_act": result["cpu_us"] / episode.length,
        "reward_rate": float(sum(result["rewards"]) / episode.length),
        "action_accuracy": float(sum(row_matches) / episode.length),
        "recovery": _recovery(episode, row_actions, row_matches),
        "probe": None, "reset_probe": None,
    }


def _summary(rows, arms):
    summary = []
    for arm in arms:
        selected = [row for row in rows if row["arm"] == arm]
        if not selected:
            continue
        summary.append({
            "arm": arm, "agent": arm != "ceiling", "oracle": arm == "ceiling",
            "n": len(selected),
            "reward_median": median(row["reward_rate"] for row in selected),
            "reward_min": min(row["reward_rate"] for row in selected),
            "reward_max": max(row["reward_rate"] for row in selected),
            "action_median": median(row["action_accuracy"] for row in selected),
            "action_min": min(row["action_accuracy"] for row in selected),
            "action_max": max(row["action_accuracy"] for row in selected),
            "experiences_median": median(row["experiences"] for row in selected),
            "updates_median": median(row["updates"] for row in selected),
            "weight_updates_median": median(row["weight_updates"] for row in selected),
            "state_bytes_median": median(row["state_bytes"] for row in selected),
            "cpu_us_per_act_median": median(row["cpu_us_per_act"] for row in selected),
        })
    return summary


def _paired_and_decision(rows, arms, model_seeds):
    simple = [arm for arm in arms if arm in SIMPLE_ARMS]
    by_key = {(row["model_seed"], row["episode"], row["arm"]): row for row in rows}
    paired = {}
    for arm in GRU_ARMS:
        if arm not in arms:
            continue
        diffs, per_seed = [], {}
        for seed in model_seeds:
            seed_diffs = []
            for (ms, episode, name), row in sorted(by_key.items()):
                if ms != seed or name != arm:
                    continue
                alternatives = [by_key[(seed, episode, simple_arm)]["reward_rate"]
                                for simple_arm in simple
                                if (seed, episode, simple_arm) in by_key]
                if not alternatives:
                    continue
                difference = row["reward_rate"] - max(alternatives)
                seed_diffs.append(difference)
                diffs.append(difference)
            if seed_diffs:
                per_seed[str(seed)] = median(seed_diffs)
        paired[arm] = {
            "median_minus_best_simple": median(diffs) if diffs else None,
            "min_minus_best_simple": min(diffs) if diffs else None,
            "max_minus_best_simple": max(diffs) if diffs else None,
            "per_model_seed_median": per_seed,
        }
    summary = _summary(rows, arms)
    simple_medians = [item["reward_median"] for item in summary if item["arm"] in simple]
    ceiling_items = [item for item in summary if item["arm"] == "ceiling"]
    best_simple_median = max(simple_medians) if simple_medians else None
    ceiling_median = ceiling_items[0]["reward_median"] if ceiling_items else None
    ceiling_margin = (ceiling_median - best_simple_median
                      if ceiling_median is not None and best_simple_median is not None else None)
    candidates = []
    for arm, values in paired.items():
        diff = values["median_minus_best_simple"]
        per_seed = list(values["per_model_seed_median"].values())
        if (diff is not None and diff >= MARGIN and per_seed and all(v > 0 for v in per_seed)
                and ceiling_margin is not None and ceiling_margin >= MARGIN):
            candidates.append((diff, arm))
    winner = max(candidates)[1] if candidates else None
    if ceiling_margin is not None and ceiling_margin < MARGIN:
        outcome = "ceiling_limited_inconclusive"
    elif winner is not None:
        outcome = "positive_keep_gru_arm"
    else:
        outcome = "negative_keep_simple_controls"
    return paired, {
        "margin": MARGIN, "primary": "reward_rate", "best_simple_median": best_simple_median,
        "ceiling_median": ceiling_median, "ceiling_margin": ceiling_margin, "winner": winner,
        "outcome": outcome, "paired": paired,
    }


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def evaluate(split="val", episodes=2, model_seeds=(0, 1, 2), arms=ARMS,
             train_episodes=TRAIN_EPISODES, train_start=TRAIN_START,
             train_window=TRAIN_WINDOW, train_batch=TRAIN_BATCH, train_updates=TRAIN_UPDATES,
             hidden=HIDDEN, plastic_every=PLASTIC_EVERY, plastic_lr=PLASTIC_LR,
             probe_every=PROBE_EVERY, probe_len=PROBE_LEN, k=K, p=P, segments=SEGMENTS,
             commit="unknown", dirty="unknown", image="unknown"):
    require_split(split)
    if not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    if not model_seeds or any(not isinstance(seed, int) or seed < 0 for seed in model_seeds):
        raise ValueError("model_seeds must be non-negative integers")
    if not arms or any(arm not in ARMS for arm in arms):
        raise ValueError(f"unknown arm; available: {', '.join(ARMS)}")
    if hidden not in (32, 64, 128, 256):
        raise ValueError("hidden must be one of (32, 64, 128, 256)")
    if not isinstance(train_updates, int) or train_updates < 1:
        raise ValueError("train_updates must be at least 1")
    if not isinstance(train_episodes, int) or train_episodes < 1:
        raise ValueError("train_episodes must be at least 1")
    if not isinstance(train_window, int) or not 1 <= train_window <= TICKS:
        raise ValueError("train_window must be in 1..ticks")
    if not isinstance(train_batch, int) or train_batch < 1:
        raise ValueError("train_batch must be at least 1")
    if not isinstance(plastic_every, int) or plastic_every < 1:
        raise ValueError("plastic_every must be at least 1")
    if not math.isfinite(plastic_lr) or plastic_lr <= 0:
        raise ValueError("plastic_lr must be a positive finite number")
    if not isinstance(probe_every, int) or probe_every < 1:
        raise ValueError("probe_every must be at least 1")
    if not isinstance(probe_len, int) or probe_len < 1:
        raise ValueError("probe_len must be at least 1")
    if sum(segments) != TICKS:
        raise ValueError(f"segments must sum to {TICKS}")
    episodes_list = [make_episode(split, index, k=k, segments=segments, p=p)
                     for index in range(episodes)]
    training, weights_by_seed = {}, {}
    for seed in model_seeds:
        weights, info = train_gru(
            seed, train_episodes=train_episodes, train_start=train_start,
            updates=train_updates, batch=train_batch, window=train_window,
            hidden=hidden, p=p, k=k, segments=segments)
        training[str(seed)] = info
        weights_by_seed[seed] = weights
    rows = []
    for seed in model_seeds:
        for arm in arms:
            if arm in GRU_ARMS:
                rows.extend(run_gru_arm(
                    arm, weights_by_seed[seed], seed, episodes_list,
                    plastic_every=plastic_every, plastic_lr=plastic_lr,
                    probe_every=probe_every, probe_len=probe_len))
            else:
                for episode in episodes_list:
                    rows.append(_control_row(arm, episode, seed,
                                             run_control(arm, episode, seed=seed)))
    summary = _summary(rows, arms)
    paired, decision = _paired_and_decision(rows, arms, list(model_seeds))
    config = {
        "k": k, "p": p, "ticks": TICKS, "segments": list(segments), "episodes": episodes,
        "model_seeds": list(model_seeds), "arms": list(arms), "hidden": hidden,
        "plastic_every": plastic_every, "plastic_lr": plastic_lr,
        "probe_every": probe_every, "probe_len": probe_len,
        "train_episodes": train_episodes, "train_start": train_start,
        "train_window": train_window, "train_batch": train_batch,
        "train_updates": train_updates, "train_lr": TRAIN_LR, "window": WINDOW,
        "margin": MARGIN, "recovery_target": 0.8, "recovery_window": 25,
    }
    try:
        import torch
        torch_version = torch.__version__
    except ImportError:
        torch_version = None
    return {
        "protocol": "w7-e4-adaptation", "split": split, "test_refused": True,
        "config": config,
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version(), "numpy": np.__version__,
                     "torch": torch_version, "platform": platform.platform()},
        "training": training, "rows": rows, "summary": summary,
        "paired": paired, "decision": decision, "peak_rss_kib": _peak_rss_kib(),
    }


def _ints(text):
    try:
        values = [int(part) for part in str(text).split(",") if part.strip()]
    except ValueError:
        raise ValueError("expected comma separated integers") from None
    if not values:
        raise ValueError("expected a non-empty integer list")
    return values


def _parser():
    parser = argparse.ArgumentParser(prog="python -m training.e4_adaptation", description=__doc__)
    parser.add_argument("--split", default="val", choices=SPLITS)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--model-seeds", default="0,1,2")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--train-episodes", type=int, default=TRAIN_EPISODES)
    parser.add_argument("--train-start", type=int, default=TRAIN_START)
    parser.add_argument("--train-window", type=int, default=TRAIN_WINDOW)
    parser.add_argument("--train-batch", type=int, default=TRAIN_BATCH)
    parser.add_argument("--train-updates", type=int, default=TRAIN_UPDATES)
    parser.add_argument("--hidden", type=int, default=HIDDEN)
    parser.add_argument("--plastic-every", type=int, default=PLASTIC_EVERY)
    parser.add_argument("--plastic-lr", type=float, default=PLASTIC_LR)
    parser.add_argument("--probe-every", type=int, default=PROBE_EVERY)
    parser.add_argument("--probe-len", type=int, default=PROBE_LEN)
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--dirty", default="unknown", choices=("yes", "no", "unknown"))
    parser.add_argument("--image", default="unknown")
    parser.add_argument("--out", required=True)
    return parser


def main(argv=None):
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        report = evaluate(
            split=args.split, episodes=args.episodes,
            model_seeds=tuple(_ints(args.model_seeds)),
            arms=tuple(part.strip() for part in args.arms.split(",") if part.strip()),
            train_episodes=args.train_episodes, train_start=args.train_start,
            train_window=args.train_window, train_batch=args.train_batch,
            train_updates=args.train_updates, hidden=args.hidden,
            plastic_every=args.plastic_every, plastic_lr=args.plastic_lr,
            probe_every=args.probe_every, probe_len=args.probe_len,
            commit=args.commit, dirty=args.dirty, image=args.image)
    except ValueError as error:
        print(f"training.e4_adaptation: {error}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
