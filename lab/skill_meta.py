"""M1.5 meta-strategy pilot: transfer of problem-solving strategies across qualitatively new families.

The resident does not carry items, rules or hidden states between families.  Before a new family it
can only carry a learned prior over a small library of observation-only, generic strategies (how to
explore, count evidence and adapt).  Training families are constant-observation hidden-action tasks
with stationarity (fixed), a mid-episode change (switch) or stochastic reward (noisy).  Held-out
val families are qualitatively new: an observable context selects the hidden action (context) and
that mapping changes mid-episode (context_change).  Controls separate strategy transfer from
memorized consequences and from a fixed strong explicit-memory baseline; the oracle is marked.
"""
from __future__ import annotations
import argparse
import json
import math
import platform
import random
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from lab.env import SPLITS, derive_seed
from lab.skill_eval import _median, _peak_rss_kib

TRAIN_FAMILIES = ("fixed", "switch", "noisy")
VAL_FAMILIES = ("context", "context_change")
FAMILIES = TRAIN_FAMILIES + VAL_FAMILIES
STRATEGIES = ("random", "cyclic", "win_stay", "count_greedy", "recent_greedy")
ARMS = ("fresh", "experienced", "reset", "random", "memory", "knowledge", "oracle")
ACTIONS, TICKS = 4, 24
NOISY_P, RECENT_WINDOW, UCB_C = 0.7, 8, 1.0
TRAIN_EPISODES, VAL_EPISODES, WORLDS, SEEDS = 16, 24, 12, (0, 1)
SUCCESS_RETURN = 0.6
EXPERIENCE_MIN_REDUCTION, SHARE_WORLDS = 0.25, 0.75
EFFECT_MIN_DIFF = 0.2
UNKNOWN = "unknown"
METHOD_ARMS = ("fresh", "method", "reset", "knowledge", "memory", "recent", "random", "oracle")
METHOD_INIT_WEIGHTS = (-1.0, 2.0, 1.0, 1.0)
METHOD_LR, METHOD_EMA = 0.05, 0.5


def _obs(context: int | None) -> tuple[int, int]:
    return (0, 0) if context is None else (context, 0)


@dataclass(frozen=True)
class Problem:
    """One hidden problem instance; evaluator-only truth, never passed to a strategy."""

    family: str
    contexts: tuple[int, ...] | None
    targets: tuple[int, int]
    switch_tick: int | None
    noise_draws: tuple[float, ...] | None
    context_targets: tuple[int, int] | None
    changed_context: int | None
    changed_action: int | None

    def observation(self, tick: int) -> tuple[int, int]:
        return _obs(None if self.contexts is None else self.contexts[tick])

    def correct_action(self, tick: int) -> int:
        if self.family in ("fixed", "switch", "noisy"):
            if (self.family == "switch" and self.switch_tick is not None
                    and tick >= self.switch_tick):
                return self.targets[1]
            return self.targets[0]
        context = self.contexts[tick]
        if (self.family == "context_change" and self.changed_context == context
                and tick >= self.switch_tick):
            return self.changed_action
        return self.context_targets[context]

    def reward(self, tick: int, action: int) -> int:
        if action != self.correct_action(tick):
            return 0
        if self.family == "noisy":
            return int(self.noise_draws[tick] < NOISY_P)
        return 1


def make_problem(split: str, family: str, world: int, episode: int,
                 ticks: int = TICKS, actions: int = ACTIONS) -> Problem:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; available: {', '.join(FAMILIES)}")
    if not isinstance(world, int) or world < 0 or not isinstance(episode, int) or episode < 0:
        raise ValueError("world and episode must be non-negative integers")
    if not isinstance(ticks, int) or ticks < 2 or not isinstance(actions, int) or actions < 2:
        raise ValueError("ticks and actions must be integers >= 2")
    rng = random.Random(derive_seed("skill-meta-task", split, family, world, episode))
    target = rng.randrange(actions)
    other = rng.choice([a for a in range(actions) if a != target])
    switch_tick = None
    if family in ("switch", "context_change"):
        switch_tick = rng.randrange(max(1, ticks // 3), max(2, 2 * ticks // 3))
    if family in ("fixed", "switch", "noisy"):
        noise = None
        if family == "noisy":
            noise_rng = random.Random(derive_seed("skill-meta-noise", split, family, world, episode))
            noise = tuple(noise_rng.random() for _ in range(ticks))
        return Problem(family, None, (target, other), switch_tick, noise, None, None, None)
    context_rng = random.Random(derive_seed("skill-meta-context", split, family, world, episode))
    contexts = tuple(context_rng.randrange(2) for _ in range(ticks))
    targets = tuple(rng.sample(range(actions), 2))
    changed_context = changed_action = None
    if family == "context_change":
        changed_context = rng.randrange(2)
        changed_action = rng.choice([a for a in range(actions)
                                     if a != targets[changed_context]])
    return Problem(family, contexts, (target, other), switch_tick, None,
                   targets, changed_context, changed_action)


def tie_order(seed: int, n_actions: int, tag: str = "") -> tuple[float, ...]:
    rng = random.Random(derive_seed("skill-meta-tie", seed, tag))
    return tuple(rng.random() for _ in range(n_actions))


class Strategy:
    """Observation-only strategy interface; one instance per problem episode."""
    name = "base"

    def __init__(self, n_actions: int, seed: int) -> None:
        self.n_actions, self.seed = n_actions, seed
        self.updates = 0

    def act(self, observation) -> int:
        raise NotImplementedError

    def observe(self, observation, action: int, reward: int) -> None:
        raise NotImplementedError


class RandomStrategy(Strategy):
    name = "random"

    def __init__(self, n_actions: int, seed: int) -> None:
        super().__init__(n_actions, seed)
        self.rng = random.Random(derive_seed("skill-meta-random", seed))

    def act(self, observation) -> int:
        return self.rng.randrange(self.n_actions)

    def observe(self, observation, action: int, reward: int) -> None:
        pass


class CyclicStrategy(Strategy):
    name = "cyclic"

    def __init__(self, n_actions: int, seed: int) -> None:
        super().__init__(n_actions, seed)
        self.tick = 0

    def act(self, observation) -> int:
        action = self.tick % self.n_actions
        self.tick += 1
        return action

    def observe(self, observation, action: int, reward: int) -> None:
        pass


class WinStayStrategy(Strategy):
    name = "win_stay"

    def __init__(self, n_actions: int, seed: int) -> None:
        super().__init__(n_actions, seed)
        order = tie_order(seed, n_actions, "win_stay")
        self.pending = order.index(min(order))

    def act(self, observation) -> int:
        self.action = self.pending
        return self.action

    def observe(self, observation, action: int, reward: int) -> None:
        self.pending = action if reward > 0 else (action + 1) % self.n_actions


class GreedyStrategy(Strategy):
    """Observation-keyed empirical greedy with optimistic untried actions.
    ``window=None`` uses full counts; otherwise a per-action recent window.  ``initial`` is an
    optional payload of previously memorized (observation, action) sums/counts."""

    def __init__(self, n_actions: int, seed: int, name: str, window: int | None = None,
                 initial: dict | None = None) -> None:
        super().__init__(n_actions, seed)
        self.name, self.window = name, window
        self.tie = tie_order(seed, n_actions, f"{name}:{window}")
        self.data: dict = {}
        if initial:
            for obs, rows in initial.items():
                if window is None:
                    self.data[obs] = [[sums, count] for sums, count in rows]
                else:
                    store = []
                    for sums, count in rows:
                        queue = deque(maxlen=window)
                        queue.extend([sums / count] * min(count, window) if count else [])
                        store.append(queue)
                    self.data[obs] = store

    def _rows(self, obs):
        if obs not in self.data:
            self.data[obs] = ([[0, 0] for _ in range(self.n_actions)] if self.window is None
                              else [deque(maxlen=self.window) for _ in range(self.n_actions)])
        return self.data[obs]

    def act(self, observation) -> int:
        rows = self._rows(observation)
        best = None
        for action in range(self.n_actions):
            row = rows[action]
            if self.window is None:
                total, count = row
                score = 2.0 if count == 0 else total / count
            else:
                count = len(row)
                score = 2.0 if count == 0 else sum(row) / count
            key = (score, -count, self.tie[action])
            if best is None or key > best[0]:
                best = (key, action)
        return best[1]

    def observe(self, observation, action: int, reward: int) -> None:
        rows = self._rows(observation)
        if self.window is None:
            rows[action][0] += reward
            rows[action][1] += 1
        else:
            rows[action].append(reward)
        self.updates += 1


def make_strategy(name: str, n_actions: int, seed: int, initial: dict | None = None) -> Strategy:
    if name == "random":
        return RandomStrategy(n_actions, seed)
    if name == "cyclic":
        return CyclicStrategy(n_actions, seed)
    if name == "win_stay":
        return WinStayStrategy(n_actions, seed)
    if name == "count_greedy":
        return GreedyStrategy(n_actions, seed, name, None, initial)
    if name == "recent_greedy":
        return GreedyStrategy(n_actions, seed, name, RECENT_WINDOW, initial)
    raise ValueError(f"unknown strategy {name!r}")


@dataclass(frozen=True)
class StrategyPrior:
    """Counts and returns of strategies observed on train families only."""
    sums: tuple[float, ...]
    counts: tuple[int, ...]
    episodes: int
    experiences: int
    updates: int
    cpu_us: float
    split: str

    @property
    def bytes(self) -> int:
        return len(self.sums) * 8 + len(self.counts) * 8


def _select_ucb(sums, counts, rng: random.Random) -> int:
    total = sum(counts)
    if any(count == 0 for count in counts):
        untried = [i for i, count in enumerate(counts) if count == 0]
        return rng.choice(untried)
    scores = [sums[i] / counts[i] + UCB_C * math.sqrt(math.log(total + 1) / counts[i])
              for i in range(len(sums))]
    best = max(scores)
    return rng.choice([i for i, score in enumerate(scores) if score == best])


def _run_episode(problem: Problem, strategy: Strategy, ticks: int,
                 measure: bool = False) -> tuple[float, int | None, int]:
    first_tick = None
    total = act_ns = 0
    for tick in range(ticks):
        observation = problem.observation(tick)
        begin = time.process_time_ns() if measure else 0
        action = strategy.act(observation)
        reward = problem.reward(tick, action)
        strategy.observe(observation, action, reward)
        if measure:
            act_ns += time.process_time_ns() - begin
        if reward > 0 and first_tick is None:
            first_tick = tick
        total += reward
    return total / ticks, first_tick, act_ns


def learn_prior(split: str = "train", seed: int = 0,
                train_families=TRAIN_FAMILIES, episodes: int = TRAIN_EPISODES,
                ticks: int = TICKS, actions: int = ACTIONS) -> StrategyPrior:
    """Learn a strategy prior from disjoint train family episodes only."""
    if split != "train":
        raise ValueError("the pre-life prior is learned from train worlds only")
    train_families = tuple(train_families)
    if not train_families or any(f not in TRAIN_FAMILIES for f in train_families):
        raise ValueError(f"unknown train families; available: {', '.join(TRAIN_FAMILIES)}")
    if not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    begin = time.process_time_ns()
    sums, counts = [0.0] * len(STRATEGIES), [0] * len(STRATEGIES)
    rng = random.Random(derive_seed("skill-meta-train-ucb", seed))
    seen = 0
    for family in train_families:
        for episode in range(episodes):
            index = _select_ucb(sums, counts, rng)
            problem = make_problem(split, family, 0, episode, ticks, actions)
            strategy = make_strategy(STRATEGIES[index], actions,
                                     derive_seed("skill-meta-train-play", seed, family, episode))
            value, _, _ = _run_episode(problem, strategy, ticks)
            sums[index] += value
            counts[index] += 1
            seen += 1
    return StrategyPrior(tuple(sums), tuple(counts), seen, seen * ticks, seen,
                         (time.process_time_ns() - begin) / 1000.0, split)


def learn_knowledge(split: str = "train", seed: int = 0,
                    train_families=TRAIN_FAMILIES, episodes: int = TRAIN_EPISODES,
                    ticks: int = TICKS, actions: int = ACTIONS) -> dict:
    """Memorize observation-conditioned consequences from train episodes only."""
    if split != "train":
        raise ValueError("memorized consequences are learned from train worlds only")
    begin = time.process_time_ns()
    store: dict = {}
    updates = 0
    for family in train_families:
        for episode in range(episodes):
            problem = make_problem(split, family, 0, episode, ticks, actions)
            strategy = make_strategy("count_greedy", actions,
                                     derive_seed("skill-meta-train-store", seed, family, episode))
            _run_episode(problem, strategy, ticks)
            updates += strategy.updates
            for observation, rows in strategy.data.items():
                target = store.setdefault(observation, [[0, 0] for _ in range(actions)])
                for action in range(actions):
                    target[action][0] += rows[action][0]
                    target[action][1] += rows[action][1]
    facts = sum(count for rows in store.values() for _, count in rows)
    return {"store": {obs: tuple((s, c) for s, c in rows) for obs, rows in store.items()},
            "experiences": len(train_families) * episodes * ticks,
            "updates": updates, "facts": facts,
            "bytes": len(store) * actions * 2 * 8,
            "cpu_us": (time.process_time_ns() - begin) / 1000.0, "split": split}


def _arm_run(split: str, arm: str, seed: int, family: str, world: int,
             prior: StrategyPrior | None, knowledge: dict | None, episodes: int, ticks: int,
             actions: int) -> dict:
    begin = time.process_time_ns()
    act_ns = 0
    meta_updates = value_updates = replays = 0
    first_success = None
    threshold_episode = None
    returns = []
    strategy_plays = {name: 0 for name in STRATEGIES}
    knowledge_hits = 0
    prior_keys = set(knowledge["store"]) if arm == "knowledge" and knowledge else set()
    if arm in ("experienced", "reset") and prior is None:
        raise ValueError(f"arm {arm!r} needs a train prior")
    if arm == "knowledge" and knowledge is None:
        raise ValueError("knowledge arm needs a train consequence store")
    pre_life_experiences = pre_life_updates = 0
    pre_life_cpu_us = pre_life_bytes = 0
    if prior is not None and arm in ("experienced", "reset"):
        pre_life_experiences = prior.experiences
        pre_life_updates = prior.updates
        pre_life_cpu_us = prior.cpu_us
        pre_life_bytes = prior.bytes
    if arm == "knowledge" and knowledge is not None:
        pre_life_experiences = knowledge["experiences"]
        pre_life_updates = knowledge["updates"]
        pre_life_cpu_us = knowledge["cpu_us"]
        pre_life_bytes = knowledge["bytes"]
    if arm == "experienced" and prior is not None:
        sums, counts = list(prior.sums), list(prior.counts)
    else:
        # ``reset`` charges the train prior above, then discards its state before val.
        sums, counts = [0.0] * len(STRATEGIES), [0] * len(STRATEGIES)
    ucb_rng = random.Random(derive_seed("skill-meta-ucb-val", seed, family, world))
    random_rng = random.Random(derive_seed("skill-meta-random-select", seed, family, world))
    for episode in range(episodes):
        problem = make_problem(split, family, world, episode, ticks, actions)
        play_seed = derive_seed("skill-meta-play", seed, family, world, episode)
        if arm == "oracle":
            value, first_tick = _oracle_episode(problem, ticks)
            strategy_name = "oracle"
        else:
            if arm in ("fresh", "experienced", "reset"):
                index = _select_ucb(sums, counts, ucb_rng)
                strategy_name = STRATEGIES[index]
                meta_updates += 1
            elif arm == "random":
                index = random_rng.randrange(len(STRATEGIES))
                strategy_name = STRATEGIES[index]
            elif arm in ("memory", "knowledge"):
                index = STRATEGIES.index("count_greedy")
                strategy_name = "count_greedy"
            else:
                raise ValueError(f"unknown arm {arm!r}")
            initial = (knowledge["store"] if arm == "knowledge" and knowledge else None)
            strategy = make_strategy(strategy_name, actions, play_seed, initial)
            if arm == "knowledge":
                knowledge_hits += sum(problem.observation(t) in prior_keys for t in range(ticks))
            value, first_tick, spent = _run_episode(problem, strategy, ticks, measure=True)
            act_ns += spent
            value_updates += strategy.updates
        returns.append(value)
        strategy_plays[strategy_name] = strategy_plays.get(strategy_name, 0) + 1
        if arm in ("fresh", "experienced", "reset"):
            sums[index] += value
            counts[index] += 1
        if first_tick is not None and first_success is None:
            first_success = episode * ticks + first_tick + 1
        if threshold_episode is None and value >= SUCCESS_RETURN:
            threshold_episode = episode + 1
    experiences = episodes * ticks
    reached = threshold_episode is not None
    if reached:
        episodes_to_threshold = threshold_episode
        experiences_to_threshold = threshold_episode * ticks
    else:
        # Exact unreached sentinels: episodes + 1 and (episodes + 1) * ticks + 1.
        episodes_to_threshold = episodes + 1
        experiences_to_threshold = (episodes + 1) * ticks + 1
    carried_prior = prior.bytes if arm == "experienced" and prior else 0
    carried_knowledge = knowledge["bytes"] if arm == "knowledge" and knowledge else 0
    return {
        "arm": arm, "family": family, "world": world, "seed": seed,
        "ceiling": arm == "oracle",
        "prior_reset": arm == "reset",
        "experiences": experiences, "replays": replays,
        "meta_updates": meta_updates, "value_updates": value_updates,
        "pre_life_experiences": pre_life_experiences,
        "pre_life_updates": pre_life_updates,
        "pre_life_cpu_us": pre_life_cpu_us,
        "pre_life_bytes": pre_life_bytes,
        "first_success_experiences": first_success if first_success is not None
        else experiences + 1,
        "episodes_to_threshold": episodes_to_threshold,
        "experiences_to_threshold": experiences_to_threshold,
        "threshold_reached": reached,
        "return_all": sum(returns) / len(returns),
        "return_last4": sum(returns[-min(4, len(returns)):])
        / min(4, len(returns)),
        "strategy_plays": strategy_plays,
        "knowledge_hits": knowledge_hits,
        "knowledge_facts": knowledge["facts"] if arm == "knowledge" and knowledge else 0,
        "knowledge_bytes": knowledge["bytes"] if arm == "knowledge" and knowledge else 0,
        "prior_bytes": carried_prior,
        "state_bytes": carried_prior + carried_knowledge,
        "act_cpu_us": act_ns / 1000.0,
        "val_cpu_us": (time.process_time_ns() - begin) / 1000.0,
    }


def _oracle_episode(problem: Problem, ticks: int) -> tuple[float, int | None]:
    first = None
    total = 0
    for tick in range(ticks):
        reward = problem.reward(tick, problem.correct_action(tick))
        if reward > 0 and first is None:
            first = tick
        total += reward
    return total / ticks, first


def _spread(values):
    values = [v for v in values if v is not None]
    return {"median": _median(values), "min": min(values, default=None),
            "max": max(values, default=None), "n": len(values)}


def _by_world(rows, key):
    buckets = {}
    for row in rows:
        buckets.setdefault(row["world"], []).append(row[key])
    return {w: sum(v) / len(v) for w, v in buckets.items()}


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _paired(rows, family, current_name, reference_name):
    cur_all = [r for r in rows if r["family"] == family and r["arm"] == current_name]
    ref_all = [r for r in rows if r["family"] == family and r["arm"] == reference_name]
    keys = ("experiences_to_threshold", "episodes_to_threshold",
            "first_success_experiences", "return_all", "return_last4")
    cur, ref = {k: _by_world(cur_all, k) for k in keys}, {k: _by_world(ref_all, k) for k in keys}
    reductions, diffs = [], {k: [] for k in keys[2:]}
    first_diff, threshold_diff = [], []
    for world in sorted(set(cur["return_all"]) & set(ref["return_all"])):
        baseline, value = ref["experiences_to_threshold"][world], cur["experiences_to_threshold"][world]
        reductions.append((baseline - value) / max(baseline, 1))
        first_diff.append(cur["first_success_experiences"][world]
                          - ref["first_success_experiences"][world])
        threshold_diff.append(cur["episodes_to_threshold"][world]
                              - ref["episodes_to_threshold"][world])
        for key in diffs:
            diffs[key].append(cur[key][world] - ref[key][world])
    return {
        "family": family, "current": current_name, "reference": reference_name,
        "experience_relative_reduction": _spread(reductions),
        "share_worlds_shorter": _mean([float(v > 0) for v in reductions]),
        "episodes_to_threshold_difference": _spread(threshold_diff),
        "first_success_experiences_difference": _spread(first_diff),
        "return_all_difference": _spread(diffs["return_all"]),
        "return_last4_difference": _spread(diffs["return_last4"]),
    }


def evaluate(split: str = "val", worlds: int = WORLDS, seeds=SEEDS,
             train_episodes: int = TRAIN_EPISODES, val_episodes: int = VAL_EPISODES,
             ticks: int = TICKS, actions: int = ACTIONS, commit: str = UNKNOWN,
             dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    if split not in SPLITS or split == "test":
        raise ValueError("split must be train or val; the test split is refused")
    seeds = tuple(seeds)
    if (not isinstance(worlds, int) or worlds < 1 or not seeds
            or any(not isinstance(s, int) for s in seeds)):
        raise ValueError("worlds must be positive and seeds integers")
    if any(not isinstance(n, int) or n < 1 for n in (train_episodes, val_episodes, ticks)):
        raise ValueError("episode and tick counts must be positive integers")
    if not isinstance(actions, int) or actions < 2:
        raise ValueError("actions must be an integer >= 2")
    started = time.process_time_ns()
    priors, knowledge, training = {}, {}, []
    for seed in seeds:
        prior = learn_prior("train", seed, episodes=train_episodes, ticks=ticks, actions=actions)
        facts = learn_knowledge("train", seed, episodes=train_episodes, ticks=ticks, actions=actions)
        priors[seed], knowledge[seed] = prior, facts
        means = [round(prior.sums[i] / prior.counts[i], 4) if prior.counts[i] else None
                 for i in range(len(STRATEGIES))]
        training.append({
            "seed": seed, "episodes": prior.episodes, "experiences": prior.experiences,
            "updates": prior.updates, "replays": 0, "cpu_us": prior.cpu_us,
            "bytes": prior.bytes, "strategy_counts": dict(zip(STRATEGIES, prior.counts)),
            "strategy_means": dict(zip(STRATEGIES, means)),
            "knowledge_experiences": facts["experiences"],
            "knowledge_updates": facts["updates"], "knowledge_facts": facts["facts"],
            "knowledge_bytes": facts["bytes"], "knowledge_cpu_us": facts["cpu_us"]})
    rows = []
    for family in VAL_FAMILIES:
        for world in range(worlds):
            for seed in seeds:
                prior = priors[seed] if seed in priors else None
                for arm in ARMS:
                    saw_prior = prior if arm in ("experienced", "reset") else None
                    saw_knowledge = knowledge.get(seed) if arm == "knowledge" else None
                    rows.append(_arm_run(split, arm, seed, family, world, saw_prior,
                                         saw_knowledge, val_episodes, ticks, actions))
    summary, paired = [], []
    for family in VAL_FAMILIES:
        for arm in ARMS:
            selected = [r for r in rows if r["family"] == family and r["arm"] == arm]
            keys = ("first_success_experiences", "episodes_to_threshold",
                    "experiences_to_threshold", "return_all", "return_last4",
                    "experiences", "meta_updates", "value_updates", "replays",
                    "pre_life_experiences", "pre_life_updates", "pre_life_cpu_us",
                    "pre_life_bytes", "knowledge_hits", "prior_bytes", "state_bytes",
                    "act_cpu_us", "val_cpu_us")
            fields = {key: _by_world(selected, key) for key in keys}
            summary.append({
                "family": family, "arm": arm, "ceiling": arm == "oracle",
                "worlds": len(fields["return_all"]),
                "threshold_reached_share": _mean(
                    list(_by_world(selected, "threshold_reached").values())),
                **{f"{key}_median": _median(list(values.values()))
                   for key, values in fields.items()},
                "return_all_spread": _spread(list(fields["return_all"].values())),
                "experiences_to_threshold_spread": _spread(
                    list(fields["experiences_to_threshold"].values())),
            })
        paired.append(_paired(rows, family, "experienced", "fresh"))
        paired.append(_paired(rows, family, "experienced", "reset"))
        paired.append(_paired(rows, family, "knowledge", "memory"))
    effects = {}
    for family in VAL_FAMILIES:
        exp_fresh = next(p for p in paired if p["family"] == family
                         and p["current"] == "experienced" and p["reference"] == "fresh")
        know_mem = next(p for p in paired if p["family"] == family
                        and p["current"] == "knowledge" and p["reference"] == "memory")
        reduction = exp_fresh["experience_relative_reduction"]["median"]
        share = exp_fresh["share_worlds_shorter"]
        return_diff = exp_fresh["return_all_difference"]["median"]
        know_red = know_mem["experience_relative_reduction"]["median"]
        know_share = know_mem["share_worlds_shorter"]
        know_diff = know_mem["return_all_difference"]["median"]
        effects[family] = {
            "strategy_transfer": {
                "median_relative_reduction": reduction,
                "share_worlds_shorter": share,
                "return_all_difference": return_diff,
                "material": bool(reduction is not None and share is not None
                                 and reduction >= EXPERIENCE_MIN_REDUCTION
                                 and share >= SHARE_WORLDS),
                "criterion": {"min_relative_reduction": EXPERIENCE_MIN_REDUCTION,
                              "min_share_worlds": SHARE_WORLDS,
                              "return_diff_material": EFFECT_MIN_DIFF}},
            "knowledge_transfer": {
                "median_relative_reduction": know_red,
                "share_worlds_shorter": know_share,
                "return_all_difference": know_diff,
                "material": bool(know_red is not None and know_share is not None
                                 and know_red >= EXPERIENCE_MIN_REDUCTION
                                 and know_share >= SHARE_WORLDS)
                or bool(know_diff is not None and know_diff >= EFFECT_MIN_DIFF)},
        }
    return {
        "split": split, "worlds": worlds, "seeds": list(seeds),
        "train_families": list(TRAIN_FAMILIES), "val_families": list(VAL_FAMILIES),
        "strategies": list(STRATEGIES), "arms": list(ARMS),
        "actions": actions, "ticks": ticks, "val_episodes": val_episodes,
        "train_episodes": train_episodes, "success_return": SUCCESS_RETURN,
        "noisy_p": NOISY_P, "recent_window": RECENT_WINDOW, "ucb_c": UCB_C,
        "effect_min_diff": EFFECT_MIN_DIFF,
        "training": training, "results": rows, "summary": summary,
        "paired": paired, "effects": effects,
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "peak_rss_kib": _peak_rss_kib(),
        "evaluate_cpu_us": (time.process_time_ns() - started) / 1000.0,
    }


class ParamStrategy(Strategy):
    """Learned scoring method: weights over full-history mean, recent evidence and untried status."""

    name = "param"

    def __init__(self, n_actions: int, seed: int, weights=None, initial: dict | None = None):
        super().__init__(n_actions, seed)
        self.weights = list(METHOD_INIT_WEIGHTS if weights is None else weights)
        self.tie = tie_order(seed, n_actions, "param")
        self.stats: dict = {}
        if initial:
            for obs, rows in initial.items():
                store = []
                for total, count in rows:
                    mean = total / count if count else 0.0
                    store.append([float(total), int(count), mean])
                self.stats[obs] = store

    def _rows(self, obs):
        if obs not in self.stats:
            self.stats[obs] = [[0.0, 0, 0.0] for _ in range(self.n_actions)]
        return self.stats[obs]

    def _features(self, row):
        total, count, ema = row
        return (1.0, total / count if count else 0.0, ema if count else 0.0,
                1.0 if count == 0 else 0.0)

    def _score(self, features):
        return sum(weight * value for weight, value in zip(self.weights, features))

    def act(self, observation) -> int:
        rows = self._rows(observation)
        best = None
        for action in range(self.n_actions):
            score = self._score(self._features(rows[action]))
            key = (score, self.tie[action])
            if best is None or key > best[0]:
                best = (key, action)
        return best[1]

    def observe(self, observation, action: int, reward: int) -> None:
        rows = self._rows(observation)
        features = self._features(rows[action])
        prediction = 1.0 / (1.0 + math.exp(-self._score(features)))
        for index, value in enumerate(features):
            updated = self.weights[index] + METHOD_LR * (reward - prediction) * value
            self.weights[index] = min(5.0, max(-5.0, updated))
        row = rows[action]
        if row[1] == 0:
            row[2] = float(reward)
        else:
            row[2] = (1.0 - METHOD_EMA) * row[2] + METHOD_EMA * reward
        row[0] += reward
        row[1] += 1
        self.updates += 1


@dataclass(frozen=True)
class MethodPrior:
    """Learned scoring weights from train families only (no consequence table)."""

    weights: tuple[float, ...]
    episodes: int
    experiences: int
    updates: int
    cpu_us: float
    split: str

    @property
    def bytes(self) -> int:
        return len(self.weights) * 8


def learn_method(split: str = "train", seed: int = 0, train_families=TRAIN_FAMILIES,
                 episodes: int = TRAIN_EPISODES, ticks: int = TICKS,
                 actions: int = ACTIONS) -> MethodPrior:
    if split != "train":
        raise ValueError("the pre-life method is learned from train worlds only")
    train_families = tuple(train_families)
    if not train_families or any(f not in TRAIN_FAMILIES for f in train_families):
        raise ValueError(f"unknown train families; available: {', '.join(TRAIN_FAMILIES)}")
    if not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    begin = time.process_time_ns()
    weights, seen, updates = list(METHOD_INIT_WEIGHTS), 0, 0
    for family in train_families:
        for episode in range(episodes):
            problem = make_problem(split, family, 0, episode, ticks, actions)
            strategy = ParamStrategy(actions,
                                     derive_seed("skill-method-train-play", seed, family, episode),
                                     tuple(weights))
            _run_episode(problem, strategy, ticks)
            weights = list(strategy.weights)
            updates += strategy.updates
            seen += 1
    return MethodPrior(tuple(weights), seen, seen * ticks, updates,
                       (time.process_time_ns() - begin) / 1000.0, split)


def _method_arm_run(split: str, arm: str, seed: int, family: str, world: int,
                    prior: MethodPrior | None, knowledge: dict | None, episodes: int,
                    ticks: int, actions: int) -> dict:
    begin = time.process_time_ns()
    act_ns = 0
    value_updates = method_updates = replays = 0
    first_success = None
    threshold_episode = None
    returns = []
    if arm in ("method", "reset") and prior is None:
        raise ValueError(f"arm {arm!r} needs a train method prior")
    if arm == "knowledge" and knowledge is None:
        raise ValueError("knowledge arm needs a train consequence store")
    pre_life_experiences = pre_life_updates = pre_life_cpu_us = pre_life_bytes = 0
    if arm in ("method", "reset") and prior is not None:
        pre_life_experiences, pre_life_updates = prior.experiences, prior.updates
        pre_life_cpu_us, pre_life_bytes = prior.cpu_us, prior.bytes
    if arm == "knowledge" and knowledge is not None:
        pre_life_experiences, pre_life_updates = knowledge["experiences"], knowledge["updates"]
        pre_life_cpu_us, pre_life_bytes = knowledge["cpu_us"], knowledge["bytes"]
    weights = list(METHOD_INIT_WEIGHTS)
    if arm == "method" and prior is not None:
        weights = list(prior.weights)
    prior_keys = set(knowledge["store"]) if arm == "knowledge" and knowledge else set()
    knowledge_hits = 0
    for episode in range(episodes):
        problem = make_problem(split, family, world, episode, ticks, actions)
        play_seed = derive_seed("skill-method-play", seed, family, world, episode)
        if arm == "oracle":
            value, first_tick = _oracle_episode(problem, ticks)
        elif arm in ("memory", "recent", "random"):
            name = {"memory": "count_greedy", "recent": "recent_greedy",
                    "random": "random"}[arm]
            strategy = make_strategy(name, actions, play_seed)
            value, first_tick, spent = _run_episode(problem, strategy, ticks, measure=True)
            act_ns += spent
            value_updates += strategy.updates
        else:
            initial = knowledge["store"] if arm == "knowledge" and knowledge else None
            strategy = ParamStrategy(actions, play_seed, tuple(weights), initial)
            if arm == "knowledge":
                knowledge_hits += sum(problem.observation(t) in prior_keys
                                      for t in range(ticks))
            value, first_tick, spent = _run_episode(problem, strategy, ticks, measure=True)
            weights = list(strategy.weights)
            method_updates += strategy.updates
            value_updates += strategy.updates
            act_ns += spent
        returns.append(value)
        if first_tick is not None and first_success is None:
            first_success = episode * ticks + first_tick + 1
        if threshold_episode is None and value >= SUCCESS_RETURN:
            threshold_episode = episode + 1
    experiences = episodes * ticks
    reached = threshold_episode is not None
    episodes_to_threshold = threshold_episode if reached else episodes + 1
    experiences_to_threshold = (threshold_episode * ticks if reached
                                else (episodes + 1) * ticks + 1)
    prior_bytes = prior.bytes if arm == "method" and prior else 0
    knowledge_bytes = knowledge["bytes"] if arm == "knowledge" and knowledge else 0
    return {
        "arm": arm, "family": family, "world": world, "seed": seed,
        "ceiling": arm == "oracle", "prior_reset": arm == "reset",
        "experiences": experiences, "replays": replays,
        "meta_updates": 0, "value_updates": value_updates,
        "method_updates": method_updates,
        "pre_life_experiences": pre_life_experiences,
        "pre_life_updates": pre_life_updates, "pre_life_cpu_us": pre_life_cpu_us,
        "pre_life_bytes": pre_life_bytes,
        "first_success_experiences": first_success if first_success is not None
        else experiences + 1,
        "episodes_to_threshold": episodes_to_threshold,
        "experiences_to_threshold": experiences_to_threshold,
        "threshold_reached": reached,
        "return_all": sum(returns) / len(returns),
        "return_last4": sum(returns[-min(4, len(returns)):])
        / min(4, len(returns)),
        "knowledge_hits": knowledge_hits,
        "knowledge_facts": knowledge["facts"] if arm == "knowledge" and knowledge else 0,
        "knowledge_bytes": knowledge_bytes,
        "prior_bytes": prior_bytes, "state_bytes": prior_bytes + knowledge_bytes,
        "weights": [round(weight, 6) for weight in weights],
        "act_cpu_us": act_ns / 1000.0,
        "val_cpu_us": (time.process_time_ns() - begin) / 1000.0,
    }


def evaluate_method(split: str = "val", worlds: int = WORLDS, seeds=SEEDS,
                    train_episodes: int = TRAIN_EPISODES, val_episodes: int = VAL_EPISODES,
                    ticks: int = TICKS, actions: int = ACTIONS, commit: str = UNKNOWN,
                    dirty: str = UNKNOWN, image: str = UNKNOWN) -> dict:
    """Learn method weights on train families and transfer to held-out val families."""
    if split not in SPLITS or split == "test":
        raise ValueError("split must be train or val; the test split is refused")
    seeds = tuple(seeds)
    if (not isinstance(worlds, int) or worlds < 1 or not seeds
            or any(not isinstance(s, int) for s in seeds)):
        raise ValueError("worlds must be positive and seeds integers")
    if any(not isinstance(n, int) or n < 1 for n in (train_episodes, val_episodes, ticks)):
        raise ValueError("episode and tick counts must be positive integers")
    if not isinstance(actions, int) or actions < 2:
        raise ValueError("actions must be an integer >= 2")
    started = time.process_time_ns()
    priors, knowledge, training = {}, {}, []
    for seed in seeds:
        prior = learn_method("train", seed, episodes=train_episodes, ticks=ticks, actions=actions)
        facts = learn_knowledge("train", seed, episodes=train_episodes, ticks=ticks,
                                actions=actions)
        priors[seed], knowledge[seed] = prior, facts
        training.append({
            "seed": seed, "episodes": prior.episodes, "experiences": prior.experiences,
            "updates": prior.updates, "replays": 0, "cpu_us": prior.cpu_us,
            "bytes": prior.bytes, "weights": list(prior.weights),
            "knowledge_experiences": facts["experiences"],
            "knowledge_updates": facts["updates"], "knowledge_facts": facts["facts"],
            "knowledge_bytes": facts["bytes"], "knowledge_cpu_us": facts["cpu_us"]})
    rows = []
    for family in VAL_FAMILIES:
        for world in range(worlds):
            for seed in seeds:
                for arm in METHOD_ARMS:
                    prior = priors[seed] if arm in ("method", "reset") else None
                    saw_knowledge = knowledge.get(seed) if arm == "knowledge" else None
                    rows.append(_method_arm_run(split, arm, seed, family, world, prior,
                                                saw_knowledge, val_episodes, ticks, actions))
    summary, paired = [], []
    keys = ("first_success_experiences", "episodes_to_threshold", "experiences_to_threshold",
            "return_all", "return_last4", "experiences", "value_updates", "method_updates",
            "replays", "pre_life_experiences", "pre_life_updates", "pre_life_cpu_us",
            "pre_life_bytes", "knowledge_hits", "prior_bytes", "state_bytes",
            "act_cpu_us", "val_cpu_us")
    for family in VAL_FAMILIES:
        for arm in METHOD_ARMS:
            selected = [r for r in rows if r["family"] == family and r["arm"] == arm]
            fields = {key: _by_world(selected, key) for key in keys}
            summary.append({
                "family": family, "arm": arm, "ceiling": arm == "oracle",
                "worlds": len(fields["return_all"]),
                "threshold_reached_share": _mean(
                    list(_by_world(selected, "threshold_reached").values())),
                **{f"{key}_median": _median(list(values.values()))
                   for key, values in fields.items()},
                "return_all_spread": _spread(list(fields["return_all"].values())),
                "experiences_to_threshold_spread": _spread(
                    list(fields["experiences_to_threshold"].values()))})
        for current, reference in (("method", "fresh"), ("method", "memory"),
                                   ("method", "recent"), ("knowledge", "fresh"),
                                   ("knowledge", "memory"), ("method", "oracle")):
            paired.append(_paired(rows, family, current, reference))
    effects = {}
    for family in VAL_FAMILIES:
        entry = {}
        for name, current, reference in (("method_vs_fresh", "method", "fresh"),
                                         ("method_vs_memory", "method", "memory"),
                                         ("method_vs_recent", "method", "recent"),
                                         ("knowledge_vs_fresh", "knowledge", "fresh"),
                                         ("knowledge_vs_memory", "knowledge", "memory")):
            comp = next(p for p in paired if p["family"] == family
                        and p["current"] == current and p["reference"] == reference)
            reduction = comp["experience_relative_reduction"]["median"]
            share = comp["share_worlds_shorter"]
            return_diff = comp["return_all_difference"]["median"]
            entry[name] = {
                "median_relative_reduction": reduction, "share_worlds_shorter": share,
                "return_all_difference": return_diff,
                "material": bool(reduction is not None and share is not None
                                 and reduction >= EXPERIENCE_MIN_REDUCTION
                                 and share >= SHARE_WORLDS)
                or bool(return_diff is not None and return_diff >= EFFECT_MIN_DIFF),
                "criterion": {"min_relative_reduction": EXPERIENCE_MIN_REDUCTION,
                              "min_share_worlds": SHARE_WORLDS,
                              "return_diff_material": EFFECT_MIN_DIFF}}
        effects[family] = entry
    rates = {entry["arm"]: entry["return_all_median"] for entry in summary}
    method_rates = {a: v for a, v in rates.items() if a != "oracle"}
    return {
        "protocol": "method", "split": split, "worlds": worlds, "seeds": list(seeds),
        "train_families": list(TRAIN_FAMILIES), "val_families": list(VAL_FAMILIES),
        "arms": list(METHOD_ARMS), "actions": actions, "ticks": ticks,
        "val_episodes": val_episodes, "train_episodes": train_episodes,
        "success_return": SUCCESS_RETURN, "method_init_weights": list(METHOD_INIT_WEIGHTS),
        "method_lr": METHOD_LR, "method_ema": METHOD_EMA,
        "effect_min_diff": EFFECT_MIN_DIFF,
        "training": training, "results": rows, "summary": summary,
        "paired": paired, "effects": effects,
        "calibration": {"oracle_return": rates.get("oracle"),
                        "best_non_oracle": max(method_rates.values()) if method_rates else None,
                        "inconclusive": {key: abs(value) < EFFECT_MIN_DIFF
                                         for key, value in rates.items()
                                         if value is not None and key != "oracle"}},
        "manifest": {"commit": commit, "dirty": dirty, "image": image,
                     "python": platform.python_version()},
        "peak_rss_kib": _peak_rss_kib(),
        "evaluate_cpu_us": (time.process_time_ns() - started) / 1000.0,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.skill_meta", description=__doc__)
    parser.add_argument("--protocol", choices=("meta", "method"), default="meta")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=WORLDS)
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--train-episodes", type=int, default=TRAIN_EPISODES)
    parser.add_argument("--val-episodes", type=int, default=VAL_EPISODES)
    parser.add_argument("--ticks", type=int, default=TICKS)
    parser.add_argument("--actions", type=int, default=ACTIONS)
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    try:
        args = parser.parse_args(argv)
    except SystemExit as code:
        return int(code.code)
    try:
        seeds = tuple(int(part) for part in args.seeds.split(",") if part.strip())
        if not seeds:
            raise ValueError("seeds must not be empty")
        runner = evaluate_method if args.protocol == "method" else evaluate
        report = runner(args.split, args.worlds, seeds, args.train_episodes,
                        args.val_episodes, args.ticks, args.actions,
                        commit=args.commit, dirty=args.dirty, image=args.image)
    except ValueError as error:
        print(f"lab.skill_meta: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
