"""Small Stream-X pilot on E2: per-transition online RL without a replay buffer.

Compares a Stream-AC-style online learner (ObGD eligibility traces, sparse initialisation,
layer norm) with the existing GRU actor-critic from ``training.rl``, a simple tabular control
and a scripted ceiling. Only ``--split val`` is accepted; each arm/seed runs in a fresh
worker subprocess so its CPU and peak RSS are isolated.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from training import model, rl, rl_env

INPUTS, OUTPUTS, STREAM_HIDDEN, BATCH = 6, 4, 32, 64
GAMMA, ENTROPY, DATA_BASE = 0.99, 0.01, 1_000_000
ARMS = ("stream_x", "ours_rl", "simple_tabular", "scripted_ceiling")
ROOT = pathlib.Path(__file__).resolve().parents[1]


class ObGD(torch.optim.Optimizer):
    """ObGD from the Stream-X reference implementation (eligibility traces + step norm)."""

    def __init__(self, params, lr=1.0, gamma=0.99, lamda=0.8, kappa=2.0):
        super().__init__(params, dict(lr=lr, gamma=gamma, lamda=lamda, kappa=kappa))

    def step(self, delta, reset=False):
        z_sum = 0.0
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["eligibility_trace"] = torch.zeros_like(p.data)
                e = state["eligibility_trace"]
                e.mul_(group["gamma"] * group["lamda"]).add_(p.grad, alpha=1.0)
                z_sum += e.abs().sum().item()
        delta_bar = max(abs(float(delta)), 1.0)
        for group in self.param_groups:
            lr = group["lr"]
            dot_product = delta_bar * z_sum * lr * group["kappa"]
            step_size = lr / dot_product if dot_product > 1 else lr
            with torch.no_grad():
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    e = self.state[p]["eligibility_trace"]
                    p.add_(e, alpha=-step_size * float(delta))
                    if reset:
                        e.zero_()


def _sparse_init(linear: torch.nn.Linear, generator: torch.Generator, sparsity: float = 0.9) -> None:
    with torch.no_grad():
        fan_out, fan_in = linear.weight.shape
        bound = math.sqrt(1.0 / fan_in)
        linear.weight.uniform_(-bound, bound, generator=generator)
        zeros = min(int(math.ceil(sparsity * fan_in)), fan_in - 1)
        for row in range(fan_out):
            order = torch.randperm(fan_in, generator=generator)
            linear.weight[row, order[:zeros]] = 0.0
        if linear.bias is not None:
            linear.bias.zero_()


class _MLP(torch.nn.Module):
    """Two hidden layers with layer norm and leaky ReLU, as in the reference actor/critic."""

    def __init__(self, generator: torch.Generator, outputs: int, hidden: int = STREAM_HIDDEN):
        super().__init__()
        self.fc1 = torch.nn.Linear(INPUTS, hidden)
        self.fc2 = torch.nn.Linear(hidden, hidden)
        self.out = torch.nn.Linear(hidden, outputs)
        for layer in (self.fc1, self.fc2, self.out):
            _sparse_init(layer, generator)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.leaky_relu(F.layer_norm(self.fc1(x), (self.fc1.out_features,)))
        x = F.leaky_relu(F.layer_norm(self.fc2(x), (self.fc2.out_features,)))
        return self.out(x)


def _sample(obs) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(obs, dtype=np.float32)).reshape(1, -1)


class StreamAC(torch.nn.Module):
    """Feedforward actor-critic with per-transition ObGD updates and no replay buffer."""

    def __init__(self, seed: int, hidden: int = STREAM_HIDDEN, lr: float = 1.0,
                 gamma: float = GAMMA, lamda: float = 0.8, kappa_policy: float = 3.0,
                 kappa_value: float = 2.0) -> None:
        super().__init__()
        self.gamma = gamma
        generator = torch.Generator().manual_seed(seed)
        self.actor = _MLP(generator, OUTPUTS, hidden)
        self.critic = _MLP(generator, 1, hidden)
        self.actor_optimizer = ObGD(self.actor.parameters(), lr, gamma, lamda, kappa_policy)
        self.critic_optimizer = ObGD(self.critic.parameters(), lr, gamma, lamda, kappa_value)

    def sample(self, observation, generator: torch.Generator) -> int:
        with torch.no_grad():
            probs = torch.softmax(self.actor(_sample(observation)), dim=-1)[0]
            return int(torch.multinomial(probs, 1, generator=generator).item())

    def update_params(self, s, a, r, s_prime, done: bool, entropy_coeff: float = ENTROPY) -> float:
        s_t, sp_t = _sample(s), _sample(s_prime)
        v_s = self.critic(s_t).reshape(())
        v_prime = self.critic(sp_t).reshape(())
        delta = float(r) + self.gamma * v_prime * (0.0 if done else 1.0) - v_s
        probs = torch.softmax(self.actor(s_t), dim=-1)
        dist = torch.distributions.Categorical(probs=probs)
        log_prob = -dist.log_prob(torch.tensor([int(a)], dtype=torch.long)).sum()
        entropy = -entropy_coeff * dist.entropy().sum() * float(torch.sign(delta).item())
        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()
        (-v_s).backward()
        (log_prob + entropy).backward()
        value = float(delta.detach().item())
        self.actor_optimizer.step(value, reset=done)
        self.critic_optimizer.step(value, reset=done)
        return value

    def trace_entries(self) -> int:
        total = 0
        for optimizer in (self.actor_optimizer, self.critic_optimizer):
            for group in optimizer.param_groups:
                for p in group["params"]:
                    trace = optimizer.state.get(p, {}).get("eligibility_trace")
                    if trace is not None:
                        total += int(trace.numel())
        return total


def _evaluate_stream(agent: StreamAC, val_x, val_score) -> tuple[float, float]:
    with torch.no_grad():
        inputs = torch.as_tensor(np.ascontiguousarray(val_x.reshape(-1, INPUTS), dtype=np.float32))
        logits = agent.actor(inputs)
        log_probs = torch.log_softmax(logits, dim=-1)
        entropy = float(-(log_probs.exp() * log_probs).sum(-1).mean())
        actions = logits.argmax(-1).reshape(val_x.shape[:2]).numpy().astype(np.int64)
    return float(val_score(actions).mean()), entropy


class Tabular:
    """Simple epsilon-greedy tabular control updated on E2's credited first-tick pair."""

    def __init__(self, seed: int, alpha: float = 0.2, epsilon: float = 0.1) -> None:
        self.q = np.zeros((OUTPUTS, OUTPUTS), dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self.alpha, self.epsilon = alpha, epsilon

    @staticmethod
    def _symbol(observation) -> int:
        return int(np.argmax(np.asarray(observation)[:OUTPUTS]))

    def act(self, observation) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(OUTPUTS))
        return self.greedy(observation)

    def greedy(self, observation) -> int:
        return int(np.argmax(self.q[self._symbol(observation)]))

    def update(self, observation, action, reward) -> None:
        s = self._symbol(observation)
        self.q[s, action] += self.alpha * (float(reward) - self.q[s, action])


class ScriptedReactive:
    """Marked scripted ceiling: copies the visible symbol to the action (not an agent)."""

    @staticmethod
    def act(observation) -> int:
        return int(np.argmax(np.asarray(observation)[:OUTPUTS]))

    def greedy(self, observation) -> int:
        return self.act(observation)


def _milestones(episodes: int, eval_every: int) -> list[int]:
    milestones = list(range(eval_every, episodes + 1, eval_every))
    if not milestones or milestones[-1] != episodes:
        milestones.append(episodes)
    return milestones


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _data_start(seed: int) -> int:
    return DATA_BASE + seed * 10_000_000


def _row(seed, agent, control, episodes, env_steps, updates, train_wall_s, train_cpu_s,
         env_wall_s, action_wall_s, update_wall_s, eval_wall_s, eval_cpu_s,
         params, trace_entries, reward, curve=None, **extra) -> dict:
    row = {
        "seed": seed, "agent": agent, "control": control,
        "episodes": episodes, "env_steps": env_steps, "replays": 0, "updates": updates,
        "train_wall_s": train_wall_s, "train_cpu_s": train_cpu_s,
        "env_wall_s": env_wall_s, "action_wall_s": action_wall_s,
        "update_wall_s": update_wall_s, "eval_wall_s": eval_wall_s, "eval_cpu_s": eval_cpu_s,
        "update_us": 1e6 * update_wall_s / updates if updates else 0.0,
        "action_us_per_step": 1e6 * action_wall_s / env_steps if env_steps else 0.0,
        "params": params, "trace_entries": trace_entries,
        "pid": os.getpid(), "isolated": True, "scripted": False, "privileged": False,
        "peak_rss_kib": _peak_rss_kib(), "final_val_reward": reward,
    }
    if curve is not None:
        row["curve"] = curve
    row.update(extra)
    return row


def _stream_row(args, split: str, seed: int) -> dict:
    agent = StreamAC(seed)
    generator = torch.Generator().manual_seed(seed)
    milestones = _milestones(args.episodes, args.eval_every)
    env_s = action_s = update_s = eval_wall = eval_cpu = 0.0
    episodes = env_steps = updates = 0

    t0, c0 = time.perf_counter(), time.process_time()
    val_x, val_score = rl_env.batch(args.task, split, 0, args.val_episodes, args.delay)
    eval_wall += time.perf_counter() - t0
    eval_cpu += time.process_time() - c0
    t0, c0 = time.perf_counter(), time.process_time()
    reward, entropy = _evaluate_stream(agent, val_x, val_score)
    eval_wall += time.perf_counter() - t0
    eval_cpu += time.process_time() - c0
    curve = [{"episodes": 0, "val_reward": reward, "entropy": entropy}]
    next_index = 0

    train_t0, train_c0 = time.perf_counter(), time.process_time()
    loop_eval_wall = loop_eval_cpu = 0.0
    for episode in range(args.episodes):
        t0 = time.perf_counter()
        x, score = rl_env.batch(args.task, split, _data_start(seed) + episode, 1, args.delay)
        env_s += time.perf_counter() - t0
        ticks = x.shape[0]
        actions = np.zeros((ticks, 1), dtype=np.int64)
        for tick in range(ticks):
            observation = x[tick, 0]
            t0 = time.perf_counter()
            action = agent.sample(observation, generator)
            action_s += time.perf_counter() - t0
            actions[tick, 0] = action
            if tick + 1 < ticks:
                reward_tick, next_observation, done = 0.0, x[tick + 1, 0], False
            else:
                reward_tick = float(score(actions)[0])
                next_observation = np.zeros(INPUTS, dtype=np.float32)
                done = True
            t0 = time.perf_counter()
            agent.update_params(observation, action, reward_tick, next_observation, done)
            update_s += time.perf_counter() - t0
            updates += 1
            env_steps += 1
        episodes += 1
        while next_index < len(milestones) and episodes >= milestones[next_index]:
            t0, c0 = time.perf_counter(), time.process_time()
            reward, entropy = _evaluate_stream(agent, val_x, val_score)
            wall, cpu = time.perf_counter() - t0, time.process_time() - c0
            eval_wall += wall
            eval_cpu += cpu
            loop_eval_wall += wall
            loop_eval_cpu += cpu
            curve.append({"episodes": episodes, "val_reward": reward, "entropy": entropy})
            next_index += 1

    train_wall = (time.perf_counter() - train_t0) - loop_eval_wall
    train_cpu = (time.process_time() - train_c0) - loop_eval_cpu
    return _row(
        seed, "stream_x", "method", episodes, env_steps, updates, train_wall, train_cpu,
        env_s, action_s, update_s, eval_wall, eval_cpu,
        int(sum(p.numel() for p in agent.parameters())), agent.trace_entries(),
        curve[-1]["val_reward"], curve=curve,
    )


def _ours_row(args, split: str, seed: int) -> dict:
    net = rl.make_net(seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    generator = torch.Generator().manual_seed(seed)
    milestones = _milestones(args.episodes, args.eval_every)
    env_s = rollout_s = update_s = eval_wall = eval_cpu = 0.0
    episodes = env_steps = updates = 0

    t0, c0 = time.perf_counter(), time.process_time()
    val_x, val_score = rl_env.batch(args.task, split, 0, args.val_episodes, args.delay)
    eval_wall += time.perf_counter() - t0
    eval_cpu += time.process_time() - c0

    def greedy_eval() -> tuple[float, float]:
        actions, entropy = rl.greedy(net, val_x)
        return float(val_score(actions).mean()), entropy

    t0, c0 = time.perf_counter(), time.process_time()
    reward, entropy = greedy_eval()
    eval_wall += time.perf_counter() - t0
    eval_cpu += time.process_time() - c0
    curve = [{"episodes": 0, "val_reward": reward, "entropy": entropy}]
    next_index = 0

    train_t0, train_c0 = time.perf_counter(), time.process_time()
    loop_eval_wall = loop_eval_cpu = 0.0
    while episodes < args.episodes:
        size = min(BATCH, args.episodes - episodes)
        t0 = time.perf_counter()
        x, score = rl_env.batch(args.task, split, _data_start(seed) + episodes, size, args.delay)
        env_s += time.perf_counter() - t0
        t0 = time.perf_counter()
        actions = rl.rollout(net, x, generator)
        rollout_s += time.perf_counter() - t0
        t0 = time.perf_counter()
        rl.update(net, optimizer, x, actions, score(actions), gamma=GAMMA,
                  entropy=ENTROPY, value_coef=0.5)
        update_s += time.perf_counter() - t0
        updates += 1
        episodes += size
        env_steps += size * x.shape[0]
        while next_index < len(milestones) and episodes >= milestones[next_index]:
            if curve[-1]["episodes"] != episodes:
                t0, c0 = time.perf_counter(), time.process_time()
                reward, entropy = greedy_eval()
                wall, cpu = time.perf_counter() - t0, time.process_time() - c0
                eval_wall += wall
                eval_cpu += cpu
                loop_eval_wall += wall
                loop_eval_cpu += cpu
                curve.append({"episodes": episodes, "val_reward": reward, "entropy": entropy})
            next_index += 1

    train_wall = (time.perf_counter() - train_t0) - loop_eval_wall
    train_cpu = (time.process_time() - train_c0) - loop_eval_cpu
    return _row(
        seed, "ours_rl", "baseline_ours", episodes, env_steps, updates, train_wall, train_cpu,
        env_s, rollout_s, update_s, eval_wall, eval_cpu,
        int(sum(p.numel() for p in net.parameters())), 0, curve[-1]["val_reward"], curve=curve,
    )


def _reactive_row(args, split: str, seed: int, scripted: bool) -> dict:
    learner = ScriptedReactive() if scripted else Tabular(seed)
    env_s = action_s = update_s = eval_wall = eval_cpu = 0.0
    episodes = env_steps = updates = 0

    t0, c0 = time.perf_counter(), time.process_time()
    val_x, val_score = rl_env.batch(args.task, split, 0, args.val_episodes, args.delay)
    eval_wall += time.perf_counter() - t0
    eval_cpu += time.process_time() - c0

    train_t0, train_c0 = time.perf_counter(), time.process_time()
    for episode in range(args.episodes):
        t0 = time.perf_counter()
        x, score = rl_env.batch(args.task, split, _data_start(seed) + episode, 1, args.delay)
        env_s += time.perf_counter() - t0
        ticks = x.shape[0]
        actions = np.zeros((ticks, 1), dtype=np.int64)
        first_observation = first_action = None
        reward_tick = 0.0
        for tick in range(ticks):
            observation = x[tick, 0]
            t0 = time.perf_counter()
            action = learner.act(observation)
            action_s += time.perf_counter() - t0
            actions[tick, 0] = action
            if tick == 0:
                first_observation, first_action = observation, action
            if tick + 1 == ticks:
                reward_tick = float(score(actions)[0])
        if not scripted:
            t0 = time.perf_counter()
            learner.update(first_observation, first_action, reward_tick)
            update_s += time.perf_counter() - t0
            updates += 1
        episodes += 1
        env_steps += ticks

    train_wall = time.perf_counter() - train_t0
    train_cpu = time.process_time() - train_c0
    t0, c0 = time.perf_counter(), time.process_time()
    val_actions = np.empty(val_x.shape[:2], dtype=np.int64)
    for tick in range(val_x.shape[0]):
        for index in range(val_x.shape[1]):
            val_actions[tick, index] = learner.greedy(val_x[tick, index])
    reward = float(val_score(val_actions).mean())
    eval_wall += time.perf_counter() - t0
    eval_cpu += time.process_time() - c0
    return _row(
        seed, "scripted_ceiling" if scripted else "simple_tabular",
        "marked_ceiling_scripted" if scripted else "simple",
        episodes, env_steps, updates, train_wall, train_cpu,
        env_s, action_s, update_s, eval_wall, eval_cpu,
        0 if scripted else int(learner.q.size), 0, reward,
        scripted=scripted, privileged=False,
    )


def _arm_row(args, arm: str, seed: int) -> dict:
    torch.set_num_threads(args.threads)
    if arm == "stream_x":
        return _stream_row(args, args.split, seed)
    if arm == "ours_rl":
        return _ours_row(args, args.split, seed)
    if arm == "simple_tabular":
        return _reactive_row(args, args.split, seed, scripted=False)
    return _reactive_row(args, args.split, seed, scripted=True)


def _spawn(args: argparse.Namespace, arm: str, seed: int) -> dict:
    command = [
        sys.executable, "-m", "training.stream_x", "--worker", "--arm", arm,
        "--seed", str(seed), "--split", args.split, "--task", args.task,
        "--delay", str(args.delay), "--episodes", str(args.episodes),
        "--eval-every", str(args.eval_every), "--val-episodes", str(args.val_episodes),
        "--threads", str(args.threads),
    ]
    result = subprocess.run(command, capture_output=True, text=True, cwd=str(ROOT))
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"worker failed: {result.returncode}")
    return json.loads(result.stdout)


def _measure(args: argparse.Namespace) -> dict:
    rows = [_spawn(args, arm, seed) for seed in args.seeds for arm in ARMS]
    return {
        "python": platform.python_version(),
        "versions": {"numpy": np.__version__, "torch": torch.__version__},
        "config": {
            "split": args.split, "task": args.task, "delay": args.delay,
            "episodes": args.episodes, "eval_every": args.eval_every,
            "val_episodes": args.val_episodes, "seeds": list(args.seeds),
            "threads": args.threads, "data_start": DATA_BASE,
            "isolation": "fresh worker subprocess per arm and seed",
            "gamma": GAMMA, "entropy": ENTROPY,
            "stream": {"hidden": STREAM_HIDDEN, "lr": 1.0, "lamda": 0.8,
                       "kappa_policy": 3.0, "kappa_value": 2.0, "sparsity": 0.9},
            "ours": {"hidden": model.HIDDEN, "lr": 0.01, "batch": BATCH, "value_coef": 0.5},
            "simple": {"alpha": 0.2, "epsilon": 0.1},
        },
        "rows": rows,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.stream_x", description=__doc__)
    parser.add_argument("--split", required=True, help="only val is accepted; test is rejected")
    parser.add_argument("--task", default="e2", choices=("e2",))
    parser.add_argument("--delay", type=int, default=15)
    parser.add_argument("--episodes", type=int, default=3200)
    parser.add_argument("--eval-every", type=int, default=64)
    parser.add_argument("--val-episodes", type=int, default=512)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    return parser


def _problem(args: argparse.Namespace) -> str | None:
    if args.split != "val":
        return f"only --split val is allowed; {args.split!r} is rejected"
    if args.task not in ("e2",):
        return f"unsupported task {args.task!r}"
    if args.delay < 0 or args.episodes < 1 or args.eval_every < 1 or args.val_episodes < 1:
        return "delay must be non-negative and episodes/eval-every/val-episodes positive"
    if args.threads < 1:
        return "threads must be positive"
    if args.worker:
        if args.arm not in ARMS or args.seed is None or args.seed < 0:
            return "worker requires --arm and a non-negative --seed"
        return None
    if not args.seeds or any(seed < 0 for seed in args.seeds):
        return "seeds must be present and non-negative"
    return None


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    problem = _problem(args)
    if problem is not None:
        print(f"training.stream_x: {problem}", file=sys.stderr)
        return 2
    try:
        if args.worker:
            row = _arm_row(args, args.arm, args.seed)
            print(json.dumps(row, sort_keys=True, allow_nan=False))
        else:
            manifest = _measure(args)
            print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    except Exception as error:  # noqa: BLE001 - the CLI must not print a traceback
        print(f"training.stream_x: no manifest: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
