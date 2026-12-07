"""Train the GRU with actor-critic RL on E1, E2 or E2b and write a manifest.

``python -m training.rl_run --task e1|e2|e2b --delay N ... --out DIR`` writes only the policy
checkpoint and a manifest.  Data generation, rollout, update and evaluation are timed
separately; a rejected configuration or a non-finite result leaves no files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

UNKNOWN = "unknown"
TASKS = ("e1", "e2", "e2b")
INPUTS = 6
OUTPUTS = 4
HIDDEN = 64
ALLOWED_HIDDEN = (32, 64, 128, 256)

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.rl_run", description=__doc__)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--decisions", type=int,
                        help="E2b only: number of ticks that can be rewarded")
    parser.add_argument("--first", type=int, default=0,
                        help="E2b only: first tick that can be rewarded")
    parser.add_argument("--hidden", type=int, default=HIDDEN, choices=ALLOWED_HIDDEN)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--val-episodes", type=int, default=512)
    parser.add_argument("--target", type=float, default=0.95)
    parser.add_argument("--stop-at-target", action="store_true")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True)
    return parser

def _problem(args: argparse.Namespace) -> str | None:
    """The first configuration error, or None; checked before anything is created."""
    checks = (
        (args.hidden in ALLOWED_HIDDEN, f"hidden must be one of {ALLOWED_HIDDEN}"),
        (args.delay >= 0 and args.seed >= 0 and args.updates >= 1 and args.batch >= 1,
         "delay/seed must be non-negative and updates/batch positive"),
        (args.threads >= 1 and args.eval_every >= 1 and args.val_episodes >= 1,
         "threads/eval-every/val-episodes must be positive"),
        (math.isfinite(args.lr) and args.lr > 0 and math.isfinite(args.gamma)
         and 0 < args.gamma <= 1, "lr and gamma out of range"),
        (math.isfinite(args.entropy) and args.entropy >= 0 and math.isfinite(args.value_coef)
         and args.value_coef >= 0, "entropy/value-coef must be non-negative"),
        (math.isfinite(args.target) and 0 < args.target <= 1, "target must be in (0, 1]"),
        (args.decisions is None or (
            args.task == "e2b" and 1 <= args.decisions
            and args.first + args.decisions <= args.delay + 1
        ), "decisions requires --task e2b and must fit in the window"),
        (0 <= args.first <= args.delay if args.task == "e2b" else args.first == 0,
         "first requires --task e2b and must be in 0..delay"),
    )
    return next((message for ok, message in checks if not ok), None)

def _parameter_count(weights: dict) -> int:
    """Number of learned numbers in the exported policy."""
    return int(sum(array.size for array in weights.values()))


def _measure(args: argparse.Namespace) -> tuple[dict, dict]:
    """Run the training loop and return ``(manifest, weights)``; writes nothing."""
    from bench import run as bench_run

    bench_run._configure_numpy_threads(args.threads)
    import numpy as np
    import torch

    from training import init, rl, rl_env

    torch.set_num_threads(args.threads)
    versions = {"numpy": np.__version__, "torch": torch.__version__}
    weights = init.init_weights(args.seed, INPUTS, OUTPUTS, args.hidden)
    net = rl.ActorCritic(weights)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    hyper = {"gamma": args.gamma, "entropy": args.entropy, "value_coef": args.value_coef}

    # One warmup on a copy; it changes neither the weights nor the optimizer state.
    warm_net = rl.ActorCritic(weights)
    warm_optimizer = torch.optim.Adam(warm_net.parameters(), lr=args.lr)
    warm_x, warm_score = rl_env.batch(
        args.task, "train", args.seed * 10_000_000, args.batch, args.delay,
        decisions=args.decisions, first=args.first,
    )
    warm_actions = rl.rollout(warm_net, warm_x, torch.Generator().manual_seed(args.seed))
    rl.update(warm_net, warm_optimizer, warm_x, warm_actions, warm_score(warm_actions), **hyper)
    del warm_net, warm_optimizer

    env_s = rollout_s = update_s = eval_s = 0.0
    total_start, cpu_start = time.perf_counter(), time.process_time()
    started = time.perf_counter()
    val_x, val_score = rl_env.batch(
        args.task, "val", 0, args.val_episodes, args.delay,
        decisions=args.decisions, first=args.first,
    )
    val_symbols = rl_env.visible_symbols(val_x) if args.task == "e2b" else None
    eval_s += time.perf_counter() - started
    curve: list[dict] = []
    target_reached: int | None = None

    def evaluate(update: int) -> float:
        nonlocal eval_s
        started = time.perf_counter()
        actions, entropy = rl.greedy(net, val_x)
        reward = float(val_score(actions).mean())
        eval_s += time.perf_counter() - started
        entry = {
            "update": update, "val_reward": reward, "entropy": entropy,
            "episodes": update * args.batch, "wall_s": env_s + rollout_s + update_s,
        }
        if val_symbols is not None:
            entry["val_all_tick_accuracy"] = float((actions == val_symbols).mean())
        curve.append(entry)
        return reward

    reward = evaluate(0)
    target_reached = 0 if reward >= args.target else None
    updates_done = 0
    for update in range(1, args.updates + 1):
        if args.stop_at_target and target_reached is not None:
            break
        started = time.perf_counter()
        x, score = rl_env.batch(
            args.task, "train",
            args.seed * 10_000_000 + (update - 1) * args.batch, args.batch, args.delay,
            decisions=args.decisions, first=args.first,
        )
        env_s += time.perf_counter() - started
        started = time.perf_counter()
        actions = rl.rollout(net, x, generator)
        rollout_s += time.perf_counter() - started
        started = time.perf_counter()
        rl.update(net, optimizer, x, actions, score(actions), **hyper)
        update_s += time.perf_counter() - started
        updates_done = update
        if update % args.eval_every == 0 or update == args.updates:
            reward = evaluate(update)
            if target_reached is None and reward >= args.target:
                target_reached = update

    ticks = args.delay + (2 if args.task == "e1" else 1)
    episodes = updates_done * args.batch
    env_steps = episodes * ticks
    training_s = env_s + rollout_s + update_s
    manifest = {
        "commit": args.commit, "dirty": args.dirty, "image": args.image,
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu_model": bench_run._cpu_model(), "mem_total_kib": bench_run._mem_total_kib(),
        "versions": versions,
        "config": {
            "task": args.task, "delay": args.delay, "decisions": args.decisions,
            "first": args.first, "hidden": args.hidden,
            "seed": args.seed, "updates": args.updates,
            "batch": args.batch, "lr": args.lr, "gamma": args.gamma, "entropy": args.entropy,
            "value_coef": args.value_coef, "threads": args.threads,
            "eval_every": args.eval_every, "val_episodes": args.val_episodes,
            "data_start": args.seed * 10_000_000,
            "target": args.target, "stop_at_target": bool(args.stop_at_target),
        },
        "parameters": _parameter_count(weights),
        "trained_parameters": sum(parameter.numel() for parameter in net.parameters()),
        "state_bytes": 4 * args.hidden,
        "effective_threads": int(torch.get_num_threads()),
        "updates_done": updates_done, "episodes": episodes, "env_steps": env_steps,
        "env_wall_s": env_s, "rollout_wall_s": rollout_s,
        "update_wall_s": update_s, "eval_wall_s": eval_s,
        "cpu_s": time.process_time() - cpu_start,
        "total_wall_s": time.perf_counter() - total_start,
        "env_steps_per_s": env_steps / training_s if training_s > 0 else 0.0,
        "peak_rss_kib": bench_run._peak_rss_kib(), "curve": curve,
        "target_reached_update": target_reached,
        "episodes_to_target": None if target_reached is None else target_reached * args.batch,
        "final_val_reward": curve[-1]["val_reward"],
        **({"final_val_all_tick_accuracy": curve[-1]["val_all_tick_accuracy"]}
           if args.task == "e2b" else {}),
    }
    return manifest, net.policy_weights()

def _write(manifest: dict, weights: dict, out: Path) -> None:
    """Write checkpoint and manifest only after both serialize; never leave one alone."""
    from runtime import checkpoint

    out.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=out, prefix=".checkpoint-", suffix=".npz")
    os.close(handle)
    try:
        checkpoint.save(temporary, weights)
        manifest["checkpoint_sha256"] = hashlib.sha256(Path(temporary).read_bytes()).hexdigest()
        text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
        os.replace(temporary, out / "checkpoint.npz")
        (out / "manifest.json").write_text(text, encoding="utf-8")
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return an exit code; a failed run leaves no manifest or checkpoint."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    problem = _problem(args)
    if problem is not None:
        print(f"training.rl_run: {problem}", file=sys.stderr)
        return 2
    try:
        manifest, weights = _measure(args)
        _write(manifest, weights, Path(args.out))
    except Exception as error:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.rl_run: no manifest written: {error}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
