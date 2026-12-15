"""Train the explicit-memory GRU-64 on E1 in PyTorch and write an ``ala-grumem`` checkpoint.

``python -m training.mem_run --variant 5a|5b --delay N ... --out DIR`` trains variant 5a (fixed
cue write, no write parameters) or 5b (learned scalar gate) with observations, actions and
rewards only: the trainer never receives a memory target.  It writes ``DIR/checkpoint.npz`` and
``DIR/manifest.json``; a bad configuration or a non-finite result leaves no manifest and no
checkpoint and prints no traceback.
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
VARIANTS = ("5a", "5b")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.mem_run", description=__doc__)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--data-start", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--val-episodes", type=int, default=512)
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--pre-export", metavar="PATH",
                        help="also save the raw PyTorch state dict before export")
    parser.add_argument("--out", required=True, help="output directory")
    return parser


def _problem(args: argparse.Namespace) -> str | None:
    """The first configuration error, or None; checked before anything is created."""
    if args.delay < 0 or args.seed < 0 or args.data_start < 0:
        return "delay, seed and data-start must be non-negative"
    if args.updates < 1 or args.batch < 1:
        return "updates and batch must be positive"
    if args.threads < 1 or args.eval_every < 1 or args.val_episodes < 1:
        return "threads, eval-every and val-episodes must be positive"
    if not math.isfinite(args.lr) or args.lr <= 0:
        return "lr must be a positive finite number"
    return None


def _weights_sha256(weights: dict) -> str:
    """SHA-256 over every array, its name, shape and dtype (no NumPy import needed)."""
    digest = hashlib.sha256()
    for key in sorted(weights):
        array = weights[key]
        digest.update(f"{key}:{array.shape}:{array.dtype}:".encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _save_pre_export(net, path: str) -> None:
    """Save ``net``'s raw PyTorch parameters before the checkpoint export."""
    import torch

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=".pre-export-", suffix=".pt")
    os.close(handle)
    try:
        torch.save(net.state_dict(), temporary)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _measure(args: argparse.Namespace) -> tuple[dict, dict]:
    """Run the training loop and return ``(manifest, weights)``; writes only ``--pre-export``."""
    from bench import run as bench_run

    bench_run._configure_numpy_threads(args.threads)
    import numpy as np
    import torch

    from runtime import memory
    from training import data, init, mem_model

    torch.set_num_threads(args.threads)
    weights = init.init_weights(args.seed, memory.INPUTS, memory.OUTPUTS)
    if args.variant == "5b":
        mem_model.add_gate_weights(weights, args.seed)
    net = mem_model.from_weights(weights, args.variant)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)

    data_ns = update_wall_ns = update_cpu_ns = eval_ns = 0
    updates_done = 0
    last_loss = None
    curve: list[dict] = []

    started = time.perf_counter_ns()
    val_x, val_targets = data.batch("val", 0, args.val_episodes, args.delay)
    data_ns += time.perf_counter_ns() - started
    val_inputs = torch.from_numpy(np.ascontiguousarray(val_x, np.float32))

    def evaluate(update: int) -> float:
        nonlocal eval_ns
        started = time.perf_counter_ns()
        with torch.no_grad():
            logits = net(val_inputs)[0][-1].numpy()
        accuracy = float(np.mean(logits.argmax(axis=1) == val_targets))
        eval_ns += time.perf_counter_ns() - started
        curve.append({"update": update, "train_loss": last_loss, "val_accuracy": accuracy})
        return accuracy

    evaluate(0)
    for update in range(1, args.updates + 1):
        started = time.perf_counter_ns()
        x, targets = data.batch(
            "train", args.data_start + (update - 1) * args.batch, args.batch, args.delay
        )
        data_ns += time.perf_counter_ns() - started
        inputs = torch.from_numpy(np.ascontiguousarray(x, np.float32))
        target = torch.from_numpy(np.ascontiguousarray(targets, np.int64))
        wall_start, cpu_start = time.perf_counter_ns(), time.process_time_ns()
        logits = net(inputs)[0][-1]
        loss = torch.nn.functional.cross_entropy(logits, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        update_wall_ns += time.perf_counter_ns() - wall_start
        update_cpu_ns += time.process_time_ns() - cpu_start
        updates_done = update
        last_loss = float(loss.item())
        if not math.isfinite(last_loss):
            raise ValueError("training loss is not finite")
        if update % args.eval_every == 0 or update == args.updates:
            evaluate(update)

    update_wall_s = update_wall_ns / 1e9
    manifest = {
        "commit": args.commit,
        "dirty": args.dirty,
        "image": args.image,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {"numpy": np.__version__, "torch": torch.__version__},
        "config": {
            "variant": args.variant,
            "delay": args.delay,
            "inputs": memory.INPUTS,
            "outputs": memory.OUTPUTS,
            "hidden": memory.HIDDEN,
            "memory": memory.MEMORY,
            "seed": args.seed,
            "updates": args.updates,
            "batch": args.batch,
            "data_start": args.data_start,
            "lr": args.lr,
            "threads": args.threads,
            "eval_every": args.eval_every,
            "val_episodes": args.val_episodes,
        },
        "effective_threads": int(torch.get_num_threads()),
        "parameters": int(sum(parameter.numel() for parameter in net.parameters())),
        "memory_bytes": int(memory.MEMORY * np.dtype(np.float32).itemsize),
        "init_weights_sha256": _weights_sha256(weights),
        "updates_done": updates_done,
        "update_wall_s": update_wall_s,
        "update_cpu_s": update_cpu_ns / 1e9,
        "data_wall_s": data_ns / 1e9,
        "eval_wall_s": eval_ns / 1e9,
        "updates_per_s": updates_done / update_wall_s if update_wall_s > 0 else 0.0,
        "peak_rss_kib": bench_run._peak_rss_kib(),
        "curve": curve,
        "final_val_accuracy": curve[-1]["val_accuracy"],
    }
    if args.pre_export is not None:
        _save_pre_export(net, args.pre_export)
    return manifest, mem_model.to_weights(net)


def _write(manifest: dict, weights: dict, out: Path) -> None:
    """Write checkpoint and manifest only after both serialize; never leave one alone."""
    from runtime import memory

    out.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=out, prefix=".checkpoint-", suffix=".npz")
    os.close(handle)
    try:
        memory.save(temporary, weights)
        manifest["checkpoint_sha256"] = hashlib.sha256(
            Path(temporary).read_bytes()
        ).hexdigest()
        text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
        os.replace(temporary, out / "checkpoint.npz")
        (out / "manifest.json").write_text(text, encoding="utf-8")
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI; a failed run leaves no manifest and no checkpoint."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    problem = _problem(args)
    if problem is not None:
        print(f"training.mem_run: {problem}", file=sys.stderr)
        return 2
    try:
        manifest, weights = _measure(args)
        _write(manifest, weights, Path(args.out))
    except ValueError as error:
        print(f"training.mem_run: no manifest written: {error}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.mem_run: failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
