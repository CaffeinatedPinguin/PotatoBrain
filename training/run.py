"""Train the E1 cue-recall GRU in NumPy or PyTorch and write a manifest.

``python -m training.run --backend numpy|torch ... --out DIR`` trains on ``train`` batches of
``batch`` episodes, validates on a fixed ``val`` batch and writes ``DIR/checkpoint.npz`` and
``DIR/manifest.json``. Only ``trainer.update`` is timed as an update; data generation and
evaluation are timed separately. The NumPy backend never imports torch and sets its thread
environment before NumPy is imported. A NaN/Inf result or a bad configuration exits non-zero
without a manifest, a checkpoint or a traceback.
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
BACKENDS = ("numpy", "torch")
OUTPUTS = 4
HIDDEN = 64
ALLOWED_HIDDEN = (32, 64, 128, 256)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.run", description=__doc__)
    parser.add_argument("--backend", required=True, choices=BACKENDS)
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--inputs", type=int, default=6)
    parser.add_argument("--hidden", type=int, default=HIDDEN,
                        choices=ALLOWED_HIDDEN)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--data-start", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--val-episodes", type=int, default=512)
    parser.add_argument("--target", type=float, default=0.99)
    parser.add_argument("--stop-at-target", action="store_true")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output directory")
    return parser


def _problem(args: argparse.Namespace) -> str | None:
    """The first configuration error, or None; checked before anything is created."""
    if args.delay < 0:
        return "delay must be non-negative"
    if args.inputs < 6:
        return "inputs must be at least 6"
    if args.hidden not in ALLOWED_HIDDEN:
        return f"hidden must be one of {ALLOWED_HIDDEN}"
    if args.backend == "numpy" and args.hidden != HIDDEN:
        return "the numpy backend is the frozen reference and supports hidden 64 only"
    if args.updates < 1:
        return "updates must be at least 1"
    if args.batch < 1:
        return "batch must be at least 1"
    if args.data_start < 0:
        return "data-start must be non-negative"
    if args.threads < 1:
        return "threads must be at least 1"
    if args.eval_every < 1:
        return "eval-every must be at least 1"
    if args.val_episodes < 1:
        return "val-episodes must be at least 1"
    if not math.isfinite(args.lr) or args.lr <= 0:
        return "lr must be a positive finite number"
    if not math.isfinite(args.target) or not 0 < args.target <= 1:
        return "target must be in (0, 1]"
    return None


def _weights_sha256(weights: dict) -> str:
    """SHA-256 over every array, its name, shape and dtype (no NumPy import needed)."""
    digest = hashlib.sha256()
    for key in sorted(weights):
        array = weights[key]
        digest.update(f"{key}:{array.shape}:{array.dtype}:".encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _parameter_count(weights: dict) -> int:
    """Number of learned numbers in the exported policy."""
    return int(sum(array.size for array in weights.values()))


def _measure(args: argparse.Namespace) -> tuple[dict, dict]:
    """Run the training loop and return ``(manifest, weights)``; writes nothing."""
    from bench import run as bench_run

    bench_run._configure_numpy_threads(args.threads)
    import numpy as np

    from training import data, init

    versions = {"numpy": np.__version__, "torch": None}
    if args.backend == "torch":
        import torch

        torch.set_num_threads(args.threads)
        from training import torch_trainer as backend

        versions["torch"] = torch.__version__
    else:
        from training import numpy_trainer as backend

    weights = init.init_weights(args.seed, args.inputs, OUTPUTS, args.hidden)
    trainer = backend.Trainer(weights, args.lr)

    data_ns = 0
    eval_ns = 0
    update_wall_ns = 0
    update_cpu_ns = 0
    updates_done = 0
    last_loss = None
    target_reached = None
    target_wall = None
    curve: list[dict] = []
    train_digest = hashlib.sha256()

    started = time.perf_counter_ns()
    val_x, val_targets = data.batch("val", 0, args.val_episodes, args.delay, args.inputs)
    data_ns += time.perf_counter_ns() - started

    def evaluate(update: int) -> float:
        nonlocal eval_ns
        started = time.perf_counter_ns()
        accuracy = float(np.mean(np.argmax(trainer.logits(val_x), axis=1) == val_targets))
        eval_ns += time.perf_counter_ns() - started
        curve.append(
            {
                "update": update,
                "train_loss": last_loss,
                "val_accuracy": accuracy,
                "update_wall_s": update_wall_ns / 1e9,
            }
        )
        return accuracy

    def first_target(update: int, accuracy: float) -> None:
        nonlocal target_reached, target_wall
        if target_reached is None and accuracy >= args.target:
            target_reached, target_wall = update, update_wall_ns / 1e9

    first_target(0, evaluate(0))
    for update in range(1, args.updates + 1):
        if args.stop_at_target and target_reached is not None:
            break
        started = time.perf_counter_ns()
        x, targets = data.batch(
            "train", args.data_start + (update - 1) * args.batch, args.batch, args.delay,
            args.inputs
        )
        data_ns += time.perf_counter_ns() - started
        train_digest.update(x.tobytes())
        train_digest.update(targets.tobytes())
        wall_start, cpu_start = time.perf_counter_ns(), time.process_time_ns()
        last_loss = float(trainer.update(x, targets))
        update_wall_ns += time.perf_counter_ns() - wall_start
        update_cpu_ns += time.process_time_ns() - cpu_start
        updates_done = update
        if update % args.eval_every == 0 or update == args.updates:
            first_target(update, evaluate(update))

    update_wall_s = update_wall_ns / 1e9
    if args.backend == "torch":
        effective_threads = int(torch.get_num_threads())
    else:
        effective_threads = bench_run._process_threads()
    manifest = {
        "commit": args.commit,
        "dirty": args.dirty,
        "image": args.image,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": bench_run._cpu_model(),
        "cpu_flags": bench_run._cpu_flags(),
        "mem_total_kib": bench_run._mem_total_kib(),
        "versions": versions,
        "config": {
            "backend": args.backend,
            "delay": args.delay,
            "inputs": args.inputs,
            "outputs": OUTPUTS,
            "hidden": args.hidden,
            "seed": args.seed,
            "updates": args.updates,
            "batch": args.batch,
            "data_start": args.data_start,
            "lr": args.lr,
            "threads": args.threads,
            "eval_every": args.eval_every,
            "val_episodes": args.val_episodes,
            "target": args.target,
            "stop_at_target": bool(args.stop_at_target),
        },
        "parameters": _parameter_count(weights),
        "trained_parameters": _parameter_count(weights),
        "state_bytes": 4 * args.hidden,
        "effective_threads": effective_threads,
        "init_weights_sha256": _weights_sha256(weights),
        "train_data_sha256": train_digest.hexdigest(),
        "updates_done": updates_done,
        "update_wall_s": update_wall_s,
        "update_cpu_s": update_cpu_ns / 1e9,
        "data_wall_s": data_ns / 1e9,
        "eval_wall_s": eval_ns / 1e9,
        "updates_per_s": updates_done / update_wall_s if update_wall_s > 0 else 0.0,
        "episodes_per_s": (
            updates_done * args.batch / update_wall_s if update_wall_s > 0 else 0.0
        ),
        "peak_rss_kib": bench_run._peak_rss_kib(),
        "curve": curve,
        "target_reached_update": target_reached,
        "target_update_wall_s": target_wall,
        "final_val_accuracy": curve[-1]["val_accuracy"],
    }
    return manifest, trainer.weights()


def _write(manifest: dict, weights: dict, out: Path) -> None:
    """Write checkpoint and manifest only after both serialize; never leave one alone."""
    from runtime import checkpoint

    out.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=out, prefix=".checkpoint-", suffix=".npz")
    os.close(handle)
    try:
        checkpoint.save(temporary, weights)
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
    """Run the CLI and return an exit code; a failed run leaves no manifest or checkpoint."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    problem = _problem(args)
    if problem is not None:
        print(f"training.run: {problem}", file=sys.stderr)
        return 2
    try:
        manifest, weights = _measure(args)
        _write(manifest, weights, Path(args.out))
    except ValueError as error:
        print(f"training.run: no manifest written: {error}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.run: failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
