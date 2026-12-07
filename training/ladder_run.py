"""Train one difficulty-ladder architecture on the G-1 memory task and write a manifest.

``python -m training.ladder_run`` trains on ``train`` batches, validates on a fixed ``val``
batch and writes ``DIR/manifest.json``; ``--split`` accepts only ``val``. Data generation,
training, evaluation and single-episode inference are timed apart. A rejected configuration or
a failing run leaves no manifest and prints no traceback.
"""

from __future__ import annotations

import argparse, json, math, sys, time
from pathlib import Path

UNKNOWN = "unknown"
ARCHS = ("gru", "slots-rule", "slots-gate")
HIDDEN, KEYS, VALUES = 64, 32, 4
ALLOWED_HIDDEN = (32, 64, 128, 256)
FLOOR, THRESHOLD = 1.0 / VALUES, 0.8


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.ladder_run", description=__doc__)
    parser.add_argument("--arch", required=True, choices=ARCHS)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--overwrites", type=int, default=0)
    parser.add_argument("--slots", type=int, default=KEYS)
    parser.add_argument("--hidden", type=int, default=HIDDEN, choices=ALLOWED_HIDDEN)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--val-episodes", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--split", default="val")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output directory")
    return parser


def _problem(args: argparse.Namespace) -> str | None:
    """The first configuration error, or None; checked before anything is created."""
    checks = (
        (args.split == "val", "--split accepts only 'val'"),
        (1 <= args.pairs <= KEYS, f"pairs must be in 1..{KEYS}"),
        (args.delay >= 0 and args.overwrites >= 0, "delay and overwrites must be non-negative"),
        (args.slots >= KEYS, f"slots must be at least {KEYS} (memory is indexed by key)"),
        (args.seed >= 0 and args.updates >= 1 and args.batch >= 1,
         "seed must be non-negative and updates/batch positive"),
        (args.threads >= 1 and args.eval_every >= 1 and args.val_episodes >= 1,
         "threads/eval-every/val-episodes must be positive"),
        (math.isfinite(args.lr) and args.lr > 0, "lr must be a positive finite number"),
    )
    return next((message for ok, message in checks if not ok), None)


def _normalized(accuracy: float) -> float:
    return (accuracy - FLOOR) / (1.0 - FLOOR)


def _measure(args: argparse.Namespace) -> dict:
    """Train, evaluate the fixed val batch and return the manifest; writes nothing."""
    from bench import run as bench_run

    bench_run._configure_numpy_threads(args.threads)
    import numpy as np
    import torch
    import torch.nn.functional as functional
    from lab.mem import MemoryTask
    from lab.mem_eval import shortcut_table
    from training import ladder_data
    from training.ladder_model import KEYS as MODEL_KEYS, VALUES as MODEL_VALUES, LadderNet

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    task = MemoryTask(pairs=args.pairs, delay=args.delay, overwrites=args.overwrites)
    net = LadderNet(args.arch, args.hidden, args.slots).copy_seed_weights(args.seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    val_x, val_query, val_target = ladder_data.batch(task, "val", 0, args.val_episodes)
    val_x_t, val_query_t, val_target_t = (
        torch.from_numpy(val_x), torch.from_numpy(val_query), torch.from_numpy(val_target))

    def evaluate(update: int) -> float:
        net.eval()
        with torch.no_grad():
            accuracy = float(
                (net(val_x_t, val_query_t).argmax(dim=1) == val_target_t).float().mean())
        net.train()
        return accuracy

    curve, last_loss = [], None
    train_start = args.seed * 10_000_000
    cpu_start, wall_start = time.process_time(), time.perf_counter()
    accuracy = evaluate(0)
    curve.append({"update": 0, "val_accuracy": accuracy, "train_loss": None})
    first_update = 0 if _normalized(accuracy) >= THRESHOLD else None
    for update in range(1, args.updates + 1):
        x, query, target = ladder_data.batch(
            task, "train", train_start + (update - 1) * args.batch, args.batch)
        optimizer.zero_grad()
        loss = functional.cross_entropy(
            net(torch.from_numpy(x), torch.from_numpy(query)), torch.from_numpy(target))
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
        if update % args.eval_every == 0 or update == args.updates:
            accuracy = evaluate(update)
            curve.append({"update": update, "val_accuracy": accuracy, "train_loss": last_loss})
            if first_update is None and _normalized(accuracy) >= THRESHOLD:
                first_update = update
    training_cpu = time.process_time() - cpu_start
    training_wall = time.perf_counter() - wall_start

    episode = task.episode("val", 0)
    one_x = torch.from_numpy(val_x[: episode.length, :1])
    one_query = torch.from_numpy(np.asarray([episode.length - 1], dtype=np.int64))
    net.eval()
    with torch.no_grad():
        net(one_x, one_query)
        started = time.process_time()
        for _ in range(20):
            net(one_x, one_query)
        decision_us = (time.process_time() - started) * 1e6 / (20 * episode.length)

    final = curve[-1]["val_accuracy"]
    memory_bytes = 0 if args.arch == "gru" else MODEL_KEYS * MODEL_VALUES * 4
    config = {"arch": args.arch, "pairs": args.pairs, "delay": args.delay,
              "overwrites": args.overwrites, "slots": args.slots, "hidden": args.hidden,
              "seed": args.seed, "updates": args.updates, "batch": args.batch,
              "lr": args.lr, "eval_every": args.eval_every,
              "val_episodes": args.val_episodes, "threads": args.threads,
              "split": args.split, "data_start": train_start}
    return {
        "commit": args.commit, "dirty": args.dirty, "image": args.image,
        "versions": {"numpy": np.__version__, "torch": torch.__version__},
        "config": config, "curve": curve,
        "final": {"accuracy": final, "normalized": _normalized(final)},
        "first_update_at_0_8": first_update,
        "controls": shortcut_table(task, "val", args.val_episodes),
        "parameters": int(sum(parameter.numel() for parameter in net.parameters())),
        "state_bytes": 4 * args.hidden + memory_bytes,
        "cpu_s": training_cpu,
        "wall_s": training_wall,
        "peak_rss_kib": bench_run._peak_rss_kib(),
        "cpu_us_per_decision_tick": decision_us,
    }


def _write(manifest: dict, out: Path) -> None:
    """Write the manifest through a temporary name; a failed serialisation leaves nothing."""
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / ".manifest.json"
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(out / "manifest.json")


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return an exit code; a failed run leaves no manifest."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    problem = _problem(args)
    if problem is not None:
        print(f"training.ladder_run: {problem}", file=sys.stderr)
        return 2
    try:
        _write(_measure(args), Path(args.out))
    except Exception as error:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.ladder_run: no manifest written: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
