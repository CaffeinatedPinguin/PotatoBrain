"""Train one difficulty-ladder architecture on the G-1 memory task and write a manifest.

``python -m training.ladder_run`` trains on ``train`` batches, validates on a fixed ``val``
batch and writes ``DIR/manifest.json`` and ``DIR/weights.npz``; ``--split`` accepts only ``val``
and ``--curriculum`` may grow the pair count over the same total updates. ``weights.npz`` holds
the internal ``LadderNet`` state (torch parameter arrays), not a ``runtime.checkpoint`` file.
Data generation, training, evaluation and single-episode inference are timed apart. A rejected
configuration or a failing run writes neither file and prints no traceback.
"""

from __future__ import annotations

import argparse, hashlib, json, math, sys, time
from pathlib import Path

UNKNOWN = "unknown"
ARCHS = ("gru", "slots-rule", "slots-gate", "slots-bounded")
HIDDEN, KEYS, VALUES = 64, 32, 4
BOUNDED_SLOTS = 16
ALLOWED_HIDDEN = (32, 64, 128, 256)
FLOOR, THRESHOLD = 1.0 / VALUES, 0.8


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.ladder_run", description=__doc__)
    parser.add_argument("--arch", required=True, choices=ARCHS)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--overwrites", type=int, default=0)
    parser.add_argument("--slots", type=int, default=None,
                        help=f"slot rows: 1..{KEYS} for slots-bounded (default {BOUNDED_SLOTS}); "
                             f"ignored by the other architectures and must be omitted or {KEYS}")
    parser.add_argument("--hidden", type=int, default=HIDDEN, choices=ALLOWED_HIDDEN)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--val-episodes", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--split", default="val")
    parser.add_argument("--curriculum", default=None,
                        help="growing comma-separated pair counts; the last must equal --pairs")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output directory")
    return parser


def _problem(args: argparse.Namespace) -> str | None:
    """The first configuration error, or None; checked before anything is created."""
    if args.arch == "slots-bounded":
        slots_ok = 1 <= args.slots <= KEYS
        slots_problem = f"slots must be in 1..{KEYS} for slots-bounded"
    else:
        # The full table is always 32 x 4: a different --slots describes a model we do not build.
        slots_ok = args.slots is None or args.slots == KEYS
        slots_problem = f"--slots is ignored by {args.arch}: omit it or pass {KEYS}"
    checks = (
        (args.split == "val", "--split accepts only 'val'"),
        (1 <= args.pairs <= KEYS, f"pairs must be in 1..{KEYS}"),
        (args.delay >= 0 and args.overwrites >= 0, "delay and overwrites must be non-negative"),
        (slots_ok, slots_problem),
        (args.seed >= 0 and args.updates >= 1 and args.batch >= 1,
         "seed must be non-negative and updates/batch positive"),
        (args.threads >= 1 and args.eval_every >= 1 and args.val_episodes >= 1,
         "threads/eval-every/val-episodes must be positive"),
        (math.isfinite(args.lr) and args.lr > 0, "lr must be a positive finite number"),
    )
    return next((message for ok, message in checks if not ok), None)


def _curriculum(value: str | None, pairs: int, updates: int) -> list[int] | None:
    """Parse ``--curriculum``; raises ValueError with the first configuration problem."""
    if value is None:
        return None
    try:
        stages = [int(part) for part in value.split(",")]
    except ValueError:
        raise ValueError("curriculum must be comma-separated integers") from None
    if any(not 1 <= stage <= KEYS for stage in stages):
        raise ValueError(f"curriculum pair counts must be in 1..{KEYS}")
    if any(later <= earlier for earlier, later in zip(stages, stages[1:])):
        raise ValueError("curriculum pair counts must be strictly growing")
    if stages[-1] != pairs:
        raise ValueError("the last curriculum stage must equal --pairs")
    _schedule(stages, updates)  # every stage needs at least one update
    return stages


def _schedule(stages: list[int], updates: int) -> list[tuple[int, int]]:
    """Pair count and update count per stage; the remainder goes to the last stage.

    Raises ``ValueError`` when a stage would receive no update.
    """
    if len(stages) > updates:
        raise ValueError("curriculum stages must not exceed --updates (each stage needs one)")
    share = updates // len(stages)
    return ([(pairs, share) for pairs in stages[:-1]]
            + [(stages[-1], updates - share * (len(stages) - 1))])


def _normalized(accuracy: float) -> float:
    return (accuracy - FLOOR) / (1.0 - FLOOR)


def _memory_hit_rate(net, x, query) -> float | None:
    """Fraction of episodes whose read at the query tick is non-zero; None off slots-bounded.

    It depends only on the observations (the fixed ``val`` batch), never on the trained weights.
    """
    if net.arch != "slots-bounded":
        return None
    import torch

    with torch.no_grad():
        picked = net.memory_reads(x)[query, torch.arange(x.shape[1])]
        return float((picked.abs().sum(dim=1) > 0).float().mean())


def _measure(args: argparse.Namespace) -> tuple[dict, dict]:
    """Train, evaluate the fixed val batch and return ``(manifest, weights)``; writes nothing."""
    from bench import run as bench_run

    bench_run._configure_numpy_threads(args.threads)
    import numpy as np
    import torch
    import torch.nn.functional as functional
    from lab.mem import MemoryTask
    from lab.mem_agents import SlotMemory
    from lab.mem_eval import evaluate as evaluate_agent, shortcut_table
    from training import ladder_data
    from training.ladder_model import LadderNet, state_bytes as model_state_bytes

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    plan = _schedule(args.curriculum or [args.pairs], args.updates)
    tasks = {pairs: MemoryTask(pairs=pairs, delay=args.delay, overwrites=args.overwrites)
             for pairs, _ in plan}
    # Evaluation and the curve always stay on the target task, never on an easier stage.
    target_task = tasks[args.pairs]
    # The other architectures always index the full KEYS x VALUES table: --slots is unused.
    slots = args.slots if args.arch == "slots-bounded" else None
    net = LadderNet(args.arch, args.hidden, slots).copy_seed_weights(args.seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    val_x, val_query, val_target = ladder_data.batch(
        target_task, "val", 0, args.val_episodes)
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
    train_pairs = [pairs for pairs, count in plan for _ in range(count)]
    train_start = args.seed * 10_000_000
    cpu_start, wall_start = time.process_time(), time.perf_counter()
    accuracy = evaluate(0)
    pairs_now = plan[0][0]
    # ``stage_pairs`` is the legacy alias of ``train_pairs``; ``eval_pairs`` is the target.
    curve.append({"update": 0, "val_accuracy": accuracy, "train_loss": None,
                  "stage_pairs": pairs_now, "train_pairs": pairs_now,
                  "eval_pairs": args.pairs})
    first_update = 0 if _normalized(accuracy) >= THRESHOLD else None
    for update in range(1, args.updates + 1):
        pairs_now = train_pairs[update - 1]
        x, query, target = ladder_data.batch(
            tasks[pairs_now], "train", train_start + (update - 1) * args.batch, args.batch)
        optimizer.zero_grad()
        loss = functional.cross_entropy(
            net(torch.from_numpy(x), torch.from_numpy(query)), torch.from_numpy(target))
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
        if update % args.eval_every == 0 or update == args.updates:
            accuracy = evaluate(update)
            curve.append({"update": update, "val_accuracy": accuracy,
                          "train_loss": last_loss, "stage_pairs": pairs_now,
                          "train_pairs": pairs_now, "eval_pairs": args.pairs})
            if first_update is None and _normalized(accuracy) >= THRESHOLD:
                first_update = update
    training_cpu = time.process_time() - cpu_start
    training_wall = time.perf_counter() - wall_start

    episode = target_task.episode("val", 0)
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
    controls = shortcut_table(target_task, "val", args.val_episodes)
    if args.arch == "slots-bounded":
        # The same slot count as the network, so the manifest shows the task ceiling.
        controls["slot_store"] = evaluate_agent(
            target_task, SlotMemory(args.slots, target_task.keys, target_task.values),
            "val", args.val_episodes)
    config = {"arch": args.arch, "pairs": args.pairs, "delay": args.delay,
              "overwrites": args.overwrites, "slots": slots, "hidden": args.hidden,
              "seed": args.seed, "updates": args.updates, "batch": args.batch,
              "lr": args.lr, "eval_every": args.eval_every,
              "val_episodes": args.val_episodes, "threads": args.threads,
              "split": args.split, "data_start": train_start,
              "curriculum": args.curriculum}
    manifest = {
        "commit": args.commit, "dirty": args.dirty, "image": args.image,
        "versions": {"numpy": np.__version__, "torch": torch.__version__},
        "config": config, "curve": curve,
        "curriculum_plan": [[pairs, count] for pairs, count in plan],
        "final": {"accuracy": final, "normalized": _normalized(final)},
        "first_update_at_0_8": first_update,
        "controls": controls,
        "parameters": int(sum(parameter.numel() for parameter in net.parameters())),
        "state_bytes": model_state_bytes(args.arch, args.hidden, slots),
        "memory_hit_rate": _memory_hit_rate(net, val_x_t, val_query_t),
        "cpu_s": training_cpu,
        "wall_s": training_wall,
        "peak_rss_kib": bench_run._peak_rss_kib(),
        "cpu_us_per_decision_tick": decision_us,
    }
    weights = {name: tensor.detach().numpy() for name, tensor in net.state_dict().items()}
    return manifest, weights


def _weights_sha256(weights: dict) -> str:
    """SHA-256 over every array's name, shape, dtype and bytes (no NumPy import needed)."""
    digest = hashlib.sha256()
    for name in sorted(weights):
        array = weights[name]
        digest.update(f"{name}:{array.shape}:{array.dtype}:".encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _write(manifest: dict, weights: dict, out: Path) -> None:
    """Write weights and the manifest through temporary names, keeping previous outputs intact.

    A failed write removes only temporary files and the targets this attempt created, then
    restores the previous pair; a stale ``.bak`` that cannot be deleted is ignored.
    """
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    manifest_path, weights_path = out / "manifest.json", out / "weights.npz"
    temporary_manifest, temporary_weights = out / ".manifest.json", out / ".weights.npz"
    manifest["weights_sha256"] = _weights_sha256(weights)
    backups: list[tuple[Path, Path]] = []
    created: list[Path] = []  # targets with no previous file, removed if this attempt fails
    try:
        np.savez(temporary_weights, **weights)
        temporary_manifest.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
        for temporary, target in ((temporary_weights, weights_path),
                                  (temporary_manifest, manifest_path)):
            backup = out / f".{target.name}.bak"
            if target.exists():
                target.replace(backup)
                backups.append((backup, target))
            else:
                created.append(target)
            temporary.replace(target)
    except Exception:
        for path in (temporary_weights, temporary_manifest):
            path.unlink(missing_ok=True)
        for target in created:
            target.unlink(missing_ok=True)
        for backup, target in reversed(backups):
            target.unlink(missing_ok=True)
            backup.replace(target)
        raise
    for backup, _ in backups:
        try:
            backup.unlink()
        except OSError:
            pass  # the new pair is committed; a locked backup must not turn success into exit 1


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return an exit code; a failed run leaves no manifest or weights."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    if args.arch == "slots-bounded" and args.slots is None:
        args.slots = BOUNDED_SLOTS
    problem = _problem(args)
    if problem is not None:
        print(f"training.ladder_run: {problem}", file=sys.stderr)
        return 2
    try:
        args.curriculum = _curriculum(args.curriculum, args.pairs, args.updates)
    except ValueError as error:
        print(f"training.ladder_run: {error}", file=sys.stderr)
        return 2
    try:
        manifest, weights = _measure(args)
        _write(manifest, weights, Path(args.out))
    except Exception as error:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.ladder_run: no output written: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
