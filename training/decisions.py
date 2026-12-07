"""Compare NumPy runtime decisions with PyTorch on E1 (LAB-004).

Both sides start from a zero hidden state; outputs and hidden states are compared on every
tick and argmax decisions at the query tick. The CLI refuses ``test`` unless
:func:`training.guard.check_split` allows it; non-finite or refused runs write no report and
never print a traceback.
"""

from __future__ import annotations

import argparse, hashlib, json, pathlib, sys

import numpy as np
import torch

from runtime import checkpoint, policy
from training import data, guard, model

TOLERANCE = 1e-4
HIDDEN = 64
UNKNOWN = "unknown"

def _max_abs(lhs, rhs) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        difference = np.abs(np.asarray(lhs, np.float64) - np.asarray(rhs, np.float64))
    return float("inf") if not np.isfinite(difference).all() else float(difference.max())

def compare(weights: dict, x: np.ndarray) -> dict:
    """Compare outputs, states and query decisions; ``min_margin`` is PyTorch's top-two gap."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError("x must have shape (ticks>=1, episodes>=1, inputs)")
    ticks, episodes, _ = x.shape
    runtime, net = policy.Policy(weights), model.from_weights(weights)
    hidden, torch_hidden = runtime.start(episodes), torch.zeros(1, episodes, HIDDEN)
    output_max = hidden_max = 0.0
    disagreements, min_margin = 0, float("inf")
    with torch.no_grad():
        for tick in range(ticks):
            outputs, hidden = runtime.step(x[tick], hidden)
            gru_out, torch_hidden = net.gru(torch.from_numpy(x[tick][None]), torch_hidden)
            reference = net.linear(gru_out[0]).numpy()
            output_max = max(output_max, _max_abs(outputs, reference))
            hidden_max = max(hidden_max, _max_abs(hidden, torch_hidden[0].numpy()))
            if tick == ticks - 1:
                finite = np.isfinite(outputs).all(1) & np.isfinite(reference).all(1)
                disagreements = int((~finite | (outputs.argmax(1) != reference.argmax(1))).sum())
                if finite.all():
                    top2 = np.sort(reference, axis=1)[:, -2:]
                    min_margin = float((top2[:, 1] - top2[:, 0]).min())
    return {"episodes": int(episodes), "disagreements": disagreements,
            "output_max_abs": output_max, "hidden_max_abs": hidden_max,
            "min_margin": min_margin}

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.decisions", description=__doc__)
    parser.add_argument("checkpoint", help="path to an ala-gru checkpoint")
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--experiment")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    return parser

def _problem(args, directory) -> str | None:
    if args.delay < 0 or args.start < 0:
        return "delay and start must be non-negative"
    if args.episodes < 1:
        return "episodes must be at least 1"
    return guard.check_split(args.split, args.experiment, args.commit, args.image,
                             args.dirty, directory)

def main(argv: list[str] | None = None, experiments_dir=None) -> int:
    """Run the CLI; 0 only when decisions agree and both differences stay in tolerance."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    directory = pathlib.Path(experiments_dir) if experiments_dir is not None else (
        pathlib.Path(__file__).resolve().parent.parent / "docs" / "experiments")
    problem = _problem(args, directory)
    if problem is not None:
        print(f"training.decisions: {problem}", file=sys.stderr)
        return 2
    try:
        weights = checkpoint.load(args.checkpoint)
        x, _ = data.batch(args.split, args.start, args.episodes, args.delay,
                          allow_test=args.split == "test")
        result = compare(weights, x)
        if not (np.isfinite(result["output_max_abs"]) and np.isfinite(result["hidden_max_abs"])):
            print(f"training.decisions: non-finite difference {result!r}", file=sys.stderr)
            return 1
        report = {**result, "commit": args.commit, "image": args.image, "dirty": args.dirty,
                  "experiment": args.experiment, "delay": args.delay, "split": args.split,
                  "start": args.start, "tolerance": TOLERANCE,
                  "checkpoint_sha256": hashlib.sha256(
                      pathlib.Path(args.checkpoint).read_bytes()).hexdigest()}
        report["passed"] = bool(result["disagreements"] == 0
                                and result["output_max_abs"] <= TOLERANCE
                                and result["hidden_max_abs"] <= TOLERANCE)
        pathlib.Path(args.out).write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    except checkpoint.CheckpointError as exc:
        print(f"training.decisions: invalid checkpoint {args.checkpoint}: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.decisions: failed: {exc}", file=sys.stderr)
        return 1
    if not report["passed"]:
        print(f"training.decisions: FAILED {result!r} tolerance={TOLERANCE}", file=sys.stderr)
        return 1
    print(f"training.decisions: passed {result!r}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
