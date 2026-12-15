"""Linear probe for the E1 cue in the GRU hidden state (LAB-004).

``states`` returns the state after the last distractor (never the query), ``fit`` is a
deterministic full-batch Adam logistic regression, and ``test`` goes through the guard.
A bad checkpoint or a refusal exits non-zero, writes no file and prints no traceback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

from runtime import checkpoint, policy
from training import data, guard, init

PROBE_FIT_START = 900_000_000
OUTPUTS = 4
UNKNOWN = "unknown"

def states(weights: dict, x: np.ndarray) -> np.ndarray:
    """State ``(episodes, hidden)`` after the last distractor; the query is not read."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("x must have shape (ticks>=2, episodes>=1, inputs)")
    live = policy.Policy(weights)
    hidden = live.start(x.shape[1])
    for tick in range(x.shape[0] - 1):
        _, hidden = live.step(x[tick], hidden)
    return hidden

def fit(states: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Full-batch Adam logistic regression (300 steps, lr 0.05, zeros); returns weight/bias."""
    import torch

    states = np.asarray(states, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.int64)
    if states.ndim != 2 or states.shape[1] < 1 or targets.shape != (states.shape[0],):
        raise ValueError("states must be (episodes, hidden) and targets (episodes,)")
    hidden = int(states.shape[1])
    torch.set_num_threads(1)
    features = torch.from_numpy(np.ascontiguousarray(states))
    labels = torch.from_numpy(np.ascontiguousarray(targets))
    weight = torch.zeros(OUTPUTS, hidden, requires_grad=True)
    bias = torch.zeros(OUTPUTS, requires_grad=True)
    optimizer = torch.optim.Adam([weight, bias], lr=0.05)
    for _ in range(300):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(features @ weight.T + bias, labels).backward()
        optimizer.step()
    with torch.no_grad():
        return (weight.detach().numpy().astype(np.float32),
                bias.detach().numpy().astype(np.float32))

def _accuracy(logits: np.ndarray, targets: np.ndarray) -> float:
    return float(np.mean(np.argmax(logits, axis=1) == targets))

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.probe", description=__doc__)
    parser.add_argument("checkpoint", help="path to an ala-gru checkpoint")
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--fit-episodes", type=int, default=2048)
    parser.add_argument("--control-seed", type=int, default=0)
    parser.add_argument("--experiment")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--test-block")
    parser.add_argument("--out", required=True, help="output JSON report")
    return parser

def _problem(args, directory) -> str | None:
    if args.delay < 0 or args.control_seed < 0:
        return "delay and control-seed must be non-negative"
    if args.episodes < 1 or args.fit_episodes < 1:
        return "episodes and fit-episodes must be at least 1"
    problem = guard.check_split(args.split, args.experiment, args.commit, args.image,
                                args.dirty, directory)
    if problem is not None:
        return problem
    return guard.check_test_block(args.split, args.test_block, args.experiment, args.commit,
                                  args.delay, args.episodes, 0)

def main(argv: list[str] | None = None, experiments_dir=None) -> int:
    """Run the CLI; a refused or invalid run writes no report and prints no traceback."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    directory = pathlib.Path(experiments_dir) if experiments_dir is not None else (
        pathlib.Path(__file__).resolve().parent.parent / "docs" / "experiments")
    problem = _problem(args, directory)
    if problem is not None:
        print(f"training.probe: {problem}", file=sys.stderr)
        return 2
    try:
        weights = checkpoint.load(args.checkpoint)
        hidden = int(weights["weight_hh"].shape[1])
        fit_x, fit_targets = data.batch(
            "train", PROBE_FIT_START, args.fit_episodes, args.delay)
        weight, bias = fit(states(weights, fit_x), fit_targets)
        eval_x, eval_targets = data.batch(
            args.split, 0, args.episodes, args.delay, allow_test=args.split == "test")
        eval_states = states(weights, eval_x)
        action_logits, _ = policy.Policy(weights).step(eval_x[-1], eval_states)
        control = init.init_weights(args.control_seed, 6, 4, hidden)
        control_weight, control_bias = fit(states(control, fit_x), fit_targets)
        report = {
            "probe_accuracy": _accuracy(eval_states @ weight.T + bias, eval_targets),
            "action_accuracy": _accuracy(action_logits, eval_targets),
            "control_probe_accuracy": _accuracy(
                states(control, eval_x) @ control_weight.T + control_bias, eval_targets),
            "fit_start": PROBE_FIT_START,
            "fit_episodes": args.fit_episodes,
            "episodes": args.episodes,
            "delay": args.delay,
            "split": args.split,
            "checkpoint_sha256": hashlib.sha256(
                pathlib.Path(args.checkpoint).read_bytes()).hexdigest(),
            "commit": args.commit,
            "image": args.image,
            "dirty": args.dirty,
            "experiment": args.experiment,
        }
        if not all(np.isfinite(report[key]) for key in
                   ("probe_accuracy", "action_accuracy", "control_probe_accuracy")):
            raise ValueError("a probe accuracy is not finite")
        pathlib.Path(args.out).write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
    except checkpoint.CheckpointError as exc:
        print(f"training.probe: invalid checkpoint {args.checkpoint}: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.probe: failed: {exc}", file=sys.stderr)
        return 1
    print(f"training.probe: probe={report['probe_accuracy']:.3f} "
          f"action={report['action_accuracy']:.3f} "
          f"control={report['control_probe_accuracy']:.3f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
