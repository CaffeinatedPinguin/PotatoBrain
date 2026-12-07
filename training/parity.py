"""Tick-by-tick parity between the NumPy policy and PyTorch ``torch.nn.GRU``."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np
import torch

from runtime import checkpoint, policy
from training import model

TOLERANCE = 1e-4


def _max_abs(lhs: np.ndarray, rhs: np.ndarray) -> float:
    """Max abs difference, or ``inf`` when either side holds NaN or an infinity."""
    with np.errstate(over="ignore", invalid="ignore"):
        difference = np.abs(np.asarray(lhs, dtype=np.float64) - np.asarray(rhs, dtype=np.float64))
    if not np.isfinite(difference).all():
        return float("inf")
    return float(difference.max())


def compare(weights: dict, inputs: np.ndarray, resets: np.ndarray) -> dict:
    """Max abs difference over every tick and agent, same resets on both sides."""
    inputs = np.asarray(inputs, dtype=np.float32)
    resets = np.asarray(resets)
    if inputs.ndim != 3:
        raise ValueError("inputs must have shape (ticks, agents, inputs)")
    ticks, agents, _ = inputs.shape
    if resets.shape != (ticks, agents):
        raise ValueError("resets must have shape (ticks, agents)")
    numpy_policy = policy.Policy(weights)
    net = model.from_weights(weights)
    hidden = numpy_policy.start(agents)
    torch_hidden = torch.zeros(1, agents, numpy_policy.hidden)
    output_max = hidden_max = 0.0
    with torch.no_grad():
        for tick in range(ticks):
            mask = torch.from_numpy(np.ascontiguousarray(resets[tick], dtype=bool))
            torch_hidden[0, mask] = 0
            logits, hidden = numpy_policy.step(inputs[tick], hidden, resets[tick])
            gru_out, torch_hidden = net.gru(torch.from_numpy(inputs[tick][None]), torch_hidden)
            reference = net.linear(gru_out[0]).numpy()
            output_max = max(output_max, _max_abs(logits, reference))
            hidden_max = max(hidden_max, _max_abs(hidden, torch_hidden[0].numpy()))
    return {"output_max_abs": output_max, "hidden_max_abs": hidden_max}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.parity", description=__doc__)
    parser.add_argument("checkpoint", help="path to an ala-gru checkpoint")
    parser.add_argument("--agents", type=int, default=20)
    parser.add_argument("--ticks", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="JSON report path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        weights = checkpoint.load(args.checkpoint)
        rng = np.random.default_rng(args.seed)
        inputs = rng.uniform(
            -1.0, 1.0, (args.ticks, args.agents, weights["weight_ih"].shape[1])
        ).astype(np.float32)
        resets = rng.random((args.ticks, args.agents)) < 0.1
        result = compare(weights, inputs, resets)
        report = {
            "agents": args.agents,
            "ticks": args.ticks,
            "seed": args.seed,
            "tolerance": TOLERANCE,
            "output_max_abs": result["output_max_abs"],
            "hidden_max_abs": result["hidden_max_abs"],
            "passed": bool(
                np.isfinite(result["output_max_abs"])
                and np.isfinite(result["hidden_max_abs"])
                and result["output_max_abs"] <= TOLERANCE
                and result["hidden_max_abs"] <= TOLERANCE
            ),
            "checkpoint_sha256": hashlib.sha256(
                pathlib.Path(args.checkpoint).read_bytes()
            ).hexdigest(),
        }
        finite = np.isfinite(result["output_max_abs"]) and np.isfinite(
            result["hidden_max_abs"]
        )
        if not finite:
            print(
                "parity: FAILED non-finite difference "
                f"output_max_abs={report['output_max_abs']!r} "
                f"hidden_max_abs={report['hidden_max_abs']!r}",
                file=sys.stderr,
            )
            return 1
        pathlib.Path(args.out).write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except checkpoint.CheckpointError as exc:
        print(f"parity: invalid checkpoint {args.checkpoint}: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"parity: failed: {exc}", file=sys.stderr)
        return 1
    if not report["passed"]:
        print(
            "parity: FAILED "
            f"output_max_abs={report['output_max_abs']!r} "
            f"hidden_max_abs={report['hidden_max_abs']!r} tolerance={TOLERANCE}",
            file=sys.stderr,
        )
        return 1
    print(
        "parity: passed "
        f"output_max_abs={report['output_max_abs']!r} "
        f"hidden_max_abs={report['hidden_max_abs']!r}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
