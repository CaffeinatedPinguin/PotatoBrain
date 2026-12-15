"""Trace the NumPy and PyTorch float32 paths of an ``ala-grumem`` checkpoint on ``val``.

LAB-006 (owner option 2 of PR 74): for every ``val`` episode whose final decision differs between
:mod:`runtime.memory` and :mod:`training.mem_model`, report the per-tick maximum absolute difference
of the 5b gate, memory, hidden state and output; the first tick above 1e-7, 1e-4 and 1e-1 per array
with the observation values of that tick; both paths in float64; and the one-float32-ulp
sensitivity of the NumPy state at the first drift tick. Data path as in ``training.mem_e1_eval``;
the tool never trains and never reads ``test``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np
import torch

from runtime import memory
from training import data, mem_diag, mem_model

SPLIT = "val"
THRESHOLDS = (("1e-7", 1e-7), ("1e-4", 1e-4), ("1e-1", 1e-1))


def _spread(numpy_trace: dict, torch_trace: dict, names: tuple) -> dict:
    """Largest absolute difference per channel over the whole batch."""
    return {name: mem_diag._max_abs(numpy_trace[name], torch_trace[name]) for name in names}


def _detail(numpy_trace: dict, torch_trace: dict, names: tuple, labels: tuple,
            index: int, targets: np.ndarray, x: np.ndarray) -> dict:
    """One episode: per-tick differences and each crossing with the inputs of that tick."""
    per_tick = {name: mem_diag._per_tick(numpy_trace[name][:, index],
                                         torch_trace[name][:, index]) for name in names}
    crossings = {}
    for name in names:
        crossings[name] = {}
        for label, threshold in THRESHOLDS:
            tick = mem_diag._first_above(per_tick[name], threshold)
            crossings[name][label] = None if tick is None else {
                "tick": int(tick), "input": [float(value) for value in x[tick, index]]}
    drift = [cross["tick"] for channel in crossings.values()
             for cross in channel.values() if cross is not None]
    return {
        "target": int(targets[index]),
        "decisions": {labels[0]: int(numpy_trace["output"][-1, index].argmax()),
                      labels[1]: int(torch_trace["output"][-1, index].argmax())},
        "first_drift_tick": min(drift) if drift else None,
        "first_tick_above": crossings,
        "per_tick": {name: per_tick[name].tolist() for name in names},
    }


def _one_ulp(values: np.ndarray, direction: float) -> np.ndarray:
    """Move every float32 value by exactly one ulp toward +inf or -inf."""
    return np.nextafter(values, np.float32(direction) * np.float32(np.inf)).astype(np.float32)


def _probe(policy, x: np.ndarray, trace: dict, index: int, tick: int,
           direction: float = 0.0) -> np.ndarray:
    """One NumPy episode from ``tick`` with the state of ``trace``, moved by one ulp or not."""
    hidden, state = (np.zeros((1, memory.HIDDEN), np.float32),
                     np.zeros((1, memory.MEMORY), np.float32))
    if tick:
        hidden = trace["hidden"][tick - 1, index][None].copy()
        state = trace["memory"][tick - 1, index][None].copy()
    if direction:
        hidden, state = _one_ulp(hidden, direction), _one_ulp(state, direction)
    output = None
    for step in range(tick, x.shape[0]):
        output, hidden, state = policy.step(x[step, index][None], hidden, state)
    return output


def _sensitivity(policy, x: np.ndarray, trace: dict, index: int, tick: int) -> dict:
    """Compare a one-ulp continuation with the unperturbed single-episode run from ``tick``."""
    base = _probe(policy, x, trace, index, tick)
    base_action = int(base.argmax(1)[0])
    result = {}
    for label, direction in (("plus_one_ulp", 1.0), ("minus_one_ulp", -1.0)):
        output = _probe(policy, x, trace, index, tick, direction)
        result[label] = {
            "tick": int(tick),
            "final_output_max_abs": mem_diag._max_abs(output, base),
            "decision_changed": bool(int(output.argmax(1)[0]) != base_action),
        }
    return result


def _single_numpy(policy, x: np.ndarray) -> np.ndarray:
    """Decision of every episode replayed alone (batch 1) in the NumPy runtime."""
    actions = np.empty(x.shape[1], dtype=np.int64)
    for index in range(x.shape[1]):
        hidden, state = policy.start(1)
        for tick in range(x.shape[0]):
            output, hidden, state = policy.step(x[tick, index][None], hidden, state)
        actions[index] = int(output.argmax(1)[0])
    return actions


def _single_torch(weights: dict, variant: str, x: np.ndarray) -> np.ndarray:
    """Decision of every episode replayed alone (batch 1) in the PyTorch model."""
    net = mem_model.from_weights(weights, variant)
    actions = np.empty(x.shape[1], dtype=np.int64)
    with torch.no_grad():
        for index in range(x.shape[1]):
            single = torch.from_numpy(np.ascontiguousarray(x[:, index:index + 1]))
            actions[index] = int(net(single)[0][-1, 0].argmax())
    return actions


def _pair(lhs: np.ndarray, rhs: np.ndarray) -> dict:
    """Episodes where two decision arrays differ."""
    episodes = [int(i) for i in np.nonzero(lhs != rhs)[0]]
    return {"count": len(episodes), "episodes": episodes}


def analyze(weights: dict, delay: int, episodes: int) -> dict:
    """Full trace over ``episodes`` of the ``val`` split at ``delay``."""
    variant = memory.weights_variant(weights)
    policy = memory.Policy(weights)
    x, targets = data.batch(SPLIT, 0, episodes, delay)
    trace = mem_diag._run(policy, x)
    names = ("gate", "memory", "hidden", "output") if trace[3] is not None else (
        "memory", "hidden", "output")
    numpy32 = {"output": trace[0], "hidden": trace[1], "memory": trace[2]}
    if trace[3] is not None:
        numpy32["gate"] = trace[3]
    torch32 = mem_diag._torch_trace(weights, variant, x, torch.float32)
    different = mem_diag._different_episodes(numpy32["output"], torch32["output"])
    numpy_actions = numpy32["output"][-1].argmax(1)
    torch_actions = torch32["output"][-1].argmax(1)
    numpy_single = _single_numpy(policy, x)
    torch_single = _single_torch(weights, variant, x)
    detail = {str(i): _detail(numpy32, torch32, names, ("numpy_float32", "torch_float32"),
                              i, targets, x) for i in different}
    numpy64 = mem_diag._numpy_trace(weights, variant, x, np.float64)
    torch64 = mem_diag._torch_trace(weights, variant, x, torch.float64)
    return {
        "variant": variant, "split": SPLIT, "delay": int(delay), "episodes": int(episodes),
        "channels": list(names),
        "decisions": {"different_episodes": [int(i) for i in different]},
        "decision_pairs": {
            "numpy_batch__torch_batch": _pair(numpy_actions, torch_actions),
            "numpy_single__torch_batch": _pair(numpy_single, torch_actions),
            "numpy_single__numpy_batch": _pair(numpy_single, numpy_actions),
            "torch_single__torch_batch": _pair(torch_single, torch_actions),
            "numpy_single__torch_single": _pair(numpy_single, torch_single)},
        "float32_max_abs": _spread(numpy32, torch32, names),
        "episodes_detail": detail,
        "float64": {"different_episodes": [
            int(i) for i in mem_diag._different_episodes(numpy64["output"], torch64["output"])],
            "max_abs": _spread(numpy64, torch64, names)},
        "sensitivity": {str(i): _sensitivity(policy, x, numpy32, i,
                                             detail[str(i)]["first_drift_tick"] or 0)
                        for i in different},
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.mem_trace", description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="path to an ala-grumem checkpoint")
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--out", required=True, help="output JSON report")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI; a refused or invalid run writes no report and prints no traceback."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    if args.delay < 0 or args.episodes < 1:
        print("training.mem_trace: delay must be non-negative and episodes at least 1",
              file=sys.stderr)
        return 2
    try:
        weights = memory.load(args.checkpoint)
        result = analyze(weights, args.delay, args.episodes)
        report = {"checkpoint_sha256": hashlib.sha256(
            pathlib.Path(args.checkpoint).read_bytes()).hexdigest(), **result}
        pathlib.Path(args.out).write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
    except memory.CheckpointError as exc:
        print(f"training.mem_trace: invalid checkpoint {args.checkpoint}: {exc}",
              file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.mem_trace: failed: {exc}", file=sys.stderr)
        return 1
    print(f"training.mem_trace: {result['variant']} delay={args.delay} "
          f"different={len(result['decisions']['different_episodes'])}/{result['episodes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
