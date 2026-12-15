"""Evaluate an ``ala-grumem`` checkpoint on E1 with memory and hidden-state interventions.

The report holds the normalized accuracy against the same reference agents as
``training.e1_eval`` and interventions on the same episodes: ``memory_reset`` and
``hidden_reset`` zero the memory or the GRU state just before the query tick, while
``memory_swap`` replaces the memory with a donor episode's real memory; 5b also reports the
observational mean gate on cue, distractor and query ticks.  ``parity`` compares the NumPy runtime
with PyTorch: every decision must agree (ADR 0008), NaN/Inf is an error and a difference above
1e-4 is reported but does not fail.  The CLI refuses ``test`` unless ``training.guard`` allows
it and never prints a traceback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np
import torch

from lab.agents import AGENTS, make_agent
from runtime import memory
from training import data, guard, mem_model
from training.e1_eval import _evaluate

TOLERANCE = 1e-4
UNKNOWN = "unknown"


def _max_abs(lhs, rhs) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        difference = np.abs(np.asarray(lhs, np.float64) - np.asarray(rhs, np.float64))
    return float("inf") if not np.isfinite(difference).all() else float(difference.max())


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _run(policy, x: np.ndarray, targets: np.ndarray, intervention: str | None = None):
    """Batched accuracy and (5b) gate means; interventions zero state before the query tick."""
    if intervention not in (None, "memory_reset", "hidden_reset"):
        raise ValueError(f"unknown intervention {intervention!r}")
    ticks, _, _ = x.shape
    hidden, memory_state = policy.start(x.shape[1])
    cue, distractor, query, outputs = [], [], [], None
    for tick in range(ticks):
        if tick == ticks - 1:
            if intervention == "memory_reset":
                memory_state = np.zeros_like(memory_state)
            elif intervention == "hidden_reset":
                hidden = np.zeros_like(hidden)
        if policy.variant == "5b":
            gate = policy.gate(x[tick], hidden)
            cue.extend(gate[x[tick, :, 4] > 0.5].tolist())
            mask = (x[tick, :, 4] < 0.5) & (x[tick, :, 5] < 0.5)
            distractor.extend(gate[mask].tolist())
            query.extend(gate[x[tick, :, 5] > 0.5].tolist())
        outputs, hidden, memory_state = policy.step(x[tick], hidden, memory_state)
    accuracy = float(np.mean(np.argmax(outputs, axis=1) == targets))
    gates = None
    if policy.variant == "5b":
        gates = {"gate_cue": _mean(cue), "gate_distractor": _mean(distractor),
                 "gate_query": _mean(query)}
    return accuracy, gates


def _donors(targets: np.ndarray) -> list[int]:
    """Deterministic donor per episode: the first cyclic episode with a different target, or -1."""
    total = len(targets)
    donors = []
    for index, target in enumerate(targets):
        donor = -1
        for step in range(1, total):
            candidate = (index + step) % total
            if targets[candidate] != target:
                donor = candidate
                break
        donors.append(donor)
    return donors


def _memory_swap(policy, x: np.ndarray, targets: np.ndarray) -> dict:
    """Swap each query-tick memory for a donor's real memory after the write, before the GRU."""
    ticks, episodes, _ = x.shape
    donors = _donors(targets)
    hidden, memory_state = policy.start(episodes)
    for tick in range(ticks):
        replace = None
        if tick == ticks - 1:
            before = memory_state.copy()
            replace = before.copy()
            for index, donor in enumerate(donors):
                if donor >= 0:
                    replace[index] = before[donor]
        outputs, hidden, memory_state = policy.step(x[tick], hidden, memory_state,
                                                    replace_memory=replace)
    actions = np.argmax(outputs, axis=1)
    included = [i for i, donor in enumerate(donors) if donor >= 0]
    follow = sum(int(actions[i] == targets[donors[i]]) for i in included)
    keep = sum(int(actions[i] == targets[i]) for i in included)
    total = len(included)

    def fraction(count: int) -> float:
        return count / total if total else 0.0

    return {"follow_donor": fraction(follow), "keep_own": fraction(keep),
            "other": fraction(total - follow - keep), "episodes": total,
            "skipped": episodes - total}


def _parity_batch(weights: dict, x: np.ndarray) -> tuple[dict, np.ndarray]:
    """Compare every tick of the NumPy path with PyTorch on ``x``; returns fields and actions."""
    net = mem_model.from_weights(weights)
    with torch.no_grad():
        logits, torch_hidden, torch_memory = net(torch.from_numpy(x))
    logits, torch_hidden, torch_memory = (logits.numpy(), torch_hidden.numpy(),
                                          torch_memory.numpy())
    policy = memory.Policy(weights)
    hidden, memory_state = policy.start(x.shape[1])
    output_max = hidden_max = memory_max = 0.0
    disagreements = 0
    actions = np.zeros(x.shape[1], dtype=np.int64)
    for tick in range(x.shape[0]):
        outputs, hidden, memory_state = policy.step(x[tick], hidden, memory_state)
        output_max = max(output_max, _max_abs(outputs, logits[tick]))
        hidden_max = max(hidden_max, _max_abs(hidden, torch_hidden[tick]))
        memory_max = max(memory_max, _max_abs(memory_state, torch_memory[tick]))
        if tick == x.shape[0] - 1:
            actions = outputs.argmax(1)
            disagreements = int((actions != logits[tick].argmax(1)).sum())
    return {"output_max_abs": output_max, "hidden_max_abs": hidden_max,
            "memory_max_abs": memory_max, "disagreements": disagreements}, actions


def _parity(weights: dict, delay: int, split: str, episodes: int) -> dict:
    """Compare every tick of the NumPy path with PyTorch on the evaluated episodes."""
    x, _ = data.batch(split, 0, episodes, delay, allow_test=split == "test")
    fields, _ = _parity_batch(weights, x)
    output_max, hidden_max, memory_max = (
        fields["output_max_abs"], fields["hidden_max_abs"], fields["memory_max_abs"])
    return {
        "variant": memory.weights_variant(weights),
        "episodes": int(episodes),
        "decisions": int(episodes),
        **fields,
        "tolerance": TOLERANCE,
        "tolerance_exceeded": bool(
            max(output_max, hidden_max, memory_max) > TOLERANCE),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.mem_e1_eval", description=__doc__)
    parser.add_argument("checkpoint", help="path to an ala-grumem checkpoint")
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--experiment")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--test-block")
    parser.add_argument("--out", required=True, help="output JSON report")
    return parser


def _problem(args, directory) -> str | None:
    if args.delay < 0:
        return "delay must be non-negative"
    if args.episodes < 1:
        return "episodes must be at least 1"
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
        print(f"training.mem_e1_eval: {problem}", file=sys.stderr)
        return 2
    try:
        weights = memory.load(args.checkpoint)
        variant = memory.weights_variant(weights)
        policy = memory.Policy(weights)
        result = _evaluate(memory.MemoryAgent(policy), args.delay, args.split, args.episodes)
        references = {name: _evaluate(make_agent(name), args.delay, args.split, args.episodes)
                      for name in AGENTS}
        x, targets = data.batch(args.split, 0, args.episodes, args.delay,
                                allow_test=args.split == "test")
        _, gates = _run(policy, x, targets)
        memory_reset, _ = _run(policy, x, targets, "memory_reset")
        hidden_reset, _ = _run(policy, x, targets, "hidden_reset")
        memory_swap = _memory_swap(policy, x, targets)
        parity = _parity(weights, args.delay, args.split, args.episodes)
        for field in ("output_max_abs", "hidden_max_abs", "memory_max_abs"):
            if not np.isfinite(parity[field]):
                print(f"training.mem_e1_eval: non-finite difference {parity!r}", file=sys.stderr)
                return 1
        random_accuracy = references["random"]["accuracy"]
        gap = references["scripted_memory"]["accuracy"] - random_accuracy
        if gap < 0.2:
            print(f"training.mem_e1_eval: scripted_memory - random = {gap:.3f} < 0.2",
                  file=sys.stderr)
            return 2

        def normalized(accuracy: float) -> float | None:
            return (accuracy - random_accuracy) / gap if gap else None

        result["normalized"] = normalized(result["accuracy"])
        report = {
            "commit": args.commit,
            "image": args.image,
            "dirty": args.dirty,
            "experiment": args.experiment,
            "delay": args.delay,
            "split": args.split,
            "episodes": args.episodes,
            "variant": variant,
            "checkpoint_sha256": hashlib.sha256(
                pathlib.Path(args.checkpoint).read_bytes()).hexdigest(),
            "agents": {**references, "memory": result},
            "interventions": {
                "memory_reset": {"accuracy": memory_reset,
                                 "normalized": normalized(memory_reset)},
                "hidden_reset": {"accuracy": hidden_reset,
                                 "normalized": normalized(hidden_reset)},
                "memory_swap": memory_swap,
            },
            "gate_cue": None if gates is None else gates["gate_cue"],
            "gate_distractor": None if gates is None else gates["gate_distractor"],
            "gate_query": None if gates is None else gates["gate_query"],
            "parity": parity,
            "passed": bool(parity["disagreements"] == 0),
        }
        pathlib.Path(args.out).write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
    except memory.CheckpointError as exc:
        print(f"training.mem_e1_eval: invalid checkpoint {args.checkpoint}: {exc}",
              file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.mem_e1_eval: failed: {exc}", file=sys.stderr)
        return 1
    if parity["tolerance_exceeded"]:
        print(f"training.mem_e1_eval: WARNING tolerance {TOLERANCE} exceeded {parity!r}",
              file=sys.stderr)
    if not report["passed"]:
        print(f"training.mem_e1_eval: FAILED {parity!r}", file=sys.stderr)
        return 1
    print(f"training.mem_e1_eval: {variant} accuracy={result['accuracy']:.3f} "
          f"normalized={result['normalized']:.3f} decisions={parity['decisions']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
