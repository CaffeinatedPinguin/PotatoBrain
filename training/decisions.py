"""Compare NumPy runtime decisions with PyTorch on E1 (LAB-004).

Both sides start from a zero hidden state; outputs and hidden states are compared on every
tick and argmax decisions at the query tick. Batch invariance is checked separately: the query
decisions of the batched NumPy path and of one :class:`runtime.agent.GruAgent` per episode (one
observation at a time, reset before each episode) must match; ``single_disagreements`` counts
mismatches and ``passed`` requires zero on both paths. The single-agent check is not a second
implementation, so ``numpy_min_margin`` (the NumPy top-two gap) shows whether a mismatch is a
near-tie. A difference above ``TOLERANCE`` sets ``tolerance_exceeded`` and is explained by a
PyTorch float64 reference run instead of failing the run. The CLI refuses ``test`` unless
:func:`training.guard.check_split` allows it and the ``--test-block`` token matches the run;
non-finite or refused runs write no report and never print a traceback.
"""

from __future__ import annotations

import argparse, hashlib, json, pathlib, sys

import numpy as np
import torch

from runtime import checkpoint, memory, policy
from runtime.agent import GruAgent
from training import data, guard, model

TOLERANCE = 1e-4
UNKNOWN = "unknown"

def _max_abs(lhs, rhs) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        difference = np.abs(np.asarray(lhs, np.float64) - np.asarray(rhs, np.float64))
    return float("inf") if not np.isfinite(difference).all() else float(difference.max())

def single_decisions(weights: dict, x: np.ndarray, agent_factory=GruAgent,
                     policy_factory=policy.Policy) -> np.ndarray:
    """Batch-invariance check: one agent per episode, reset first, one observation at a time."""
    agent = agent_factory(policy_factory(weights))
    actions = np.empty(x.shape[1], dtype=np.int64)
    for episode in range(x.shape[1]):
        agent.reset()
        for tick in range(x.shape[0]):
            action = agent.act(x[tick, episode])
        actions[episode] = int(action)
    return actions

def _is_memory(weights: dict) -> bool:
    """Whether ``weights`` is an ``ala-grumem`` checkpoint rather than a plain GRU."""
    if set(weights) not in (set(memory.BASE_KEYS), set(memory.BASE_KEYS + memory.GATE_KEYS)):
        return False
    return (weights["weight_ih"].shape == (3 * memory.HIDDEN, memory.INPUTS)
            and weights["weight_hh"].shape == (3 * memory.HIDDEN, memory.HIDDEN)
            and weights["weight_out"].shape == (memory.OUTPUTS, memory.HIDDEN))


def compare_memory(weights: dict, x: np.ndarray, agent_factory=None) -> dict:
    """Decision parity for an explicit-memory checkpoint (batch and single-agent paths)."""
    from training import mem_e1_eval
    agent_factory = agent_factory or memory.MemoryAgent
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError("x must have shape (ticks>=1, episodes>=1, inputs)")
    fields, batch_actions = mem_e1_eval._parity_batch(weights, x)
    single = single_decisions(weights, x, agent_factory, memory.Policy)
    return {"variant": memory.weights_variant(weights), "episodes": int(x.shape[1]),
            **fields,
            "single_disagreements": int((single != batch_actions).sum())}


def compare(weights: dict, x: np.ndarray, agent_factory=None) -> dict:
    """Compare outputs, states and query decisions; ``min_margin`` is PyTorch's top-two gap.

    The float64 fields measure the NumPy path and the float32 PyTorch mirror against the same
    PyTorch double reference, so a tolerance warning can be attributed to float32 rounding.
    """
    if _is_memory(weights):
        return compare_memory(weights, x, agent_factory)
    agent_factory = agent_factory or GruAgent
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError("x must have shape (ticks>=1, episodes>=1, inputs)")
    ticks, episodes, _ = x.shape
    runtime, net = policy.Policy(weights), model.from_weights(weights)
    reference_net = model.from_weights(weights).double()
    width = runtime.hidden
    hidden, torch_hidden = runtime.start(episodes), torch.zeros(1, episodes, width)
    double_hidden = torch.zeros(1, episodes, width, dtype=torch.float64)
    output_max = hidden_max = 0.0
    numpy64_max = torch64_max = 0.0
    disagreements, numpy64_disagree, torch64_disagree = 0, 0, 0
    batch_actions = np.zeros(episodes, dtype=np.int64)
    numpy_min_margin = 0.0
    min_margin = float("inf")
    with torch.no_grad():
        for tick in range(ticks):
            outputs, hidden = runtime.step(x[tick], hidden)
            gru_out, torch_hidden = net.gru(torch.from_numpy(x[tick][None]), torch_hidden)
            reference = net.linear(gru_out[0]).numpy()
            double_out, double_hidden = reference_net.gru(
                torch.from_numpy(x[tick][None]).double(), double_hidden)
            double_reference = reference_net.linear(double_out[0]).numpy()
            output_max = max(output_max, _max_abs(outputs, reference))
            hidden_max = max(hidden_max, _max_abs(hidden, torch_hidden[0].numpy()))
            numpy64_max = max(numpy64_max, _max_abs(hidden, double_hidden[0].numpy()))
            torch64_max = max(torch64_max,
                              _max_abs(torch_hidden[0].numpy(), double_hidden[0].numpy()))
            if tick == ticks - 1:
                finite = np.isfinite(outputs).all(1) & np.isfinite(reference).all(1)
                batch_actions = outputs.argmax(1)
                top2_numpy = np.sort(outputs, axis=1)[:, -2:]
                numpy_min_margin = float((top2_numpy[:, 1] - top2_numpy[:, 0]).min())
                disagreements = int((~finite | (outputs.argmax(1) != reference.argmax(1))).sum())
                numpy64_disagree = int((outputs.argmax(1) != double_reference.argmax(1)).sum())
                torch64_disagree = int((reference.argmax(1) != double_reference.argmax(1)).sum())
                if finite.all():
                    top2 = np.sort(reference, axis=1)[:, -2:]
                    min_margin = float((top2[:, 1] - top2[:, 0]).min())
    single = single_decisions(weights, x, agent_factory)
    single_disagreements = int((single != batch_actions).sum())
    return {"episodes": int(episodes), "disagreements": disagreements,
            "single_disagreements": single_disagreements,
            "output_max_abs": output_max, "hidden_max_abs": hidden_max,
            "min_margin": min_margin, "numpy_min_margin": numpy_min_margin,
            "numpy_float64_hidden_max_abs": numpy64_max,
            "torch_float64_hidden_max_abs": torch64_max,
            "float64_disagreements_numpy": numpy64_disagree,
            "float64_disagreements_torch": torch64_disagree}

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
    parser.add_argument("--test-block",
                        help="token written by training/exp_run.sh before a test run")
    parser.add_argument("--out", required=True, help="output JSON report")
    return parser

def _test_block_problem(args) -> str | None:
    """A test run must carry the token that the runner wrote for its block."""
    return guard.check_test_block(args.split, args.test_block, args.experiment, args.commit,
                                  args.delay, args.episodes, args.start)

def _problem(args, directory) -> str | None:
    if args.delay < 0 or args.start < 0:
        return "delay and start must be non-negative"
    if args.episodes < 1:
        return "episodes must be at least 1"
    problem = guard.check_split(args.split, args.experiment, args.commit, args.image,
                                args.dirty, directory)
    if problem is not None:
        return problem
    if args.split == "test":
        return _test_block_problem(args)
    return None

def main(argv: list[str] | None = None, experiments_dir=None) -> int:
    """Run the CLI; 0 when batch and single-agent decisions agree, also above the tolerance."""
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
        try:
            weights = checkpoint.load(args.checkpoint)
        except checkpoint.CheckpointError as gru_error:
            try:
                weights = memory.load(args.checkpoint)
            except memory.CheckpointError:
                raise gru_error from None
        x, _ = data.batch(args.split, args.start, args.episodes, args.delay,
                          allow_test=args.split == "test")
        result = compare(weights, x)
        finite_fields = [field for field in (
            "output_max_abs", "hidden_max_abs", "memory_max_abs",
            "numpy_float64_hidden_max_abs", "torch_float64_hidden_max_abs")
            if field in result]
        finite = all(np.isfinite(result[field]) for field in finite_fields)
        if not finite:
            print(f"training.decisions: non-finite difference {result!r}", file=sys.stderr)
            return 1
        tolerance_exceeded = bool(any(result[field] > TOLERANCE for field in (
            "output_max_abs", "hidden_max_abs", "memory_max_abs") if field in result))
        report = {**result, "commit": args.commit, "image": args.image, "dirty": args.dirty,
                  "experiment": args.experiment, "delay": args.delay, "split": args.split,
                  "start": args.start, "tolerance": TOLERANCE,
                  "tolerance_exceeded": tolerance_exceeded,
                  "checkpoint_sha256": hashlib.sha256(
                      pathlib.Path(args.checkpoint).read_bytes()).hexdigest()}
        report["passed"] = bool(result["disagreements"] == 0
                                and result["single_disagreements"] == 0)
        pathlib.Path(args.out).write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    except checkpoint.CheckpointError as exc:
        print(f"training.decisions: invalid checkpoint {args.checkpoint}: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.decisions: failed: {exc}", file=sys.stderr)
        return 1
    if tolerance_exceeded:
        print(f"training.decisions: WARNING tolerance {TOLERANCE} exceeded {result!r}",
              file=sys.stderr)
    if not report["passed"]:
        print(f"training.decisions: FAILED {result!r} tolerance={TOLERANCE}", file=sys.stderr)
        return 1
    print(f"training.decisions: passed {result!r}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
