"""Diagnose LAB-006 inference without training: export drift, sensitivity and memory use.

``divergence`` replays the episodes through the NumPy runtime, PyTorch float32, PyTorch float64
and an independent NumPy float64 reference. It reports the first tick where the paths drift,
the divergent episodes with targets and decisions, and which path is numerically closer. The
tool studies the loaded checkpoint only; the training-time export step is not replayed.
``sensitivity`` perturbs the hidden state, the memory read or both at one tick with a fixed 1e-6
direction. ``memory_use`` applies memory-only and hidden-only donor transplants, zero-read
variants, symbol masking and a frozen write; masking keeps the write on the real observation, but
for 5b the hidden-dependent gate still changes it. The tool never trains and never changes the
registered experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys

import numpy as np
import torch

from lab.agents import AGENTS, make_agent
from runtime import memory
from training import data, guard, mem_model
from training.e1_eval import _evaluate
from training.mem_e1_eval import _donors

UNKNOWN = "unknown"
THRESHOLDS = (("1e-6", 1e-6), ("1e-4", 1e-4), ("1e-2", 1e-2))
SENSITIVITY_TICKS = (0, 1, 5, 20, 40)
MEMORY_TICKS = (0, 1, 2, 3, 5, 10, 20, 40)
NOISE = 1e-6
SCOPE = "inference on the loaded checkpoint; the training-time export step is not replayed"


def _max_abs(lhs, rhs) -> float:
    difference = np.abs(np.asarray(lhs, np.float64) - np.asarray(rhs, np.float64))
    if not np.isfinite(difference).all():
        raise ValueError("non-finite state during diagnostics")
    return float(difference.max())


def _mean(values) -> float:
    return float(np.mean(values)) if len(values) else 0.0


def _write(policy, observations, hidden, state):
    """The runtime write rule, before the GRU reads the memory."""
    if policy.variant == "5a":
        return np.where(observations[:, 4:5] > 0.5, observations[:, :memory.MEMORY], state)
    gate = policy.gate(observations, hidden)[:, None]
    return (gate * observations[:, :memory.MEMORY]
            + (np.float32(1.0) - gate) * state).astype(np.float32)


def _advance(policy, observations, hidden, state, read=None, replace=None, replace_mask=None,
             freeze=False, mask_symbols=False, read_noise=None):
    """One tick: write, optional memory override, then feed the GRU the (possibly masked) read.

    Mirrors ``runtime.memory.Policy.step``; ``test_mem_diag`` checks exact equality for 5a/5b.
    ``read_noise`` perturbs only the value read by the GRU, not the stored write.
    """
    written = state if freeze else _write(policy, observations, hidden, state)
    if replace is not None:
        replacement = np.asarray(replace, dtype=np.float32)
        written = (replacement if replace_mask is None else
                   np.where(np.asarray(replace_mask)[:, None], replacement, written))
    seen = written if read is None else np.asarray(read, dtype=np.float32)
    if read_noise is not None:
        seen = seen + np.asarray(read_noise, dtype=np.float32)
    if mask_symbols:
        observations = observations.copy()
        observations[:, :memory.MEMORY] = 0.0
    outputs, hidden = policy._step.step(
        np.concatenate([observations, seen], axis=1), hidden)
    return outputs, hidden, written


def _run(policy, x, *, replace=None, replace_from=0, replace_mask=None,
         hidden_replace=None, hidden_from=0, hidden_mask=None,
         zero_from=None, zero_before=None, freeze_from=None,
         mask_from=None, mask_before=None):
    """Full trace under one intervention; all arrays are stacked by tick."""
    ticks, episodes, _ = x.shape
    zeros = np.zeros((episodes, memory.MEMORY), dtype=np.float32)
    hidden, state = policy.start(episodes)
    outputs, hiddens, states, gates = [], [], [], []
    for tick in range(ticks):
        if hidden_replace is not None and tick >= hidden_from:
            replacement = hidden_replace[tick]
            hidden = (replacement if hidden_mask is None else
                      np.where(np.asarray(hidden_mask)[:, None], replacement, hidden))
        observation = x[tick]
        if policy.variant == "5b":
            gates.append(policy.gate(observation, hidden))
        zero = ((zero_from is not None and tick >= zero_from)
                or (zero_before is not None and tick < zero_before))
        frozen = freeze_from is not None and tick >= freeze_from
        masked = ((mask_from is not None and tick >= mask_from)
                  or (mask_before is not None and tick < mask_before))
        replacement = replace[tick] if replace is not None and tick >= replace_from else None
        output, hidden, state = _advance(
            policy, observation, hidden, state, read=zeros if zero else None,
            replace=replacement, replace_mask=replace_mask, freeze=frozen,
            mask_symbols=masked)
        outputs.append(output)
        hiddens.append(hidden)
        states.append(state)
    return (np.stack(outputs), np.stack(hiddens), np.stack(states),
            np.stack(gates) if gates else None)


def _per_tick(lhs, rhs) -> np.ndarray:
    difference = np.abs(np.asarray(lhs, np.float64) - np.asarray(rhs, np.float64))
    return difference.reshape(difference.shape[0], -1).max(axis=1)


def _first_above(values, threshold):
    return next((index for index, value in enumerate(values) if value > threshold), None)


def _different_episodes(lhs, rhs) -> list[int]:
    """Episodes whose final NumPy and PyTorch decisions differ."""
    return [int(index) for index in
            np.nonzero(lhs[-1].argmax(1) != rhs[-1].argmax(1))[0]]


def _metrics(outputs, targets, donors, base_actions) -> dict:
    actions = outputs.argmax(1)
    included = donors >= 0
    donor_targets = targets[donors[included]]
    donor_actions = base_actions[donors[included]]
    return {
        "accuracy": _mean(actions == targets),
        "follow_donor": _mean(actions[included] == donor_targets),
        "keep_own": _mean(actions[included] == targets[included]),
        "follow_donor_action": _mean(actions[included] == donor_actions),
        "keep_own_action": _mean(actions[included] == base_actions[included]),
        "donor_accuracy": _mean(donor_actions == donor_targets),
        "episodes": int(len(targets)),
        "included": int(included.sum()),
    }


def _numpy_trace(weights, variant, x, dtype) -> dict:
    """Independent NumPy float64 (or float32) forward pass written out from the equations."""
    values = {name: np.asarray(value, dtype=dtype) for name, value in weights.items()}
    weight_ih, weight_hh = values["weight_ih"], values["weight_hh"]
    bias_ih, bias_hh = values["bias_ih"], values["bias_hh"]
    weight_out, bias_out = values["weight_out"], values["bias_out"]
    hidden_size = memory.HIDDEN
    episodes = x.shape[1]
    hidden = np.zeros((episodes, hidden_size), dtype=dtype)
    state = np.zeros((episodes, memory.MEMORY), dtype=dtype)
    outputs, hiddens, states, gates = [], [], [], []
    for observation in x:
        observation = observation.astype(dtype)
        if variant == "5a":
            state = np.where(observation[:, 4:5] > 0.5,
                             observation[:, :memory.MEMORY], state)
        else:
            gate = 1.0 / (1.0 + np.exp(-(observation @ values["gate_weight_x"]
                                         + hidden @ values["gate_weight_h"]
                                         + values["gate_bias"])))
            gates.append(gate)
            state = (gate[:, None] * observation[:, :memory.MEMORY]
                     + (1.0 - gate[:, None]) * state)
        inputs = np.concatenate([observation, state], axis=1)
        gate_x = inputs @ weight_ih.T + bias_ih
        gate_h = hidden @ weight_hh.T + bias_hh
        reset = 1.0 / (1.0 + np.exp(-(gate_x[:, :hidden_size]
                                      + gate_h[:, :hidden_size])))
        update = 1.0 / (1.0 + np.exp(-(gate_x[:, hidden_size:2 * hidden_size]
                                       + gate_h[:, hidden_size:2 * hidden_size])))
        candidate = np.tanh(gate_x[:, 2 * hidden_size:]
                            + reset * gate_h[:, 2 * hidden_size:])
        hidden = (1.0 - update) * candidate + update * hidden
        outputs.append(hidden @ weight_out.T + bias_out)
        hiddens.append(hidden)
        states.append(state)
    return {"output": np.stack(outputs), "hidden": np.stack(hiddens),
            "memory": np.stack(states), "gate": np.stack(gates) if gates else None}


def _gates_from_hidden(net, observations, hidden):
    gates, previous = [], torch.zeros_like(hidden[0])
    for tick in range(len(observations)):
        gates.append(torch.sigmoid(observations[tick] @ net.gate_weight_x
                                   + previous @ net.gate_weight_h + net.gate_bias))
        previous = hidden[tick]
    return torch.stack(gates)


def _torch_trace(weights, variant, x, dtype) -> dict:
    net = mem_model.from_weights(weights, variant).to(dtype)
    observations = torch.from_numpy(x.astype(np.float64 if dtype == torch.float64 else np.float32))
    with torch.no_grad():
        logits, hidden, states = net(observations)
        gates = _gates_from_hidden(net, observations, hidden) if variant == "5b" else None
    return {"output": logits.numpy(), "hidden": hidden.numpy(), "memory": states.numpy(),
            "gate": None if gates is None else gates.numpy()}


def _torch_gate_on_hidden(weights, x, hidden_trace) -> np.ndarray:
    net = mem_model.from_weights(weights, "5b").to(torch.float32)
    observations = torch.from_numpy(np.ascontiguousarray(x))
    hidden = torch.from_numpy(np.ascontiguousarray(hidden_trace))
    with torch.no_grad():
        return _gates_from_hidden(net, observations, hidden).numpy()


def _margins(trace, index) -> float:
    row = np.sort(np.asarray(trace["output"][-1, index], np.float64))
    return float(row[-1] - row[-2])


def _reference_report(reference, numpy_trace, torch32, names, targets, spread) -> dict:
    error = {name: {"numpy": _max_abs(numpy_trace[name], reference[name]),
                    "torch_float32": _max_abs(torch32[name], reference[name])}
             for name in names}
    closer = {}
    for name in names:
        difference = abs(error[name]["numpy"] - error[name]["torch_float32"])
        if spread[name] >= max(1e-12, difference):
            closer[name] = "inconclusive"
        else:
            closer[name] = ("numpy" if error[name]["numpy"] < error[name]["torch_float32"]
                            else "torch_float32"
                            if error[name]["torch_float32"] < error[name]["numpy"] else "tie")
    final = reference["output"][-1].argmax(1)
    return {
        "max_abs_error": error,
        "closer": closer,
        "decision_agreement": {
            "numpy": int(np.sum(numpy_trace["output"][-1].argmax(1) == final)),
            "torch_float32": int(np.sum(torch32["output"][-1].argmax(1) == final)),
            "decisions": int(len(targets)),
        },
    }


def divergence(weights: dict, variant: str, x: np.ndarray, targets: np.ndarray, base) -> dict:
    """NumPy vs PyTorch float32 drift, with two float64 references and target correctness."""
    numpy_trace = {"output": base[0], "hidden": base[1], "memory": base[2], "gate": base[3]}
    torch32 = _torch_trace(weights, variant, x, torch.float32)
    references = {"pytorch_float64": _torch_trace(weights, variant, x, torch.float64),
                  "numpy_float64": _numpy_trace(weights, variant, x, np.float64)}
    paths = {"numpy": numpy_trace, "torch_float32": torch32, **references}
    names = ("gate", "memory", "hidden", "output") if variant == "5b" else (
        "memory", "hidden", "output")
    spreads = {name: _max_abs(references["pytorch_float64"][name],
                              references["numpy_float64"][name]) for name in names}
    per_tick = {name: _per_tick(numpy_trace[name], torch32[name]).tolist() for name in names}
    first = {name: {label: _first_above(per_tick[name], value)
                    for label, value in THRESHOLDS} for name in names}
    different = _different_episodes(numpy_trace["output"], torch32["output"])
    details = {}
    for index in different:
        values = {name: _per_tick(numpy_trace[name][:, index],
                                  torch32[name][:, index]) for name in names}
        details[str(index)] = {
            "target": int(targets[index]),
            "decisions": {name: int(trace["output"][-1, index].argmax())
                          for name, trace in paths.items()},
            "correct": {name: bool(trace["output"][-1, index].argmax() == targets[index])
                        for name, trace in paths.items()},
            "margin": {name: _margins(trace, index) for name, trace in paths.items()},
            **{name: {"max_abs": float(values[name].max()),
                      "per_tick": values[name].tolist(),
                      "first_tick_above": {label: _first_above(values[name], value)
                                           for label, value in THRESHOLDS}}
               for name in names},
        }
    numpy_actions = numpy_trace["output"][-1].argmax(1)
    torch_actions = torch32["output"][-1].argmax(1)
    torch64_actions = references["pytorch_float64"]["output"][-1].argmax(1)
    result = {
        "variant": variant,
        "episodes": int(x.shape[1]),
        "different_episodes": different,
        "max_abs_per_tick": per_tick,
        "first_tick_above": first,
        "episode_details": details,
        "reference": {name: _reference_report(reference, numpy_trace, torch32, names,
                                              targets, spreads)
                      for name, reference in references.items()},
        "reference_spread": spreads,
        "reference_note": "closer is inconclusive when the float64 reference spread reaches the gap between the two errors; "
                          "target correctness is in errors",
        "errors": {name: int(np.sum(trace["output"][-1].argmax(1) != targets))
                   for name, trace in paths.items()},
        "pytorch64_only_episodes": [int(index) for index in
                                    np.nonzero((numpy_actions == torch_actions)
                                               & (numpy_actions != torch64_actions))[0]],
        "decision_changes_per_tick": [
            int(np.sum(numpy_trace["output"][tick].argmax(1)
                       != torch32["output"][tick].argmax(1)))
            for tick in range(x.shape[0])],
    }
    if variant == "5b":
        same = _per_tick(numpy_trace["gate"], _torch_gate_on_hidden(weights, x, base[1]))
        result["gate_same_hidden"] = {
            "max_abs": float(same.max()),
            "per_tick": same.tolist(),
            "first_tick_above": {label: _first_above(same, value)
                                 for label, value in THRESHOLDS},
        }
    return result


def _noise(shape) -> np.ndarray:
    values = np.ones(shape, dtype=np.float32)
    values[..., 1::2] = -1.0
    return values * np.float32(NOISE)


def sensitivity(policy, x, base) -> dict:
    """Fixed alternating 1e-6 perturbation of hidden, memory and both at registered ticks."""
    outputs, hiddens, states, _ = base
    ticks, episodes, _ = x.shape
    actions = outputs[-1].argmax(1)
    per_k = {}
    for k in SENSITIVITY_TICKS:
        if k >= ticks:
            continue
        zero_h = np.zeros((episodes, memory.HIDDEN), np.float32)
        zero_m = np.zeros((episodes, memory.MEMORY), np.float32)
        hidden_before = zero_h if k == 0 else hiddens[k - 1]
        state_before = zero_m if k == 0 else states[k - 1]
        channels = {}
        for name, hidden_noise, state_noise in (
                ("hidden", _noise(hidden_before.shape),
                 np.zeros((episodes, memory.MEMORY), np.float32)),
                ("memory", np.zeros((episodes, memory.HIDDEN), np.float32),
                 _noise(state_before.shape)),
                ("both", _noise(hidden_before.shape), _noise(state_before.shape))):
            hidden = hidden_before + hidden_noise
            state = state_before.copy()
            read_noise = state_noise if np.any(state_noise) else None
            final = None
            for tick in range(k, ticks):
                final, hidden, state = _advance(
                    policy, x[tick], hidden, state,
                    read_noise=read_noise if tick == k else None)
            final_hidden = _max_abs(hidden, hiddens[-1])
            final_memory = _max_abs(state, states[-1])
            initial_hidden = float(np.abs(hidden_noise).max())
            initial_memory = float(np.abs(state_noise).max())
            if name == "memory":
                amplification = (final_hidden / initial_memory
                                 if initial_memory > 0.0 else None)
                basis = "hidden_response_per_memory_read"
            else:
                ratios = [(final, initial) for final, initial in
                          ((final_hidden, initial_hidden), (final_memory, initial_memory))
                          if initial > 0.0]
                amplification = (max(final / initial for final, initial in ratios)
                                 if ratios else None)
                basis = "max_of_hidden_and_memory" if name == "both" else "hidden"
            channels[name] = {
                "initial_hidden_diff": initial_hidden,
                "initial_memory_diff": initial_memory,
                "final_hidden_diff": final_hidden,
                "final_memory_diff": final_memory,
                "final_output_diff": _max_abs(final, outputs[-1]),
                "amplification": amplification,
                "amplification_basis": basis,
                "decision_changes": int(np.sum(final.argmax(1) != actions)),
            }
        per_k[str(k)] = channels
    return {"path": "numpy", "direction": "alternating-sign",
            "memory_perturbation": "noise added to the memory read at tick k",
            "ticks": [int(k) for k in per_k], "per_tick": per_k}


def _donor_trace(trace, donors):
    result = np.zeros_like(trace)
    valid = donors >= 0
    result[:, valid] = trace[:, donors[valid]]
    return result, valid


def memory_use(policy, x, targets, base, delay: int, split: str) -> dict:
    """Two donor transplants, zero-read variants, symbol masking and a frozen write."""
    ticks = x.shape[0]
    outputs, hiddens, states, gates = base
    base_actions = outputs[-1].argmax(1)
    donors = np.asarray(_donors(targets))
    donor_memory, valid = _donor_trace(states, donors)
    hidden_before = np.concatenate([np.zeros_like(hiddens[:1]), hiddens[:-1]], axis=0)
    donor_hidden, _ = _donor_trace(hidden_before, donors)
    ladder = sorted({k for k in MEMORY_TICKS + (ticks - 2, ticks - 1) if 0 <= k < ticks})

    def result(trace):
        values = _metrics(trace[0][-1], targets, donors, base_actions)
        if gates is not None:
            means = trace[3].mean(axis=1)
            values["gate_mean_per_tick"] = means.tolist()
            values["gate_open_ticks"] = int(np.sum(means > 0.5))
        return values

    per_tick = {}
    for k in ladder:
        per_tick[str(k)] = {
            "swap_from_k": result(_run(policy, x, replace=donor_memory, replace_from=k,
                                       replace_mask=valid)),
            "hidden_swap_from_k": result(_run(policy, x, hidden_replace=donor_hidden,
                                              hidden_from=k, hidden_mask=valid)),
            "zero_read_from_k": result(_run(policy, x, zero_from=k)),
            "zero_read_before_k": result(_run(policy, x, zero_before=k)),
            "mask_symbols_from_k": result(_run(policy, x, mask_from=k)),
            "mask_symbols_before_k": result(_run(policy, x, mask_before=k)),
            "mask_symbols_zero_read_from_k": result(_run(policy, x, mask_from=k, zero_from=k)),
            "write_off_from_k": result(_run(policy, x, freeze_from=k)),
        }
    ordinary = _evaluate(memory.MemoryAgent(policy), delay, split, len(targets))["accuracy"]
    ordinary_actions = np.asarray([_ordinary_action(policy, x, index)
                                   for index in range(len(targets))])
    control = _metrics(outputs[-1], targets, donors, base_actions)
    references = {name: _evaluate(make_agent(name), delay, split, len(targets))["accuracy"]
                  for name in AGENTS}
    random_accuracy = references["random"]
    gap = references["scripted_memory"] - random_accuracy
    normalized_control = ((control["accuracy"] - random_accuracy) / gap
                          if gap >= 0.2 else None)
    return {
        "control": {**control, "ordinary_accuracy": ordinary,
                    "normalized": normalized_control,
                    "matches_ordinary": bool(
                        math.isclose(control["accuracy"], ordinary, abs_tol=1e-12)
                        and np.array_equal(outputs[-1].argmax(1), ordinary_actions))},
        "references": references,
        "gap": gap,
        "notes": {
            "swap_from_k": "donor memory after the write, continuously overwritten at every "
                            "tick >= k (a single transplant only for the last k); mem_e1_eval._memory_swap "
                            "uses pre-write memory at the query tick",
            "hidden_swap_from_k": "donor hidden clamped before each tick >= k; "
                                  "not a one-time transplant",
            "mask_symbols": "GRU input symbols zeroed; the write uses the original observation, "
                            "but 5b still changes it through the hidden-dependent gate",
            "write_off_from_k": "memory frozen at tick k-1; gate stats are would-be",
        },
        "ticks": ladder,
        "per_tick": per_tick,
        "gate_mean_per_tick": None if gates is None else gates.mean(axis=1).tolist(),
        "gate_open_ticks": None if gates is None else int(
            np.sum(gates.mean(axis=1) > 0.5)),
    }


def _ordinary_action(policy, x, index) -> int:
    hidden, state = policy.start(1)
    output = None
    for tick in range(x.shape[0]):
        output, hidden, state = policy.step(x[tick, index][None], hidden, state)
    return int(output.argmax(1)[0])


def analyze(weights: dict, delay: int, split: str, episodes: int) -> dict:
    variant = memory.weights_variant(weights)
    policy = memory.Policy(weights)
    x, targets = data.batch(split, 0, episodes, delay, allow_test=split == "test")
    base = _run(policy, x)
    return {
        "variant": variant,
        "scope": SCOPE,
        "limits": "gate_same_hidden recomputes the torch gate from the same hidden trace, "
                  "not Net.forward's internal gate; zero-read and swap are inference "
                  "diagnostics, not proof of memory use.",
        "divergence": divergence(weights, variant, x, targets, base),
        "sensitivity": sensitivity(policy, x, base),
        "memory_use": memory_use(policy, x, targets, base, delay, split),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.mem_diag", description=__doc__)
    parser.add_argument("checkpoint", help="path to an ala-grumem checkpoint")
    parser.add_argument("--delay", type=int, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--experiment")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    return parser


def _problem(args, directory) -> str | None:
    if args.delay < 0:
        return "delay must be non-negative"
    if args.episodes < 1:
        return "episodes must be at least 1"
    return guard.check_split(args.split, args.experiment, args.commit, args.image,
                             args.dirty, directory)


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
        print(f"training.mem_diag: {problem}", file=sys.stderr)
        return 2
    try:
        weights = memory.load(args.checkpoint)
        result = analyze(weights, args.delay, args.split, args.episodes)
        report = {
            "commit": args.commit, "image": args.image, "dirty": args.dirty,
            "experiment": args.experiment, "delay": args.delay, "split": args.split,
            "episodes": args.episodes,
            "checkpoint_sha256": hashlib.sha256(
                pathlib.Path(args.checkpoint).read_bytes()).hexdigest(),
            **result,
        }
        pathlib.Path(args.out).write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
    except memory.CheckpointError as exc:
        print(f"training.mem_diag: invalid checkpoint {args.checkpoint}: {exc}",
              file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.mem_diag: failed: {exc}", file=sys.stderr)
        return 1
    print(f"training.mem_diag: {result['variant']} delay={args.delay} "
          f"divergent={len(result['divergence']['different_episodes'])} "
          f"control={result['memory_use']['control']['accuracy']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
