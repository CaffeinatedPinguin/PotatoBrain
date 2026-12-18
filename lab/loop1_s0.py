"""LOOP1 S0 integrity harness (val only): determinism, save/restore, leakage and adapter check.

This is a harness, not a capability experiment: it runs the simple random and reactive test
stubs on the minimal 2D world, verifies deterministic traces, state/action hashes across
save/restore and a fresh-brain swap, reports separate counters and CPU/state size per world
and model seed, and records the static I1e adapter feasibility check.  ``test`` is refused.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import resource
import sys
import time
from pathlib import Path

from lab.env import SPLITS
from lab.loop1_contract import (Evaluator, Runner, canonical, component_hashes, make_brain,
                                swap_brain)
from lab.loop1_world import (ACTION_NAMES, DEFAULT_FLAGS, FLAG_NAMES, RADIUS, World, Body,
                             body_seed, evaluator_seed, normalize_flags)

EXPERIMENT = "loop1-s0"
DEFAULT_WORLDS, DEFAULT_SEEDS, DEFAULT_TICKS = 3, (0, 1, 2), 32
STUB_BRAINS = ("random", "reactive")


def _make_runner(split: str, index: int, seed: int, kind: str, flags: dict) -> Runner:
    world = World(split, index, flags)
    body = Body(world.start, body_seed(split, index))
    evaluator = Evaluator(evaluator_seed(split, index))
    return Runner(world, body, make_brain(kind, seed), evaluator)


def _row(split: str, index: int, seed: int, kind: str, ticks: int,
         flags: dict) -> dict:
    started = time.process_time_ns()
    runner = _make_runner(split, index, seed, kind, flags)
    actions = runner.run(ticks)
    elapsed_ns = time.process_time_ns() - started
    hashes = component_hashes(runner)

    again = _make_runner(split, index, seed, kind, flags)
    repeat_actions = again.run(ticks)
    deterministic = (actions == repeat_actions
                     and runner.trace_hash == again.trace_hash
                     and runner.actions_hash == again.actions_hash
                     and hashes == component_hashes(again))

    mid = max(1, len(actions) // 2) if actions else 0
    saved = _make_runner(split, index, seed, kind, flags)
    first = saved.run(mid)
    mid_hashes = component_hashes(saved)
    state = json.loads(canonical(saved.snapshot()).decode("utf-8"))
    restored = Runner.from_state(state)
    second = restored.run(len(actions) - mid)
    save_restore = (first + second == actions
                    and restored.trace_hash == runner.trace_hash
                    and restored.actions_hash == runner.actions_hash
                    and component_hashes(restored) == hashes)

    swapped = swap_brain(state, lambda: make_brain(kind, seed))
    brain_swap = (component_hashes(swapped)["world"] == mid_hashes["world"]
                  and component_hashes(swapped)["body"] == mid_hashes["body"]
                  and all(value == 0 for value in swapped.brain.counters.values()))
    return {
        "world": index, "seed": seed, "brain": kind, "steps": len(actions),
        "done": bool(runner.body.done), "alive": bool(runner.body.alive),
        "final_needs": list(runner.body.needs),
        "last_outcome": runner.body.last_outcome,
        "trace_sha256": runner.trace_hash, "actions_sha256": runner.actions_hash,
        "state_sha256": hashes["all"], "component_hashes": hashes,
        "deterministic": deterministic, "save_restore": save_restore,
        "brain_swap": brain_swap, "counters": dict(runner.brain.counters),
        "evaluator": runner.evaluator.summary(),
        "cpu_us_per_tick": (elapsed_ns / len(actions) / 1000.0) if actions else 0.0,
        "state_bytes": len(canonical(runner.snapshot())),
    }


def _summary(rows: list[dict], seeds: tuple[int, ...]) -> list[dict]:
    out = []
    for seed in seeds:
        for kind in STUB_BRAINS:
            group = [row for row in rows if row["seed"] == seed and row["brain"] == kind]
            cpu = sorted(row["cpu_us_per_tick"] for row in group)
            sizes = sorted(row["state_bytes"] for row in group)
            middle = len(group) // 2
            out.append({
                "seed": seed, "brain": kind, "runs": len(group),
                "steps_median": sorted(row["steps"] for row in group)[middle],
                "own_exp_total": sum(row["counters"]["own_exp"] for row in group),
                "delivered_exp_total": sum(row["counters"]["delivered_exp"] for row in group),
                "updates_total": sum(row["counters"]["updates"] for row in group),
                "replays_total": sum(row["counters"]["replays"] for row in group),
                "predictions_total": sum(row["counters"]["predictions"] for row in group),
                "decisions_total": sum(row["counters"]["decisions"] for row in group),
                "cpu_us_per_tick_min": cpu[0], "cpu_us_per_tick_median": cpu[middle],
                "cpu_us_per_tick_max": cpu[-1],
                "state_bytes_min": sizes[0], "state_bytes_median": sizes[middle],
                "state_bytes_max": sizes[-1],
                "deterministic_all": all(row["deterministic"] for row in group),
                "save_restore_all": all(row["save_restore"] for row in group),
                "brain_swap_all": all(row["brain_swap"] for row in group),
            })
    return out


def adapter_assessment() -> dict:
    """Static interface check of the existing I1e components against the 2D contract."""
    import inspect

    from lab import e5a_voi, i1_life, skill, skill_i0
    from lab.skill_latent_life import LatentModel

    patch_cells = (2 * RADIUS + 1) ** 2
    info_bits = patch_cells * math.log2(5) + 2 * math.log2(65)

    def params(obj):
        return list(inspect.signature(obj).parameters)[1:]

    return {
        "components": {
            "I0Agent.decide": params(skill_i0.I0Agent.decide),
            "LatentModel.observe": params(LatentModel.observe),
            "GapVoiAcquirer.choose": params(i1_life.GapVoiAcquirer.choose),
            "LearnedVoiAgent.act": params(e5a_voi.LearnedVoiAgent.act),
        },
        "existing_item_bits": skill.BITS,
        "existing_ops": skill.OPS,
        "loop1_actions": len(ACTION_NAMES),
        "loop1_patch_cells": patch_cells,
        "loop1_observation_info_bits_lower_bound": round(info_bits, 1),
        "injective_8bit_mapping_possible": info_bits <= skill.BITS,
        "thin_adapter_feasible": False,
        "decision": "do_not_fork_or_rebuild; defer I1e candidate and present variants",
    }


def evaluate(split: str = "val", worlds: int = DEFAULT_WORLDS,
             seeds: tuple[int, ...] = DEFAULT_SEEDS, ticks: int = DEFAULT_TICKS,
             flags: dict | None = None, commit: str = "unknown",
             dirty: str = "unknown", image: str = "unknown") -> dict:
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    seeds = tuple(seeds)
    if (not isinstance(worlds, int) or worlds < 1 or ticks < 1 or not seeds
            or any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds)):
        raise ValueError("worlds and ticks must be positive; seeds must be integers")
    flags = normalize_flags(flags)
    rows = [_row(split, index, seed, kind, ticks, flags)
            for index in range(worlds) for seed in seeds for kind in STUB_BRAINS]
    checks = {
        "rows": len(rows),
        "deterministic_rows": sum(row["deterministic"] for row in rows),
        "save_restore_rows": sum(row["save_restore"] for row in rows),
        "brain_swap_rows": sum(row["brain_swap"] for row in rows),
        "all_integrity_rows": all(row["deterministic"] and row["save_restore"]
                                  and row["brain_swap"] for row in rows),
        "test_refusal_api": True,
    }
    try:
        World("test", 0)
    except ValueError:
        pass
    else:
        checks["test_refusal_api"] = False
    return {
        "experiment": EXPERIMENT, "split": split, "worlds": worlds,
        "seeds": list(seeds), "ticks": ticks, "flags": flags,
        "flag_names": list(FLAG_NAMES), "default_flags": dict(DEFAULT_FLAGS),
        "stub_brains": list(STUB_BRAINS), "commit": commit, "dirty": dirty,
        "image": image, "python": platform.python_version(),
        "platform": platform.platform(),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "checks": checks, "adapter": adapter_assessment(),
        "rows": rows, "summary": _summary(rows, seeds),
    }


def render_report(result: dict) -> str:
    lines = [
        f"experiment: {result['experiment']} split: {result['split']} "
        f"worlds: {result['worlds']} seeds: {result['seeds']} ticks: {result['ticks']}",
        f"commit: {result['commit']} dirty: {result['dirty']} image: {result['image']} "
        f"python: {result['python']}",
        f"flags: {result['flags']}",
        f"checks: {result['checks']}",
        f"peak_rss_kib: {result['peak_rss_kib']}",
        "", "| world | seed | brain | steps | alive | det | save | swap | own_exp | "
        "deliv | upd | rep | pred | dec | cpu_us/tick | state_bytes | trace_sha256 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        counters = row["counters"]
        lines.append(
            f"| {row['world']} | {row['seed']} | {row['brain']} | {row['steps']} | "
            f"{int(row['alive'])} | {int(row['deterministic'])} | "
            f"{int(row['save_restore'])} | {int(row['brain_swap'])} | "
            f"{counters['own_exp']} | {counters['delivered_exp']} | "
            f"{counters['updates']} | {counters['replays']} | "
            f"{counters['predictions']} | {counters['decisions']} | "
            f"{row['cpu_us_per_tick']:.3f} | {row['state_bytes']} | "
            f"{row['trace_sha256'][:12]} |")
    lines += ["", "| seed | brain | runs | steps_med | own | deliv | upd | rep | pred | "
              "dec | cpu_us/tick min/med/max | state_bytes min/med/max | det | save | swap |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for item in result["summary"]:
        lines.append(
            f"| {item['seed']} | {item['brain']} | {item['runs']} | "
            f"{item['steps_median']} | {item['own_exp_total']} | "
            f"{item['delivered_exp_total']} | {item['updates_total']} | "
            f"{item['replays_total']} | {item['predictions_total']} | "
            f"{item['decisions_total']} | {item['cpu_us_per_tick_min']:.3f}/"
            f"{item['cpu_us_per_tick_median']:.3f}/{item['cpu_us_per_tick_max']:.3f} | "
            f"{item['state_bytes_min']}/{item['state_bytes_median']}/"
            f"{item['state_bytes_max']} | {int(item['deterministic_all'])} | "
            f"{int(item['save_restore_all'])} | {int(item['brain_swap_all'])} |")
    adapter = result["adapter"]
    lines += ["", f"adapter_components: {adapter['components']}",
              f"adapter_info: item_bits={adapter['existing_item_bits']} "
              f"ops={adapter['existing_ops']} loop1_actions={adapter['loop1_actions']} "
              f"patch_cells={adapter['loop1_patch_cells']} "
              f"info_bits_lb={adapter['loop1_observation_info_bits_lower_bound']} "
              f"injective={adapter['injective_8bit_mapping_possible']} "
              f"thin_feasible={adapter['thin_adapter_feasible']}",
              f"adapter_decision: {adapter['decision']}"]
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m lab.loop1_s0", description=__doc__)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--worlds", type=int, default=DEFAULT_WORLDS)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--ticks", type=int, default=DEFAULT_TICKS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--dirty", default="unknown")
    parser.add_argument("--image", default="unknown")
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    if args.split not in ("train", "val"):
        print("lab.loop1_s0: only train or val are allowed; the test split is refused",
              file=sys.stderr)
        return 2
    try:
        seeds = tuple(int(part) for part in args.seeds.split(",") if part != "")
        result = evaluate(args.split, args.worlds, seeds, args.ticks, commit=args.commit,
                          dirty=args.dirty, image=args.image)
    except ValueError as error:
        print(f"lab.loop1_s0: {error}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
