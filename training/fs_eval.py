"""Evaluate the few-shot pilot variants after a resident's life; write one JSON report.

``--block tune|measure`` picks the ``val`` stream index base; ``test`` is never available.
"""

from __future__ import annotations

import argparse, copy, json, math, random, sys, time
from pathlib import Path

import torch

from lab.env import derive_seed
from lab.fewshot import FewShotTask
from lab.fewshot_agents import SlotStore
from lab.fewshot_eval import best_bound
from training import fs_data, fs_model, fs_online

FIRST = {"measure": 0, "tune": 1_000_000}
OPTIMAL = {0: 0.25, 1: 0.5, 2: 0.75}
CONFIGS = {
    "shown": dict(o1r1=(1, 1, 0), o4r1=(4, 1, 0), o16r1=(16, 1, 0), o64r1=(64, 1, 0),
                  o4r4=(4, 4, 0), o4r16=(4, 16, 0), o4r64=(4, 64, 0), o4r4u=(4, 4, 1)),
    "reward": dict(o1r1=(1, 1, 0), o1r4=(1, 4, 0), o1r16=(1, 16, 0), o4r1=(4, 1, 0),
                   o4r4=(4, 4, 0), o4r16=(4, 16, 0), o4r64=(4, 64, 0)),
}


def _parser():
    parser = argparse.ArgumentParser(prog="python -m training.fs_eval")
    parser.add_argument("--mode", required=True, choices=("shown", "reward"))
    parser.add_argument("--variant", required=True, choices=("z", "zm", "o", "h", "hw", "m"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--block", required=True, choices=("tune", "measure"))
    parser.add_argument("--streams", type=int, required=True)
    parser.add_argument("--replays", type=int, default=4)
    parser.add_argument("--slots", type=int, default=16)
    parser.add_argument("--configs")
    parser.add_argument("--threads", type=int, default=1)
    for name in ("commit", "dirty", "image"):
        parser.add_argument(f"--{name}", default="unknown")
    parser.add_argument("--out", required=True)
    return parser


def _names(args):
    names = list(CONFIGS[args.mode])
    if args.configs is None:
        return names
    wanted = {name.strip() for name in args.configs.split(",") if name.strip()}
    unknown = wanted - set(names)
    if not wanted or unknown:
        raise ValueError(f"bad --configs: {', '.join(sorted(unknown)) or 'empty'}")
    return [name for name in names if name in wanted]


def _problem(args):
    online = args.variant in fs_online.ONLINE
    checks = (
        (args.streams >= 1 and args.threads >= 1 and args.slots >= 1,
         "streams/threads/slots must be positive"),
        (0 <= args.replays <= 32, "replays must be in 0..32"),
        (not online or (args.lr is not None and math.isfinite(args.lr) and args.lr > 0),
         "--lr must be finite and positive for an online variant"),
        (args.variant == "m" or args.checkpoint is not None,
         "a checkpoint is required for this variant"),
        (args.variant != "m" or args.checkpoint is None, "variant m takes no checkpoint"),
    )
    problem = next((message for ok, message in checks if not ok), None)
    if problem is not None:
        return problem
    try:
        _names(args)
    except ValueError as error:
        return str(error)
    return None


def _load_checkpoint(path, variant, mode, slots):
    payload = torch.load(path, map_location="cpu")
    arm = "zm" if variant in ("zm", "hw", "h") else "z"
    if (not isinstance(payload, dict) or payload.get("arm") != arm
            or payload.get("mode") != mode):
        raise ValueError(f"checkpoint does not fit variant {variant!r} and mode {mode!r}")
    net = fs_model.FsNet(arm == "zm", slots)
    net.load_state_dict(payload["state_dict"])
    return net.eval()


def _normalized(metric, value, bound):
    if value is None or metric == "unseen":
        return None
    if metric == "choice":
        return (value - 0.5) / 0.5
    return None if bound is None or bound - 0.25 < 0.2 else (value - 0.25) / (bound - 0.25)


def _measure(args):
    torch.set_num_threads(args.threads)
    template = (None if args.variant == "m"
                else _load_checkpoint(args.checkpoint, args.variant, args.mode, args.slots))
    first, results = FIRST[args.block], {}
    for name in _names(args):
        objects, repetitions, update = CONFIGS[args.mode][name]
        task = FewShotTask(args.mode, objects, repetitions, update=update)
        hits, counts = {}, {}
        groups = {"memory": [0, 0], "evicted": [0, 0]}
        bound_sum = optimal_sum = code_count = 0.0
        bound_sums = {metric: 0.0 for metric in fs_online.METRICS}
        bound_counts = dict.fromkeys(fs_online.METRICS, 0)
        experiences = replays = updates = ticks = cpu = evaluation_cpu = 0.0
        for index in range(args.streams):
            stream = fs_data.stream(task, "val", first + index)
            layout = fs_data.linearize(stream, args.mode)
            resident = None
            if args.variant != "m":
                started = time.process_time()
                resident = copy.deepcopy(template)
                evaluation_cpu += time.process_time() - started
            if args.variant == "m":
                outcome = fs_online.play_store(SlotStore(args.slots, first + index), layout,
                                               args.mode)
            else:
                outcome = fs_online.play(
                    resident, layout, args.mode,
                    lr=args.lr if args.variant in fs_online.ONLINE else None,
                    replays=args.replays if args.variant == "h" else 0,
                    replay_rng=random.Random(derive_seed("fs-replay", "val", first + index)))
            cpu += outcome["cpu_life"]
            evaluation_cpu += outcome["cpu_eval"]
            for metric in fs_online.METRICS:
                hits[metric] = hits.get(metric, 0) + outcome["hits"].get(metric, 0)
                counts[metric] = counts.get(metric, 0) + outcome["counts"].get(metric, 0)
                bound_sums[metric] += outcome["bound_sums"].get(metric, 0.0)
                bound_counts[metric] += outcome["bound_counts"].get(metric, 0)
            for group in groups:
                groups[group][0] += outcome["groups"][group][0]
                groups[group][1] += outcome["groups"][group][1]
            experiences += outcome["experiences"]
            replays += outcome["replays"]
            updates += outcome["updates"]
            ticks += outcome["ticks"]
            if args.mode == "reward":
                # Both sums are per object, like the count they are divided by.
                bound_sum += sum(best_bound(outcome["history"], code)
                                 for code in stream.codes)
                optimal_sum += OPTIMAL.get(repetitions, 1.0) * len(stream.codes)
                code_count += len(stream.codes)
        bound_history = bound_sum / code_count if code_count else None
        entry = {metric: (hits[metric] / counts[metric] if counts[metric] else None)
                 for metric in fs_online.METRICS}
        entry["bound"] = {metric: (bound_sums[metric] / bound_counts[metric]
                                   if bound_counts[metric] else None)
                          for metric in fs_online.METRICS}
        entry["normalized"] = {metric: _normalized(metric, entry[metric], entry["bound"][metric])
                               for metric in fs_online.METRICS}
        memory = args.variant in fs_online.WITH_MEMORY
        inside, evicted = groups["memory"], groups["evicted"]
        entry["retention_in_memory"] = (inside[0] / inside[1] if memory and inside[1] else None)
        entry["retention_evicted"] = (
            evicted[0] / evicted[1] if memory and evicted[1] else None)
        if args.mode == "reward":
            entry["bound_history"] = bound_history
            entry["bound_optimal"] = optimal_sum / code_count if code_count else None
        entry["costs"] = {
            "real_experiences": experiences / args.streams,
            "replays": replays / args.streams,
            "weight_updates": updates / args.streams,
            "life_us_per_tick": cpu / ticks * 1e6 if ticks else None,
            "life_ms_per_experience": cpu / experiences * 1e3 if experiences else None,
            "life_cpu_s": cpu,
            "evaluation_cpu_s": evaluation_cpu,
        }
        results[name] = entry
    config = {"mode": args.mode, "variant": args.variant, "block": args.block,
              "streams": args.streams, "first_index": first, "slots": args.slots,
              "threads": args.threads, "checkpoint": args.checkpoint,
              "replays": args.replays if args.variant == "h" else 0,
              "lr": args.lr if args.variant in fs_online.ONLINE else None}
    return {"commit": args.commit, "dirty": args.dirty, "image": args.image,
            "config": config, "results": results}


def main(argv=None):
    args = _parser().parse_args(argv)
    problem = _problem(args)
    if problem is not None:
        Path(args.out).unlink(missing_ok=True)
        print(f"training.fs_eval: {problem}", file=sys.stderr)
        return 2
    try:
        report = _measure(args)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                       encoding="utf-8")
    except Exception as error:  # noqa: BLE001 - the CLI must never print a traceback
        Path(args.out).unlink(missing_ok=True)
        print(f"training.fs_eval: failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
