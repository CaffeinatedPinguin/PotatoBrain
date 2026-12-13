"""Train the few-shot arms (frozen GRU, GRU + memory) offline on ``train`` and write a manifest.

``python -m training.fs_run --mode shown|reward --arm z|zm --seed S --updates N
 --commit --dirty --image --out DIR`` writes only ``DIR/model.pt`` and ``DIR/manifest.json``.
Online learning and the full pilot evaluation are later tasks.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

UNKNOWN = "unknown"
SHOWN = (("shown-o1-r1", 1, 1, False), ("shown-o4-r1", 4, 1, False),
         ("shown-o16-r1", 16, 1, False), ("shown-o4-r4", 4, 4, True))
REWARD = (("reward-o1-r1", 1, 1, False), ("reward-o1-r4", 1, 4, False),
          ("reward-o4-r1", 4, 1, False), ("reward-o4-r4", 4, 4, False))
CONFIGS = {"shown": SHOWN, "reward": REWARD}
CHOICES = {"shown": ((1, 1), (4, 1), (16, 1), (4, 4)),
           "reward": ((1, 1), (1, 2), (1, 4), (4, 1), (4, 2), (4, 4))}


def _parser():
    parser = argparse.ArgumentParser(prog="python -m training.fs_run")
    parser.add_argument("--mode", required=True, choices=("shown", "reward"))
    parser.add_argument("--arm", required=True, choices=("z", "zm"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--val-streams", type=int, default=200)
    parser.add_argument("--slots", type=int, default=16)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--split", default="val")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True)
    return parser


def _problem(args):
    checks = (
        (args.split == "val", "the only accepted split is val"),
        (args.seed >= 0 and args.updates >= 1 and args.batch >= 1,
         "seed/updates/batch out of range"),
        (min(args.eval_every, args.val_streams, args.threads, args.slots) >= 1,
         "eval-every/val-streams/threads/slots must be positive"),
        (math.isfinite(args.lr) and args.lr > 0, "lr must be finite and positive"),
    )
    return next((message for ok, message in checks if not ok), None)


def _evaluate(net, mode, streams):
    """Effectiveness per metric on the fixed ``val`` streams of every evaluation config."""
    import torch
    from lab.fewshot import FewShotTask, consequence_obs
    from training import fs_data, fs_model

    final = {}
    for name, objects, repetitions, update in CONFIGS[mode]:
        task = FewShotTask(mode, objects, repetitions, update=update)
        layouts = [fs_data.linearize(fs_data.stream(task, "val", index), mode)
                   for index in range(streams)]
        data, on_step = fs_data.batch(layouts, mode), None
        if mode == "reward":
            at_tick = {}
            for index, layout in enumerate(layouts):
                for event in layout.experiences:
                    at_tick.setdefault(event.object_tick, []).append((index, event))

            def on_step(tick, logits, data=data, at_tick=at_tick):
                for index, event in at_tick.get(tick, ()):
                    action = int(logits[index].argmax())
                    reward = int(action == event.action)
                    data.observations[event.consequence_tick, index] = consequence_obs(
                        event.code, action, reward)
                    data.actions[event.consequence_tick, index] = action
                    data.rewards[event.consequence_tick, index] = reward

        with torch.no_grad():
            _, answers, _ = fs_model.run(net, data, on_step)
        hits, counts = {}, {}
        for _, metric, expected, logit, _, _ in answers:
            hits[metric] = hits.get(metric, 0) + int(int(logit.argmax()) == expected)
            counts[metric] = counts.get(metric, 0) + 1
        final[name] = {metric: hits[metric] / counts[metric] for metric in counts}
    return final


def _measure(args):
    import torch
    from lab.fewshot import FewShotTask
    from training import fs_data, fs_model

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    net = fs_model.FsNet(args.arm == "zm", args.slots)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    rng, curve = random.Random(args.seed), []
    cpu_start, start = time.process_time(), time.perf_counter()
    for update in range(1, args.updates + 1):
        objects, repetitions = rng.choice(CHOICES[args.mode])
        task = FewShotTask(args.mode, objects, repetitions,
                           update=args.mode == "shown" and rng.random() < 0.5)
        first = args.seed * 10_000_000 + (update - 1) * args.batch
        streams = [fs_data.stream(task, "train", first + index) for index in range(args.batch)]
        layouts = [fs_data.linearize(item, args.mode) for item in streams]
        actions = (None if args.mode == "shown" else
                   [fs_data.experience_actions(item, "train", first + index)
                    for index, item in enumerate(streams)])
        data = fs_data.batch(layouts, args.mode, actions)
        logits, answers, _ = fs_model.run(net, data)
        loss = (fs_model.supervised_loss(answers) if args.mode == "shown"
                else fs_model.reward_loss(data, logits, answers, "train"))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update % args.eval_every == 0 or update == args.updates:
            curve.append({"update": update, "loss": float(loss.detach()),
                          "final": _evaluate(net, args.mode, args.val_streams)})
    cpu_s, wall_s = time.process_time() - cpu_start, time.perf_counter() - start
    try:
        import resource
        peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except ImportError:  # pragma: no cover - Linux only in the gate
        peak_rss_kib = 0
    config = {"mode": args.mode, "arm": args.arm, "seed": args.seed, "updates": args.updates,
              "batch": args.batch, "lr": args.lr, "eval_every": args.eval_every,
              "val_streams": args.val_streams, "slots": args.slots, "threads": args.threads,
              "split": args.split, "data_start": args.seed * 10_000_000}
    return {"commit": args.commit, "dirty": args.dirty, "image": args.image,
            "python": platform.python_version(), "torch": torch.__version__,
            "config": config, "curve": curve, "final": curve[-1]["final"],
            "parameters": int(sum(parameter.numel() for parameter in net.parameters())),
            "cpu_s": cpu_s, "wall_s": wall_s, "peak_rss_kib": peak_rss_kib}, net


def _write(manifest, net, out):
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "mode": manifest["config"]["mode"],
                "arm": manifest["config"]["arm"], "slots": manifest["config"]["slots"]},
               out / "model.pt")
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    try:
        args = _parser().parse_args(argv)
    except SystemExit as code:
        return int(code.code)
    problem = _problem(args)
    if problem is not None:
        print(f"training.fs_run: {problem}", file=sys.stderr)
        return 2
    try:
        manifest, net = _measure(args)
        _write(manifest, net, args.out)
    except Exception as error:  # noqa: BLE001 - the CLI must never print a traceback
        Path(args.out, "manifest.json").unlink(missing_ok=True)
        print(f"training.fs_run: no manifest written: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
