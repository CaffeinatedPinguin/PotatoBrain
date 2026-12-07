"""Manifest CLI for the E3a/E3b grid evaluations: ``python -m lab.grid_run``.

A refused run exits non-zero, prints no traceback and writes no file; ``test`` needs a clean entry.
"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

from . import grid_agents, grid_eval
from .e3a import E3a
from .e3b import E3b
from .env import SPLITS
from .run import (
    EXPERIMENT_ID, UNKNOWN, _cpu_model, _default_experiments_dir, _entry_exists, _known, _write,
)

ENVIRONMENTS = {"e3a": E3a, "e3b": E3b}
AGENTS = {"e3a": ("random", "memory", "memoryless"), "e3b": ("random", "planner", "greedy")}
KINDS = {"memory": grid_agents.MapMemoryAgent, "memoryless": grid_agents.MemorylessViewAgent,
         "planner": grid_agents.PlannerAgent, "greedy": grid_agents.GreedyAgent}


def _make_agent(name: str, seed: int):
    return grid_agents.RandomGridAgent(seed) if name == "random" else KINDS[name]()


def _validate(args: argparse.Namespace, experiments_dir: Path) -> str | None:
    if args.episodes < 1:
        return "episodes must be at least 1"
    if args.start < 0:
        return "start must be non-negative"
    if args.size < 5 or args.size % 2 == 0:
        return "size must be an odd integer of at least 5"
    if args.agent not in AGENTS[args.env]:
        return f"agent {args.agent!r} is not available for {args.env}"
    if args.experiment is not None and not EXPERIMENT_ID.fullmatch(args.experiment):
        return "experiment id must match EXP-NNN"
    if args.split == "test":
        if args.experiment is None:
            return "a test run requires --experiment EXP-NNN"
        if not _entry_exists(experiments_dir, args.experiment):
            return f"no entry file {args.experiment}-*.md in {experiments_dir}"
        if not _known(args.commit):
            return "a test run requires a known --commit"
        if not _known(args.image):
            return "a test run requires a known --image"
        if args.dirty != "no":
            return "a test run requires --dirty no"
    return None


def _manifest(args: argparse.Namespace, result: grid_eval.Result) -> dict[str, object]:
    return {
        "commit": args.commit,
        "dirty": args.dirty,
        "image": args.image,
        "experiment": args.experiment,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "config": {"env": args.env, "agent": args.agent, "size": args.size},
        "split": args.split,
        "episodes": [args.start, args.start + args.episodes],
        "agent_seed": args.agent_seed,
        "success": result.success,
        "spl": result.spl,
        "trace_sha256": result.trace_sha256,
        "cpu_us_per_act": result.cpu_us_per_act,
        "peak_rss_kib": result.peak_rss_kib,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m lab.grid_run", description=__doc__)
    parser.add_argument("--env", required=True, choices=tuple(ENVIRONMENTS))
    parser.add_argument("--agent", required=True)
    parser.add_argument("--size", required=True, type=int)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--episodes", required=True, type=int)
    parser.add_argument("--start", type=int, default=0, help="first episode index")
    parser.add_argument("--out", required=True, help="output JSON manifest")
    parser.add_argument("--agent-seed", type=int, default=0)
    parser.add_argument("--experiment", help="EXP-NNN, required for the test split")
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    return parser


def main(argv: list[str] | None = None, experiments_dir: Path | None = None) -> int:
    """Run the CLI and return an exit code; refusals never write the output file."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    directory = Path(experiments_dir) if experiments_dir is not None else _default_experiments_dir()
    problem = _validate(args, directory)
    if problem is not None:
        print(f"lab.grid_run: {problem}", file=sys.stderr)
        return 2
    environment = ENVIRONMENTS[args.env](args.size)
    result = grid_eval.evaluate(
        environment,
        _make_agent(args.agent, args.agent_seed),
        args.split,
        args.episodes,
        allow_test=True,
        start=args.start,
    )
    _write(args.out, _manifest(args, result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
