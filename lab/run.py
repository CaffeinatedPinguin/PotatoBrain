"""Runner and CLI for the M1 laboratory: ``python -m lab.run``."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .agents import AGENTS, E4_AGENTS, make_agent
from .e2 import E2
from .e2b import E2b
from .e4 import E4
from .env import SPLITS, CueRecall

EXPERIMENT_ID = re.compile(r"EXP-\d{3}")
UNKNOWN = "unknown"
K = 4
ENVIRONMENTS = ("e1", "e2", "e2b", "e4")
ENVIRONMENT_NAMES = {"e1": "cue_recall", "e2": "e2", "e2b": "e2b", "e4": "e4"}


@dataclass(frozen=True)
class Result:
    accuracy: float
    trace_sha256: str
    cpu_us_per_act: float
    peak_rss_kib: int


def evaluate(
    agent_name: str,
    delay: int,
    split: str,
    episodes: int,
    agent_seed: int = 0,
    *,
    env_name: str = "e1",
    decisions: int | None = None,
    first: int = 0,
    allow_test: bool = False,
    change_rate: float | None = None,
) -> Result:
    """Run one configuration and return the measured metrics.

    ``env_name`` selects ``e1`` (cue recall, the default), ``e2`` (symbol visible, tick-0
    action credited), ``e2b`` (a fresh symbol per tick, the action from the hidden tick
    ``tau`` credited) or ``e4`` (a hidden rule that changes without a signal; its position
    ``delay`` is the change rate when ``change_rate`` is not given). ``decisions`` and
    ``first`` narrow E2b's credited window. The ``test`` split is refused unless
    ``allow_test`` is set; only :func:`main` does that, and only after :func:`_validate`
    accepted the experiment, commit, image and dirty flag.
    """
    if env_name not in ENVIRONMENTS:
        raise ValueError(f"unknown env: {env_name}")
    if split == "test" and not allow_test:
        raise ValueError("split 'test' requires allow_test=True from the validated CLI")
    if decisions is not None and env_name != "e2b":
        raise ValueError("decisions only apply to e2b")
    if first != 0 and env_name != "e2b":
        raise ValueError("first only applies to e2b")
    if env_name == "e1":
        environment = CueRecall(delay=delay)
    elif env_name == "e2":
        environment = E2(delay=delay)
    elif env_name == "e2b":
        environment = E2b(delay=delay, decisions=decisions, first=first)
    else:
        environment = E4(float(delay if change_rate is None else change_rate))
    k = environment.k if env_name == "e4" else K
    agent = make_agent(agent_name, seed=agent_seed, k=k)
    trace = hashlib.sha256()
    correct = 0
    credited = 0
    acts = 0
    cpu_ns = 0
    for index in range(episodes):
        episode = environment.episode(split, index)
        agent.reset()
        trace.update(b"episode")
        trace.update(struct.pack("<Q", index))
        first_action = 0
        tau_action = 0
        for tick in range(episode.length):
            observation = episode.observation(tick)
            started = time.process_time_ns()
            action = agent.act(observation)
            cpu_ns += time.process_time_ns() - started
            acts += 1
            if env_name == "e1":
                reward = episode.reward(tick, action)
                done = episode.is_query(tick)
            elif env_name == "e2":
                first_action = action if tick == 0 else first_action
                reward = episode.reward(tick, first_action)
                done = tick == episode.length - 1
            elif env_name == "e2b":
                tau_action = action if tick == episode.tau else tau_action
                reward = episode.reward(tick, tau_action)
                done = tick == episode.length - 1
            else:
                reward = episode.reward(tick, action)
                done = tick == episode.length - 1
            agent.observe(reward, done)
            trace.update(bytes(observation))
            trace.update(struct.pack("<ii", action, reward))
            if env_name == "e4":
                correct += reward
                credited += 1
            elif done:
                correct += reward
    accuracy = correct / credited if env_name == "e4" else correct / episodes
    return Result(
        accuracy=accuracy,
        trace_sha256=trace.hexdigest(),
        cpu_us_per_act=cpu_ns / acts / 1000.0,
        peak_rss_kib=_peak_rss_kib(),
    )


def _peak_rss_kib() -> int:
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows-only fallback
        return 0
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        value //= 1024
    return int(value)


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            for line in stream:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or UNKNOWN


def _default_experiments_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "docs" / "experiments"


def _known(value: str) -> bool:
    value = value.strip()
    return bool(value) and value.lower() != UNKNOWN


def _entry_exists(experiments_dir: Path, experiment: str) -> bool:
    return any(experiments_dir.glob(f"{experiment}-*.md"))


def _validate(args: argparse.Namespace, experiments_dir: Path) -> str | None:
    if args.episodes < 1:
        return "episodes must be at least 1"
    if args.env == "e4":
        if args.delay is not None:
            return "--delay is only allowed outside --env e4"
        if args.change_rate is None:
            return "--env e4 requires --change-rate"
        if not math.isfinite(args.change_rate) or not 0 <= args.change_rate <= 1:
            return "change-rate must be in [0, 1]"
        if args.agent not in ("random", "adaptive", "frozen"):
            return "e4 allows only the random, adaptive and frozen agents"
    else:
        if args.change_rate is not None:
            return "--change-rate is only allowed with --env e4"
        if args.delay is None:
            return "delay is required"
        if args.agent in ("adaptive", "frozen"):
            return f"{args.agent} is only allowed with --env e4"
    if args.delay is not None and args.delay < 0:
        return "delay must be non-negative"
    if args.decisions is not None:
        if args.env != "e2b":
            return "--decisions is only allowed with --env e2b"
        if not 1 <= args.decisions <= args.delay + 1:
            return "decisions must be in 1..delay+1"
    if args.first is not None:
        if args.env != "e2b":
            return "--first is only allowed with --env e2b"
        if not 0 <= args.first <= args.delay:
            return "first must be in 0..delay"
        if args.decisions is not None and args.first + args.decisions > args.delay + 1:
            return "first+decisions must be at most delay+1"
    if args.env in ("e2", "e2b") and args.agent == "scripted_memory":
        return f"the {args.env} environment allows only the random and reactive agents"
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


def _manifest(args: argparse.Namespace, result: Result) -> dict[str, object]:
    if args.env == "e4":
        config: dict[str, object] = {
            "env": ENVIRONMENT_NAMES[args.env],
            "agent": args.agent,
            "change_rate": args.change_rate,
            "k": E4(args.change_rate).k,
        }
    else:
        config = {
            "env": ENVIRONMENT_NAMES[args.env],
            "agent": args.agent,
            "delay": args.delay,
            "k": K,
            **({"decisions": args.decisions} if args.decisions is not None else {}),
            **({"first": args.first} if args.first is not None else {}),
        }
    return {
        "commit": args.commit,
        "dirty": args.dirty,
        "image": args.image,
        "experiment": args.experiment,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "config": config,
        "split": args.split,
        "episodes": [0, args.episodes],
        "agent_seed": args.agent_seed,
        "accuracy": result.accuracy,
        "trace_sha256": result.trace_sha256,
        "cpu_us_per_act": result.cpu_us_per_act,
        "peak_rss_kib": result.peak_rss_kib,
    }


def _write(path: str, manifest: dict[str, object]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m lab.run", description=__doc__)
    parser.add_argument("--env", choices=ENVIRONMENTS, default="e1")
    parser.add_argument("--agent", required=True, choices=AGENTS + E4_AGENTS)
    parser.add_argument("--delay", type=int, help="number of distractor ticks")
    parser.add_argument("--change-rate", type=float,
                        help="E4 only: chance per tick that the hidden rule changes")
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--episodes", required=True, type=int)
    parser.add_argument("--out", required=True, help="output JSON manifest")
    parser.add_argument("--agent-seed", type=int, default=0)
    parser.add_argument("--decisions", type=int,
                        help="E2b only: number of ticks that can be rewarded")
    parser.add_argument("--first", type=int,
                        help="E2b only: first tick that can be rewarded")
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
        print(f"lab.run: {problem}", file=sys.stderr)
        return 2
    result = evaluate(
        args.agent,
        args.delay if args.delay is not None else 0,
        args.split,
        args.episodes,
        args.agent_seed,
        env_name=args.env,
        decisions=args.decisions,
        first=args.first or 0,
        allow_test=True,
        change_rate=args.change_rate,
    )
    _write(args.out, _manifest(args, result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
