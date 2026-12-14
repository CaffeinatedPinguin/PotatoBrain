"""Evaluate the frozen GRU and the three control agents on E1 (LAB-004).

Agents see the same episodes observation by observation and are reset before each episode.
``peak_rss_kib`` is the maximum of this process (``resource``), not a per-agent allocation:
all agents share one process. This module never imports torch and runs in the runtime image.
"""

from __future__ import annotations

import argparse, hashlib, json, pathlib, struct, sys, time

from lab.agents import AGENTS, make_agent
from lab.env import CueRecall
from lab.run import _peak_rss_kib
from runtime import checkpoint, policy
from runtime.agent import GruAgent
from training import guard

UNKNOWN = "unknown"

def _evaluate(agent, delay: int, split: str, episodes: int) -> dict:
    """Run one agent; the trace format matches ``lab.run.evaluate``."""
    environment, trace = CueRecall(delay=delay), hashlib.sha256()
    correct = acts = cpu_ns = 0
    for index in range(episodes):
        episode = environment.episode(split, index)
        agent.reset()
        trace.update(b"episode")
        trace.update(struct.pack("<Q", index))
        for tick in range(episode.length):
            observation = episode.observation(tick)
            started = time.process_time_ns()
            action = agent.act(observation)
            cpu_ns += time.process_time_ns() - started
            acts += 1
            reward = episode.reward(tick, action)
            done = episode.is_query(tick)
            agent.observe(reward, done)
            trace.update(bytes(observation))
            trace.update(struct.pack("<ii", action, reward))
            if done:
                correct += reward
    return {"accuracy": correct / episodes, "trace_sha256": trace.hexdigest(),
            "cpu_us_per_act": cpu_ns / acts / 1000.0, "peak_rss_kib": _peak_rss_kib()}

def _evaluate_all(checkpoint_path, delay: int, split: str, episodes: int) -> dict:
    """Run the frozen GRU and every control agent; the order keeps GRU's RSS first."""
    agents = {"gru": GruAgent(policy.load_policy(checkpoint_path))}
    agents.update({name: make_agent(name) for name in AGENTS})
    return {name: _evaluate(agent, delay, split, episodes)
            for name, agent in agents.items()}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.e1_eval", description=__doc__)
    parser.add_argument("checkpoint", help="path to an ala-gru checkpoint")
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
        print(f"training.e1_eval: {problem}", file=sys.stderr)
        return 2
    try:
        results = _evaluate_all(args.checkpoint, args.delay, args.split, args.episodes)
        random_accuracy = results["random"]["accuracy"]
        scripted_accuracy = results["scripted_memory"]["accuracy"]
        gap = scripted_accuracy - random_accuracy
        if gap < 0.2:
            print(f"training.e1_eval: scripted_memory - random = {gap:.3f} < 0.2",
                  file=sys.stderr)
            return 2
        results["gru"]["normalized"] = (
            (results["gru"]["accuracy"] - random_accuracy) / gap if gap else None)
        report = {"commit": args.commit, "image": args.image, "dirty": args.dirty,
                  "experiment": args.experiment, "delay": args.delay, "split": args.split,
                  "episodes": args.episodes,
                  "checkpoint_sha256": hashlib.sha256(
                      pathlib.Path(args.checkpoint).read_bytes()).hexdigest(),
                  "agents": results}
        pathlib.Path(args.out).write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    except checkpoint.CheckpointError as exc:
        print(f"training.e1_eval: invalid checkpoint {args.checkpoint}: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.e1_eval: failed: {exc}", file=sys.stderr)
        return 1
    print(f"training.e1_eval: gru={results['gru']['accuracy']:.3f} "
          f"scripted={scripted_accuracy:.3f} random={random_accuracy:.3f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
