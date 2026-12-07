"""Summarize official EXP-001/EXP-002 runs (standard library only).

``python -m training.exp_summary RUN_DIR [RUN_DIR ...] --split val|test --out FILE.md
--json FILE.json`` reads ``<method>-d<delay>-s<seed>`` directories, bootstraps the median of
``agents.gru.normalized`` per cell (10000 resamples, ``random.Random(20261207)``), reports the
unseen delays, probe and cost, decides H1/H2, and refuses an inconsistent run set (non-zero,
no output files, no traceback).
"""

from __future__ import annotations

import argparse, hashlib, json, math, random, re, statistics, sys
from dataclasses import dataclass
from pathlib import Path

BOOTSTRAP = 10_000
SEED = 20261207
THRESHOLDS = {("supervised", 20): 0.9, ("supervised", 60): 0.5}
H2_THRESHOLD = 0.5
RUN_NAME = re.compile(r"(supervised|rl)-d(\d+)-s(\d+)")
EVAL_NAME = re.compile(r"eval-d(\d+)\.json")
PROBE_FIELDS = {"probe": "probe_accuracy", "action": "action_accuracy",
                "control": "control_probe_accuracy"}


@dataclass(frozen=True)
class Run:
    """One result directory: its cell, manifest, evaluation reports and probe report."""

    method: str
    delay: int
    seed: int
    directory: Path
    manifest: dict
    evals: dict[int, dict]
    probe: dict | None


def _number(value: object) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _read(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path}: not a JSON object")
    return value


def _config(run: Run) -> dict:
    config = run.manifest.get("config")
    return config if isinstance(config, dict) else {}


def load(sources: list[str]) -> list[Run]:
    """Every run under the given directories; a malformed run directory is an error."""
    runs = []
    for source in sources:
        for path in sorted(Path(source).rglob("manifest.json")):
            directory = path.parent
            match = RUN_NAME.fullmatch(directory.name)
            if match is None:
                raise ValueError(f"{directory}: not <method>-d<delay>-s<seed>")
            evals = {}
            for eval_path in sorted(directory.glob("eval-d*.json")):
                eval_match = EVAL_NAME.fullmatch(eval_path.name)
                if eval_match is None:
                    raise ValueError(f"{eval_path}: not eval-d<N>.json")
                evals[int(eval_match.group(1))] = _read(eval_path)
            probe_path = directory / "probe.json"
            runs.append(Run(match.group(1), int(match.group(2)), int(match.group(3)),
                            directory, _read(path), evals,
                            _read(probe_path) if probe_path.is_file() else None))
    return runs


def validate(runs: list[Run], split: str) -> list[str]:
    """Every reason the run set is not a complete, consistent official evaluation."""
    problems: list[str] = []
    seen: dict[tuple, Run] = {}
    for run in runs:
        tag = f"{run.method}-d{run.delay}-s{run.seed}"
        for field in ("updates", "batch", "lr"):
            if field not in _config(run):
                problems.append(f"{tag}: config.{field} is missing")
        if run.delay not in run.evals:
            problems.append(f"{tag}: missing eval-d{run.delay}.json")
        checkpoint = run.directory / "checkpoint.npz"
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint.is_file() \
            else None
        if digest is None:
            problems.append(f"{tag}: checkpoint.npz is missing")
        expected = run.manifest.get("checkpoint_sha256")
        key = (run.method, run.delay, run.seed)
        if key in seen:
            problems.append(f"{tag}: duplicated cell and seed")
        seen[key] = run
        reports = [(f"eval-d{delay}.json", report)
                   for delay, report in sorted(run.evals.items())]
        if run.probe is not None:
            reports.append(("probe.json", run.probe))
        for name, report in reports:
            if report.get("split") != split:
                problems.append(f"{tag}/{name}: split {report.get('split')!r} is not {split!r}")
            if (expected is None or report.get("checkpoint_sha256") != expected
                    or report.get("checkpoint_sha256") != digest):
                problems.append(
                    f"{tag}/{name}: checkpoint_sha256 differs from the manifest or checkpoint.npz")
        for delay, report in run.evals.items():
            agents = report.get("agents")
            gru = agents.get("gru") if isinstance(agents, dict) else None
            if report.get("delay") != delay:
                problems.append(f"{tag}/eval-d{delay}.json: "
                                f"delay {report.get('delay')!r} is not {delay}")
            if not isinstance(gru, dict) or not _number(gru.get("normalized")):
                problems.append(f"{tag}/eval-d{delay}.json: "
                                "agents.gru.normalized is missing or not finite")
            if split == "test":
                if not isinstance(report.get("experiment"), str) or not report["experiment"]:
                    problems.append(f"{tag}/eval-d{delay}.json: experiment is missing")
                if report.get("dirty") != "no" or run.manifest.get("dirty") not in (None, "no"):
                    problems.append(f"{tag}: dirty={report.get('dirty')!r}, expected 'no'")
        if run.probe is not None:
            for field in PROBE_FIELDS.values():
                if not _number(run.probe.get(field)):
                    problems.append(f"{tag}/probe.json: {field} is missing or not finite")
            if split == "test" and run.probe.get("dirty") not in (None, "no"):
                problems.append(f"{tag}/probe.json: dirty={run.probe.get('dirty')!r}, "
                                "expected 'no'")
            if split == "test" and (not isinstance(run.probe.get("experiment"), str)
                                    or not run.probe["experiment"]):
                problems.append(f"{tag}/probe.json: experiment is missing")
    for method in sorted({run.method for run in runs}):
        items = [run for run in runs if run.method == method]
        for field in ("updates", "batch", "lr"):
            if len({json.dumps(_config(run).get(field)) for run in items}) > 1:
                problems.append(f"{method}: config.{field} differs between seeds")
        if split == "test":
            commits = {run.manifest.get("commit") for run in items if run.manifest.get("commit")}
            commits |= {report.get("commit") for run in items for report in run.evals.values()
                        if report.get("commit")}
            commits |= {run.probe.get("commit") for run in items
                        if run.probe and run.probe.get("commit")}
            if len(commits) > 1:
                problems.append(f"{method}: commits differ")
            images = {report.get("image") for run in items for report in run.evals.values()
                      if report.get("image")}
            if len(images) > 1:
                problems.append(f"{method}: evaluation images differ")
            probe_images = {run.probe.get("image") for run in items
                            if run.probe and run.probe.get("image")}
            if len(probe_images) > 1:
                problems.append(f"{method}: probe images differ")
    if split == "test":
        counts: dict[tuple, int] = {}
        for run in runs:
            counts[(run.method, run.delay)] = counts.get((run.method, run.delay), 0) + 1
        for (method, delay), count in sorted(counts.items()):
            if count < 10:
                problems.append(f"{method}-d{delay}: {count} seeds, expected at least 10")
    return problems


def _interval(values: list[float]) -> tuple[float, float, float]:
    """Median and the 2.5/97.5 percentiles of 10000 bootstrap medians."""
    rng = random.Random(SEED)
    medians = [statistics.median([values[rng.randrange(len(values))]
                                  for _ in range(len(values))])
               for _ in range(BOOTSTRAP)]
    medians.sort()

    def percentile(fraction: float) -> float:
        position = (len(medians) - 1) * fraction
        lower, upper = math.floor(position), math.ceil(position)
        if lower == upper:
            return medians[lower]
        return medians[lower] + (medians[upper] - medians[lower]) * (position - lower)

    return float(statistics.median(values)), percentile(0.025), percentile(0.975)


def _entry(items: list[tuple[int, float]]) -> dict:
    median, low, high = _interval([value for _, value in items])
    return {"median": median, "ci_low": low, "ci_high": high, "n": len(items),
            "values": {str(seed): value for seed, value in sorted(items)}}


def _verdict(entry: dict, threshold: float) -> str:
    if entry["ci_low"] >= threshold:
        return "confirmed"
    if entry["ci_high"] < threshold:
        return "rejected"
    return "inconclusive"


def _h1(cells: dict, split: str) -> str | None:
    if split != "test":
        return None
    low, high = cells.get("supervised-d20"), cells.get("supervised-d60")
    if low is None or high is None:
        return None
    if low["verdict"] == high["verdict"] == "confirmed":
        return "confirmed"
    if "rejected" in (low["verdict"], high["verdict"]):
        return "rejected"
    return "inconclusive"


def _h2(cells: dict, h1: str | None, split: str) -> str | None:
    if split != "test":
        return None
    rl = cells.get("rl-d20")
    if rl is None:
        return None
    if h1 in ("rejected", "inconclusive"):
        return h1
    if h1 == "confirmed":
        if rl["ci_high"] < H2_THRESHOLD:
            return "confirmed"
        if rl["ci_low"] >= H2_THRESHOLD:
            return "rejected"
    return "inconclusive"


def summarize(runs: list[Run], split: str) -> dict:
    """The JSON-ready report: cells, unseen delays, probe, cost and verdicts."""
    cells: dict[tuple, list] = {}
    unseen: dict[tuple, list] = {}
    probe: dict[str, list] = {name: [] for name in PROBE_FIELDS}
    walls, rss = [], []
    for run in runs:
        for delay, report in run.evals.items():
            value = float(report["agents"]["gru"]["normalized"])
            (cells if delay == run.delay else unseen).setdefault(
                (run.method, delay), []).append((run.seed, value))
        if run.method == "supervised" and run.probe is not None:
            for name, field in PROBE_FIELDS.items():
                probe[name].append(float(run.probe[field]))
        wall = [float(value) for key, value in run.manifest.items()
                if key.endswith("_wall_s") and _number(value)]
        if wall:
            walls.append(sum(wall))
        if _number(run.manifest.get("peak_rss_kib")):
            rss.append(float(run.manifest["peak_rss_kib"]))
    entries = {}
    for (method, delay), items in sorted(cells.items()):
        entry = _entry(items)
        threshold = THRESHOLDS.get((method, delay))
        if threshold is not None:
            entry["threshold"] = threshold
            entry["verdict"] = _verdict(entry, threshold)
        entries[f"{method}-d{delay}"] = entry
    probe_entry = None
    if probe["probe"]:
        probe_entry = {"n": len(probe["probe"]), **{
            name: {"median": float(statistics.median(values))}
            for name, values in probe.items()}}
    h1 = _h1(entries, split)
    return {
        "split": split, "cells": entries,
        "unknown_delays": {f"{method}-d{delay}": _entry(items)
                           for (method, delay), items in sorted(unseen.items())},
        "probe": probe_entry,
        "training": {"wall_s": {"median": float(statistics.median(walls))} if walls else None,
                     "peak_rss_kib": {"median": float(statistics.median(rss))} if rss else None},
        "H1": h1, "H2": _h2(entries, h1, split),
    }


def _row(entry: dict) -> str:
    return (f"{entry['n']} | {entry['median']:.4f} | {entry['ci_low']:.4f} "
            f"| {entry['ci_high']:.4f} | {entry.get('threshold', '')} "
            f"| {entry.get('verdict', '')} |")


def markdown(payload: dict) -> str:
    """The Markdown report; the JSON document is the machine-readable twin."""
    lines = ["# Official evaluation summary", "",
             f"Split: `{payload['split']}` (bootstrap {BOOTSTRAP} resamples, seed {SEED})", "",
             "## Cells", "",
             "| cell | n | median | ci_low | ci_high | threshold | verdict |",
             "|---|---|---|---|---|---|---|"]
    for name, entry in payload["cells"].items():
        lines.append(f"| {name} | {_row(entry)}")
    lines += ["", "## Unknown delays", "",
              "| cell | n | median | ci_low | ci_high | threshold | verdict |",
              "|---|---|---|---|---|---|---|"]
    for name, entry in payload["unknown_delays"].items():
        lines.append(f"| {name} | {_row(entry)}")
    lines += ["", "## Probe", "", "| measure | median |", "|---|---|"]
    if payload["probe"] is None:
        lines.append("| probe | not available |")
    else:
        for name in PROBE_FIELDS:
            lines.append(f"| {name} | {payload['probe'][name]['median']:.4f} |")
    lines += ["", "## Training cost", "", "| metric | median |", "|---|---|"]
    for name, entry in payload["training"].items():
        value = "n/a" if entry is None else f"{entry['median']:.2f}"
        lines.append(f"| {name} | {value} |")
    lines += ["", "## Verdicts", "", f"- H1: {payload['H1']}", f"- H2: {payload['H2']}", ""]
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.exp_summary", description=__doc__)
    parser.add_argument("run_dir", nargs="+", help="run directory")
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--out", required=True, help="output Markdown report")
    parser.add_argument("--json", required=True, help="output JSON report")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Write both reports and return 0, or refuse with a non-zero code and no output files."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        runs = load(args.run_dir)
        problems = validate(runs, args.split)
        if not runs:
            problems.append("no runs found")
        if problems:
            for problem in problems:
                print(f"training.exp_summary: {problem}", file=sys.stderr)
            return 1
        payload = summarize(runs, args.split)
        text = markdown(payload)
        document = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        Path(args.out).write_text(text, encoding="utf-8")
        Path(args.json).write_text(document, encoding="utf-8")
    except Exception as error:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.exp_summary: failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
