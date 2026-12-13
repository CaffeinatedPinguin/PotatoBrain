"""Summarize official EXP-003 explicit-memory runs (standard library only).

``python -m training.mem_exp_summary RUN_DIR [RUN_DIR ...] --baseline EXP-001_DIR
--split val|test --out FILE.md --json FILE.json`` reads ``<variant>-d<delay>-s<seed>``
directories, bootstraps the median of ``agents.memory.normalized`` per cell with the same
bootstrap as ``training.exp_summary``, reports interventions, 5b gates, acquisition and
cost, and decides H3 for delay 60.  A ``test`` summary requires both variants at delay 60
for seeds 100..109 and refuses unseen reports, a dirty tree or differing commits, writing no
output on any refusal.
"""

from __future__ import annotations

import argparse, hashlib, json, re, statistics, sys
from dataclasses import dataclass
from pathlib import Path

from training.exp_summary import (
    PINNED, PROTOCOL_EPISODES, PROTOCOL_FIELDS, PROTOCOL_SEEDS, PROTOCOL_UPDATES,
    _acquisition, _entry, _median, _number, _read)

VARIANTS = ("5a", "5b")
TEST_DELAYS = (60,)
H3_DELAY, H3_CEILING = 60, 0.9
PROTOCOL_HIDDEN, PROTOCOL_MEMORY = 64, 4
NORMALIZED_TOLERANCE = 1e-12
RUN_NAME = re.compile(r"(5a|5b)-d(\d+)-s(\d+)")
EVAL_NAME = re.compile(r"eval-d(\d+)\.json")
BASELINE_NAME = re.compile(r"supervised-d60-s(\d+)")
SWAP_FIELDS = ("follow_donor", "keep_own", "other", "episodes", "skipped")


@dataclass(frozen=True)
class Run:
    """One result directory: its variant, delay, manifest and evaluation reports."""

    variant: str
    delay: int
    seed: int
    directory: Path
    manifest: dict
    evals: dict[int, dict]


def _config(run: Run) -> dict:
    config = run.manifest.get("config")
    return config if isinstance(config, dict) else {}


def _agent_accuracy(agents: dict, name: str):
    """``agents.<name>.accuracy`` or None when the reference agent is absent."""
    agent = agents.get(name) if isinstance(agents, dict) else None
    return agent.get("accuracy") if isinstance(agent, dict) else None


def load(sources: list[str]) -> list[Run]:
    """Every explicit-memory run under the given directories; malformed names are errors."""
    runs = []
    for source in sources:
        for path in sorted(Path(source).rglob("manifest.json")):
            directory = path.parent
            match = RUN_NAME.fullmatch(directory.name)
            if match is None:
                raise ValueError(f"{directory}: not <variant>-d<delay>-s<seed>")
            evals = {}
            for eval_path in sorted(directory.glob("eval-d*.json")):
                eval_match = EVAL_NAME.fullmatch(eval_path.name)
                if eval_match is None:
                    raise ValueError(f"{eval_path}: not eval-d<N>.json")
                evals[int(eval_match.group(1))] = _read(eval_path)
            runs.append(Run(match.group(1), int(match.group(2)), int(match.group(3)),
                            directory, _read(path), evals))
    return runs


def validate(runs: list[Run], split: str) -> list[str]:
    """Every reason the run set is not a complete, consistent official evaluation."""
    problems: list[str] = []
    seen: set[tuple] = set()
    for run in runs:
        tag = f"{run.variant}-d{run.delay}-s{run.seed}"
        config = _config(run)
        for field in ("variant", "delay", "seed", "updates", "batch", "lr"):
            if field not in config:
                problems.append(f"{tag}: config.{field} is missing")
        if config.get("variant") != run.variant:
            problems.append(f"{tag}: config.variant {config.get('variant')!r} is not "
                            f"{run.variant!r}")
        if config.get("delay") != run.delay:
            problems.append(f"{tag}: config.delay {config.get('delay')!r} is not {run.delay}")
        if config.get("seed") != run.seed:
            problems.append(f"{tag}: config.seed {config.get('seed')!r} is not {run.seed}")
        if split == "test":
            if config.get("updates") != PROTOCOL_UPDATES:
                problems.append(f"{tag}: config.updates {config.get('updates')!r} is not "
                                f"{PROTOCOL_UPDATES}")
            if run.seed not in PROTOCOL_SEEDS:
                problems.append(f"{tag}: seed {run.seed} is not in "
                                f"{PROTOCOL_SEEDS[0]}..{PROTOCOL_SEEDS[-1]}")
            for field, pinned in {**PROTOCOL_FIELDS, **PINNED,
                                  "hidden": PROTOCOL_HIDDEN,
                                  "memory": PROTOCOL_MEMORY}.items():
                if config.get(field) != pinned:
                    problems.append(f"{tag}: config.{field} {config.get(field)!r} "
                                    f"is not {pinned!r}")
            start = run.seed * 10_000_000
            if config.get("data_start") != start:
                problems.append(f"{tag}: config.data_start {config.get('data_start')!r} "
                                f"is not {start}")
            if run.manifest.get("dirty") not in (None, "no"):
                problems.append(f"{tag}: dirty={run.manifest.get('dirty')!r}, expected 'no'")
            if run.manifest.get("updates_done") != PROTOCOL_UPDATES:
                problems.append(f"{tag}: manifest.updates_done "
                                f"{run.manifest.get('updates_done')!r} is not "
                                f"{PROTOCOL_UPDATES}")
            curve = run.manifest.get("curve")
            last = curve[-1] if isinstance(curve, list) and curve else None
            if not isinstance(last, dict) or last.get("update") != PROTOCOL_UPDATES:
                problems.append(f"{tag}: manifest.curve does not end at "
                                f"{PROTOCOL_UPDATES}, last point {last!r}")
        key = (run.variant, run.delay, run.seed)
        if key in seen:
            problems.append(f"{tag}: duplicated cell and seed")
        seen.add(key)
        checkpoint = run.directory / "checkpoint.npz"
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest() \
            if checkpoint.is_file() else None
        if digest is None:
            problems.append(f"{tag}: checkpoint.npz is missing")
        expected = run.manifest.get("checkpoint_sha256")
        if run.delay not in run.evals:
            problems.append(f"{tag}: missing eval-d{run.delay}.json")
        for delay, report in run.evals.items():
            if split == "test" and delay != run.delay:
                problems.append(f"{tag}/eval-d{delay}.json: unseen delay is not part "
                                "of test")
            if report.get("split") != split:
                problems.append(f"{tag}/eval-d{delay}.json: split {report.get('split')!r} "
                                f"is not {split!r}")
            if report.get("delay") != delay:
                problems.append(f"{tag}/eval-d{delay}.json: delay {report.get('delay')!r} "
                                f"is not {delay}")
            if expected is None or report.get("checkpoint_sha256") != expected \
                    or report.get("checkpoint_sha256") != digest:
                problems.append(f"{tag}/eval-d{delay}.json: checkpoint_sha256 differs")
            agents = report.get("agents")
            memory = agents.get("memory") if isinstance(agents, dict) else None
            if not isinstance(memory, dict) or not _number(memory.get("normalized")):
                problems.append(f"{tag}/eval-d{delay}.json: agents.memory.normalized "
                                "is missing or not finite")
            elif split == "test":
                noise = _agent_accuracy(agents, "random")
                ceiling = _agent_accuracy(agents, "scripted_memory")
                gap = ceiling - noise if _number(noise) and _number(ceiling) else 0.0
                accuracy = memory.get("accuracy")
                expected_normalized = (accuracy - noise) / gap \
                    if _number(accuracy) and gap else None
                if expected_normalized is None \
                        or abs(memory["normalized"] - expected_normalized) \
                        > NORMALIZED_TOLERANCE:
                    problems.append(f"{tag}/eval-d{delay}.json: agents.memory.normalized "
                                    f"{memory['normalized']!r} is not derived from accuracy "
                                    f"{accuracy!r}, random {noise!r}, scripted {ceiling!r}")
            if split == "test":
                if not isinstance(report.get("experiment"), str) or not report["experiment"]:
                    problems.append(f"{tag}/eval-d{delay}.json: experiment is missing")
                if report.get("dirty") != "no":
                    problems.append(f"{tag}/eval-d{delay}.json: dirty="
                                    f"{report.get('dirty')!r}, expected 'no'")
                if report.get("episodes") != PROTOCOL_EPISODES:
                    problems.append(f"{tag}/eval-d{delay}.json: episodes "
                                    f"{report.get('episodes')!r} is not {PROTOCOL_EPISODES}")
                parity = report.get("parity")
                if not isinstance(parity, dict):
                    problems.append(f"{tag}/eval-d{delay}.json: parity is missing")
                elif parity.get("disagreements") != 0:
                    problems.append(f"{tag}/eval-d{delay}.json: parity.disagreements "
                                    f"{parity.get('disagreements')!r} is not 0")
                if delay == run.delay:
                    interventions = report.get("interventions")
                    swap = interventions.get("memory_swap") \
                        if isinstance(interventions, dict) else None
                    if not isinstance(swap, dict):
                        problems.append(f"{tag}/eval-d{delay}.json: "
                                        "interventions.memory_swap is missing")
        if split == "test" and run.delay not in TEST_DELAYS:
            problems.append(f"{tag}: delay {run.delay} is not 60 in test")
    if split == "test":
        cells: dict[tuple, set] = {}
        for run in runs:
            cells.setdefault((run.variant, run.delay), set()).add(run.seed)
        for variant in VARIANTS:
            for delay in TEST_DELAYS:
                seeds = cells.get((variant, delay), set())
                if not seeds:
                    problems.append(f"{variant}-d{delay}: cell is missing")
                missing = [seed for seed in PROTOCOL_SEEDS if seed not in seeds]
                if missing:
                    problems.append(f"{variant}-d{delay}: missing seeds {missing}")
            items = [run for run in runs if run.variant == variant]
            commits = {run.manifest.get("commit") for run in items
                       if run.manifest.get("commit")}
            commits |= {report.get("commit") for run in items for report in run.evals.values()
                        if report.get("commit")}
            if len(commits) > 1:
                problems.append(f"{variant}: commits differ")
    return problems


def _points(run: Run) -> list[tuple[int, float]]:
    """Validated ``(update, val_accuracy)`` points of one manifest curve."""
    curve = run.manifest.get("curve")
    return [(int(point["update"]), float(point["val_accuracy"]))
            for point in curve if isinstance(point, dict)
            and _number(point.get("update")) and _number(point.get("val_accuracy"))] \
        if isinstance(curve, list) else []


def h3(baseline: list[float], entry: dict | None) -> str | None:
    """H3 for one variant at delay 60; the whole interval must close half the gap."""
    if not baseline or entry is None:
        return None
    median = float(statistics.median(baseline))
    if median >= H3_CEILING:
        return "N/A"
    threshold = median + (1.0 - median) / 2.0
    if entry["ci_low"] >= threshold:
        return "confirmed"
    if entry["ci_high"] < threshold:
        return "rejected"
    return "inconclusive"


def baseline_values(directory, split: str = "val") -> tuple[list[float], list[str]]:
    """``agents.gru.normalized`` of every EXP-001 ``eval-d60.json``; ``test`` needs the official set.

    The official set is exactly ``supervised-d60-s100..109`` evaluated on ``test`` from a clean
    tree at one commit.  Every violation is returned instead of a verdict.
    """
    values: list[float] = []
    problems: list[str] = []
    seeds: set[int] = set()
    commits: set[str] = set()
    for path in sorted(Path(directory).rglob("eval-d60.json")):
        report = _read(path)
        match = BASELINE_NAME.fullmatch(path.parent.name)
        if match is None:
            if split == "test":
                problems.append(f"baseline {path.parent.name}: not supervised-d60-s<seed>")
            elif path.parent.name.startswith("supervised-d"):
                agents = report.get("agents")
                gru = agents.get("gru") if isinstance(agents, dict) else None
                if isinstance(gru, dict) and _number(gru.get("normalized")):
                    values.append(float(gru["normalized"]))
            continue
        seed = int(match.group(1))
        if split == "test":
            seeds.add(seed)
            if seed not in PROTOCOL_SEEDS:
                problems.append(f"baseline {path.parent.name}: seed {seed} is not in "
                                f"{PROTOCOL_SEEDS[0]}..{PROTOCOL_SEEDS[-1]}")
            if report.get("split") != "test":
                problems.append(f"baseline {path.parent.name}: split "
                                f"{report.get('split')!r} is not 'test'")
            if report.get("dirty") != "no":
                problems.append(f"baseline {path.parent.name}: dirty="
                                f"{report.get('dirty')!r}, expected 'no'")
            if not isinstance(report.get("commit"), str) or not report["commit"]:
                problems.append(f"baseline {path.parent.name}: commit is missing")
            else:
                commits.add(report["commit"])
        agents = report.get("agents")
        gru = agents.get("gru") if isinstance(agents, dict) else None
        if isinstance(gru, dict) and _number(gru.get("normalized")):
            values.append(float(gru["normalized"]))
        else:
            problems.append(f"baseline {path.parent.name}: agents.gru.normalized is "
                            "missing or not finite")
    if split == "test":
        missing = [seed for seed in PROTOCOL_SEEDS if seed not in seeds]
        if missing:
            problems.append(f"baseline: missing seeds {missing}")
        if len(commits) > 1:
            problems.append("baseline: commits differ")
    return values, problems


def summarize(runs: list[Run], split: str, baseline: list[float]) -> dict:
    """The JSON-ready report: cells, unseen delays, interventions, gates, cost and H3."""
    cells: dict[tuple, list] = {}
    unseen: dict[tuple, list] = {}
    curves: dict[tuple, dict[str, list]] = {}
    resets = {name: {} for name in ("memory_reset", "hidden_reset")}
    swaps: dict[tuple, dict[str, list]] = {}
    gates: dict[tuple, dict[str, list]] = {}
    counters = {"parameters": {}, "memory_bytes": {}, "cpu_s": {}, "peak_rss_kib": {},
                "decision_us": {}}
    export: dict[tuple, dict[str, list]] = {}
    exceeded: list[dict] = []

    def add(table: dict, cell: tuple, value) -> None:
        if _number(value):
            table.setdefault(cell, []).append(float(value))

    for run in runs:
        cell = (run.variant, run.delay)
        curves.setdefault(cell, {})[str(run.seed)] = _points(run)
        for name, field in (("parameters", "parameters"), ("memory_bytes", "memory_bytes"),
                            ("cpu_s", "update_cpu_s"), ("peak_rss_kib", "peak_rss_kib")):
            add(counters[name], cell, run.manifest.get(field))
        for delay, report in run.evals.items():
            agents = report.get("agents")
            memory = agents.get("memory") if isinstance(agents, dict) else None
            if not isinstance(memory, dict) or not _number(memory.get("normalized")):
                continue
            value = float(memory["normalized"])
            (cells if delay == run.delay else unseen).setdefault(
                (run.variant, delay), []).append((run.seed, value))
            if delay != run.delay:
                continue
            add(counters["decision_us"], cell, memory.get("cpu_us_per_act"))
            interventions = report.get("interventions")
            interventions = interventions if isinstance(interventions, dict) else {}
            for name, bucket in resets.items():
                item = interventions.get(name)
                add(bucket, cell, item.get("normalized") if isinstance(item, dict) else None)
            item = interventions.get("memory_swap")
            if isinstance(item, dict):
                bucket = swaps.setdefault(cell, {name: [] for name in SWAP_FIELDS})
                for name in SWAP_FIELDS:
                    if _number(item.get(name)):
                        bucket[name].append(float(item[name]))
            for name in ("gate_cue", "gate_distractor", "gate_query"):
                if _number(report.get(name)):
                    gates.setdefault(cell, {}).setdefault(name, []).append(float(report[name]))
            parity = report.get("parity")
            parity = parity if isinstance(parity, dict) else {}
            bucket = export.setdefault(cell, {"decisions": [], "disagreements": [],
                                              "tolerance_exceeded": []})
            for name in ("decisions", "disagreements"):
                if _number(parity.get(name)):
                    bucket[name].append(int(parity[name]))
            bucket["tolerance_exceeded"].append(bool(parity.get("tolerance_exceeded")))
            if parity.get("tolerance_exceeded") is True:
                exceeded.append({"run": f"{run.variant}-d{run.delay}-s{run.seed}",
                                 **{name: parity.get(name) for name in
                                    ("output_max_abs", "hidden_max_abs", "memory_max_abs")}})
    entries = {f"{v}-d{d}": _entry(items) for (v, d), items in sorted(cells.items())}
    swap_summary = {f"{v}-d{d}": {name: _median(values)
                                  for name, values in sorted(bucket.items()) if values}
                    for (v, d), bucket in sorted(swaps.items())}
    interventions = {name: {f"{v}-d{d}": _median(values)
                            for (v, d), values in sorted(bucket.items())}
                     for name, bucket in resets.items()}
    interventions["memory_swap"] = swap_summary
    cost_cells = sorted(set(counters["cpu_s"]) | set(counters["peak_rss_kib"]))
    return {
        "split": split, "cells": entries,
        "unseen_delays": {f"{v}-d{d}": _entry(items)
                          for (v, d), items in sorted(unseen.items())},
        "interventions": interventions, "memory_swap": swap_summary,
        "gates": {f"{v}-d{d}": {name: _median(values)
                                for name, values in sorted(bucket.items()) if values}
                  for (v, d), bucket in sorted(gates.items())},
        "acquisition": {f"{v}-d{d}": _acquisition(items)
                        for (v, d), items in sorted(curves.items())},
        "parameters": {f"{v}-d{d}": _median(values)
                       for (v, d), values in sorted(counters["parameters"].items())},
        "memory_bytes": {f"{v}-d{d}": _median(values)
                         for (v, d), values in sorted(counters["memory_bytes"].items())},
        "training": {
            "cpu_s": _median([v for values in counters["cpu_s"].values() for v in values])
            if counters["cpu_s"] else None,
            "peak_rss_kib": _median([v for values in counters["peak_rss_kib"].values()
                                     for v in values]) if counters["peak_rss_kib"] else None,
            "cells": {f"{v}-d{d}": {
                "cpu_s": _median(counters["cpu_s"][(v, d)])
                if (v, d) in counters["cpu_s"] else None,
                "peak_rss_kib": _median(counters["peak_rss_kib"][(v, d)])
                if (v, d) in counters["peak_rss_kib"] else None}
                for v, d in cost_cells}},
        "inference": {f"{v}-d{d}": {"cpu_us_per_act": _median(values)}
                      for (v, d), values in sorted(counters["decision_us"].items())},
        "export": {
            "cells": {f"{v}-d{d}": {
                "n": len(bucket["disagreements"]),
                "decisions": sum(bucket["decisions"]),
                "disagreements": sum(bucket["disagreements"]),
                "agreement": (1.0 - sum(bucket["disagreements"]) / sum(bucket["decisions"]))
                if sum(bucket["decisions"]) else None,
                "tolerance_exceeded": sum(bucket["tolerance_exceeded"])}
                for (v, d), bucket in sorted(export.items())},
            "exceeded": exceeded},
        "H3": {variant: h3(baseline, entries.get(f"{variant}-d{H3_DELAY}"))
               if split == "test" else None
               for variant in VARIANTS},
    }


def markdown(payload: dict) -> str:
    """The Markdown report; the JSON document is the machine-readable twin."""
    lines = ["# EXP-003 explicit-memory summary", "",
             f"Split: `{payload['split']}` (same bootstrap as exp_summary).", "",
             "## Cells", "", "| cell | n | median | ci_low | ci_high |",
             "|---|---|---|---|---|"]
    for name, entry in payload["cells"].items():
        lines.append(f"| {name} | {entry['n']} | {entry['median']:.4f} "
                     f"| {entry['ci_low']:.4f} | {entry['ci_high']:.4f} |")
    lines += ["", "## Unseen delays", ""]
    if not payload["unseen_delays"]:
        lines.append("none")
    else:
        lines += ["| cell | n | median | ci_low | ci_high |", "|---|---|---|---|---|"]
        for name, entry in payload["unseen_delays"].items():
            lines.append(f"| {name} | {entry['n']} | {entry['median']:.4f} "
                         f"| {entry['ci_low']:.4f} | {entry['ci_high']:.4f} |")
    lines += ["", "## Interventions (median)", "",
              "| cell | reset | hidden | follow_donor | keep_own | other |",
              "|---|---|---|---|---|---|"]
    for name in payload["cells"]:
        reset = payload["interventions"]["memory_reset"].get(name, {}).get("median")
        hidden = payload["interventions"]["hidden_reset"].get(name, {}).get("median")
        swap = payload["memory_swap"].get(name, {})
        cells = "".join(f" {swap[field]['median']:.3f} |" for field in
                        ("follow_donor", "keep_own", "other")) if swap else " | | |"
        lines.append(f"| {name} | {reset} | {hidden} |{cells}")
    lines += ["", "## Acquisition", "",
              "| cell | threshold | median update | not reached |", "|---|---|---|---|"]
    for name, entry in payload["acquisition"].items():
        median = "never" if entry["median"] is None else f"{entry['median']:.0f}"
        lines.append(f"| {name} | {entry['threshold']} | {median} "
                     f"| {entry['not_reached']} |")
    lines += ["", "## Cost", "", "| cell | cpu_s | peak_rss_kib | decision_us |",
              "|---|---|---|---|"]
    for name in payload["cells"]:
        cost = payload["training"]["cells"].get(name, {})
        cpu = cost["cpu_s"]["median"] if cost.get("cpu_s") else None
        rss = cost["peak_rss_kib"]["median"] if cost.get("peak_rss_kib") else None
        decision = payload["inference"].get(name, {}).get("cpu_us_per_act", {}).get("median")
        lines.append(f"| {name} | {cpu} | {rss} | {decision} |")
    lines += ["", "## Decision agreement", "",
              "| cell | decisions | disagreements | tolerance exceeded (runs) |",
              "|---|---|---|---|"]
    for name, entry in payload["export"]["cells"].items():
        lines.append(f"| {name} | {entry['decisions']} | {entry['disagreements']} "
                     f"| {entry['tolerance_exceeded']} |")
    lines += ["", "## Gates (5b)", "",
              "| cell | gate_cue | gate_distractor | gate_query |",
              "|---|---|---|---|"]
    for name, entry in payload["gates"].items():
        cells = "".join(f" {entry[field]['median']:.4f} |" if field in entry else " n/a |"
                        for field in ("gate_cue", "gate_distractor", "gate_query"))
        lines.append(f"| {name} |{cells}")
    lines += ["", "## H3", ""]
    for variant, verdict in payload["H3"].items():
        label = verdict if verdict is not None else f"not decided on {payload['split']}"
        lines.append(f"- {variant}: {label}")
    return "\n".join(lines) + "\n"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.mem_exp_summary",
                                     description=__doc__)
    parser.add_argument("run_dir", nargs="+", help="run directory")
    parser.add_argument("--baseline", required=True, help="EXP-001 run directory")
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
        baseline, baseline_problems = baseline_values(args.baseline, args.split)
        problems.extend(baseline_problems)
        if not runs:
            problems.append("no runs found")
        if not baseline and not baseline_problems:
            problems.append("no baseline eval-d60.json found")
        if problems:
            for problem in problems:
                print(f"training.mem_exp_summary: {problem}", file=sys.stderr)
            return 1
        payload = summarize(runs, args.split, baseline)
        text = markdown(payload)
        document = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        Path(args.out).write_text(text, encoding="utf-8")
        Path(args.json).write_text(document, encoding="utf-8")
    except Exception as error:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.mem_exp_summary: failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
