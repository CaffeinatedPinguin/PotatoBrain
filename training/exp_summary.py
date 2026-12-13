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
DECISIONS_NAME = re.compile(r"decisions-d(\d+)\.json")
SHARED_BLOCK = "test-block-shared-with.txt"
# Official EXP-001/EXP-002 test runs were produced before infra45, on this commit (short hash).
LEGACY_COMMITS = ("bb55de7",)
LEDGER = Path(__file__).resolve().parent.parent / "docs" / "experiments" / "test-ledger.tsv"
PROBE_FIELDS = {"probe": "probe_accuracy", "action": "action_accuracy",
                "control": "control_probe_accuracy"}
WALL_FIELDS = {"supervised": ("data_wall_s", "update_wall_s"),
               "rl": ("env_wall_s", "rollout_wall_s", "update_wall_s")}
REQUIRED_DELAYS = (5, 20, 60)
UNSEEN_DELAYS = (10, 40, 90)
PINNED = {"batch": 64, "lr": 0.01}
ACQUISITION_THRESHOLD = 0.95
PROTOCOL_SEEDS = tuple(range(100, 110))
PROTOCOL_UPDATES = 4000
PROTOCOL_EPISODES = 2000
PROTOCOL_FIELDS = {"eval_every": 50, "val_episodes": 512}
METHOD_PINS = {"supervised": {"backend": "torch", "hidden": 64, "inputs": 6, "outputs": 4},
               "rl": {"task": "e1", "gamma": 0.99, "entropy": 0.01, "value_coef": 0.5}}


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
    decisions: dict | None
    unseen_decisions: dict[int, dict]
    shared_block: str | None


def _number(value: object) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _batch_invariance(report: dict | None) -> bool:
    """Whether a decision report carries the field written since the parity check (infra45)."""
    return isinstance(report, dict) and "single_disagreements" in report


def _legacy_shape(run: Run) -> bool:
    """True when every decision report of the run predates the batch-invariance field."""
    present = ([run.decisions] if run.decisions is not None else []) \
        + list(run.unseen_decisions.values())
    return bool(present) and not any(_batch_invariance(report) for report in present)


def _ledger_rows(path: Path) -> list[dict]:
    """Rows of ``test-ledger.tsv`` as dicts; a missing or malformed file gives no rows."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    names = lines[0].split("\t") if lines else []
    return [dict(zip(names, line.split("\t"))) for line in lines[1:] if line.count("\t") >= 6]


def _legacy_blockers(run: Run, rows: list[dict]) -> list[str]:
    """Why an all-legacy-shaped run is not one of the recorded pre-infra45 runs."""
    tag = f"{run.method}-d{run.delay}-s{run.seed}"
    commit = run.manifest.get("commit")
    experiment = run.decisions.get("experiment") if run.decisions else None
    if not (isinstance(commit, str)
            and any(commit.startswith(item) for item in LEGACY_COMMITS)):
        return [f"{tag}: single_disagreements is missing and commit {commit!r} "
                f"is not one of {list(LEGACY_COMMITS)}"]
    if not any(row.get("experiment") == experiment and row.get("commit")
               and commit.startswith(row["commit"]) for row in rows):
        return [f"{tag}: no test-ledger.tsv row for legacy {experiment!r} at {commit!r}"]
    return []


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


def _accuracy(agents: dict, name: str) -> object:
    agent = agents.get(name)
    return agent.get("accuracy") if isinstance(agent, dict) else None


def load(sources: list[str]) -> list[Run]:
    """Every run under the given directories; a malformed run directory is an error."""
    runs = []
    for source in sources:
        shared_path = Path(source) / SHARED_BLOCK
        shared_block = shared_path.read_text(encoding="utf-8").strip() \
            if shared_path.is_file() else None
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
            decisions_path = directory / "decisions.json"
            unseen_decisions = {}
            for unseen_path in sorted(directory.glob("decisions-d*.json")):
                match_decisions = DECISIONS_NAME.fullmatch(unseen_path.name)
                if match_decisions is None:
                    raise ValueError(f"{unseen_path}: not decisions-d<N>.json")
                unseen_decisions[int(match_decisions.group(1))] = _read(unseen_path)
            runs.append(Run(match.group(1), int(match.group(2)), int(match.group(3)),
                            directory, _read(path), evals,
                            _read(probe_path) if probe_path.is_file() else None,
                            _read(decisions_path) if decisions_path.is_file() else None,
                            unseen_decisions, shared_block))
    return runs


def validate(runs: list[Run], split: str, require_rl: bool = False,
             ledger: Path | None = None) -> list[str]:
    """Every reason the run set is not a complete, consistent official evaluation."""
    problems: list[str] = []
    seen: dict[tuple, Run] = {}
    episodes: set = set()
    ledger_rows: list[dict] | None = None
    for run in runs:
        tag = f"{run.method}-d{run.delay}-s{run.seed}"
        config = _config(run)
        for field in ("updates", "batch", "lr"):
            if field not in config:
                problems.append(f"{tag}: config.{field} is missing")
        if config.get("delay") != run.delay:
            problems.append(f"{tag}: config.delay {config.get('delay')!r} is not {run.delay}")
        if config.get("seed") != run.seed:
            problems.append(f"{tag}: config.seed {config.get('seed')!r} is not {run.seed}")
        if split == "test":
            hidden = config.get("hidden", 64)
            if hidden != 64:
                problems.append(f"{tag}: config.hidden {hidden!r} is not 64")
            if config.get("updates") != PROTOCOL_UPDATES:
                problems.append(f"{tag}: config.updates {config.get('updates')!r} "
                                f"is not {PROTOCOL_UPDATES}")
            if run.seed not in PROTOCOL_SEEDS:
                problems.append(f"{tag}: seed {run.seed} is not in "
                                f"{PROTOCOL_SEEDS[0]}..{PROTOCOL_SEEDS[-1]}")
            for field, pinned in PROTOCOL_FIELDS.items():
                if field not in config:
                    problems.append(f"{tag}: config.{field} is missing")
                elif config[field] != pinned:
                    problems.append(f"{tag}: config.{field} {config[field]!r} "
                                    f"is not {pinned}")
            start = run.seed * 10_000_000
            if "data_start" not in config:
                problems.append(f"{tag}: config.data_start is missing")
            elif config["data_start"] != start:
                problems.append(f"{tag}: config.data_start {config['data_start']!r} "
                                f"is not {start}")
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
        if run.decisions is not None:
            reports.append(("decisions.json", run.decisions))
        for delay, report in sorted(run.unseen_decisions.items()):
            reports.append((f"decisions-d{delay}.json", report))
        for name, report in reports:
            if report.get("split") != split:
                problems.append(f"{tag}/{name}: split {report.get('split')!r} is not {split!r}")
            if (expected is None or report.get("checkpoint_sha256") != expected
                    or report.get("checkpoint_sha256") != digest):
                problems.append(
                    f"{tag}/{name}: checkpoint_sha256 differs from the manifest or checkpoint.npz")
            if "episodes" in report:
                episodes.add(report["episodes"])
            if split == "test" and report.get("episodes") != PROTOCOL_EPISODES:
                problems.append(f"{tag}/{name}: episodes {report.get('episodes')!r} "
                                f"is not {PROTOCOL_EPISODES}")
        for delay, report in run.evals.items():
            agents = report.get("agents")
            gru = agents.get("gru") if isinstance(agents, dict) else None
            if report.get("delay") != delay:
                problems.append(f"{tag}/eval-d{delay}.json: "
                                f"delay {report.get('delay')!r} is not {delay}")
            if not isinstance(gru, dict) or not _number(gru.get("normalized")):
                problems.append(f"{tag}/eval-d{delay}.json: "
                                "agents.gru.normalized is missing or not finite")
            if split == "test" and isinstance(gru, dict) and _number(gru.get("normalized")):
                base, top = (_accuracy(agents, name) if isinstance(agents, dict) else None
                             for name in ("random", "scripted_memory"))
                accuracy = gru.get("accuracy")
                expected = ((accuracy - base) / (top - base)
                            if _number(accuracy) and _number(base) and _number(top)
                            and top != base else None)
                if expected is None:
                    problems.append(f"{tag}/eval-d{delay}.json: accuracy fields for "
                                    "agents.gru.normalized are missing or the gap is zero")
                elif abs(gru["normalized"] - expected) > 1e-12:
                    problems.append(f"{tag}/eval-d{delay}.json: agents.gru.normalized "
                                    f"{gru['normalized']!r} is not the normalized accuracy")
            if split == "test":
                if not isinstance(report.get("experiment"), str) or not report["experiment"]:
                    problems.append(f"{tag}/eval-d{delay}.json: experiment is missing")
                if report.get("dirty") != "no" or run.manifest.get("dirty") not in (None, "no"):
                    problems.append(f"{tag}: dirty={report.get('dirty')!r}, expected 'no'")
        if run.probe is not None and run.probe.get("delay") != run.delay:
            problems.append(f"{tag}/probe.json: delay {run.probe.get('delay')!r} "
                            f"is not training delay {run.delay}")
        decisions_reports = [("decisions.json", run.decisions, run.delay)]
        decisions_reports += [(f"decisions-d{delay}.json", report, delay)
                              for delay, report in sorted(run.unseen_decisions.items())]
        for name, report, delay in decisions_reports:
            if report is not None and report.get("delay") != delay:
                problems.append(f"{tag}/{name}: delay {report.get('delay')!r} is not {delay}")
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
        if split == "test":
            curve = run.manifest.get("curve")
            last = curve[-1] if isinstance(curve, list) and curve else None
            if not isinstance(curve, list) or not curve:
                problems.append(f"{tag}: manifest.curve is missing or empty")
            elif not isinstance(last, dict) or last.get("update") != PROTOCOL_UPDATES:
                update = last.get("update") if isinstance(last, dict) else last
                problems.append(f"{tag}: last manifest.curve update {update!r} "
                                f"is not {PROTOCOL_UPDATES}")
            if run.manifest.get("updates_done") != PROTOCOL_UPDATES:
                problems.append(f"{tag}: manifest.updates_done "
                                f"{run.manifest.get('updates_done')!r} is not {PROTOCOL_UPDATES}")
            if config.get("stop_at_target") is not False:
                problems.append(f"{tag}: config.stop_at_target "
                                f"{config.get('stop_at_target')!r} is not False")
            for field, pinned in METHOD_PINS.get(run.method, {}).items():
                if field not in config:
                    problems.append(f"{tag}: config.{field} is missing")
                elif config[field] != pinned:
                    problems.append(f"{tag}: config.{field} {config[field]!r} "
                                    f"is not {pinned!r}")
            if run.method == "supervised" and run.probe is None:
                problems.append(f"{tag}: probe.json is missing")
            if run.decisions is None:
                problems.append(f"{tag}: decisions.json is missing")
            # Reports written before the batch-invariance check carry no ``single_disagreements``;
            # only the recorded pre-infra45 commits keep the old requirements, and the run is
            # marked as lacking the new evidence.
            legacy_shape = _legacy_shape(run)
            if legacy_shape:
                if ledger_rows is None:
                    ledger_rows = _ledger_rows(ledger if ledger is not None else LEDGER)
                problems.extend(_legacy_blockers(run, ledger_rows))
            for name, report, _ in decisions_reports:
                if report is None:
                    continue
                if report.get("disagreements") != 0:
                    problems.append(f"{tag}/{name}: disagreements "
                                    f"{report.get('disagreements')!r} is not 0")
                if not legacy_shape:
                    if report.get("single_disagreements") != 0:
                        problems.append(f"{tag}/{name}: single_disagreements "
                                        f"{report.get('single_disagreements')!r} is not 0")
                    if report.get("passed") is not True:
                        problems.append(f"{tag}/{name}: passed "
                                        f"{report.get('passed')!r} is not True")
                if report.get("start") != 0:
                    problems.append(f"{tag}/{name}: start "
                                    f"{report.get('start')!r} is not 0")
                if report.get("tolerance") != 1e-4:
                    problems.append(f"{tag}/{name}: tolerance "
                                    f"{report.get('tolerance')!r} is not 0.0001")
                if report.get("dirty") != "no":
                    problems.append(f"{tag}/{name}: dirty="
                                    f"{report.get('dirty')!r}, expected 'no'")
                if not isinstance(report.get("experiment"), str) or not report["experiment"]:
                    problems.append(f"{tag}/{name}: experiment is missing")
    if split == "test":
        present = {(run.method, run.delay) for run in runs}
        for delay in REQUIRED_DELAYS:
            if ("supervised", delay) not in present:
                problems.append(f"supervised-d{delay}: cell is missing")
        if require_rl or any(run.method == "rl" for run in runs):
            for delay in REQUIRED_DELAYS:
                if ("rl", delay) not in present:
                    problems.append(f"rl-d{delay}: cell is missing")
        cells: dict[tuple, set] = {}
        for run in runs:
            cells.setdefault((run.method, run.delay), set()).add(run.seed)
        for (method, delay), seeds in sorted(cells.items()):
            missing = [seed for seed in PROTOCOL_SEEDS if seed not in seeds]
            if missing:
                problems.append(f"{method}-d{delay}: missing seeds {missing}")
        for run in runs:
            if run.delay == 20:
                for delay in UNSEEN_DELAYS:
                    if delay not in run.evals:
                        problems.append(f"{run.method}-d20-s{run.seed}: "
                                        f"missing eval-d{delay}.json")
                    if not _legacy_shape(run) \
                            and delay not in run.unseen_decisions:
                        problems.append(f"{run.method}-d20-s{run.seed}: "
                                        f"missing decisions-d{delay}.json")
        if len(episodes) > 1:
            problems.append(f"episodes differ between reports: {sorted(episodes)}")
        updates = {json.dumps(_config(run).get("updates")) for run in runs}
        if len({run.method for run in runs}) > 1 and len(updates) > 1:
            problems.append("updates differ between methods")
        for run in runs:
            for field, pinned in PINNED.items():
                if _config(run).get(field) != pinned:
                    problems.append(f"{run.method}-d{run.delay}: "
                                    f"config.{field} {_config(run).get(field)!r} is not {pinned!r}")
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
            commits |= {run.decisions.get("commit") for run in items
                        if run.decisions and run.decisions.get("commit")}
            commits |= {report.get("commit") for run in items
                        for report in run.unseen_decisions.values() if report.get("commit")}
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
    hiddens = {json.dumps(_config(run).get("hidden", 64)) for run in runs}
    if len(hiddens) > 1:
        problems.append(f"config.hidden differs between runs: {sorted(hiddens)}")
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
    if split != "test" or h1 is None:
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


def _median(values: list[float]) -> dict:
    return {"median": float(statistics.median(values))}


def _inference_bucket() -> dict[str, list]:
    return {"gru_cpu_us_per_act": [], "gru_peak_rss_kib": [],
            "others_cpu_us_per_act": []}


def _curve(run: Run) -> list[tuple[int, float]]:
    """Validated ``(update, validation value)`` points of one run's manifest curve."""
    field = "val_accuracy" if run.method == "supervised" else "val_reward"
    curve = run.manifest.get("curve")
    points = []
    for point in curve if isinstance(curve, list) else ():
        if isinstance(point, dict) and _number(point.get("update")) \
                and _number(point.get(field)):
            points.append((int(point["update"]), float(point[field])))
    return points


def _acquisition(seeds: dict[str, list[tuple[int, float]]]) -> dict:
    """First update at or above the threshold per seed, their median and the median curve."""
    reached = {seed: next((update for update, value in sorted(points)
                           if value >= ACQUISITION_THRESHOLD), None)
               for seed, points in sorted(seeds.items())}
    hits = [update for update in reached.values() if update is not None]
    curve: dict[int, list[float]] = {}
    for points in seeds.values():
        for update, value in points:
            curve.setdefault(update, []).append(value)
    return {"threshold": ACQUISITION_THRESHOLD, "updates_to_threshold": reached,
            "median": float(statistics.median(hits)) if hits else None,
            "not_reached": len(reached) - len(hits),
            "median_curve": [[update, float(statistics.median(values))]
                             for update, values in sorted(curve.items())]}


def summarize(runs: list[Run], split: str) -> dict:
    """The JSON-ready report: cells, unseen delays, probe, cost, inference and verdicts."""
    cells: dict[tuple, list] = {}
    unseen: dict[tuple, list] = {}
    probe: dict[str, list] = {name: [] for name in PROBE_FIELDS}
    probe_cells: dict[tuple, dict[str, list]] = {}
    inference: dict[tuple, dict[str, list]] = {}
    export_cells: dict[tuple, dict[str, list]] = {}
    acquisition_seeds: dict[tuple, dict[str, list]] = {}
    exceeded: list[dict] = []
    cost_cells: dict[tuple, list] = {}
    rss_cells: dict[tuple, list] = {}
    walls, rss = [], []
    for run in runs:
        cell = (run.method, run.delay)
        acquisition_seeds.setdefault(cell, {})[str(run.seed)] = _curve(run)
        for delay, report in run.evals.items():
            value = float(report["agents"]["gru"]["normalized"])
            (cells if delay == run.delay else unseen).setdefault(
                (run.method, delay), []).append((run.seed, value))
            if delay != run.delay:
                continue
            agents = report.get("agents")
            agents = agents if isinstance(agents, dict) else {}
            gru = agents.get("gru") if isinstance(agents.get("gru"), dict) else {}
            bucket = inference.setdefault(cell, _inference_bucket())
            if _number(gru.get("cpu_us_per_act")):
                bucket["gru_cpu_us_per_act"].append(float(gru["cpu_us_per_act"]))
            if _number(gru.get("peak_rss_kib")):
                bucket["gru_peak_rss_kib"].append(float(gru["peak_rss_kib"]))
            for name, agent in agents.items():
                if name != "gru" and isinstance(agent, dict) \
                        and _number(agent.get("cpu_us_per_act")):
                    bucket["others_cpu_us_per_act"].append(
                        float(agent["cpu_us_per_act"]))
        if run.method == "supervised" and run.probe is not None:
            bucket = probe_cells.setdefault(cell, {name: [] for name in PROBE_FIELDS})
            for name, field in PROBE_FIELDS.items():
                probe[name].append(float(run.probe[field]))
                bucket[name].append(float(run.probe[field]))
        total = sum(float(run.manifest[field]) for field in WALL_FIELDS.get(run.method, ())
                    if _number(run.manifest.get(field)))
        if any(_number(run.manifest.get(field)) for field in WALL_FIELDS.get(run.method, ())):
            walls.append(total)
            cost_cells.setdefault(cell, []).append(total)
        if _number(run.manifest.get("peak_rss_kib")):
            peak = float(run.manifest["peak_rss_kib"])
            rss.append(peak)
            rss_cells.setdefault(cell, []).append(peak)
        if run.decisions is not None:
            bucket = export_cells.setdefault(cell, {"output_max_abs": [],
                                                    "hidden_max_abs": [],
                                                    "single_disagreements": []})
            for field in ("output_max_abs", "hidden_max_abs"):
                if _number(run.decisions.get(field)):
                    bucket[field].append(float(run.decisions[field]))
            if _number(run.decisions.get("single_disagreements")):
                bucket["single_disagreements"].append(
                    float(run.decisions["single_disagreements"]))
            if run.decisions.get("tolerance_exceeded") is True:
                exceeded.append({
                    "run": f"{run.method}-d{run.delay}-s{run.seed}",
                    "output_max_abs": run.decisions.get("output_max_abs"),
                    "hidden_max_abs": run.decisions.get("hidden_max_abs"),
                    "numpy_float64_hidden_max_abs":
                        run.decisions.get("numpy_float64_hidden_max_abs"),
                    "torch_float64_hidden_max_abs":
                        run.decisions.get("torch_float64_hidden_max_abs")})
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
            name: _median(values) for name, values in probe.items()},
            "by_delay": {f"{method}-d{delay}": {"n": len(values["probe"]),
                         **{name: _median(items) for name, items in values.items()}}
                         for (method, delay), values in sorted(probe_cells.items())}}
    training = {"wall_s": _median(walls) if walls else None,
                "peak_rss_kib": _median(rss) if rss else None}
    training["cells"] = {
        f"{method}-d{delay}": {
            "wall_s": _median(cost_cells[(method, delay)])
            if cost_cells.get((method, delay)) else None,
            "peak_rss_kib": _median(rss_cells[(method, delay)])
            if rss_cells.get((method, delay)) else None}
        for method, delay in sorted(set(cost_cells) | set(rss_cells))}
    h1 = _h1(entries, split)
    shared = sorted({run.shared_block for run in runs if run.shared_block})
    no_evidence = sorted(f"{run.method}-d{run.delay}-s{run.seed}" for run in runs
                         if _legacy_shape(run))
    return {
        "split": split, "cells": entries,
        "unknown_delays": {f"{method}-d{delay}": _entry(items)
                           for (method, delay), items in sorted(unseen.items())},
        "probe": probe_entry,
        "training": training,
        "inference": {f"{method}-d{delay}": {
            name: _median(values) for name, values in sorted(bucket.items()) if values}
            for (method, delay), bucket in sorted(inference.items())},
        "export": {
            "cells": {f"{method}-d{delay}": {
                "n": len(values["output_max_abs"]),
                "output_max_abs": max(values["output_max_abs"])
                if values["output_max_abs"] else None,
                "hidden_max_abs": max(values["hidden_max_abs"])
                if values["hidden_max_abs"] else None,
                "single_disagreements": max(values["single_disagreements"])
                if values["single_disagreements"] else None}
                for (method, delay), values in sorted(export_cells.items())},
            "exceeded": exceeded},
        "acquisition": {f"{method}-d{delay}": _acquisition(seeds)
                        for (method, delay), seeds in sorted(acquisition_seeds.items())},
        "H1": h1, "H2": _h2(entries, h1, split),
        "test_block": {"shared_with": shared},
        "batch_invariance": {"runs_without_evidence": no_evidence},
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
        lines += ["", "| cell | measure | median |", "|---|---|---|"]
        for cell, entry in payload["probe"]["by_delay"].items():
            for name in PROBE_FIELDS:
                lines.append(f"| {cell} | {name} | {entry[name]['median']:.4f} |")
    lines += ["", "## Training cost per cell", "",
              "| cell | wall_s median | peak_rss_kib median |", "|---|---|---|"]
    for cell, entry in payload["training"]["cells"].items():
        wall = "n/a" if entry["wall_s"] is None else f"{entry['wall_s']['median']:.2f}"
        peak = "n/a" if entry["peak_rss_kib"] is None \
            else f"{entry['peak_rss_kib']['median']:.0f}"
        lines.append(f"| {cell} | {wall} | {peak} |")
    lines += ["", "## Inference cost per cell", "",
              "| cell | measure | median |", "|---|---|---|"]
    for cell, entry in payload["inference"].items():
        for name, value in entry.items():
            lines.append(f"| {cell} | {name} | {value['median']:.3f} |")
    lines.append("GRU peak RSS is measured before the other agents run in the same process.")
    lines += ["", "## Export parity per cell", "",
              "| cell | n | output_max_abs | hidden_max_abs | single_disagreements |",
              "|---|---|---|---|---|"]
    for cell, entry in payload["export"]["cells"].items():
        lines.append(f"| {cell} | {entry['n']} | {entry['output_max_abs']} "
                     f"| {entry['hidden_max_abs']} | {entry['single_disagreements']} |")
    lines += ["", "Runs above the 1e-4 tolerance:", "",
              "| run | output_max_abs | hidden_max_abs | numpy float64 | torch float64 |",
              "|---|---|---|---|---|"]
    for entry in payload["export"]["exceeded"]:
        lines.append(f"| {entry['run']} | {entry['output_max_abs']} | {entry['hidden_max_abs']} "
                     f"| {entry['numpy_float64_hidden_max_abs']} "
                     f"| {entry['torch_float64_hidden_max_abs']} |")
    lines += ["", "## Learning speed", "",
              "First validation value at or above 0.95 per seed; descriptive only.", "",
              "| cell | threshold | median update | not reached |",
              "|---|---|---|---|"]
    for cell, entry in payload["acquisition"].items():
        median = "never" if entry["median"] is None else f"{entry['median']:.0f}"
        lines.append(f"| {cell} | {entry['threshold']} | {median} | {entry['not_reached']} |")
        if entry["median_curve"]:
            lines += ["", f"Median curve {cell}:", "", "| update | median |", "|---|---|"]
            lines += [f"| {update} | {value} |" for update, value in entry["median_curve"]]
    lines += ["", "## Verdicts", "", f"- H1: {payload['H1']}", f"- H2: {payload['H2']}"]
    if payload["test_block"]["shared_with"]:
        lines.append("- shared test block with: "
                     + ", ".join(payload["test_block"]["shared_with"]))
    if payload["batch_invariance"]["runs_without_evidence"]:
        lines.append("- no batch-invariance evidence for: "
                     + ", ".join(payload["batch_invariance"]["runs_without_evidence"]))
    lines.append("")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.exp_summary", description=__doc__)
    parser.add_argument("run_dir", nargs="+", help="run directory")
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--out", required=True, help="output Markdown report")
    parser.add_argument("--json", required=True, help="output JSON report")
    parser.add_argument("--require-rl", action="store_true",
                        help="the test split must contain the complete rl set")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Write both reports and return 0, or refuse with a non-zero code and no output files."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        runs = load(args.run_dir)
        problems = validate(runs, args.split, args.require_rl)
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
