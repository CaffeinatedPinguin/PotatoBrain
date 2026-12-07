"""Summarize LAB-003 training runs and verify the NumPy/torch pairs (standard library only).

``python -m training.summarize RUN_DIR [--archive OUT.tar.xz]`` prints Markdown to stdout:
throughput medians over repetitions, one row per time-to-target run, and every validation curve.
It refuses (non-zero exit, no traceback) a missing manifest, broken JSON, any NaN/Inf, a missing
NumPy/torch partner or unequal run counts, differing ``init_weights_sha256`` in one configuration,
differing ``train_data_sha256`` at the same ``updates_done``, a missing or failed parity report of
a ``ttt-*`` run, and more than one commit. A ``ttt-*`` report must also bind to its checkpoint: both
``checkpoint_sha256`` values non-empty and equal, ``checkpoint.npz`` hashing to the manifest value
(directory mode; in an archive only when stored), ``tolerance`` 1e-4, finite non-negative
differences within it, ``passed`` true, and integer ``agents``/``ticks`` >= 1. ``--archive``
additionally requires a clean tree, a known commit and image, and a new output path; it stores
manifests, parity reports, ``summary.md`` and the ``checkpoint.npz`` of every ``ttt-*-s0`` run.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import statistics
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

TOLERANCE = 1e-4


@dataclass(frozen=True)
class Run:
    """One run directory: its name, where it lives, its JSON documents and its checkpoint hash."""

    name: str
    directory: Path | None
    manifest: dict
    parity: dict | None
    checkpoint_hash: str | None = None


def _json(data: bytes, label: str) -> dict:
    try:
        value = json.loads(data.decode("utf-8"))
    except ValueError as error:
        raise ValueError(f"{label}: invalid JSON: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label}: not a JSON object")
    return value


def _directory_runs(root: Path) -> list[Run]:
    runs = []
    for manifest_path in sorted(root.rglob("manifest.json")):
        directory = manifest_path.parent
        relative = directory.relative_to(root)
        name = root.name if relative == Path(".") else relative.as_posix()
        parity_path = directory / "parity.json"
        checkpoint_path = directory / "checkpoint.npz"
        runs.append(
            Run(
                name,
                directory,
                _json(manifest_path.read_bytes(), str(manifest_path)),
                _json(parity_path.read_bytes(), str(parity_path)) if parity_path.is_file() else None,
                hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
                if checkpoint_path.is_file()
                else None,
            )
        )
    return runs


def _archive_runs(path: Path) -> list[Run]:
    entries: dict[str, dict[str, dict]] = {}
    checkpoints: dict[str, str] = {}
    with tarfile.open(path, "r:*") as archive:
        members = sorted(archive.getmembers(), key=lambda item: item.name)
        for member in members:
            member_path = PurePosixPath(member.name)
            if not member.isfile() or member_path.name not in (
                "manifest.json", "parity.json", "checkpoint.npz"
            ):
                continue
            stream = archive.extractfile(member)
            if stream is None:  # pragma: no cover - getmembers said it is a file
                continue
            name = member_path.parent.as_posix() or "."
            if member_path.name == "checkpoint.npz":
                checkpoints[name] = hashlib.sha256(stream.read()).hexdigest()
            else:
                entries.setdefault(name, {})[member_path.name] = _json(
                    stream.read(), f"{path}:{member.name}"
                )
    return [
        Run(name, None, entry["manifest.json"], entry.get("parity.json"),
            checkpoints.get(name))
        for name, entry in sorted(entries.items())
        if "manifest.json" in entry
    ]


def load_runs(source: str | Path) -> list[Run]:
    """Read every run under a directory, or every run stored in a ``.tar.xz`` archive."""
    path = Path(source)
    if path.is_dir():
        return _directory_runs(path)
    if path.is_file():
        return _archive_runs(path)
    raise FileNotFoundError(f"no such directory or archive: {source}")


def _is_target(run: Run) -> bool:
    return PurePosixPath(run.name).name.startswith("ttt-")


def _non_finite(value: object, location: str, problems: list[str]) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        problems.append(f"{location}: non-finite number {value!r}")
    elif isinstance(value, dict):
        for key, item in value.items():
            _non_finite(item, f"{location}.{key}", problems)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _non_finite(item, f"{location}[{index}]", problems)


def _finite_number(value: object, location: str, problems: list[str]) -> int | float | None:
    """The value as a finite non-negative JSON number, or a recorded problem and ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        problems.append(f"{location}: must be a finite number")
        return None
    if isinstance(value, float) and not math.isfinite(value):
        problems.append(f"{location}: must be a finite number")
        return None
    if value < 0:
        problems.append(f"{location}: must be non-negative")
        return None
    return value


def _target_problems(run: Run, parity: dict, problems: list[str]) -> None:
    """Every reason a ``ttt-*`` parity report is not bound to its checkpoint and numbers."""
    manifest_hash = run.manifest.get("checkpoint_sha256")
    parity_hash = parity.get("checkpoint_sha256")
    for label, value in (("manifest", manifest_hash), ("parity", parity_hash)):
        if not isinstance(value, str) or not value:
            problems.append(f"{run.name}: {label} checkpoint_sha256 is missing or empty")
    if isinstance(manifest_hash, str) and isinstance(parity_hash, str) and manifest_hash != parity_hash:
        problems.append(f"{run.name}: checkpoint_sha256 differs between manifest and parity")
    if run.directory is not None and run.checkpoint_hash is None:
        problems.append(f"{run.name}: checkpoint.npz is missing")
    if (run.checkpoint_hash is not None and isinstance(manifest_hash, str)
            and run.checkpoint_hash != manifest_hash):
        problems.append(f"{run.name}: checkpoint.npz does not match manifest checkpoint_sha256")
    if parity.get("passed") is not True:
        problems.append(f"{run.name}: parity passed is not true")
    tolerance = _finite_number(parity.get("tolerance"), f"{run.name}: parity tolerance", problems)
    if tolerance is not None and tolerance != TOLERANCE:
        problems.append(f"{run.name}: parity tolerance {tolerance!r} is not {TOLERANCE!r}")
    for field in ("output_max_abs", "hidden_max_abs"):
        value = _finite_number(parity.get(field), f"{run.name}: parity {field}", problems)
        if value is not None and value > TOLERANCE:
            problems.append(f"{run.name}: parity {field} {value!r} exceeds {TOLERANCE!r}")
    for field in ("agents", "ticks"):
        value = parity.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            problems.append(f"{run.name}: parity {field} must be an integer >= 1")


def validate(runs: list[Run]) -> list[str]:
    """Every reason the run set is not a complete, consistent NumPy/torch matrix."""
    if not runs:
        return ["no manifests found"]
    problems: list[str] = []
    for run in runs:
        _non_finite(run.manifest, run.name, problems)
    commits = {str(run.manifest.get("commit")) for run in runs}
    if len(commits) > 1:
        problems.append(f"manifests span {len(commits)} commits")
    groups: dict[str, list[Run]] = {}
    for run in runs:
        config = run.manifest.get("config")
        if not isinstance(config, dict):
            problems.append(f"{run.name}: config is missing or not an object")
            continue
        backend = config.get("backend")
        if backend not in ("numpy", "torch"):
            problems.append(f"{run.name}: config.backend must be 'numpy' or 'torch'")
            continue
        groups.setdefault(
            json.dumps({k: v for k, v in config.items() if k != "backend"}, sort_keys=True),
            [],
        ).append(run)
    for key, items in groups.items():
        counts = {
            backend: sum(1 for run in items if run.manifest["config"]["backend"] == backend)
            for backend in ("numpy", "torch")
        }
        missing = [backend for backend, count in counts.items() if not count]
        if missing:
            problems.append(f"config {key}: missing {', '.join(missing)} runs")
        if counts["numpy"] != counts["torch"]:
            problems.append(
                f"config {key}: {counts['numpy']} numpy runs vs {counts['torch']} torch runs"
            )
        initial = {run.manifest.get("init_weights_sha256") for run in items}
        if len(initial) > 1:
            problems.append(f"config {key}: init_weights_sha256 differs across runs")
        by_updates: dict[object, set[object]] = {}
        for run in items:
            by_updates.setdefault(run.manifest.get("updates_done"), set()).add(
                run.manifest.get("train_data_sha256")
            )
        for updates_done, hashes in by_updates.items():
            if len(hashes) > 1:
                problems.append(
                    f"config {key}: train_data_sha256 differs at updates_done={updates_done}"
                )
    for run in runs:
        if not _is_target(run):
            continue
        if run.parity is None:
            problems.append(f"{run.name}: missing parity.json")
        else:
            _target_problems(run, run.parity, problems)
    return problems


def _median(values: list[object]) -> float:
    return float(statistics.median([float(value) for value in values]))


def _number(value: float) -> str:
    return f"{value:.2f}"


def _throughput_rows(manifest: dict) -> tuple[float, float, float, float]:
    updates_done = manifest["updates_done"]
    return (
        float(manifest["updates_per_s"]),
        float(manifest["episodes_per_s"]),
        float(manifest["update_cpu_s"]) / updates_done * 100 if updates_done else 0.0,
        float(manifest["peak_rss_kib"]) / 1024,
    )


def markdown(runs: list[Run]) -> str:
    """Markdown tables: medians per throughput configuration, every run and every curve."""
    lines = [
        "# LAB-003 training summary",
        "",
        "## Throughput",
        "",
        "| backend | inputs | threads | updates/s | episodes/s "
        "| CPU s / 100 updates | peak RSS MiB | runs |",
        "|---|---|---|---|---|---|---|---|",
    ]
    groups: dict[tuple, list[dict]] = {}
    for run in runs:
        if PurePosixPath(run.name).name.startswith("thr-"):
            config = run.manifest["config"]
            groups.setdefault(
                (config["backend"], config["inputs"], config["threads"]), []
            ).append(run.manifest)
    for key, manifests in sorted(groups.items()):
        rows = [_throughput_rows(manifest) for manifest in manifests]
        medians = [_number(_median([row[index] for row in rows])) for index in range(4)]
        lines.append(
            "| " + " | ".join([str(part) for part in key] + medians + [str(len(rows))]) + " |"
        )

    lines += [
        "",
        "## Time to target",
        "",
        "| run | backend | delay | seed | target update | update wall s "
        "| final accuracy | parity max |",
        "|---|---|---|---|---|---|---|---|",
    ]
    targets = [run for run in runs if _is_target(run)]
    for run in sorted(targets, key=lambda item: item.name):
        manifest = run.manifest
        config = manifest["config"]
        reached = manifest.get("target_reached_update")
        seconds = manifest.get("target_update_wall_s")
        if seconds is None:
            seconds = manifest.get("update_wall_s", 0.0)
        parity_max = ""
        if run.parity is not None:
            values = [
                value
                for value in (run.parity.get("output_max_abs"), run.parity.get("hidden_max_abs"))
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ]
            parity_max = f"{max(values):.2e}" if values else "n/a"
        lines.append(
            f"| {run.name} | {config['backend']} | {config['delay']} | {config['seed']} "
            f"| {reached if reached is not None else 'nie'} | {_number(float(seconds))} "
            f"| {float(manifest['final_val_accuracy']):.4f} | {parity_max} |"
        )

    lines += ["", "## Validation curves", ""]
    for run in sorted(targets, key=lambda item: item.name):
        lines += [f"### {run.name}", "", "| update | accuracy |", "|---|---|"]
        for point in run.manifest.get("curve", []):
            lines.append(f"| {point['update']} | {float(point['val_accuracy']):.4f} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def _archive_reasons(runs: list[Run], output: Path) -> list[str]:
    reasons: list[str] = []
    if output.exists():
        reasons.append(f"{output} already exists")
    commits: set[str] = set()
    for run in runs:
        manifest = run.manifest
        if manifest.get("dirty") != "no":
            reasons.append(f"{run.name}: dirty={manifest.get('dirty')!r}, expected 'no'")
        for field in ("commit", "image"):
            value = manifest.get(field)
            if value is None or value == "unknown":
                reasons.append(f"{run.name}: {field} unknown")
        if manifest.get("commit") not in (None, "unknown"):
            commits.add(str(manifest["commit"]))
    if len(commits) > 1:
        reasons.append(f"manifests span {len(commits)} commits")
    return reasons


def _write_archive(runs: list[Run], output: Path, summary: str) -> None:
    """Write manifests, parity reports, selected checkpoints and the summary atomically."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    payload = summary.encode("utf-8")
    try:
        with tarfile.open(temporary, "w:xz") as archive:
            for run in sorted(runs, key=lambda item: item.name):
                if run.directory is None:
                    raise ValueError("an archive input cannot be archived")
                prefix = PurePosixPath(run.name)
                for name in ("manifest.json", "parity.json"):
                    path = run.directory / name
                    if path.is_file():
                        archive.add(path, arcname=str(prefix / name))
                basename = prefix.name
                if basename.startswith("ttt-") and basename.endswith("-s0"):
                    path = run.directory / "checkpoint.npz"
                    if path.is_file():
                        archive.add(path, arcname=str(prefix / "checkpoint.npz"))
            info = tarfile.TarInfo("summary.md")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.summarize", description=__doc__)
    parser.add_argument("run_dir", help="run directory or summary archive")
    parser.add_argument("--archive", help="also write the runs to this new .tar.xz")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Print the summary and return an exit code; no traceback ever reaches stderr."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        runs = load_runs(args.run_dir)
    except (OSError, ValueError, tarfile.TarError) as error:
        print(f"training.summarize: {error}", file=sys.stderr)
        return 2
    if not runs:
        print(f"training.summarize: no manifests in {args.run_dir}", file=sys.stderr)
        return 2
    problems = validate(runs)
    if problems:
        for problem in problems:
            print(f"training.summarize: {problem}", file=sys.stderr)
        return 1
    try:
        output = markdown(runs)
    except Exception as error:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"training.summarize: {error}", file=sys.stderr)
        return 1
    print(output, end="")
    if args.archive:
        reasons = _archive_reasons(runs, Path(args.archive))
        if reasons:
            for reason in reasons:
                print(f"training.summarize: {reason}", file=sys.stderr)
            return 1
        try:
            _write_archive(runs, Path(args.archive), output)
        except Exception as error:  # noqa: BLE001 - the CLI must never print a traceback
            print(f"training.summarize: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
