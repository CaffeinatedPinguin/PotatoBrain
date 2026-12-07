"""Summarize LAB-002 manifests and verify cross-runtime parity.

Standard library only, so it runs in ``python:3.13-slim``::

    python -m bench.summarize bench/runs/<stamp>
    python -m bench.summarize docs/results/lab-002/<archive>.tar.xz

Markdown tables go to stdout. The exit code is non-zero when a manifest is malformed (including
any non-finite number), when a workload has no NumPy or no torch run, when the repetition counts
differ, or when the runtimes disagree on ``weights_sha256``, ``inputs_sha256``, ``h0_sha256`` or on
the decoded ``parity_f32_b64`` (absolute tolerance 1e-4). Every repetition is compared, not only
the first one.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import statistics
import struct
import sys
import tarfile
from pathlib import Path

PARITY_ATOL = 1e-4
PARITY_COLUMNS = 70  # 6 outputs and 64 hidden values per agent
SHA_FIELDS = ("weights_sha256", "inputs_sha256", "h0_sha256")
UNPACED_FIELDS = (
    "wall_us_p50",
    "wall_us_p95",
    "cpu_us_per_tick",
    "ticks_per_second",
    "peak_rss_kib",
    "rss_before_work_kib",
)
PACED_FIELDS = (
    "hz",
    "ticks",
    "expected_ticks",
    "missed_deadlines",
    "lateness_us_p95",
    "cpu_fraction",
)


def _archive_manifests(path: Path) -> list[dict[str, object]]:
    """Read the ``*.json`` members of a ``bench.archive`` tarball in a stable order."""
    manifests: list[dict[str, object]] = []
    with tarfile.open(path, "r:*") as archive:
        members = sorted(
            (member for member in archive.getmembers()
             if member.isfile() and member.name.endswith(".json")),
            key=lambda member: member.name,
        )
        for member in members:
            stream = archive.extractfile(member)
            if stream is None:  # pragma: no cover - defensive, getmembers said it is a file
                continue
            manifests.append(json.loads(stream.read().decode("utf-8")))
    return manifests


def load(source: str | Path) -> list[dict[str, object]]:
    """Read manifests from a directory or from an archive written by ``bench.archive``."""
    path = Path(source)
    if path.is_dir():
        return [
            json.loads(item.read_text(encoding="utf-8"))
            for item in sorted(path.glob("*.json"))
        ]
    if path.is_file():
        return _archive_manifests(path)
    raise FileNotFoundError(f"no such directory or archive: {source}")


def _non_finite(value: object, location: str) -> list[str]:
    """Return one message per NaN/Infinity anywhere in the loaded JSON structure."""
    problems: list[str] = []
    if isinstance(value, float) and not math.isfinite(value):
        problems.append(f"{location}: non-finite number {value!r}")
    elif isinstance(value, dict):
        for key, item in value.items():
            problems.extend(_non_finite(item, f"{location}.{key}" if location else str(key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            problems.extend(_non_finite(item, f"{location}[{index}]"))
    return problems


def _finite_number(value: object) -> bool:
    """True for JSON numbers only: booleans, strings, null and non-finite floats are rejected."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _metric_problems(manifest: dict[str, object], label: str) -> list[str]:
    """Every metric must be a finite JSON number; ``ticks_per_second`` alone may be null when paced."""
    problems: list[str] = []
    paced = manifest.get("paced")
    for field in UNPACED_FIELDS:
        value = manifest.get(field)
        if field == "ticks_per_second" and paced is not None and value is None:
            continue
        if not _finite_number(value):
            problems.append(f"{label}: {field} must be a finite number, got {value!r}")
    if isinstance(paced, dict):
        for field in PACED_FIELDS:
            value = paced.get(field)
            if not _finite_number(value):
                problems.append(
                    f"{label}: paced.{field} must be a finite number, got {value!r}"
                )
    return problems


def _decode_parity(
    manifest: dict[str, object], label: str, problems: list[str]
) -> tuple[float, ...] | None:
    """Validate and decode ``parity_shape``/``parity_f32_b64``; report and return None on error."""
    config = manifest.get("config")
    agents = config.get("agents") if isinstance(config, dict) else None
    shape = manifest.get("parity_shape")
    if not isinstance(shape, list) or len(shape) != 2:
        problems.append(f"{label}: parity_shape is missing or not a two-element list")
        return None
    if not all(
        isinstance(dimension, int) and not isinstance(dimension, bool) and dimension >= 0
        for dimension in shape
    ):
        problems.append(f"{label}: parity_shape must contain non-negative integers")
        return None
    if not isinstance(agents, int) or isinstance(agents, bool):
        problems.append(f"{label}: config.agents is missing or not an integer")
        return None
    if agents < 1:
        problems.append(f"{label}: config.agents must be at least 1")
        return None
    if shape != [agents, PARITY_COLUMNS]:
        problems.append(
            f"{label}: parity_shape {shape} does not match config.agents={agents}"
        )
        return None
    encoded = manifest.get("parity_f32_b64")
    if not isinstance(encoded, str):
        problems.append(f"{label}: parity_f32_b64 is missing or not a string")
        return None
    try:
        payload = base64.b64decode(encoded.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError):
        problems.append(f"{label}: parity_f32_b64 is not valid base64")
        return None
    expected = agents * PARITY_COLUMNS * 4
    if len(payload) != expected:
        problems.append(
            f"{label}: parity_f32_b64 has {len(payload)} bytes, expected {expected}"
        )
        return None
    values = struct.unpack(f"<{agents * PARITY_COLUMNS}f", payload)
    if any(not math.isfinite(value) for value in values):
        problems.append(f"{label}: parity_f32_b64 contains a non-finite value")
        return None
    return values


def validate(
    manifests: list[dict[str, object]],
) -> tuple[list[str], dict[int, tuple[float, ...]]]:
    """Return structural problems and the decoded parity values of valid manifests."""
    problems: list[str] = []
    decoded: dict[int, tuple[float, ...]] = {}
    for index, manifest in enumerate(manifests):
        label = f"manifest {index}"
        if not isinstance(manifest, dict):
            problems.append(f"{label}: not a JSON object")
            continue
        problems.extend(_non_finite(manifest, label))
        problems.extend(_metric_problems(manifest, label))
        config = manifest.get("config")
        if not isinstance(config, dict):
            problems.append(f"{label}: config is missing or not an object")
            continue
        if config.get("runtime") not in ("numpy", "torch"):
            problems.append(f"{label}: config.runtime must be 'numpy' or 'torch'")
        values = _decode_parity(manifest, label, problems)
        if values is not None:
            decoded[index] = values
    return problems, decoded


def _workload(manifest: dict[str, object]) -> str:
    """Stable key of a workload: the whole config except ``runtime`` (pacing included)."""
    config = manifest["config"]
    assert isinstance(config, dict)
    filtered = {key: value for key, value in config.items() if key != "runtime"}
    return json.dumps(filtered, sort_keys=True)


def check_parity(
    manifests: list[dict[str, object]], decoded: dict[int, tuple[float, ...]] | None = None
) -> list[str]:
    """Return one message per distinct NumPy/torch mismatch over every repetition."""
    if decoded is None:
        structural, decoded = validate(manifests)
        if structural:
            return structural
    groups: dict[str, list[int]] = {}
    for index in decoded:
        groups.setdefault(_workload(manifests[index]), []).append(index)

    problems: list[str] = []
    seen: set[str] = set()

    def report(message: str) -> None:
        if message not in seen:
            seen.add(message)
            problems.append(message)

    for key, indices in groups.items():
        by_runtime: dict[str, list[int]] = {"numpy": [], "torch": []}
        for index in indices:
            runtime = manifests[index]["config"]["runtime"]  # type: ignore[index]
            by_runtime[runtime].append(index)
        numpy = by_runtime["numpy"]
        torch = by_runtime["torch"]
        missing = [name for name, runs in (("numpy", numpy), ("torch", torch)) if not runs]
        if missing:
            report(f"workload {key}: missing {', '.join(missing)} runs")
            continue
        if len(numpy) != len(torch):
            report(f"workload {key}: {len(numpy)} numpy runs vs {len(torch)} torch runs")
        reference = numpy[0]
        reference_manifest = manifests[reference]
        for other in indices:
            if other == reference:
                continue
            other_manifest = manifests[other]
            for field in SHA_FIELDS:
                if reference_manifest.get(field) != other_manifest.get(field):
                    report(
                        f"workload {key}: {field} differs in run {other} "
                        f"({reference_manifest.get(field)} vs {other_manifest.get(field)})"
                    )
            worst = max(
                (
                    abs(left - right)
                    for left, right in zip(decoded[reference], decoded[other])
                ),
                default=0.0,
            )
            if worst > PARITY_ATOL:
                report(
                    f"workload {key}: parity_f32_b64 differs in run {other} "
                    f"by {worst:.3g} > {PARITY_ATOL}"
                )
    return problems


def evaluate(manifests: list[dict[str, object]]) -> list[str]:
    """Return every problem; an empty list means the manifests are consistent."""
    problems, decoded = validate(manifests)
    if problems:
        return problems
    return check_parity(manifests, decoded)


def _unpaced_groups(
    manifests: list[dict[str, object]],
) -> dict[tuple[object, ...], list[dict[str, object]]]:
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for manifest in manifests:
        if manifest["paced"] is not None:
            continue
        config = manifest["config"]
        assert isinstance(config, dict)
        key = (config["runtime"], config["agents"], config["weights"], config["threads"])
        groups.setdefault(key, []).append(manifest)
    return groups


def _paced_groups(
    manifests: list[dict[str, object]],
) -> dict[tuple[object, ...], list[dict[str, object]]]:
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for manifest in manifests:
        paced = manifest["paced"]
        if not isinstance(paced, dict):
            continue
        config = manifest["config"]
        assert isinstance(config, dict)
        key = (config["runtime"], config["agents"], config["weights"], paced["hz"])
        groups.setdefault(key, []).append(paced)  # type: ignore[arg-type]
    return groups


def _median(values: list[object]) -> float:
    return float(statistics.median([float(value) for value in values]))


def _number(value: float) -> str:
    return f"{value:.2f}"


def markdown(manifests: list[dict[str, object]]) -> str:
    """Markdown tables: medians over repetitions plus the number of runs per row."""
    lines = [
        "# LAB-002 summary",
        "",
        "## Unpaced",
        "",
        "| runtime | agents | weights | threads | wall p50 us | wall p95 us | cpu us/tick "
        "| ticks/s | peak RSS KiB | RSS before work KiB | runs |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, items in sorted(_unpaced_groups(manifests).items()):
        values = [_number(_median([m[field] for m in items])) for field in UNPACED_FIELDS]
        lines.append(
            "| " + " | ".join([str(part) for part in key] + values + [str(len(items))]) + " |"
        )

    lines += [
        "",
        "## Paced",
        "",
        "| runtime | agents | weights | hz | ticks/expected | missed | lateness p95 us "
        "| cpu fraction | runs |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, items in sorted(_paced_groups(manifests).items()):
        ticks = _median([p["ticks"] for p in items])
        expected = _median([p["expected_ticks"] for p in items])
        missed = _median([p["missed_deadlines"] for p in items])
        lateness = _median([p["lateness_us_p95"] for p in items])
        fraction = _median([p["cpu_fraction"] for p in items])
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {_number(float(key[3]))} "
            f"| {ticks:.0f}/{expected:.0f} | {missed:.0f} | {_number(lateness)} "
            f"| {_number(fraction)} | {len(items)} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 1:
        print("usage: python -m bench.summarize DIR_OR_ARCHIVE", file=sys.stderr)
        return 2
    try:
        manifests = load(arguments[0])
    except (OSError, ValueError, tarfile.TarError) as error:
        print(f"bench.summarize: {error}", file=sys.stderr)
        return 2
    if not manifests:
        print(f"bench.summarize: no manifests in {arguments[0]}", file=sys.stderr)
        return 2
    try:
        structural, decoded = validate(manifests)
    except Exception as error:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"bench.summarize: {error}", file=sys.stderr)
        return 1
    if structural:
        for problem in structural:
            print(f"bench.summarize: {problem}", file=sys.stderr)
        return 1
    try:
        problems = check_parity(manifests, decoded)
        output = markdown(manifests)
    except Exception as error:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"bench.summarize: {error}", file=sys.stderr)
        return 1
    print(output, end="")
    for problem in problems:
        print(f"bench.summarize: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
