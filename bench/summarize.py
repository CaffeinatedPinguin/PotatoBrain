"""Summarize LAB-002 manifests and verify cross-runtime parity.

Standard library only, so it runs in ``python:3.13-slim``::

    python -m bench.summarize bench/runs/<stamp>

Markdown tables go to stdout. The exit code is non-zero when a NumPy and a torch manifest of
the same workload disagree on ``weights_sha256``, ``inputs_sha256``, ``h0_sha256`` or on
``parity_vector`` (absolute tolerance 1e-4).
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

PARITY_ATOL = 1e-4
SHA_FIELDS = ("weights_sha256", "inputs_sha256", "h0_sha256")
UNPACED_FIELDS = (
    "wall_us_p50",
    "wall_us_p95",
    "cpu_us_per_tick",
    "ticks_per_second",
    "peak_rss_kib",
    "rss_before_work_kib",
)


def load(directory: str | Path) -> list[dict[str, object]]:
    """Read every ``*.json`` manifest in ``directory`` in a stable order."""
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(directory).glob("*.json"))
    ]


def _workload(manifest: dict[str, object]) -> tuple[tuple[str, object], ...]:
    config = manifest["config"]
    assert isinstance(config, dict)
    return tuple(sorted((key, value) for key, value in config.items() if key != "runtime"))


def check_parity(manifests: list[dict[str, object]]) -> list[str]:
    """Return one message per distinct NumPy/torch mismatch of the same workload."""
    groups: dict[tuple[tuple[str, object], ...], list[dict[str, object]]] = {}
    for manifest in manifests:
        groups.setdefault(_workload(manifest), []).append(manifest)

    problems: list[str] = []
    seen: set[str] = set()

    def report(message: str) -> None:
        if message not in seen:
            seen.add(message)
            problems.append(message)

    for key, group in groups.items():
        numpy = [m for m in group if m["config"]["runtime"] == "numpy"]  # type: ignore[index]
        torch = [m for m in group if m["config"]["runtime"] == "torch"]  # type: ignore[index]
        if not numpy or not torch:
            continue
        reference = numpy[0]
        for other in torch:
            for field in SHA_FIELDS:
                if reference.get(field) != other.get(field):
                    report(
                        f"workload {key}: {field} differs "
                        f"(numpy {reference.get(field)} vs torch {other.get(field)})"
                    )
            left = reference.get("parity_vector")
            right = other.get("parity_vector")
            if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right):
                report(f"workload {key}: parity_vector missing or of different length")
                continue
            worst = max((abs(float(a) - float(b)) for a, b in zip(left, right)), default=0.0)
            if worst > PARITY_ATOL:
                report(f"workload {key}: parity_vector differs by {worst:.3g} > {PARITY_ATOL}")
    return problems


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
        groups.setdefault(key, []).append(paced)
    return groups


def _median(values: list[object]) -> float:
    return float(statistics.median([float(value) for value in values]))


def _number(value: float) -> str:
    return f"{value:.2f}"


def markdown(manifests: list[dict[str, object]]) -> str:
    """Markdown tables: medians over repetitions for unpaced and paced runs."""
    lines = [
        "# LAB-002 summary",
        "",
        "## Unpaced",
        "",
        "| runtime | agents | weights | threads | wall p50 us | wall p95 us | cpu us/tick "
        "| ticks/s | peak RSS KiB | RSS before work KiB |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, items in sorted(_unpaced_groups(manifests).items()):
        values = [_number(_median([m[field] for m in items])) for field in UNPACED_FIELDS]
        lines.append("| " + " | ".join([str(part) for part in key] + values) + " |")

    lines += [
        "",
        "## Paced",
        "",
        "| runtime | agents | weights | hz | ticks/expected | missed | lateness p95 us "
        "| cpu fraction |",
        "|---|---|---|---|---|---|---|---|",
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
            f"| {_number(fraction)} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 1:
        print("usage: python -m bench.summarize DIR", file=sys.stderr)
        return 2
    manifests = load(arguments[0])
    if not manifests:
        print(f"bench.summarize: no manifests in {arguments[0]}", file=sys.stderr)
        return 2
    problems = check_parity(manifests)
    print(markdown(manifests), end="")
    for problem in problems:
        print(f"bench.summarize: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
