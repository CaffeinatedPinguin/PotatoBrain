"""Markdown summary of grid manifests: ``python -m lab.grid_summary DIR``.

One row per ``(env, size, agent)``; with several ``agent_seed`` runs the success, SPL and CPU
columns are the median and ``n`` is the number of seeds.  ``normalized`` maps the median random
run to 0 and the environment reference (``memory`` for E3a, ``planner`` for E3b) to 1; it is ``-``
when the span is zero or missing.  A directory with a repeated seed or with manifests that
disagree on split, episodes, commit, image or experiment is refused.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

REFERENCES = {"e3a": "memory", "e3b": "planner"}
COLUMNS = ("env", "size", "agent", "n", "success", "spl", "normalized", "cpu_us_per_act")
SHARED = ("split", "episodes", "commit", "image", "experiment")
METRICS = ("success", "spl", "cpu_us_per_act")


def load(source: str | Path) -> list[dict[str, object]]:
    """Read every ``*.json`` manifest in a directory, in file-name order."""
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(source).glob("*.json"))]


def _config(manifest: dict[str, object]) -> tuple[str, int, str]:
    config = manifest["config"]
    return str(config["env"]), int(config["size"]), str(config["agent"])


def _validate(manifests: list[dict[str, object]]) -> None:
    """Refuse duplicates and mixed runs: one split, range, commit, image and experiment."""
    seeds = set()
    shared: dict[str, object] = {}
    for manifest in manifests:
        key = (*_config(manifest), int(manifest["agent_seed"]))
        if key in seeds:
            raise ValueError(f"duplicate run {key}")
        seeds.add(key)
        for field in SHARED:
            value = manifest.get(field)
            if field not in shared:
                shared[field] = value
            elif shared[field] != value:
                raise ValueError(f"manifests disagree on {field}")


def _medians(manifests: list[dict[str, object]]) -> dict[tuple[str, int, str], dict[str, float]]:
    grouped: dict[tuple[str, int, str], list[dict[str, object]]] = {}
    for manifest in manifests:
        grouped.setdefault(_config(manifest), []).append(manifest)
    return {
        key: {metric: statistics.median(float(m[metric]) for m in group) for metric in METRICS}
        for key, group in grouped.items()
    }


def _normalized(key: tuple[str, int, str], medians: dict[tuple[str, int, str], dict[str, float]]) -> float | None:
    env, size, _ = key
    reference = REFERENCES.get(env)
    base = medians.get((env, size, "random"))
    target = medians.get((env, size, reference)) if reference is not None else None
    if base is None or target is None:
        return None
    span = target["spl"] - base["spl"]
    return (medians[key]["spl"] - base["spl"]) / span if span else None


def markdown(manifests: list[dict[str, object]]) -> str:
    """The summary table; deterministic for a given set of manifests."""
    medians = _medians(manifests)
    lines = [
        "# Grid summary",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "|".join("---" for _ in COLUMNS) + "|",
    ]
    for key in sorted(medians):
        env, size, agent = key
        values = medians[key]
        value = _normalized(key, medians)
        shown = "-" if value is None else f"{value:.3f}"
        count = sum(1 for manifest in manifests if _config(manifest) == key)
        lines.append(
            f"| {env} | {size} | {agent} | {count} "
            f"| {values['success']:.3f} | {values['spl']:.3f} | {shown} "
            f"| {values['cpu_us_per_act']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 1:
        print("usage: python -m lab.grid_summary DIR", file=sys.stderr)
        return 2
    try:
        manifests = load(arguments[0])
        _validate(manifests)
    except (OSError, ValueError, KeyError) as error:
        print(f"lab.grid_summary: {error}", file=sys.stderr)
        return 2
    print(markdown(manifests), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
