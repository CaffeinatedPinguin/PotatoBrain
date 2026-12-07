"""Markdown summary of grid manifests: ``python -m lab.grid_summary DIR``.

One row per ``(env, size, agent)``; ``normalized`` maps random to 0 and the environment reference
(``memory`` for E3a, ``planner`` for E3b) to 1.  It is ``-`` when the span is zero or missing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REFERENCES = {"e3a": "memory", "e3b": "planner"}
COLUMNS = ("env", "size", "agent", "success", "spl", "normalized", "cpu_us_per_act")


def load(source: str | Path) -> list[dict[str, object]]:
    """Read every ``*.json`` manifest in a directory, in file-name order."""
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(source).glob("*.json"))]


def _config(manifest: dict[str, object]) -> tuple[str, int, str]:
    config = manifest["config"]
    return str(config["env"]), int(config["size"]), str(config["agent"])


def _normalized(manifest: dict[str, object], manifests: list[dict[str, object]]) -> float | None:
    env, size, _ = _config(manifest)
    same = {_config(o)[2]: o for o in manifests if _config(o)[:2] == (env, size)}
    reference = REFERENCES.get(env)
    if "random" not in same or reference not in same:
        return None
    base = float(same["random"]["spl"])
    span = float(same[reference]["spl"]) - base
    return (float(manifest["spl"]) - base) / span if span else None


def markdown(manifests: list[dict[str, object]]) -> str:
    """The summary table; deterministic for a given set of manifests."""
    lines = [
        "# Grid summary",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "|".join("---" for _ in COLUMNS) + "|",
    ]
    for manifest in sorted(manifests, key=_config):
        env, size, agent = _config(manifest)
        value = _normalized(manifest, manifests)
        shown = "-" if value is None else f"{value:.3f}"
        lines.append(
            f"| {env} | {size} | {agent} | {float(manifest['success']):.3f} "
            f"| {float(manifest['spl']):.3f} | {shown} "
            f"| {float(manifest['cpu_us_per_act']):.2f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 1:
        print("usage: python -m lab.grid_summary DIR", file=sys.stderr)
        return 2
    try:
        manifests = load(arguments[0])
    except (OSError, ValueError) as error:
        print(f"lab.grid_summary: {error}", file=sys.stderr)
        return 2
    print(markdown(manifests), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
