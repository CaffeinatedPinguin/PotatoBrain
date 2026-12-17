"""NT2b negative-transfer diagnosis on the frozen CAL7 ``partial`` family (``val`` only).

Thin runner over the existing NT2 protocol (``lab.i1_nt2``) and the frozen CAL7
partial family (``lab.i1_calibration_partial``): it reuses every NT2 life
variant, copy ablation, stream/budget hash check, condition role and report
renderer unchanged and only swaps the calibrated task family to ``partial``.
No learner, forgetting or reset policy is added; ``test`` is refused by the API
and the CLI, and privileged/oracle diagnostics stay marked and are never agents.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

from lab import i1_calibration as cal
from lab import i1_calibration_partial as partial
from lab import i1_life, i1_nt2 as nt2
from lab.env import SPLITS

LEVEL = "partial"
UNKNOWN = "unknown"
CONDITIONS = nt2.CONDITIONS
LIFE_VARIANTS = nt2.LIFE_VARIANTS
CALIBRATION = {
    "source": "cal7", "selected_level": LEVEL,
    "family": partial.FAMILY, "depth": partial.DEPTH, "gadgets": 2,
    "tasks_per_gadget": 2,
    "train_fresh_rate": 46 / 96, "val_fresh_rate": 31 / 60,
    "criterion": partial.CRITERION, "calibrated": True,
    "frozen": {"family": partial.FAMILY, "depth": partial.DEPTH, "gadgets": 2,
               "tasks_per_gadget": 2, "tasks": i1_life.NEW_TASKS,
               "new_learn": i1_life.NEW_LEARN,
               "components": list(i1_life.DEFAULT_COMPONENTS)},
    "range": [partial.LOW, partial.HIGH],
}


class _PartialCal:
    """Adapter exposing CAL7's partial family through NT2's cal6 call shape."""

    LOW = partial.LOW
    HIGH = partial.HIGH

    @staticmethod
    def resolve_level(level):
        return partial.resolve_level(level)

    @staticmethod
    def task_world(level, split, index):
        if level == LEVEL:
            return partial.task_world(split, index)
        return cal.task_world(level, split, index)

    @staticmethod
    def tasks_for_level(level, split, index, count=i1_life.NEW_TASKS):
        if level == LEVEL:
            return partial.tasks_for_level(split, index, count)
        return cal.tasks_for_level(level, split, index, count)


ADAPTER = _PartialCal()


def evaluate(split="val", worlds=5, seeds=(0, 1, 2), workers=1, level=LEVEL,
             commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    """Run NT2b on the frozen partial family; ``test`` is refused."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    if level != LEVEL:
        raise ValueError(f"nt2b runs only the frozen {LEVEL!r} family")
    original = nt2.cal
    nt2.cal = ADAPTER
    try:
        report = nt2.evaluate(split, worlds, seeds, workers, level, commit, dirty,
                              image)
    finally:
        nt2.cal = original
    report["experiment"] = "nt2b"
    report["family"] = partial.FAMILY
    report["level_calibrated"] = bool(CALIBRATION["calibrated"])
    report["calibration"] = copy.deepcopy(CALIBRATION)
    report["parents"] = {"runner": "lab.i1_nt2",
                         "family": "lab.i1_calibration_partial"}
    report["settings"].update({
        "family": partial.FAMILY, "depth": partial.DEPTH, "gadgets": 2,
        "tasks_per_gadget": 2, "calibration_source": "cal7"})
    return report


def render_report(report):
    """Render NT2b metadata followed by the reused NT2 tables from the JSON."""
    header = (f"experiment={report.get('experiment', 'nt2b')} "
              f"level={report['level']} "
              f"family={report.get('family', partial.FAMILY)} "
              f"calibrated={report.get('level_calibrated')} "
              f"calibration={report.get('calibration', CALIBRATION)}")
    return header + "\n\n" + nt2.render_report(report)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.i1_nt2b",
                                     description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=5)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--jobs", type=int, default=1,
                        help="parallel world workers (default 1)")
    parser.add_argument("--level", default=LEVEL)
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        if args.split == "test":
            raise ValueError("the test split is refused")
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, seeds, args.jobs, args.level,
                          args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.i1_nt2b: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
