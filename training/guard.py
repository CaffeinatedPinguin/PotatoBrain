"""Split and experiment guard shared by the training CLIs (same rules as ``lab.run``)."""

from __future__ import annotations

import re
from pathlib import Path

EXPERIMENT_ID = re.compile(r"EXP-\d{3}")
UNKNOWN = "unknown"

def _known(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value.strip().lower() != UNKNOWN

def check_split(
    split: str, experiment, commit, image, dirty, experiments_dir
) -> str | None:
    """First refusal reason for ``split``, or None; ``test`` needs the full ``lab.run`` set."""
    if experiment is not None and (
        not isinstance(experiment, str) or not EXPERIMENT_ID.fullmatch(experiment)
    ):
        return "experiment id must match EXP-NNN"
    if split != "test":
        return None
    if experiment is None:
        return "a test run requires --experiment EXP-NNN"
    directory = Path(experiments_dir)
    if not any(directory.glob(f"{experiment}-*.md")):
        return f"no entry file {experiment}-*.md in {directory}"
    if not _known(commit):
        return "a test run requires a known --commit"
    if not _known(image):
        return "a test run requires a known --image"
    if dirty != "no":
        return "a test run requires --dirty no"
    return None
