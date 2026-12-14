"""Split and experiment guard shared by the training CLIs (same rules as ``lab.run``)."""

from __future__ import annotations

import json
import os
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


def _token_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def _ledger_path() -> Path:
    default = Path(__file__).resolve().parent.parent / "docs" / "experiments" / "test-ledger.tsv"
    return Path(os.environ["LEDGER"]) if os.environ.get("LEDGER") else default


def _episode_span(text: str) -> tuple[int, int] | None:
    if text.isdigit():
        return 0, int(text)
    match = re.fullmatch(r"(\d+)-(\d+)", text)
    if match:
        return int(match.group(1)), int(match.group(2)) - int(match.group(1)) + 1
    return None


def _row_delays(value) -> str:
    if isinstance(value, list):
        value = " ".join(str(item) for item in value)
    return " ".join(value.split()) if isinstance(value, str) else ""


def _ledger_row_matches(path: Path, token: dict, experiment, delays, unseen, episodes,
                        start, kind) -> bool:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return False
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) < 7:
            continue
        utc, led_experiment, led_delays, led_unseen, led_episodes, _, _ = fields[:7]
        extra = fields[7] if len(fields) > 7 else ""
        row_kind = extra if extra in ("parity", "paired") else "test"
        span = _episode_span(led_episodes)
        if span is None:
            continue
        if (utc == token.get("utc") and led_experiment == experiment
                and " ".join(led_delays.split()) == delays
                and " ".join(led_unseen.split()) == unseen
                and span == (start, episodes) and row_kind == kind):
            return True
    return False


def check_test_block(split, test_block, experiment, commit,
                     delay=None, episodes=None, start=0) -> str | None:
    """A ``test`` run needs a block token matching a recorded ledger row."""
    if split != "test":
        return None
    if not test_block:
        return ("a test run must be started by training/exp_run.sh or "
                "training/mem_exp_run.sh (--test-block)")
    try:
        token = json.loads(Path(test_block).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return f"invalid test block {test_block}: {error}"
    if not isinstance(token, dict):
        return f"invalid test block {test_block}: not a JSON object"
    if token.get("experiment") != experiment or token.get("commit") != commit:
        return f"test block {test_block} does not match this experiment and commit"
    if not isinstance(token.get("utc"), str) or not token["utc"].strip() \
            or token.get("kind") not in ("test", "parity", "paired"):
        return f"invalid test block {test_block}: missing row metadata"
    delays = _row_delays(token.get("delays"))
    if not delays:
        return f"invalid test block {test_block}: missing delays"
    unseen = _row_delays(token.get("unseen", ""))
    if token.get("unseen") is not None and not isinstance(token["unseen"], (str, list)):
        return f"invalid test block {test_block}: invalid unseen delays"
    if delay is not None and str(delay) not in (delays + " " + unseen).split():
        return f"test block {test_block} does not match delay {delay}"
    token_episodes = _token_int(token.get("episodes"))
    if token_episodes is None:
        return f"invalid test block {test_block}: missing episodes"
    if episodes is not None and token_episodes != episodes:
        return f"test block {test_block} does not match episodes {episodes}"
    token_start = _token_int(token.get("start"))
    if token_start is None:
        return f"invalid test block {test_block}: missing start"
    if start is not None and token_start != start:
        return f"test block {test_block} does not match start {start}"
    if not _ledger_row_matches(_ledger_path(), token, experiment, delays, unseen,
                               token_episodes, token_start, token["kind"]):
        return f"test block {test_block} has no matching row in the ledger"
    return None
