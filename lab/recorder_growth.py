"""OBS-002 gap structure and long-history resume pilot (standard library only).

Builds deterministic synthetic v1 traces with 1e3/1e4/1e5 records and 0%, 10% or 50%
``unavailable`` gap markers, then measures gap-structure sizes and the cost of restarting
an ``EventRecorder`` on the file and of ``recorder.replay``. Timings are a noisy pilot
from one run; rerun: ``python -m lab.recorder_growth``.
"""
from __future__ import annotations
import argparse, json, tempfile, time
from pathlib import Path
from lab import recorder, trace

RUN = "obs002-growth"
COUNTS = (1000, 10000, 100000)
GAP_FRACTIONS = (0.0, 0.1, 0.5)
_TIMING_NOTE = "noisy pilot on one machine in one run, not a benchmark; rerun: python -m lab.recorder_growth"


def _is_gap(index, fraction):
    if fraction <= 0.0:
        return False
    period = max(1, round(1.0 / fraction))
    return (index + 1) % period == 0


def write_trace(path, records, gap_fraction):
    """Write a deterministic v1 trace with ``records`` lines and that gap-marker share."""
    if records < 1 or not 0.0 <= gap_fraction <= 1.0:
        raise ValueError("records must be positive and gap_fraction in [0, 1]")
    markers = 0
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        writer = trace.TraceWriter(handle, run=RUN, world="synthetic", resident="r0", clock=None)
        for index in range(records):
            if _is_gap(index, gap_fraction):
                writer.gap(index, "overflow", missing=1)
                markers += 1
            else:
                writer.event("observed", index, {"observation": [0, 1, 2]})
    return markers


def measure_file(path, gap_fraction):
    """Measure resumed gap structures, replay structures and wall time on one trace."""
    size = Path(path).stat().st_size
    started = time.perf_counter_ns()
    resumed = recorder.EventRecorder(path, run=RUN, world="synthetic", resident="r0", clock=None)
    resume_us = (time.perf_counter_ns() - started) / 1000.0
    missing_ranges = len(resumed._missing)
    eid_entries = len(resumed._eid_to_ref)
    recovered_loss = resumed.report()["recovered_loss"]
    if not resumed.close(30.0):
        raise RuntimeError("resumed recorder did not close")
    started = time.perf_counter_ns()
    replayed = recorder.replay(path)
    replay_us = (time.perf_counter_ns() - started) / 1000.0
    markers = replayed["loss_markers"]
    return {
        "records": len(replayed["records"]), "gap_fraction": gap_fraction,
        "gap_markers": len(markers), "missing_total": sum(r["data"]["missing"] for r in markers),
        "missing_ranges": missing_ranges, "replay_gaps": len(replayed["gaps"]),
        "loss_markers": len(markers), "eid_entries": eid_entries, "bytes": size,
        "resume_us": resume_us, "replay_us": replay_us, "recovered_loss": recovered_loss,
    }


def measure(counts=COUNTS, gap_fractions=GAP_FRACTIONS):
    """Return one measured row per (record count, gap-marker share)."""
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for count in counts:
            for fraction in gap_fractions:
                path = Path(tmp) / f"trace-{count}-{fraction}.jsonl"
                expected = write_trace(path, count, fraction)
                row = measure_file(path, fraction)
                if row["gap_markers"] != expected:
                    raise RuntimeError("written gap marker count does not match replay")
                rows.append(row)
    return {"run": RUN, "command": "python -m lab.recorder_growth", "timing_note": _TIMING_NOTE,
            "counts": list(counts), "gap_fractions": list(gap_fractions), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(measure(), sort_keys=True))


if __name__ == "__main__":
    main()
