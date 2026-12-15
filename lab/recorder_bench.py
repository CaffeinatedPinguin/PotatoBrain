"""OBS-002 pilot benchmark: bounded EventRecorder storage, replay, snapshots and cost.

Standard library only. Timings are a noisy pilot; rerun: python -m lab.recorder_bench --pilot
(in Docker: python:3.13.18-slim). Extrapolated day/month/year values are estimates.
"""
from __future__ import annotations
import argparse, gzip, json, subprocess, sys, tempfile, time
from pathlib import Path
from lab import recorder, trace

FIXTURE_DIR = Path(__file__).resolve().parent / "tests" / "fixtures" / "trace"
CONFIGS = ((20, 10, 10), (20, 20, 10), (60, 10, 5), (120, 20, 2))
SNAPSHOT_DATA = {"health": 1, "age": 120, "inventory": [0, 1, 2, 3, 4, 5, 6, 7],
                 "plans": [[0, 1, 2, 3], [2, 1, 0]], "skills": {"flip0": 0.75, "flip1": 0.5},
                 "findings": ["rule0", "rule1", "rule2"]}
_TIMING_NOTE = "noisy pilot on a loaded machine; one command to rerun: python -m lab.recorder_bench --pilot"
class _Throttled:
    """Slow sink used only for the small-capacity overloaded row."""
    def __init__(self, stream, delay): self.stream, self.delay = stream, delay
    def write(self, data):
        time.sleep(self.delay); return self.stream.write(data)
    def flush(self): return self.stream.flush()
def _peak_rss_kib():
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (ImportError, ValueError):
        return 0
def _templates():
    return [r for r in trace.load_jsonl(FIXTURE_DIR / "i0_demo.jsonl") if r["kind"] == "event"]
def fixture_metrics():
    """Bytes/event and replay on the committed I0 and E3a v1 fixtures."""
    result = {}
    for name in ("i0_demo.jsonl", "e3a_demo.jsonl"):
        path = FIXTURE_DIR / name
        raw = path.read_bytes()
        started = time.perf_counter_ns()
        replayed = recorder.replay(path)
        elapsed_us = (time.perf_counter_ns() - started) / 1000.0
        count = len(replayed["records"])
        result[name] = {"bytes": len(raw), "records": count, "bytes_per_event": len(raw) / count,
                        "gzip_bytes_per_event": len(gzip.compress(raw)) / count,
                        "replay_us": elapsed_us, "replay_us_per_event": elapsed_us / count,
                        "gaps": len(replayed["gaps"]), "complete": replayed["complete"]}
    return result
def run_synthetic(mode, residents, hz, seconds, tmpdir):
    """Record a deterministic synthetic stream in append, chunk, snapshot or overloaded mode."""
    events = residents * hz * seconds
    overloaded = mode == "overloaded"
    capacity = 8 if overloaded else max(1024, events)
    path = Path(tmpdir) / f"{mode}-{residents}-{hz}.jsonl"
    raw_handle = open(path, "w", encoding="utf-8", newline="\n") if overloaded else None
    target = _Throttled(raw_handle, 0.001) if overloaded else path
    rec = recorder.EventRecorder(
        target, run="obs002-pilot", world="synthetic", resident="r0", capacity=capacity,
        chunk_size=32 if mode == "chunk" else 1, flush_each=True, clock=time.monotonic,
        model="obs002-synthetic-v1")
    templates = _templates()
    started_cpu, started_wall, max_submit_ns = time.process_time_ns(), time.perf_counter_ns(), 0
    if mode == "snapshots":
        calls = [(second * hz, SNAPSHOT_DATA, r) for second in range(seconds)
                 for r in range(residents)]
        for tick, data, r in calls:
            call = time.perf_counter_ns()
            rec.snapshot(tick, data, resident=f"r{r}")
            max_submit_ns = max(max_submit_ns, time.perf_counter_ns() - call)
    else:
        for tick in range(seconds * hz):
            for r in range(residents):
                template = templates[(tick + r) % len(templates)]
                call = time.perf_counter_ns()
                rec.submit(tick, template["type"], template["data"], resident=f"r{r}",
                           view=template["view"])
                max_submit_ns = max(max_submit_ns, time.perf_counter_ns() - call)
    flushed, closed = rec.flush(timeout=60.0), rec.close(timeout=60.0)
    if raw_handle is not None: raw_handle.close()
    cpu_ns, wall_ns = time.process_time_ns() - started_cpu, time.perf_counter_ns() - started_wall
    report, raw = rec.report(), path.read_bytes()
    started = time.perf_counter_ns()
    replayed = recorder.replay(path)
    replay_us = (time.perf_counter_ns() - started) / 1000.0
    records, events_per_hour = len(replayed["records"]), residents * hz * 3600
    compressed, cpu_us = len(gzip.compress(raw)), cpu_ns / 1000.0
    return {
        "mode": mode, "residents": residents, "hz": hz, "seconds": seconds,
        "source_events": events, "calls": report["calls"], "records": records,
        "written": report["written"], "accepted": report["accepted"],
        "capacity": capacity, "peak_queue": report["peak_queue"],
        "dropped_overflow": report["dropped_overflow"], "gap_markers": report["gap_markers"],
        "missing_total": report["missing_total"], "bytes": len(raw),
        "bytes_per_source_event": len(raw) / events, "bytes_per_record": len(raw) / max(1, records),
        "bytes_per_sim_hour": len(raw) / events * events_per_hour,
        "gzip_bytes": compressed, "gzip_bytes_per_source_event": compressed / events,
        "cpu_us_per_record": cpu_us / max(1, records), "cpu_us_per_source_event": cpu_us / events,
        "wall_ms": wall_ns / 1e6, "max_submit_us": max_submit_ns / 1000.0,
        "writes": report["writes"], "flushes": report["flushes"],
        "write_us": report["write_ns"] / 1000.0 / max(1, report["writes"]),
        "flush_us": report["flush_ns"] / 1000.0 / max(1, report["flushes"]),
        "replay_us": replay_us, "replay_us_per_record": replay_us / max(1, records),
        "replay_us_per_source_event": replay_us / events, "replay_gaps": len(replayed["gaps"]),
        "complete": report["complete"] and flushed and closed and replayed["complete"],
        "preserves_history": mode != "snapshots", "peak_rss_kib": _peak_rss_kib()}

def run_off_on(residents=20, hz=10, seconds=5):
    """Deterministic synthetic simulation off vs on; checks parity and measures CPU."""
    events, mask64, mask63 = residents * hz * seconds, (1 << 64) - 1, (1 << 63) - 1
    def simulate(record):
        state, checksum, rec, path = 123456789, 0, None, None
        tmp = tempfile.TemporaryDirectory() if record else None
        if record:
            path = Path(tmp.name) / "off-on.jsonl"
            rec = recorder.EventRecorder(
                path, run="obs002-off-on", world="synthetic", resident="r0",
                capacity=max(1024, events), clock=None, model="obs002-synthetic-v1")
        started = time.process_time_ns()
        for tick in range(seconds * hz):
            for r in range(residents):
                state = (state * 6364136223846793005 + 1442695040888963407) & mask64
                op = (state >> 33) & 7
                checksum = (checksum * 31 + op + ((state >> 40) & 1)) & mask63
                if rec is not None:
                    rec.submit(tick, "observed", {
                        "item": [(state >> i) & 1 for i in range(8)], "op": op,
                        "result": [(state >> (i + 1)) & 1 for i in range(8)]}, resident=f"r{r}")
        if rec is not None:
            rec.flush(timeout=30.0); rec.close(timeout=30.0)
        cpu_ns = time.process_time_ns() - started
        info = None if rec is None else (rec.report(), recorder.replay(path))
        if tmp is not None: tmp.cleanup()
        return checksum, cpu_ns, info
    off_checksum, off_ns, _ = simulate(False)
    on_checksum, on_ns, (report, replayed) = simulate(True)
    off_us, on_us = off_ns / 1000.0 / events, on_ns / 1000.0 / events
    return {"events": events, "parity": off_checksum == on_checksum,
            "off_us_per_event": off_us, "on_us_per_event": on_us,
            "overhead_ratio": on_us / off_us if off_us else None,
            "complete": report["complete"] and replayed["complete"],
            "written": report["written"]}

def _isolated(mode, residents, hz, seconds):
    proc = subprocess.run([sys.executable, "-m", "lab.recorder_bench", "--one", mode,
                           str(residents), str(hz), str(seconds)],
                          capture_output=True, text=True, timeout=120)
    if proc.returncode != 0: raise RuntimeError(proc.stderr)
    return json.loads(proc.stdout)

def pilot():
    synthetic = [_isolated(mode, residents, hz, seconds)
                 for mode in ("append", "chunk", "snapshots")
                 for residents, hz, seconds in CONFIGS]
    synthetic.append(_isolated("overloaded", 20, 10, 1))
    base = next(row for row in synthetic
                if row["mode"] == "append" and row["residents"] == 20 and row["hz"] == 20)
    per_hour = base["bytes_per_source_event"] * 20 * 20 * 3600
    estimates = {"base": "20 residents at 20 Hz, append-only, measured bytes/event",
                 "events_per_sim_hour": 20 * 20 * 3600,
                 "bytes_per_sim_hour_estimate": per_hour,
                 "bytes_per_sim_day_estimate": per_hour * 24,
                 "bytes_per_sim_month_estimate": per_hour * 24 * 30,
                 "bytes_per_sim_year_estimate": per_hour * 24 * 365,
                 "assumptions": "constant event mix/size, continuous rate, no compression"}
    return {"run": "obs002-pilot", "command": "python -m lab.recorder_bench --pilot",
            "timing_note": _TIMING_NOTE, "fixtures": fixture_metrics(),
            "synthetic": synthetic, "off_on": run_off_on(),
            "estimates": estimates, "peak_rss_kib": _peak_rss_kib()}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="run the fixed pilot matrix")
    parser.add_argument("--one", nargs=4, metavar=("MODE", "RESIDENTS", "HZ", "SECONDS"))
    args = parser.parse_args()
    if args.one:
        mode, residents, hz, seconds = args.one
        with tempfile.TemporaryDirectory() as tmpdir:
            row = run_synthetic(mode, int(residents), int(hz), int(seconds), tmpdir)
        print(json.dumps(row, sort_keys=True))
    else:
        print(json.dumps(pilot(), sort_keys=True))

if __name__ == "__main__":
    main()
