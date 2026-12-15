"""Tests for the OBS-002 bounded Event Recorder, replay, failure modes and pilot bench."""
from __future__ import annotations
import io, json, subprocess, sys, tempfile, threading, time, unittest
from pathlib import Path
from lab import recorder, recorder_bench, trace
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "trace"
REPO = Path(__file__).resolve().parents[2]

class BlockingStream:
    def __init__(self):
        self.release, self.started, self.parts = threading.Event(), threading.Event(), []
    def write(self, data):
        self.started.set(); self.release.wait(5.0); self.parts.append(data); return len(data)
    def flush(self): return None
class DeadStream:
    def write(self, data): raise OSError("disk full")
    def flush(self): raise OSError("disk full")
class SlowStream:
    def __init__(self, delay=0.001): self.delay, self.parts = delay, []
    def write(self, data):
        time.sleep(self.delay); self.parts.append(data); return len(data)
    def flush(self): return None
def observed(item=None):
    return {"item": [0, 1, 0, 0, 1, 1, 0, 0], "op": 0,
            "result": [0, 1, 0, 0, 1, 1, 1, 0]} if item is None else item
def record_fixture(path, chunk_size=1):
    records = trace.load_jsonl(path)
    first = records[0]
    buffer = io.StringIO()
    rec = recorder.EventRecorder(
        buffer, run=first["run"], world=first["world"], resident=first["resident"],
        capacity=64, chunk_size=chunk_size, clock=None, model=first.get("model"))  # noqa: E501
    seq_to_token = {}
    for record in records:
        ref = seq_to_token[record["ref"]] if "ref" in record else None
        kwargs = dict(resident=record["resident"], view=record["view"], ref=ref)
        if record["kind"] == "snapshot":
            token = rec.snapshot(record["tick"], record["data"], **kwargs)
        else:
            token = rec.submit(record["tick"], record["type"], record["data"], **kwargs)
        if token is None: raise AssertionError("fixture event dropped")
        seq_to_token[record["seq"]] = token
    rec.flush(5.0); rec.close(5.0)
    return buffer.getvalue(), rec.report()
class FailureTest(unittest.TestCase):
    def test_slow_recorder_overflow_is_nonblocking_and_marked(self):
        stream = BlockingStream()
        rec = recorder.EventRecorder(stream, run="slow", world="val:0", capacity=4, clock=None)
        self.assertIsNotNone(rec.submit(0, "observed", observed(), eid="first"))
        self.assertTrue(stream.started.wait(2.0))
        started, drops = time.perf_counter(), 0
        for index in range(20):
            if rec.submit(0, "observed", observed(
                    {"item": [index], "op": 0, "result": [index]})) is None: drops += 1
        self.assertLess(time.perf_counter() - started, 0.5)
        self.assertEqual(drops, 16)
        self.assertFalse(rec.report()["complete"])
        stream.release.set()
        self.assertTrue(rec.flush(5.0) and rec.close(5.0))
        report = rec.report()
        self.assertEqual((report["accepted"], report["written"], report["dropped_overflow"], report["gap_markers"], report["missing_total"]), (5, 5, 16, 4, 16))
        self.assertEqual((report["peak_queue"], report["capacity"]), (4, 4))
        self.assertFalse(report["complete"])
        replayed = recorder.replay(io.StringIO("".join(stream.parts)))
        self.assertFalse(replayed["complete"])
        self.assertEqual(sum(b - a + 1 for a, b in replayed["gaps"]), 16)
        markers = [r for r in replayed["records"] if r["type"] == "unavailable"]
        self.assertEqual([m["data"] for m in markers], [{"reason": "overflow", "missing": 4}] * 4)
    def test_dead_recorder_never_blocks_or_raises(self):
        rec = recorder.EventRecorder(DeadStream(), run="dead", world="val:0", capacity=4, clock=None)
        started = time.perf_counter()
        rec.submit(0, "observed", observed())
        deadline = time.monotonic() + 2.0
        while not rec.report()["dead"] and time.monotonic() < deadline: time.sleep(0.005)
        for index in range(10): self.assertIsNone(rec.submit(index, "observed", observed()))
        self.assertLess(time.perf_counter() - started, 0.5)
        self.assertTrue(rec.close(2.0))
        report = rec.report()
        self.assertEqual((report["dead"], report["complete"], report["written"]), (True, False, 0))
        self.assertGreaterEqual(report["errors"], 1)
    def test_restart_recovers_partial_tail_with_gap_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            first = recorder.EventRecorder(path, run="run", world="val:0", clock=None)
            self.assertIsNotNone(first.submit(0, "observed", observed()))
            self.assertIsNotNone(first.submit(1, "action", {"action": 0}))
            self.assertTrue(first.close(5.0))
            original = path.read_bytes()
            with open(path, "ab") as handle: handle.write(b'{"v":1,"kind":"event","run":"run"')
            restarted = recorder.EventRecorder(path, run="run", world="val:0", clock=None)
            self.assertIsNotNone(restarted.submit(2, "outcome", {"reward": 1, "done": False}))
            self.assertTrue(restarted.flush(5.0) and restarted.close(5.0))
            report = restarted.report()
            self.assertEqual((report["recovered_partial"], report["gap_markers"]), (1, 1))
            self.assertFalse(report["complete"])
            replayed = recorder.replay(path)
            self.assertFalse(replayed["complete"])
            self.assertEqual(replayed["gaps"], [(2, 2)])
            self.assertEqual(path.read_bytes()[:len(original)], original)
            records = replayed["records"]
            self.assertEqual([r["type"] for r in records],
                             ["observed", "action", "unavailable", "outcome"])
            self.assertEqual(records[2]["data"], {"reason": "partial_tail", "missing": 1})
            self.assertEqual(records[-1]["seq"], 4)
    def test_restart_of_lossy_trace_stays_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lossy.jsonl"
            stream = BlockingStream()
            rec = recorder.EventRecorder(stream, run="lossy", world="val:0", capacity=1, clock=None)
            rec.submit(0, "observed", observed())
            self.assertTrue(stream.started.wait(2.0))
            rec.submit(1, "observed", observed())
            rec.submit(2, "observed", observed())
            rec.submit(3, "observed", observed())
            stream.release.set()
            self.assertTrue(rec.flush(5.0) and rec.close(5.0))
            path.write_text("".join(stream.parts), encoding="utf-8")
            first = recorder.replay(path)
            self.assertFalse(first["complete"])
            self.assertIn("overflow", [r["data"].get("reason") for r in first["records"]])
            restarted = recorder.EventRecorder(path, run="lossy", world="val:0", clock=None)
            self.assertEqual(restarted.report()["recovered_loss"], 1)
            self.assertFalse(restarted.report()["complete"])
            restarted.submit(4, "observed", observed())
            self.assertTrue(restarted.flush(5.0) and restarted.close(5.0))
            report = restarted.report()
            self.assertEqual((report["recovered_loss"], report["complete"]), (1, False))
            self.assertFalse(recorder.replay(path)["complete"])
    def test_duplicate_out_of_order_invalid_and_missing_ref(self):
        buffer = io.StringIO()
        rec = recorder.EventRecorder(buffer, run="run", world="val:0", capacity=16, clock=None)
        first = rec.submit(0, "observed", observed(), eid="a")
        self.assertEqual(rec.submit(0, "observed", observed(), eid="a"), first)
        self.assertIsNotNone(rec.submit(1, "action", {"action": 0}, ref=first))
        rec.submit(0, "observed", observed())  # backwards tick -> rejected by writer
        rec.submit(2, "observed", {"observation": "bad"})
        rec.submit(2, "action", {"action": 0}, ref=999)
        self.assertTrue(rec.flush(5.0) and rec.close(5.0))
        report = rec.report()
        self.assertEqual((report["duplicates"], report["written"],
                          report["rejected_out_of_order"], report["rejected_invalid"],
                          report["rejected_missing_ref"], report["gap_markers"]), (1, 2, 1, 1, 1, 3))
        self.assertFalse(report["complete"])
        replayed = recorder.replay(io.StringIO(buffer.getvalue()))
        self.assertEqual((len(replayed["records"]), len(replayed["gaps"])), (5, 3))
        self.assertEqual(replayed["records"][1]["ref"], 0)
        reasons = [r["data"]["reason"] for r in replayed["records"]
                   if r["type"] == "unavailable"]
        self.assertEqual(reasons, ["out_of_order", "invalid_event", "missing_ref"])
    def test_refs_large_batches_eid_eviction_and_restart_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            rec = recorder.EventRecorder(path, run="run", world="val:0", capacity=8192, clock=None)
            first = rec.submit(0, "observed", observed(), eid="e0")
            for index in range(1, 4100):
                rec.submit(index, "observed", observed(), eid=f"e{index}")
            self.assertIsNotNone(rec.submit(4100, "observed", observed(), ref=first))
            self.assertIsNotNone(rec.submit(4101, "observed", observed(), ref=0))
            self.assertIsNotNone(rec.submit(4102, "observed", observed(), eid="e4099"))
            self.assertTrue(rec.flush(30.0) and rec.close(30.0))
            report = rec.report()
            self.assertGreater(report["eid_evicted"], 0)
            self.assertEqual((report["rejected_missing_ref"], report["duplicates"]), (0, 1))
            self.assertFalse(report["complete"])
            replayed = recorder.replay(path)
            self.assertEqual(replayed["gaps"], [])
            self.assertEqual([r["ref"] for r in replayed["records"][-2:]], [0, 0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "retry.jsonl"
            first = recorder.EventRecorder(path, run="retry", world="val:0", clock=None)
            self.assertIsNotNone(first.submit(0, "observed", observed(), eid="retry"))
            self.assertTrue(first.close(5.0))
            restarted = recorder.EventRecorder(path, run="retry", world="val:0", clock=None)
            duplicate = restarted.submit(0, "observed", observed(), eid="retry")
            self.assertEqual((duplicate is not None, duplicate.seq), (True, 0))
            self.assertEqual(restarted.report()["duplicates"], 1)
            restarted.submit(1, "observed", observed())
            self.assertTrue(restarted.flush(5.0) and restarted.close(5.0))
            replayed = recorder.replay(path)
            self.assertEqual((len(replayed["records"]), replayed["records"][0]["eid"]), (2, "retry"))
            self.assertTrue(replayed["complete"])
    def test_restart_refuses_mismatched_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            first = recorder.EventRecorder(path, run="run-a", world="val:0", clock=None)
            first.submit(0, "observed", observed())
            self.assertTrue(first.close(5.0))
            with open(path, "ab") as handle: handle.write(b'{"v":1,"kind":"event"')
            original = path.read_bytes()
            for kwargs in ({"run": "run-b", "world": "val:0"},
                           {"run": "run-a", "world": "other"},
                           {"run": "run-a", "world": "val:0", "resident": "other"}):
                with self.assertRaises(ValueError): recorder.EventRecorder(path, clock=None, **kwargs)
                self.assertEqual(path.read_bytes(), original)
    def test_non_serializable_payload_is_rejected_not_dead(self):
        buffer = io.StringIO()
        rec = recorder.EventRecorder(buffer, run="run", world="val:0", capacity=16, clock=None)
        rec.submit(0, "snapshot", {"bad": {1, 2}})
        rec.submit(1, "observed", observed())
        self.assertTrue(rec.flush(5.0) and rec.close(5.0))
        report = rec.report()
        self.assertEqual((report["dead"], report["errors"], report["rejected_invalid"],
                          report["written"]), (False, 0, 1, 1))
        self.assertFalse(report["complete"])
        replayed = recorder.replay(io.StringIO(buffer.getvalue()))
        self.assertEqual((replayed["gaps"], len(replayed["records"])), ([(0, 0)], 2))
    def test_overflow_fairness_processes_accepted_events(self):
        stream = SlowStream()
        rec = recorder.EventRecorder(stream, run="fair", world="val:0", capacity=2, clock=None)
        stop, started = threading.Event(), threading.Event()
        def producer():
            index = 0
            while not stop.is_set():
                rec.submit(index, "observed", observed()); index += 1
                started.set(); time.sleep(0.0005)
        thread = threading.Thread(target=producer); thread.start()
        self.assertTrue(started.wait(2.0))
        deadline, progress = time.monotonic() + 2.0, False
        while time.monotonic() < deadline:
            stats = rec.report()
            if stats["written"] >= 5 and stats["dropped_overflow"] > 0:
                progress = True; break
            time.sleep(0.005)
        stop.set(); thread.join(2.0)
        self.assertTrue(progress, rec.report())
        self.assertTrue(rec.flush(5.0) and rec.close(5.0))
        report = rec.report()
        self.assertGreater(report["dropped_overflow"], 0)
        self.assertEqual((report["written"], report["accepted"]),
                         (report["accepted"], report["written"]))
        self.assertEqual(report["missing_total"], report["dropped_overflow"])
        self.assertLessEqual(report["peak_queue"], 2)
        self.assertFalse(report["complete"])
        replayed = recorder.replay(io.StringIO("".join(stream.parts)))
        self.assertFalse(replayed["complete"])
        self.assertEqual(sum(b - a + 1 for a, b in replayed["gaps"]),
                         report["dropped_overflow"])
class ReplayTest(unittest.TestCase):
    def test_fixtures_rerecorded_and_replay_integrity(self):
        for name in ("i0_demo.jsonl", "e3a_demo.jsonl"):
            path = FIXTURES / name
            expected = path.read_text(encoding="utf-8")
            for chunk_size in (1, 3):
                text, report = record_fixture(path, chunk_size)
                self.assertEqual(text, expected)
                self.assertTrue(report["complete"])
            self.assertEqual(report["writes"], (len(expected.splitlines()) + 2) // 3)
            replayed = recorder.replay(path)
            self.assertEqual(replayed["records"], trace.load_jsonl(path))
            self.assertEqual((replayed["gaps"], replayed["loss_markers"]), ([], []))
            self.assertTrue(replayed["complete"])
        self.assertEqual(recorder.replay(FIXTURES / "i0_demo.jsonl")["latest_snapshot_seq"], 0)
        self.assertIsNone(recorder.replay(FIXTURES / "e3a_demo.jsonl")["latest_snapshot_seq"])
    def test_off_on_parity_and_small_pilot(self):
        result = recorder_bench.run_off_on(residents=4, hz=10, seconds=2)
        self.assertEqual((result["parity"], result["complete"], result["written"]),
                         (True, True, result["events"]))
        self.assertGreater(result["off_us_per_event"], 0.0)
        self.assertGreater(result["overhead_ratio"], 0.0)
        proc = subprocess.run([sys.executable, "-m", "lab.recorder_bench", "--pilot"],
                              cwd=REPO, capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["run"], "obs002-pilot")
        self.assertIn("python -m lab.recorder_bench --pilot", data["timing_note"])
        for fixture in data["fixtures"].values():
            self.assertEqual((fixture["complete"], fixture["gaps"]), (True, 0))
            self.assertGreater(fixture["bytes_per_event"], 0.0)
            self.assertGreater(fixture["replay_us"], 0.0)
        self.assertEqual(len(data["synthetic"]), 13)
        for row in data["synthetic"]:
            overloaded = row["mode"] == "overloaded"
            self.assertEqual((row["replay_gaps"] > 0, row["complete"]), (overloaded, not overloaded))
            self.assertEqual(row["preserves_history"], row["mode"] != "snapshots")
            self.assertLessEqual(row["peak_queue"], row["capacity"])
            self.assertGreaterEqual(row["peak_rss_kib"], 0)
            for key in ("bytes_per_source_event", "bytes_per_sim_hour", "cpu_us_per_record", "cpu_us_per_source_event",
                        "replay_us_per_record", "replay_us_per_source_event", "max_submit_us"):
                self.assertGreater(row[key], 0.0, key)
            self.assertGreaterEqual(row["writes"], 1)
            self.assertGreaterEqual(row["flushes"], 1)
            if overloaded:
                self.assertGreater(row["dropped_overflow"], 0)
                self.assertEqual(row["missing_total"], row["dropped_overflow"])
            else:
                self.assertEqual(row["replay_gaps"], 0)
        self.assertTrue(data["off_on"]["parity"] and data["off_on"]["complete"])
        estimates = data["estimates"]
        self.assertGreater(estimates["bytes_per_sim_hour_estimate"], 0.0)
        self.assertGreater(estimates["bytes_per_sim_year_estimate"],
                           estimates["bytes_per_sim_day_estimate"])
        self.assertGreaterEqual(data["peak_rss_kib"], 0)
        keys = ("mode", "residents", "hz", "seconds", "source_events", "calls", "records", "written", "capacity",
                "peak_queue", "dropped_overflow", "gap_markers", "missing_total", "bytes", "bytes_per_source_event",
                "bytes_per_sim_hour", "gzip_bytes_per_source_event", "cpu_us_per_record", "cpu_us_per_source_event",
                "wall_ms", "max_submit_us", "writes", "flushes", "write_us", "flush_us", "replay_us",
                "replay_us_per_record", "replay_us_per_source_event", "peak_rss_kib")
        summary = {"fixtures": data["fixtures"], "off_on": data["off_on"], "estimates": estimates,
                   "peak_rss_kib": data["peak_rss_kib"],
                   "synthetic": [{k: row[k] for k in keys} for row in data["synthetic"]]}
        print("obs002-pilot", json.dumps(summary, sort_keys=True, separators=(",", ":")))
if __name__ == "__main__":
    unittest.main()
