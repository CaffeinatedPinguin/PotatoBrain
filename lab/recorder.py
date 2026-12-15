"""Bounded non-blocking v1 Event Recorder pilot (OBS-002, standard library only).

Consumes the read-only contract in ``lab.trace``: append/chunk JSON Lines, live snapshots, bounded
producer queue, explicit gap markers, restart recovery and strict replay. No contract change needed.
"""
from __future__ import annotations
import json, os, threading, time
from collections import deque
from pathlib import Path
from . import trace

class _Ref:
    """Opaque reference returned by ``submit``/``snapshot``; resolves to written ``seq``."""
    __slots__ = ("seq",)
    def __init__(self, seq=None): self.seq = seq
class _Target:
    """Writes JSON Lines in chunks of ``chunk_size`` records; tracks bytes and I/O latency."""
    def __init__(self, stream, chunk_size=1, flush_each=True):
        self.stream, self.chunk_size, self.flush_each = stream, max(1, int(chunk_size)), flush_each
        self.parts, self.bytes, self.writes, self.flushes, self.write_ns, self.flush_ns = [], 0, 0, 0, 0, 0
    def write_line(self, line):
        self.parts.append(line)
        if len(self.parts) >= self.chunk_size: self._emit()
    def _emit(self):
        if not self.parts: return
        data, self.parts = "".join(self.parts), []
        started = time.perf_counter_ns(); written = self.stream.write(data)
        self.write_ns += time.perf_counter_ns() - started; self.writes += 1
        if written is not None and written != len(data): raise OSError("short write")
        self.bytes += len(data.encode("utf-8"))
        if self.flush_each: self._flush()
    def _flush(self):
        started = time.perf_counter_ns(); self.stream.flush()
        self.flush_ns += time.perf_counter_ns() - started; self.flushes += 1
    def flush(self):
        self._emit(); self._flush()
class EventRecorder:
    """Non-blocking producer API: append events/snapshots to a bounded queue drained by one thread.

    Writer assigns ``seq``, checks tick order/refs, validates with ``lab.trace.check_record`` and
    marks loss with ``unavailable`` gap markers. ``ref`` is an earlier returned token or record
    ``seq``. ``eid`` is persisted in the v1-ignored field of that name; bounded window eviction
    increments ``eid_evicted`` and makes ``complete`` false.
    """
    def __init__(self, target, *, run, world, resident="r0", capacity=1024, chunk_size=1,
                 flush_each=True, dedupe_window=4096, clock=time.monotonic, model=None):
        if capacity < 1 or dedupe_window < 1 or not run or not world or not resident:
            raise ValueError("capacity/dedupe_window must be positive and identities non-empty")
        self.run, self.world, self.resident, self.clock, self.model = run, world, resident, clock, model
        self.capacity, self._dedupe_window = int(capacity), int(dedupe_window)
        self._lock, self._io_lock = threading.Condition(), threading.Lock()
        self._queue, self._closed, self._dead, self._writing = deque(), False, False, False
        self._pending_drops, self._seq, self._last_tick, self._peak_queue = 0, 0, -1, 0
        self._last_wall, self._eid_to_ref, self._missing = None, {}, []
        self._stats = {key: 0 for key in (
            "calls", "accepted", "written", "dropped_overflow", "dropped_dead", "duplicates",
            "rejected_out_of_order", "rejected_invalid", "rejected_missing_ref", "gap_markers",
            "missing_total", "errors", "recovered_partial", "recovered_loss", "eid_evicted")}
        recovered, truncated, offset, last_wall, add_newline = [], False, 0, None, False
        if isinstance(target, (str, os.PathLike)):
            self._path, self._own = Path(target), True
            if self._path.exists() and self._path.stat().st_size:
                recovered, truncated, offset, last_wall, add_newline = self._scan_file(self._path)
            if recovered and not self._same_identity(recovered):
                raise ValueError("recovered trace identity does not match run/world/resident")
            if truncated:
                with open(self._path, "r+b") as handle: handle.truncate(offset)
            elif add_newline:
                with open(self._path, "ab") as handle: handle.write(b"\n")
            self._stream = open(self._path, "a", encoding="utf-8", newline="\n")
        else:
            self._path, self._own, self._stream = None, False, target
        self._start = None if clock is None else clock() - (last_wall or 0.0) / 1000.0
        if recovered:
            self._seq, self._last_tick = recovered[-1]["seq"] + 1, recovered[-1]["tick"]
            self._missing = trace.validate(recovered)
            markers = [r for r in recovered if r["kind"] == "event" and r["type"] == "unavailable"
                       and isinstance(r["data"].get("missing"), int) and r["data"]["missing"] > 0]
            if self._missing or markers:
                with self._lock: self._stats["recovered_loss"] = 1
            for record in recovered:
                if "eid" in record: self._remember_eid(record["eid"], _Ref(record["seq"]))
        self._target = _Target(self._stream, chunk_size, flush_each)
        if truncated:
            with self._lock: self._stats["recovered_partial"] = 1
            self._emit_gap("partial_tail", 1)
        self._thread = threading.Thread(target=self._loop, name="obs002-recorder", daemon=True)
        self._thread.start()
    def _same_identity(self, records):
        return (all(r["run"] == self.run and r["world"] == self.world for r in records)
                and self.resident in {r["resident"] for r in records})
    def _remember_eid(self, eid, ref):
        self._eid_to_ref[eid] = ref
        if len(self._eid_to_ref) > self._dedupe_window:
            self._eid_to_ref.pop(next(iter(self._eid_to_ref)))
            with self._lock: self._stats["eid_evicted"] += 1
    def _scan_file(self, path):
        data, records, offset, truncated = path.read_bytes(), [], 0, False
        for line in data.splitlines(keepends=True):
            text = line.decode("utf-8", errors="replace")
            if not text.strip(): offset += len(line); continue
            try:
                record = json.loads(text); trace.check_record(record)
            except (ValueError, TypeError): truncated = True; break
            records.append(record); offset += len(line)
        trace.validate(records)
        add_newline = bool(data and not data.endswith(b"\n") and not truncated)
        last_wall = next((r["wall_ms"] for r in reversed(records) if "wall_ms" in r), None)
        return records, truncated, offset, last_wall, add_newline
    def _wall(self, record):
        if self.clock is not None:
            value = round((self.clock() - self._start) * 1000.0, 3)
            if self._last_wall is not None: value = max(value, self._last_wall)
            record["wall_ms"] = value
    def _write_line(self, record):
        trace.check_record(record)
        line = json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n"
        with self._io_lock: self._target.write_line(line)
    def _is_written_seq(self, seq):
        if not isinstance(seq, int) or isinstance(seq, bool) or seq < 0 or seq >= self._seq:
            return False
        return not any(first <= seq <= last for first, last in self._missing)
    def _emit_record(self, item, ref_seq):
        tick = item["tick"]
        if not isinstance(tick, int) or isinstance(tick, bool) or tick < 0 or tick < self._last_tick:
            raise ValueError("tick out of order or invalid")
        record = {"v": trace.SCHEMA_VERSION, "kind": item["kind"], "run": self.run, "tick": tick,
                  "world": item["world"] or self.world, "resident": item["resident"] or self.resident,
                  "seq": self._seq, "type": item["type"], "view": item["view"],
                  "data": {} if item["data"] is None else item["data"]}
        if item["eid"] is not None: record["eid"] = item["eid"]
        self._wall(record)
        model = item["model"] if item["model"] is not None else self.model
        if model is not None: record["model"] = model
        if ref_seq is not None: record["ref"] = ref_seq
        self._write_line(record)
        self._last_tick, self._seq = tick, self._seq + 1
        if item["handle"] is not None: item["handle"].seq = record["seq"]
        if "wall_ms" in record: self._last_wall = record["wall_ms"]
        return record["seq"]
    def _emit_gap(self, reason, missing):
        if missing <= 0: return
        first = self._seq; self._seq += missing
        self._missing.append((first, first + missing - 1))
        tick = max(self._last_tick, 0)
        record = {"v": trace.SCHEMA_VERSION, "kind": "event", "run": self.run, "world": self.world,
                  "resident": self.resident, "tick": tick, "seq": self._seq, "type": "unavailable",
                  "view": "evaluator", "data": {"reason": reason, "missing": missing}}
        self._wall(record)
        if self.model is not None: record["model"] = self.model
        self._write_line(record)
        self._seq, self._last_tick = self._seq + 1, max(self._last_tick, tick)
        if "wall_ms" in record: self._last_wall = record["wall_ms"]
        with self._lock:
            self._stats["gap_markers"] += 1; self._stats["missing_total"] += missing
    def _enqueue(self, kind, type_, tick, data, view, resident, ref, model, world, eid):
        item = {"kind": kind, "type": type_, "tick": tick, "data": data, "view": view,
                "resident": resident, "ref": ref, "model": model, "world": world, "eid": eid}
        with self._lock:
            self._stats["calls"] += 1
            if self._closed or self._dead:
                self._stats["dropped_dead"] += 1; return None
            if eid is not None and eid in self._eid_to_ref:
                self._stats["duplicates"] += 1; return self._eid_to_ref[eid]
            if len(self._queue) >= self.capacity:
                self._stats["dropped_overflow"] += 1; self._pending_drops += 1
                self._lock.notify(); return None
            handle = _Ref(); item["handle"] = handle
            self._queue.append(item); self._stats["accepted"] += 1
            self._peak_queue = max(self._peak_queue, len(self._queue))
            if eid is not None: self._remember_eid(eid, handle)
            self._lock.notify(); return handle
    def submit(self, tick, type_, data=None, *, resident=None, view="resident", ref=None,
               model=None, world=None, eid=None):
        """Queue one durable event without blocking; returns a ref token or ``None`` if dropped."""
        return self._enqueue("event", type_, tick, data, view, resident, ref, model, world, eid)
    def snapshot(self, tick, data=None, *, resident=None, view="resident", ref=None,
                 model=None, world=None, eid=None):
        """Queue one replaceable live snapshot without blocking; returns a ref token or ``None``."""
        return self._enqueue("snapshot", "snapshot", tick, data, view, resident, ref, model, world, eid)
    def _reject(self, reason):
        key = {"out_of_order": "rejected_out_of_order", "missing_ref": "rejected_missing_ref",
               "invalid_event": "rejected_invalid"}[reason]
        with self._lock: self._stats[key] += 1
        self._emit_gap(reason, 1)
    def _process(self, item):
        tick = item["tick"]
        if not isinstance(tick, int) or isinstance(tick, bool) or tick < 0:
            self._reject("invalid_event"); return
        if tick < self._last_tick: self._reject("out_of_order"); return
        ref_seq = None
        if item["ref"] is not None:
            raw = item["ref"]
            ref_seq = raw.seq if isinstance(raw, _Ref) else (raw if type(raw) is int else None)
            if ref_seq is None or not self._is_written_seq(ref_seq):
                self._reject("missing_ref"); return
        try:
            seq = self._emit_record(item, ref_seq)
        except (ValueError, TypeError):
            self._reject("invalid_event"); return
        with self._lock: self._stats["written"] += 1
        return seq
    def _fail(self):
        with self._lock:
            if self._dead: return
            self._dead = True; self._stats["errors"] += 1
            self._stats["dropped_dead"] += len(self._queue); self._queue.clear()
            self._pending_drops, self._writing = 0, False
            self._lock.notify_all()
    def _loop(self):
        while True:
            item, drops = None, 0
            with self._lock:
                while (not self._dead and not self._queue and self._pending_drops == 0
                       and not self._closed):
                    self._lock.wait(0.05)
                if self._dead: break
                if self._pending_drops:
                    drops = min(self._pending_drops, max(1, self.capacity))
                    self._pending_drops -= drops
                if self._queue: item = self._queue.popleft()
                if not drops and item is None:
                    if self._closed: break
                    continue
                self._writing = True
            try:
                if drops: self._emit_gap("overflow", drops)
                if item is not None: self._process(item)
            except Exception: self._fail()
            with self._lock: self._writing = False; self._lock.notify_all()
        if not self._dead:
            try:
                with self._io_lock: self._target.flush()
            except Exception: self._fail()
        with self._lock:
            self._writing = False; self._lock.notify_all()
    def flush(self, timeout=5.0):
        """Wait up to ``timeout`` seconds for queue/gap markers and flush buffered chunks."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            while (self._queue or self._pending_drops or self._writing) and not self._dead:
                remaining = 0.05 if deadline is None else deadline - time.monotonic()
                if remaining <= 0: return False
                self._lock.wait(remaining)
        if self._dead: return False
        try:
            with self._io_lock: self._target.flush()
            return True
        except Exception:
            self._fail(); return False
    def close(self, timeout=5.0):
        """Stop accepting events, drain the queue and close an owned file; returns join status."""
        with self._lock:
            self._closed = True; self._lock.notify_all()
        self._thread.join(timeout)
        joined = not self._thread.is_alive()
        if joined and self._own and not getattr(self, "_stream_closed", False):
            self._stream_closed = True
            try:
                with self._io_lock: self._stream.close()
            except Exception: pass
        return joined
    def report(self):
        """Thread-safe statistics; ``complete`` is false after any loss, failure or eviction."""
        with self._lock:
            stats = dict(self._stats)
            stats.update(queue_len=len(self._queue), pending_gaps=self._pending_drops,
                         peak_queue=self._peak_queue, capacity=self.capacity,
                         dead=self._dead, closed=self._closed)
            stats["drained"] = not self._queue and self._pending_drops == 0 and not self._writing
            target = self._target
            stats.update(bytes=target.bytes, writes=target.writes, flushes=target.flushes,
                         write_ns=target.write_ns, flush_ns=target.flush_ns)
            loss = any(stats.get(k) for k in (
                "pending_gaps", "dropped_overflow", "dropped_dead", "rejected_out_of_order",
                "rejected_invalid", "rejected_missing_ref", "gap_markers", "errors",
                "recovered_partial", "recovered_loss", "eid_evicted"))
            stats["complete"] = not (self._dead or loss)
            return stats
def replay(source):
    """Strictly parse/validate v1 JSON Lines; return records, open gaps and completeness."""
    if isinstance(source, (str, os.PathLike)):
        with open(source, encoding="utf-8") as handle: lines = list(handle)
    else:
        lines = list(source)
    records = trace.read_jsonl(lines)
    gaps = trace.validate(records)
    loss_markers = [record for record in records if record["kind"] == "event"
                    and record["type"] == "unavailable"
                    and isinstance(record["data"].get("missing"), int)
                    and record["data"]["missing"] > 0]
    latest = trace.latest_snapshot(records)
    return {"records": records, "gaps": gaps, "loss_markers": loss_markers,
            "complete": not gaps and not loss_markers,
            "latest_snapshot_seq": None if latest is None else latest["seq"]}
