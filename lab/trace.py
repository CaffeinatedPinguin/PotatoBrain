"""Versioned read-only observation trace envelope (OBS-001, schema v1), JSON Lines, stdlib only.

``kind`` separates durable ``event`` records from live ``snapshot`` records; event ``type`` is one
epistemic category; ``view`` separates resident data from evaluator-only truth. Unknown fields are
ignored by readers. Named future fields (not implemented): sensors, physiology, learning.
"""
from __future__ import annotations
import json, time
SCHEMA_VERSION, KINDS = 1, ("event", "snapshot")
EVENT_TYPES = ("observed", "prediction", "hypothesis", "action", "outcome", "unavailable", "episode")
VIEWS = ("resident", "evaluator")
REQUIRED = ("v", "kind", "run", "world", "resident", "tick", "seq", "type", "view", "data")


def _int(v): return isinstance(v, int) and not isinstance(v, bool)
def _ints(v): return isinstance(v, list) and all(_int(x) for x in v)
def _natural(v): return _int(v) and v >= 0


def _cell(v): return isinstance(v, list) and len(v) == 2 and all(_natural(x) for x in v)
def _rules(data):
    rules = data.get("rules")
    if not isinstance(rules, list) or len(rules) != 8: return False
    targets = set()
    for r in rules:
        if not isinstance(r, dict): return False
        c, t, v = r.get("condition"), r.get("target"), r.get("value")
        if not (_natural(c) and _natural(t) and _int(v) and c < 8 and t < 8 and c != t
                and v in (0, 1) and t not in targets): return False
        targets.add(t)
    return True
def _episode(data):
    keys = ("index", "size", "walls", "start", "heading", "query_pos", "query_heading",
            "tour", "target", "optimal", "budget", "seed")
    if not all(k in data for k in keys): return False
    size = data["size"]
    if not (_natural(size) and size >= 5 and size % 2 == 1): return False
    if not (isinstance(data["walls"], list) and all(_cell(c) for c in data["walls"])): return False
    if not all(_cell(data[k]) for k in ("start", "query_pos", "target")): return False
    if not all(_natural(data[k]) for k in ("index", "optimal", "budget", "seed")): return False
    if not all(_int(data[k]) and 0 <= data[k] < 4 for k in ("heading", "query_heading")): return False
    return _ints(data["tour"]) and all(x in (0, 1, 2) for x in data["tour"]) and data["index"] >= 0
def _check_snapshot(view, data):
    if view == "resident": return
    if _rules(data) or _episode(data): return
    raise ValueError("invalid evaluator snapshot payload")


def _check_payload(type_, data):
    skill = all(k in data for k in ("item", "op", "result")) and _ints(data["item"]) \
        and _natural(data["op"]) and _ints(data["result"])
    if type_ == "observed":
        ok = skill or ("observation" in data and _ints(data["observation"]))
    elif type_ == "prediction":
        ok = all(k in data for k in ("item", "op", "prediction")) and _ints(data["item"]) \
            and _natural(data["op"]) and _ints(data["prediction"])
    elif type_ == "hypothesis":
        ok = _ints(data.get("plan"))
    elif type_ == "action":
        ok = _int(data.get("action")) and ("proposed" not in data or _int(data["proposed"])) \
            and ("forced" not in data or isinstance(data["forced"], bool))
    elif type_ == "outcome":
        ok = skill or ("reward" in data and "done" in data and _int(data["reward"])
                       and isinstance(data["done"], bool))
    elif type_ == "episode":
        ok = _episode(data)
    else:
        ok = isinstance(data.get("what"), str) or isinstance(data.get("reason"), str)
    if not ok: raise ValueError(f"invalid payload for {type_!r} event")


def check_record(record) -> dict:
    """Validate envelope and payload schema; unknown fields are ignored and preserved."""
    if not isinstance(record, dict): raise ValueError("trace record must be a JSON object")
    for key in REQUIRED:
        if key not in record: raise ValueError(f"trace record is missing {key!r}")
    if record["v"] != SCHEMA_VERSION: raise ValueError(f"unsupported schema version {record['v']!r}")
    if record["kind"] not in KINDS: raise ValueError(f"unknown record kind {record['kind']!r}")
    if record["kind"] == "snapshot" and record["type"] != "snapshot":
        raise ValueError("a snapshot record has type 'snapshot'")
    if record["kind"] == "event" and record["type"] not in EVENT_TYPES:
        raise ValueError(f"unknown event type {record['type']!r}")
    if record["view"] not in VIEWS: raise ValueError(f"unknown view {record['view']!r}")
    if any(not isinstance(record[k], str) or not record[k] for k in ("run", "world", "resident")):
        raise ValueError("run, world and resident must be non-empty strings")
    if not _natural(record["tick"]) or not _natural(record["seq"]):
        raise ValueError("tick and seq must be non-negative integers")
    if not isinstance(record["data"], dict): raise ValueError("data must be an object")
    if record["kind"] == "event":
        if record["type"] == "episode" and record["view"] != "evaluator":
            raise ValueError("episode truth must use view 'evaluator'")
        _check_payload(record["type"], record["data"])
    else:
        _check_snapshot(record["view"], record["data"])
    if "wall_ms" in record and (isinstance(record["wall_ms"], bool)
            or not isinstance(record["wall_ms"], (int, float)) or record["wall_ms"] < 0):
        raise ValueError("wall_ms must be a non-negative number")
    if "ref" in record and not _natural(record["ref"]): raise ValueError("ref must be a sequence number")
    if "model" in record and (not isinstance(record["model"], str) or not record["model"]):
        raise ValueError("model must be a non-empty string")
    return record


class TraceWriter:
    """Append-only JSON Lines writer; ``seq`` is per run, ``tick`` is simulation time."""
    def __init__(self, stream, run, world, resident, *, clock=time.monotonic, model=None):
        if not run or not world or not resident: raise ValueError("run/world/resident must be non-empty")
        self.stream, self.run, self.world, self.resident = stream, run, world, resident
        self.clock, self.model, self.seq, self.last_tick = clock, model, 0, -1
        self._start = clock() if clock is not None else None
        self._written = set()
    def _write(self, kind, type_, tick, data, view, ref):
        record = {"v": SCHEMA_VERSION, "kind": kind, "run": self.run, "world": self.world,
                  "resident": self.resident, "tick": tick, "seq": self.seq, "type": type_,
                  "view": view, "data": {} if data is None else data}
        if self.clock is not None:
            record["wall_ms"] = round((self.clock() - self._start) * 1000.0, 3)
        if self.model is not None: record["model"] = self.model
        if ref is not None:
            if ref not in self._written: raise ValueError("ref must name an earlier record")
            record["ref"] = ref
        check_record(record)
        if tick < self.last_tick: raise ValueError("simulation tick must not move backwards")
        self.stream.write(json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n")
        self.last_tick, self.seq = tick, self.seq + 1
        self._written.add(record["seq"])
        return record["seq"]
    def event(self, type_, tick, data=None, *, view="resident", ref=None):
        if type_ not in EVENT_TYPES: raise ValueError(f"unknown event type {type_!r}")
        return self._write("event", type_, tick, data, view, ref)
    def snapshot(self, tick, data=None, *, view="resident", ref=None):
        return self._write("snapshot", "snapshot", tick, data, view, ref)
    def gap(self, tick, reason, *, missing=0, view="evaluator"):
        """Mark unavailable data; ``missing`` leaves that many sequence numbers open."""
        if not _natural(missing): raise ValueError("missing must be a non-negative integer")
        self.seq += missing
        return self.event("unavailable", tick, {"reason": reason, "missing": missing}, view=view)


def validate(records) -> list[tuple[int, int]]:
    """Check order, time and refs; return open missing sequence ranges ``(first, last)``."""
    last_seq, last_tick, last_wall, gaps, seen = -1, -1, None, [], set()
    for record in records:
        check_record(record)
        seq, tick = record["seq"], record["tick"]
        if seq <= last_seq: raise ValueError(f"sequence out of order: {seq} after {last_seq}")
        if seq > last_seq + 1: gaps.append((last_seq + 1, seq - 1))
        if tick < last_tick: raise ValueError(f"tick out of order: {tick} after {last_tick}")
        if "wall_ms" in record:
            if last_wall is not None and record["wall_ms"] < last_wall:
                raise ValueError("wall time out of order")
            last_wall = record["wall_ms"]
        if "ref" in record and record["ref"] not in seen:
            raise ValueError(f"ref {record['ref']} does not name an earlier record")
        last_seq, last_tick = seq, tick
        seen.add(seq)
    return gaps


def read_jsonl(lines) -> list[dict]:
    """Parse JSON Lines, validate records/order/refs; unknown fields are ignored."""
    records = []
    for number, line in enumerate(lines, 1):
        if isinstance(line, bytes): line = line.decode("utf-8")
        if not line.strip(): continue
        try: records.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON on line {number}") from error
    validate(records)
    return records


def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return read_jsonl(handle)


def latest_snapshot(records, *, run=None, world=None, resident=None):
    """Latest live snapshot for the identity; snapshots are not durable history."""
    for record in reversed(records):
        if record.get("kind") == "snapshot" and all(
                expected is None or record.get(key) == expected
                for key, expected in (("run", run), ("world", world), ("resident", resident))):
            return record
    return None
