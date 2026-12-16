"""Deterministic read-only export of an OBS-001 trace for human/external-AI analysis.

Package: report.md (goal, method, results, limits), metrics.json, evidence.json (bounded
fragments around analyst alerts with event ids/refs, resident/evaluator separated and explicit
unavailable markers), manifest.json (versions, command, seed, input hashes) and questions.md.
Stdlib only; no LLM, API, network or autonomous experiment execution.
"""
from __future__ import annotations
import argparse, hashlib, json, re, time
from collections import Counter
from pathlib import Path
from . import obs_analyst, trace

EXPORT_VERSION = 1
DEFAULT_LIMITS = {"max_fragments": 8, "max_records_per_fragment": 160,
                  "max_evidence_bytes": 262144, "padding_ticks": 5,
                  "max_evaluator_records": 32, "max_alerts": 64,
                  "max_metric_entries": 256, "max_report_alerts": 20,
                  "max_results_bytes": 65536}
FILES = ("report.md", "metrics.json", "evidence.json", "manifest.json", "questions.md")
SELECTED_FILE = "selected_evidence.json"
MAX_SELECTED_BYTES = 65536
MAX_COMPLETE_ATTEMPT_BYTES = 131072
_CONTEXT_KEYS = ("context_before", "context_after", "context_changed",
                 "context_identity_changed", "memory_updated",
                 "knowledge_updated", "result_before",
                 "knowledge_result_before", "knowledge_result_after",
                 "source", "attempt_id")
DATA_KEYS = {
    "observed": ("item", "op", "result", "observation") + _CONTEXT_KEYS,
    "prediction": ("item", "op", "prediction", "context", "cause", "attempt_id"),
    "hypothesis": ("plan", "expected", "item", "goal", "path", "source",
                   "context", "attempt_id"),
    "action": ("action", "proposed", "forced", "item", "goal", "path",
               "source", "context", "cause", "attempt_id"),
    "outcome": ("item", "op", "result", "reward", "done") + _CONTEXT_KEYS,
    "episode": ("index", "size", "walls", "start", "heading", "query_pos",
                "query_heading", "tour", "target", "optimal", "budget", "seed"),
    "unavailable": ("what", "reason", "missing", "attempt_id"),
}
ENVELOPE = ("v", "kind", "run", "world", "resident", "tick", "seq", "type", "view", "ref", "model")
_PATH_RE = re.compile(r"(?<![\w])/(?:[^\s\"'<>]+)|[A-Za-z]:\\[^\s\"'<>]+")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def _sanitize(value):
    if isinstance(value, str):
        return _EMAIL_RE.sub("<email>", _PATH_RE.sub("<path>", value))
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, dict):
        return {_sanitize(key): _sanitize(item) for key, item in value.items()}
    return value


def _dumps(data):
    return json.dumps(_sanitize(data), indent=2, sort_keys=True) + "\n"


def _compact_dumps(data):
    return json.dumps(_sanitize(data), sort_keys=True, separators=(",", ":"))


def _limits(overrides=None):
    limits = dict(DEFAULT_LIMITS)
    if overrides:
        unknown = set(overrides) - set(limits)
        if unknown:
            raise ValueError(f"unknown export limit(s): {sorted(unknown)}")
        limits.update(overrides)
    if (limits["max_fragments"] < 0 or limits["max_records_per_fragment"] < 1
            or limits["max_evidence_bytes"] < 1 or limits["padding_ticks"] < 0
            or any(limits[key] < 1 for key in (
                "max_evaluator_records", "max_alerts", "max_metric_entries",
                "max_report_alerts", "max_results_bytes"))):
        raise ValueError("export limits are out of range")
    return limits


def _tick_range(value):
    if isinstance(value, str):
        parts = [part.strip() for part in value.replace("-", ":").split(":")]
        if len(parts) == 2 and all(part.isdigit() for part in parts):
            value = [int(parts[0]), int(parts[1])]
    if isinstance(value, dict):
        if set(value) == {"start", "end"}:
            value = [value["start"], value["end"]]
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(not isinstance(x, int) or isinstance(x, bool) or x < 0
                   for x in value) or value[0] > value[1]):
        raise ValueError("tick_range must be [start, end] non-negative integers")
    return [value[0], value[1]]


def _selection(selection):
    if selection is None:
        return None
    if not isinstance(selection, dict):
        raise ValueError("selection must be an object")
    unknown = set(selection) - {"event_id", "run", "resident", "tick_range",
                                "tick_start", "tick_end", "attempt_id"}
    if unknown:
        raise ValueError(f"unknown selection key(s): {sorted(unknown)}")
    clean = {key: str(value) for key, value in selection.items()
             if key in ("event_id", "run", "resident", "attempt_id")
             and value is not None and str(value) != ""}
    has_range = selection.get("tick_range") is not None and selection.get(
        "tick_range") != ""
    has_ends = any(selection.get(key) is not None for key in ("tick_start", "tick_end"))
    if has_range and has_ends:
        raise ValueError("give tick_range or tick_start/tick_end, not both")
    if has_range:
        clean["tick_range"] = _tick_range(selection["tick_range"])
    if has_ends:
        if selection.get("tick_start") is None or selection.get("tick_end") is None:
            raise ValueError("tick_start and tick_end must be given together")
        clean["tick_range"] = _tick_range([selection["tick_start"],
                                           selection["tick_end"]])
    if not clean:
        raise ValueError("selection needs event_id, run, resident and/or tick_range")
    if "attempt_id" in clean and any(key in clean for key in ("event_id", "tick_range")):
        raise ValueError("attempt_id selects one complete attempt; omit event_id/tick_range")
    return clean


def _record_attempt_id(record):
    data = record.get("data") or {}
    return data.get("attempt_id", record.get("attempt_id"))


_DERIVED_TYPES = ("knowledge_update", "context_change")


def _is_derived(record):
    return bool(record.get("derived", False)) or record.get("type") in _DERIVED_TYPES


def _event_id(record):
    if record.get("event_id") is not None:
        return record["event_id"]
    if record.get("run") is not None and record.get("seq") is not None:
        return f"{record['run']}:{record['seq']}"
    return None


def verify_attempt_continuity(records, attempt_id=None, bounds=None, *,
                              expected_count=None, expected_first_seq=None,
                              expected_last_seq=None, expected_first_tick=None,
                              expected_last_tick=None, check_derived=True,
                              derived_expected=False, **kwargs):
    """Check source completeness/bounds/order/duplicates and derived consistency."""
    if isinstance(bounds, int) and not isinstance(bounds, bool):
        if expected_count is None:
            expected_count = bounds
        bounds = None
    bounds = dict(bounds or {})

    def pick(explicit, names):
        if explicit is not None:
            return explicit
        for name in names:
            if name in bounds and bounds[name] is not None:
                return bounds[name]
            if name in kwargs and kwargs[name] is not None:
                return kwargs[name]
        return None

    expected_count = pick(expected_count, (
        "record_count", "source_record_count", "expected_count", "count",
        "expected_records", "expected_source_count", "source_count"))
    first_seq = pick(expected_first_seq, (
        "first_seq", "first_source_seq", "start_seq", "first_index",
        "source_first_index", "expected_first_index", "first_source_index"))
    last_seq = pick(expected_last_seq, (
        "last_seq", "last_source_seq", "end_seq", "last_index",
        "source_last_index", "expected_last_index", "last_source_index"))
    first_tick = pick(expected_first_tick, ("first_tick", "start_tick"))
    last_tick = pick(expected_last_tick, ("last_tick", "end_tick"))
    matched = [record for record in records
               if attempt_id is None or _record_attempt_id(record) == attempt_id]
    source = [record for record in matched if not _is_derived(record)]
    derived = [record for record in matched if _is_derived(record)]

    keys = [(record.get("run"), record["seq"]) for record in source]
    seq_counts = Counter(record["seq"] for record in source)
    id_counts = Counter(_event_id(record) for record in source
                        if _event_id(record) is not None)
    duplicate_seqs = sorted(seq for seq, count in seq_counts.items() if count > 1)
    duplicate_ids = sorted(event_id for event_id, count in id_counts.items()
                           if count > 1)
    duplicate_count = len(source) - len(set(keys))
    seq_values = [record["seq"] for record in source]
    tick_values = [record["tick"] for record in source]
    seq_set, tick_set = set(seq_values), set(tick_values)
    seq_order_ok = all(left["seq"] < right["seq"]
                       for left, right in zip(source, source[1:]))
    tick_non_decreasing = all(left["tick"] <= right["tick"]
                              for left, right in zip(source, source[1:]))

    def missing_values(values, low, high, fallback):
        if low is None and high is None and not fallback:
            return []
        observed = set(values)
        if low is None:
            low = min(observed) if observed else None
        if high is None:
            high = max(observed) if observed else None
        if low is None or high is None or high < low:
            return []
        return [value for value in range(low, high + 1) if value not in observed]

    missing_seq_values = missing_values(seq_values, first_seq, last_seq, True)
    missing_tick_values = missing_values(tick_values, first_tick, last_tick, True)
    missing_first_seq = first_seq is not None and first_seq not in seq_set
    missing_last_seq = last_seq is not None and last_seq not in seq_set
    missing_first_tick = first_tick is not None and first_tick not in tick_set
    missing_last_tick = last_tick is not None and last_tick not in tick_set
    missing_first = missing_first_seq or missing_first_tick
    missing_last = missing_last_seq or missing_last_tick
    seq_low = first_seq if first_seq is not None else (
        min(seq_set) if seq_set else None)
    seq_high = last_seq if last_seq is not None else (
        max(seq_set) if seq_set else None)
    tick_low = first_tick if first_tick is not None else (
        min(tick_set) if tick_set else None)
    tick_high = last_tick if last_tick is not None else (
        max(tick_set) if tick_set else None)
    missing_middle = (
        any(value not in (seq_low, seq_high) for value in missing_seq_values)
        or any(value not in (tick_low, tick_high) for value in missing_tick_values)
        or (expected_count is not None
            and len(set(keys)) < int(expected_count)
            and not missing_first and not missing_last))
    count_ok = (expected_count is None
                or (len(source) == int(expected_count)
                    and len(set(keys)) == int(expected_count)))

    derived_errors = []
    source_by_id = {}
    for record in source:
        event_id = _event_id(record)
        if event_id is not None:
            source_by_id[event_id] = record
    derived_id_counts = Counter(_event_id(record) for record in derived
                                if _event_id(record) is not None)
    derived_parent_counts = Counter(
        (record.get("parent_event_id"), record.get("type")) for record in derived)
    for event_id, count in sorted(derived_id_counts.items()):
        if count > 1:
            derived_errors.append(f"duplicate derived event_id {event_id}")
    for (parent_id, type_name), count in sorted(derived_parent_counts.items(),
                                                key=lambda item: str(item[0])):
        if count > 1:
            derived_errors.append(
                f"duplicate derived {type_name} for {parent_id}")
    derived_pairs = set()
    if check_derived:
        for record in derived:
            type_name = record.get("type")
            parent_id = record.get("parent_event_id")
            event_id = _event_id(record)
            if type_name not in _DERIVED_TYPES:
                derived_errors.append(f"unknown derived type {type_name!r}")
            if not parent_id or parent_id not in source_by_id:
                derived_errors.append(
                    f"orphan derived event {event_id!r} parent {parent_id!r}")
                continue
            derived_pairs.add((parent_id, type_name))
            parent = source_by_id[parent_id]
            if record.get("seq") != parent.get("seq") or record.get("tick") != parent.get("tick"):
                derived_errors.append(
                    f"derived {event_id!r} seq/tick differs from parent {parent_id!r}")
            for field in ("run", "world", "resident"):
                if field in record and field in parent and record[field] != parent[field]:
                    derived_errors.append(
                        f"derived {event_id!r} {field} differs from parent {parent_id!r}")
            if _record_attempt_id(record) != _record_attempt_id(parent):
                derived_errors.append(
                    f"derived {event_id!r} attempt_id differs from parent {parent_id!r}")
            parent_data = parent.get("data") or {}
            if type_name == "knowledge_update" and not parent_data.get("knowledge_updated"):
                derived_errors.append(
                    f"derived {event_id!r} lacks parent knowledge_updated flag")
            if type_name == "context_change" and not parent_data.get("context_identity_changed"):
                derived_errors.append(
                    f"derived {event_id!r} lacks parent context_identity_changed flag")
            if event_id is not None and event_id != f"{parent_id}:{type_name}":
                derived_errors.append(
                    f"derived {event_id!r} has wrong event_id for parent {parent_id!r}")
        if derived_expected:
            for parent_id, parent in sorted(source_by_id.items()):
                data = parent.get("data") or {}
                if data.get("knowledge_updated") and (parent_id, "knowledge_update") not in derived_pairs:
                    derived_errors.append(
                        f"missing derived knowledge_update for {parent_id}")
                if data.get("context_identity_changed") and (parent_id, "context_change") not in derived_pairs:
                    derived_errors.append(
                        f"missing derived context_change for {parent_id}")
    derived_ok = not derived_errors
    seq_missing = len(missing_seq_values)
    tick_missing = len(missing_tick_values)
    seq_continuous = bool(seq_set) and seq_missing == 0 and not missing_first_seq \
        and not missing_last_seq
    tick_continuous = bool(tick_set) and tick_missing == 0 and not missing_first_tick \
        and not missing_last_tick
    order_ok = seq_order_ok and tick_non_decreasing
    continuous = bool(
        source and seq_continuous and tick_continuous and order_ok
        and count_ok and duplicate_count == 0 and derived_ok
        and not missing_first and not missing_last and not missing_middle)
    return {
        "attempt_id": attempt_id,
        "record_count": len(source),
        "source_record_count": len(source),
        "derived_record_count": len(derived),
        "total_record_count": len(source) + len(derived),
        "seq_range": [min(seq_set), max(seq_set)] if seq_set else None,
        "tick_range": [min(tick_set), max(tick_set)] if tick_set else None,
        "expected_count": expected_count,
        "expected_first_seq": first_seq, "expected_last_seq": last_seq,
        "expected_first_tick": first_tick, "expected_last_tick": last_tick,
        "count_ok": count_ok,
        "seq_continuous": seq_continuous, "tick_continuous": tick_continuous,
        "tick_non_decreasing": tick_non_decreasing, "order_ok": order_ok,
        "incorrect_order": not order_ok,
        "missing_seqs": seq_missing, "missing_ticks": tick_missing,
        "missing_seq_values": missing_seq_values,
        "missing_tick_values": missing_tick_values,
        "missing_first_seq": missing_first_seq,
        "missing_last_seq": missing_last_seq,
        "missing_first_tick": missing_first_tick,
        "missing_last_tick": missing_last_tick,
        "missing_first": missing_first, "missing_last": missing_last,
        "missing_middle": missing_middle,
        "duplicates": duplicate_count > 0, "duplicate_count": duplicate_count,
        "duplicate_seqs": duplicate_seqs, "duplicate_event_ids": duplicate_ids,
        "derived_ok": derived_ok, "derived_errors": derived_errors,
        "continuous": continuous,
    }


def _spread(items, count):
    if count <= 0 or not items:
        return []
    if len(items) <= count:
        return list(items)
    if count == 1:
        return [items[0]]
    positions = [round(index * (len(items) - 1) / (count - 1))
                 for index in range(count)]
    return [items[pos] for pos in sorted(set(positions))]


def _sample_selection(ordered, limit):
    """Deterministic start-to-end sample that keeps non-prediction event types."""
    if len(ordered) <= limit:
        return list(ordered)
    others = [record for record in ordered if record.get("type") != "prediction"]
    predictions = [record for record in ordered if record.get("type") == "prediction"]
    if not others:
        return _spread(predictions, limit)
    other_quota = min(len(others), max(1, limit // 2))
    chosen, used = [], set()
    for type_name in sorted({record.get("type") for record in others}):
        record = next(item for item in others if item.get("type") == type_name)
        chosen.append(record)
        used.add(id(record))
    rest = [record for record in others if id(record) not in used]
    chosen += _spread(rest, other_quota - len(chosen))
    used = {id(record) for record in chosen}
    remaining = limit - len(chosen)
    if remaining > 0:
        chosen += _spread(predictions, remaining)
    if len(chosen) < limit:
        used = {id(record) for record in chosen}
        chosen += _spread([record for record in ordered
                           if id(record) not in used], limit - len(chosen))
    return chosen[:limit]


def _derived_records(public):
    if public is None:
        return []
    data = public.get("data") or {}
    out = [public]
    base_id = public["event_id"]
    if data.get("knowledge_updated"):
        derived = dict(public)
        derived["type"] = "knowledge_update"
        derived["event_id"] = f"{base_id}:knowledge_update"
        derived["parent_event_id"] = base_id
        derived["derived"] = True
        derived["data"] = {key: data[key] for key in (
            "attempt_id", "item", "op", "knowledge_result_before",
            "knowledge_result_after", "knowledge_updated") if key in data}
        out.append(derived)
    if data.get("context_identity_changed"):
        derived = dict(public)
        derived["type"] = "context_change"
        derived["event_id"] = f"{base_id}:context_change"
        derived["parent_event_id"] = base_id
        derived["derived"] = True
        derived["data"] = {key: data[key] for key in (
            "attempt_id", "context_before", "context_after",
            "context_identity_changed") if key in data}
        out.append(derived)
    return out


def _selected_evidence(records, gaps, selection, limits, attempt_bounds=None):
    sel = _selection(selection)
    tick_bounds = sel.get("tick_range")
    attempt_id = sel.get("attempt_id")
    filtered = [record for record in records
                if ("run" not in sel or record["run"] == sel["run"])
                and ("resident" not in sel or record["resident"] == sel["resident"])
                and (attempt_id is None
                     or _record_attempt_id(record) == attempt_id)
                and (tick_bounds is None
                     or tick_bounds[0] <= record["tick"] <= tick_bounds[1])]
    if not filtered:
        raise ValueError("selection matched no records")
    anchor = None
    if "event_id" in sel:
        target = sel["event_id"]
        matches = [record for record in filtered
                   if f"{record['run']}:{record['seq']}" == target]
        if not matches and target.isdigit():
            matches = [record for record in filtered if record["seq"] == int(target)]
        if len(matches) != 1:
            raise ValueError("event_id must match exactly one record")
        anchor = matches[0]
    limit = limits["max_records_per_fragment"]
    complete_attempt = attempt_id is not None
    if complete_attempt:
        chosen = sorted(filtered, key=lambda record: (record["tick"], record["seq"]))
        truncated = False
    elif anchor is not None:
        by_seq = {record["seq"]: record for record in filtered}
        lo_tick = anchor["tick"] - limits["padding_ticks"]
        hi_tick = anchor["tick"] + limits["padding_ticks"]
        if tick_bounds is not None:
            lo_tick = max(lo_tick, tick_bounds[0])
            hi_tick = min(hi_tick, tick_bounds[1])
        selected = {record["seq"]: record for record in filtered
                    if record is anchor or lo_tick <= record["tick"] <= hi_tick}
        queue = list(selected.values())
        while queue:
            record = queue.pop()
            ref = record.get("ref")
            if ref in by_seq and ref not in selected:
                selected[ref] = by_seq[ref]
                queue.append(by_seq[ref])
        ordered = sorted(selected.values(),
                         key=lambda record: (abs(record["seq"] - anchor["seq"]),
                                             record["seq"]))
        truncated = len(ordered) > limit
        chosen = sorted(ordered[:limit], key=lambda record: (record["tick"],
                                                             record["seq"]))
    else:
        ordered = sorted(filtered, key=lambda record: (record["tick"], record["seq"]))
        truncated = len(ordered) > limit
        chosen = sorted(_sample_selection(ordered, limit),
                        key=lambda record: (record["tick"], record["seq"]))
    matched = len(filtered)
    resident, evaluator, unavailable_seqs = [], [], []
    for record in chosen:
        public = _public_record(record, evaluator=record["view"] == "evaluator")
        if public is None:
            continue
        target_list = evaluator if record["view"] == "evaluator" else resident
        for item in _derived_records(public):
            target_list.append(item)
        if record["type"] == "unavailable":
            unavailable_seqs.append(record["seq"])
    continuity = None
    if complete_attempt:
        continuity = verify_attempt_continuity(
            resident + evaluator, attempt_id, bounds=attempt_bounds,
            derived_expected=True)
    identities = {(record["run"], record["world"], record["resident"])
                  for record in chosen}
    seq_range = [min((r["seq"] for r in chosen), default=0),
                 max((r["seq"] for r in chosen), default=0)]
    tick_range = ([min(r["tick"] for r in chosen), max(r["tick"] for r in chosen)]
                  if chosen else ([anchor["tick"], anchor["tick"]] if anchor else [0, 0]))
    scoped_gaps = [{"run": key[0], "world": key[1], "resident": key[2],
                    "seq_range": [lo, hi], "status": "unavailable",
                    "reason": f"sequence gap {lo}-{hi}"}
                   for key, lo, hi in gaps
                   if key in identities and lo <= seq_range[1] and hi >= seq_range[0]]
    resolved = {"identifiers": [{"run": run, "world": world, "resident": resident_id}
                                for run, world, resident_id in sorted(identities)],
                "seq_range": seq_range, "tick_range": tick_range}
    if "tick_range" in sel:
        resolved["requested_tick_range"] = sel["tick_range"]
    if attempt_id is not None:
        resolved["attempt_id"] = attempt_id
    if anchor is not None:
        resolved.update(event_id=f"{anchor['run']}:{anchor['seq']}",
                        seq=anchor["seq"], tick=anchor["tick"],
                        run=anchor["run"], world=anchor["world"],
                        resident=anchor["resident"])
    document = {
        "export_version": EXPORT_VERSION, "schema_version": trace.SCHEMA_VERSION,
        "selection": sel, "resolved": resolved,
        "context_window_ticks": limits["padding_ticks"],
        "matched_records": matched, "record_count": len(resident) + len(evaluator),
        "source_record_count": (continuity["source_record_count"]
                                if continuity is not None else len(chosen)),
        "derived_record_count": (continuity["derived_record_count"]
                                 if continuity is not None else 0),
        "truncated": truncated, "max_selected_records": None if complete_attempt else limit,
        "complete_attempt": complete_attempt, "sampling": not complete_attempt,
        "continuity": continuity,
        "resident": resident, "evaluator": evaluator,
        "evaluator_note": "evaluator view only: evaluator-only truth, never resident evidence",
        "unavailable_seqs": unavailable_seqs, "gaps": scoped_gaps,
    }
    max_bytes = MAX_COMPLETE_ATTEMPT_BYTES if complete_attempt else MAX_SELECTED_BYTES
    dumps = _compact_dumps if complete_attempt else _dumps
    while True:
        text = dumps(document)
        if len(text.encode("utf-8")) <= max_bytes:
            break
        if complete_attempt:
            raise ValueError(
                f"complete attempt evidence exceeds {MAX_COMPLETE_ATTEMPT_BYTES} bytes")
        resident = document["resident"]
        prediction = next((index for index in range(len(resident) - 1, -1, -1)
                           if resident[index].get("type") == "prediction"), None)
        if resident:
            resident.pop(prediction if prediction is not None else len(resident) - 1)
        elif document["evaluator"]:
            document["evaluator"].pop()
        else:
            raise ValueError(f"selected evidence exceeds {MAX_SELECTED_BYTES} bytes")
        document["truncated"] = True
        document["record_count"] = len(document["resident"]) + len(document["evaluator"])
    return document, text


def _public_record(record, evaluator=False):
    out = {key: record[key] for key in ENVELOPE if key in record}
    data = record["data"]
    if record["type"] == "snapshot":
        if not evaluator:
            return None
        out["data"] = data
    else:
        allowed = DATA_KEYS.get(record["type"])
        out["data"] = ({k: data[k] for k in allowed if k in data}
                       if allowed else dict(data))
    out["event_id"] = f"{record['run']}:{record['seq']}"
    attempt = _record_attempt_id(record)
    if attempt is not None:
        out["attempt_id"] = attempt
    out["status"] = "unavailable" if record["type"] == "unavailable" else "available"
    if evaluator:
        out["evaluator_only"] = True
    return _sanitize(out)


def _fragment(records, alert, alert_id, gaps, limits):
    if alert.get("run") is not None:
        identity = (alert.get("run"), alert.get("world"), alert.get("resident"))
        scope = [record for record in records
                 if (record["run"], record["world"], record["resident"]) == identity]
        scoped_gaps = [(lo, hi) for key, lo, hi in gaps if key == identity]
    else:
        scope = records
        scoped_gaps = [(lo, hi) for _, lo, hi in gaps]
    by_seq = {record["seq"]: record for record in scope}
    evidence_seqs = [seq for seq in (alert.get("evidence_seqs") or []) if seq in by_seq]
    baseline_seqs = [seq for seq in (alert.get("baseline_seqs") or []) if seq in by_seq]
    tick_range = alert.get("tick_range") or [0, 0]
    lo_tick, hi_tick = tick_range[0] - limits["padding_ticks"], tick_range[-1] + limits["padding_ticks"]
    selected = set(evidence_seqs) | set(baseline_seqs)
    for record in scope:
        if record["view"] == "resident" and record["kind"] == "snapshot":
            continue
        if lo_tick <= record["tick"] <= hi_tick:
            selected.add(record["seq"])
    queue = list(selected)
    while queue:
        record = by_seq.get(queue.pop())
        if record and "ref" in record and record["ref"] in by_seq:
            if record["ref"] not in selected:
                selected.add(record["ref"])
                queue.append(record["ref"])
    ordered = []
    for seq in evidence_seqs + baseline_seqs:
        if seq in selected and seq not in ordered:
            ordered.append(seq)
    seq_range = alert.get("seq_range") or [min(selected, default=0), max(selected, default=0)]
    center = sum(seq_range) / 2.0
    ordered += sorted((seq for seq in selected if seq not in ordered),
                      key=lambda seq: (abs(seq - center), seq))
    limit = limits["max_records_per_fragment"]
    truncated = len(ordered) > limit
    chosen = sorted(ordered[:limit])
    resident, evaluator = [], []
    for seq in chosen:
        record = by_seq[seq]
        public = _public_record(record, evaluator=record["view"] == "evaluator")
        if public is None:
            continue
        (evaluator if record["view"] == "evaluator" else resident).append(public)
    chosen_set = set(chosen)
    fragment_gaps = [{"seq_range": [lo, hi], "status": "unavailable",
                      "reason": f"sequence gap {lo}-{hi}"}
                     for lo, hi in scoped_gaps if lo <= max(chosen_set, default=-1)
                     and hi >= min(chosen_set, default=0)]
    unavailable_seqs = [seq for seq in chosen if by_seq[seq]["type"] == "unavailable"]
    return {
        "alert_id": alert_id,
        "alert": alert,
        "resident": resident,
        "evaluator": evaluator,
        "evaluator_note": "evaluator view only: evaluator-only truth, never resident evidence",
        "unavailable_seqs": unavailable_seqs,
        "gaps": fragment_gaps,
        "truncated": truncated,
        "record_count": len(resident) + len(evaluator),
    }


def _evaluator_section(records, limit):
    selected = [record for record in records
                if record["view"] == "evaluator" and record["type"] != "unavailable"]
    kept = [_public_record(record, evaluator=True) for record in selected[:limit]]
    return {
        "note": "evaluator view only: evaluator-only truth, never resident evidence",
        "records": kept,
        "total_records": len(selected),
        "omitted": len(selected) - len(kept),
        "truncated": len(selected) > len(kept),
    }


def _unavailable_markers(records, gaps):
    markers = {"resident": [], "evaluator": []}
    for record in records:
        if record["kind"] != "event" or record["type"] != "unavailable":
            continue
        markers[record["view"]].append({
            "event_id": f"{record['run']}:{record['seq']}", "seq": record["seq"],
            "tick": record["tick"], "view": record["view"], "type": "unavailable",
            "status": "unavailable",
            "data": {k: record["data"][k] for k in DATA_KEYS["unavailable"]
                     if k in record["data"]},
        })
    return {
        "resident": _sanitize(markers["resident"]),
        "evaluator": _sanitize(markers["evaluator"]),
        "gaps": [{"run": key[0], "world": key[1], "resident": key[2],
                  "seq_range": [lo, hi], "status": "unavailable",
                  "reason": f"sequence gap {lo}-{hi}"} for key, lo, hi in gaps],
        "truncated": False,
        "omitted": {"resident": 0, "evaluator": 0, "gaps": 0},
    }


def _report(metrics, evidence_summary, limits):
    counts, analyst = metrics["counts"], metrics["analyst"]
    alerts = analyst["alerts"]
    total_alerts = analyst.get("alerts_total", len(alerts))
    supplied = analyst["source"] == "provided"
    unavailable = evidence_summary["unavailable"]
    omitted = unavailable["omitted"]
    lines = [
        "# Observation export report", "",
        "## Goal",
        "Deterministic read-only export of a schema v1 observation trace for analysis by a human "
        "or an external AI; no local model, API, network or autonomous experiment execution.", "",
        "## Method",
        f"- Validated trace schema v{trace.SCHEMA_VERSION}: {counts['records']} records "
        f"({counts['events']} events, {counts['snapshots']} snapshots).",
        "- Resident records and evaluator-only truth are kept in separate marked sections; "
        "evaluator records are never resident evidence.",
        "- Independent runs are grouped by (run, world, resident) and analysed separately; "
        "windows, baselines and detector state never cross runs.",
    ]
    if supplied:
        lines.append(
            f"- Non-AI analyst (`{analyst['method']}`) baseline ran on resident events only; "
            f"the {len(alerts)} listed alert(s) were provided by the caller and are unverified "
            "by the analyst.")
    else:
        lines.append(
            f"- Non-AI analyst (`{analyst['method']}`) read resident events only and produced "
            f"{len(alerts)} alert(s).")
    lines += [
        f"- Evidence is cut around alerts in bounded fragments (max {limits['max_fragments']} "
        f"fragments, {limits['max_records_per_fragment']} records each, "
        f"{limits['max_evidence_bytes']} bytes) with event ids and refs; bounds also cap "
        "evaluator truth records, metric lists, result payloads and listed alerts.",
        "- Missing records, `unavailable` events and sequence gaps are explicit; absence of "
        "evidence is not evidence of no change.", "",
        "## Results",
        f"- Records: {counts['records']} total; resident={counts['resident_records']}, "
        f"evaluator={counts['evaluator_records']}; evaluator truth exported separately: "
        f"{evidence_summary['evaluator_truth_records']}.",
        f"- Alerts: {len(alerts)} listed, {total_alerts} total; unavailable markers: "
        f"resident={len(unavailable['resident'])} (+{omitted['resident']} omitted), "
        f"evaluator={len(unavailable['evaluator'])} (+{omitted['evaluator']} omitted), "
        f"sequence gaps={len(unavailable['gaps'])} (+{omitted['gaps']} omitted).",
        f"- Evidence fragments: {evidence_summary['fragment_count']} "
        f"(records={evidence_summary['fragment_records']}, "
        f"truncated={str(evidence_summary['truncated']).lower()}, "
        f"bytes={evidence_summary['evidence_bytes']}).",
    ]
    selected = metrics.get("selected_evidence")
    if selected:
        lines.append(
            f"- Selected evidence (`{selected['file']}`): {selected['record_count']} "
            f"record(s) from {selected['matched_records']} matched, truncated="
            f"{str(selected['truncated']).lower()}, bytes={selected['bytes']}; global "
            "report and evidence limits are unchanged.")
    if alerts:
        provenance = " (caller-provided, unverified by analyst)" if supplied else ""
        for alert in alerts[:limits["max_report_alerts"]]:
            lines.append(
                f"- {alert.get('alert_id', 'alert')}: signal={alert.get('signal')}, "
                f"seq_range={alert.get('seq_range')}, tick_range={alert.get('tick_range')}, "
                f"effect={alert.get('effect')}, confidence={alert.get('confidence')!r} "
                f"(uncalibrated label, not a probability), "
                f"evidence_seqs={len(alert.get('evidence_seqs') or [])}{provenance}.")
        if len(alerts) > limits["max_report_alerts"]:
            lines.append(
                f"- ... {len(alerts) - limits['max_report_alerts']} more alert(s) omitted from "
                "report; see metrics.json.")
        if total_alerts > len(alerts):
            lines.append(
                f"- ... {total_alerts - len(alerts)} alert(s) omitted by "
                f"max_alerts={limits['max_alerts']}; see manifest limits.")
    else:
        lines.append("- No alerts were produced; this trace does not support a change claim at "
                     "the analyst's window/threshold settings.")
    if metrics.get("experiment_results_truncated"):
        lines.append("- Experiment result JSON input omitted by max_results_bytes="
                     f"{limits['max_results_bytes']} (see metrics.json and manifest hash).")
    elif metrics.get("experiment_results"):
        lines.append(f"- Experiment result JSON inputs included: "
                     f"{len(metrics['experiment_results'])} (see metrics.json and manifest.json).")
    runs = analyst.get("runs", [])
    run_summary = analyst.get("runs_summary", {})
    if runs:
        lines += [
            "", "## Runs",
            f"- {len(runs)} independent run(s) analysed separately (run/world/resident); "
            "aggregate built from finished per-run results only.",
            f"- Aggregate: {run_summary.get('alerts', 0)} alert(s), "
            f"{run_summary.get('unavailable', 0)} unavailable entry(ies), "
            f"{run_summary.get('records', 0)} records.",
            "", "| run | world | resident | resident records | alerts | unavailable |",
            "|---|---|---|---|---|---|",
        ]
        for run in runs:
            cells = [str(run["run"]).replace("|", "\\|"),
                     str(run["world"]).replace("|", "\\|"),
                     str(run["resident"]).replace("|", "\\|"),
                     run["records"], run["alerts"], run["unavailable"]]
            lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    lines += [
        "", "## Limitations",
        "- Alerts are window-statistic correlation evidence; they do not establish cause, "
        "intention, skill novelty or general intelligence.",
        "- Analyst confidence is an uncalibrated heuristic label, not a probability.",
        "- Fragments are a bounded sample around alerts, not full history; truncation is flagged. "
        "All evidence lists, metric lists, results payloads and report alert lines are bounded.",
        "- Only the supplied trace is analysed; no `test` split is accepted and no resident "
        "experiences, learning updates or replays are added by this read-only export.",
        "- Evaluator truth is separated and marked; it is not resident evidence and cannot be "
        "fed back to a resident.", "", "## Questions for reviewer",
        "See questions.md for what these data do not settle.", "",
    ]
    return "\n".join(lines)


def _questions(alerts, evidence_summary, has_experiment_results):
    items = [
        "Which alert(s), if any, reflect a real behavior change rather than sampling noise, "
        "a rare event, missing data or an environment/task change? Alerts are correlation only.",
        "Analyst confidence labels are not calibrated probabilities; what evidence would be "
        "needed to calibrate them, and which claims require abstention?",
        "Evaluator truth is separated and marked; can it explain a resident change only as a "
        "hypothesis that still needs a resident-visible test?",
        "Missing records and `unavailable` entries are explicit; the data do not show whether "
        "absence of an alert means no change or insufficient/missing samples.",
        "Fragments are bounded around alerts, not full history; what records outside the "
        "fragments would change the conclusion?",
        "Generalization beyond the supplied trace/split is untested; no `test` split is used.",
        "This export is read-only instrumentation: it measures no resident learning, replay, "
        "memory update or general intelligence.",
        "Independent runs are analysed separately by (run, world, resident); do the per-run "
        "table and summary support the conclusion, and does any alert depend on run order?",
    ]
    if not alerts:
        items.insert(0, "No alerts were produced; is the window/baseline/sample size "
                     "sufficient, and would a different window discriminate?")
    if evidence_summary["truncated"]:
        items.insert(0, "Evidence was truncated by export limits (fragments, evaluator truth or "
                     "unavailable lists); which omitted records would a reviewer need to test "
                     "the alert explanation?")
    if has_experiment_results:
        items.append("Experiment result files are summaries supplied by the caller; check "
                     "their manifest/hash and whether their raw data are available separately.")
    lines = ["# Questions for reviewer", "",
             "Questions these data do not settle (answer with evidence ids or abstain):", ""]
    lines += [f"{index}. {item}" for index, item in enumerate(items, 1)]
    return "\n".join(lines) + "\n"


def _command(seed, has_alerts, has_results, selection=None):
    text = "python -m lab.obs_export --trace <trace> --out <dir>"
    if seed is not None:
        text += f" --seed {seed}"
    if has_alerts:
        text += " --alerts <alerts.json>"
    if has_results:
        text += " --results <results.json>"
    if selection:
        if "event_id" in selection:
            text += " --event-id <event_id>"
        if "run" in selection:
            text += " --run <run>"
        if "resident" in selection:
            text += " --resident <resident>"
        if "attempt_id" in selection:
            text += " --attempt-id <attempt_id>"
        if "tick_range" in selection:
            text += " --tick-range <start>:<end>"
    return text


def build_package(records, *, raw_bytes, alerts=None, results=None, seed=None,
                  limits=None, aux_hashes=None, command=None, selection=None,
                  attempt_bounds=None):
    """Build deterministic package contents (dict of file name -> text)."""
    if any("test" in str(record.get("world", "")).split(":") for record in records):
        raise ValueError("test split is refused; use val or synthetic traces")
    selection = _selection(selection)
    gap_map = obs_analyst.validate_runs(records)
    gaps = [(key, lo, hi) for key, ranges in sorted(gap_map.items())
            for lo, hi in ranges]
    limits = _limits(limits)
    selected_doc = selected_text = None
    if selection is not None:
        selected_doc, selected_text = _selected_evidence(
            records, gaps, selection, limits, attempt_bounds=attempt_bounds)
    analyst_report = obs_analyst.detect_changes(records)
    review = obs_analyst.evidence_review(records)
    metric_cap = limits["max_metric_entries"]
    for item in review["evidence"].values():
        seqs = item.get("seqs", [])
        if len(seqs) > metric_cap:
            item["seqs"] = seqs[:metric_cap]
            item["seqs_total"] = len(seqs)
            item["seqs_truncated"] = True
    for key in ("missing", "gaps"):
        values = review.get(key, [])
        if len(values) > metric_cap:
            review[key] = values[:metric_cap]
            review[key + "_total"] = len(values)
            review[key + "_truncated"] = True
    analyst_unavailable = analyst_report["unavailable"]
    unavailable_total = len(analyst_unavailable)
    if unavailable_total > metric_cap:
        analyst_unavailable = analyst_unavailable[:metric_cap]
    if alerts is None:
        alert_list, alerts_source = analyst_report["alerts"], "obs_analyst.detect_changes"
    else:
        if isinstance(alerts, dict):
            alerts = [alerts]
        if not isinstance(alerts, list):
            raise ValueError("alerts must be a JSON object or list")
        alert_list, alerts_source = [], "provided"
        for alert in alerts:
            if not isinstance(alert, dict) or not {"signal", "evidence_seqs",
                                                   "seq_range", "tick_range"} <= set(alert):
                raise ValueError("alert needs signal, evidence_seqs, seq_range and tick_range")
            alert_list.append(dict(alert))
    total_alerts = len(alert_list)
    alert_list = alert_list[:limits["max_alerts"]]
    alerts_out = []
    for index, alert in enumerate(alert_list, 1):
        item = dict(alert, alert_id=f"alert-{index:03d}")
        for key in ("evidence_seqs", "baseline_seqs"):
            if isinstance(item.get(key), list) and len(item[key]) > metric_cap:
                item[key] = item[key][:metric_cap]
                item[key + "_truncated"] = True
        alerts_out.append(_sanitize(item))
    fragments, truncated = [], False
    for alert in alerts_out:
        if len(fragments) >= limits["max_fragments"]:
            truncated = True
            break
        fragments.append(_fragment(records, alert, alert["alert_id"], gaps, limits))
    evaluator_section = _evaluator_section(records, limits["max_evaluator_records"])
    unavailable = _unavailable_markers(records, gaps)
    evidence = {
        "export_version": EXPORT_VERSION, "schema_version": trace.SCHEMA_VERSION,
        "view_policy": "resident and evaluator sections are separated; evaluator records are "
                       "evaluator-only truth and never resident evidence",
        "limits": limits, "fragments": fragments, "evaluator": evaluator_section,
        "unavailable": unavailable,
        "truncated": truncated or evaluator_section["truncated"] or unavailable["truncated"],
        "alerts_not_fragmented": max(0, total_alerts - len(fragments)),
    }
    while True:
        evidence_text = _dumps(evidence)
        if len(evidence_text.encode("utf-8")) <= limits["max_evidence_bytes"]:
            break
        if evidence["unavailable"]["resident"]:
            evidence["unavailable"]["resident"].pop()
            evidence["unavailable"]["truncated"] = True
            evidence["unavailable"]["omitted"]["resident"] += 1
        elif evidence["unavailable"]["evaluator"]:
            evidence["unavailable"]["evaluator"].pop()
            evidence["unavailable"]["truncated"] = True
            evidence["unavailable"]["omitted"]["evaluator"] += 1
        elif evidence["unavailable"]["gaps"]:
            evidence["unavailable"]["gaps"].pop()
            evidence["unavailable"]["truncated"] = True
            evidence["unavailable"]["omitted"]["gaps"] += 1
        elif evidence["fragments"]:
            evidence["fragments"].pop()
            evidence["alerts_not_fragmented"] += 1
        elif evidence["evaluator"]["records"]:
            evidence["evaluator"]["records"].pop()
            evidence["evaluator"]["truncated"] = True
            evidence["evaluator"]["omitted"] += 1
        else:
            raise ValueError(
                f"max_evidence_bytes {limits['max_evidence_bytes']} is too small for "
                "evidence metadata")
        evidence["truncated"] = True
    evidence_summary = {
        "fragment_count": len(evidence["fragments"]),
        "fragment_records": sum(item["record_count"] for item in evidence["fragments"]),
        "evaluator_truth_records": len(evidence["evaluator"]["records"]),
        "truncated": evidence["truncated"],
        "evidence_bytes": len(evidence_text.encode("utf-8")),
        "unavailable": evidence["unavailable"],
    }
    by_view_type = {view: dict(sorted(Counter(
        record["type"] for record in records if record["view"] == view).items()))
        for view in trace.VIEWS}
    counts = {
        "records": len(records),
        "events": sum(1 for record in records if record["kind"] == "event"),
        "snapshots": sum(1 for record in records if record["kind"] == "snapshot"),
        "resident_records": sum(1 for record in records if record["view"] == "resident"),
        "evaluator_records": sum(1 for record in records if record["view"] == "evaluator"),
        "resident_snapshots_omitted": sum(
            1 for record in records
            if record["view"] == "resident" and record["kind"] == "snapshot"),
        "by_view_type": by_view_type,
        "gaps": [[lo, hi] for _, lo, hi in gaps],
    }
    result_list = [] if results is None else (results if isinstance(results, list) else [results])
    result_bytes = len(json.dumps(_sanitize(result_list), sort_keys=True,
                                  separators=(",", ":")).encode("utf-8"))
    results_truncated = None
    if result_list and result_bytes > limits["max_results_bytes"]:
        results_truncated = {"truncated": True, "items": len(result_list),
                             "original_bytes": result_bytes,
                             "limit": limits["max_results_bytes"]}
        result_list = []
    metrics = {
        "export_version": EXPORT_VERSION, "schema_version": trace.SCHEMA_VERSION,
        "seed": seed, "counts": counts,
        "analyst": {
            "source": alerts_source, "method": analyst_report["method"],
            "alerts": alerts_out, "alerts_total": total_alerts,
            "alerts_truncated": total_alerts > len(alerts_out),
            "signal_summary": analyst_report["signals"],
            "unavailable": analyst_unavailable,
            "unavailable_total": unavailable_total,
            "unavailable_truncated": unavailable_total > len(analyst_unavailable),
            "runs": analyst_report.get("runs", []),
            "runs_summary": analyst_report.get("summary", {}),
            "review": review, "evaluator_ignored": review["evaluator_ignored"],
        },
        "evidence": {
            "fragments": evidence_summary["fragment_count"],
            "fragment_records": evidence_summary["fragment_records"],
            "evaluator_truth_records": evidence_summary["evaluator_truth_records"],
            "truncated": evidence_summary["truncated"],
            "bytes": evidence_summary["evidence_bytes"], "limits": limits,
        },
        "experiment_results": result_list,
        "experiment_results_truncated": results_truncated,
        "aux_inputs": aux_hashes or {},
    }
    if selected_doc is not None:
        metrics["selected_evidence"] = {
            "file": SELECTED_FILE, "selection": selected_doc["selection"],
            "matched_records": selected_doc["matched_records"],
            "record_count": selected_doc["record_count"],
            "source_record_count": selected_doc["source_record_count"],
            "truncated": selected_doc["truncated"],
            "complete_attempt": selected_doc["complete_attempt"],
            "sampling": selected_doc["sampling"],
            "continuity": selected_doc["continuity"],
            "bytes": len(selected_text.encode("utf-8")),
            "max_selected_bytes": (MAX_COMPLETE_ATTEMPT_BYTES
                                   if selected_doc["complete_attempt"]
                                   else MAX_SELECTED_BYTES),
            "limits_unchanged": True,
        }
    report_text = _report(metrics, evidence_summary, limits)
    questions_text = _questions(alerts_out, evidence_summary,
                                bool(metrics["experiment_results"]))
    metrics_text = _dumps(metrics)
    versions = {
        "export": EXPORT_VERSION, "schema": trace.SCHEMA_VERSION,
        "models": sorted({record["model"] for record in records if "model" in record}),
    }
    manifest = {
        "export_version": EXPORT_VERSION, "schema_version": trace.SCHEMA_VERSION,
        "versions": versions,
        "command": command or _command(seed, bool(aux_hashes and "alerts_sha256" in aux_hashes),
                                       bool(aux_hashes and "results_sha256" in aux_hashes),
                                       selection),
        "seed": seed,
        "input": {"sha256": hashlib.sha256(raw_bytes).hexdigest(),
                  "bytes": len(raw_bytes), "records": len(records)},
        "aux_inputs": aux_hashes or {}, "limits": limits,
    }
    if selected_doc is not None:
        manifest["selected"] = {
            "file": SELECTED_FILE,
            "selection": selected_doc["selection"],
            "complete_attempt": selected_doc["complete_attempt"],
            "sampling": selected_doc["sampling"],
            "continuity": selected_doc["continuity"],
            "max_selected_bytes": (MAX_COMPLETE_ATTEMPT_BYTES
                                    if selected_doc["complete_attempt"]
                                    else MAX_SELECTED_BYTES),
            "limits_unchanged": True}
    preliminary = {"report.md": report_text, "metrics.json": metrics_text,
                   "evidence.json": evidence_text, "questions.md": questions_text}
    if selected_text is not None:
        preliminary[SELECTED_FILE] = selected_text
    manifest["files"] = {
        name: {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
               "bytes": len(text.encode("utf-8"))}
        for name, text in sorted(preliminary.items())
    }
    return {**preliminary, "manifest.json": _dumps(manifest)}


def write_package(out_dir, files):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in sorted(files):
        (out / name).write_text(files[name], encoding="utf-8")


def export_records(records, raw_bytes, out_dir, *, alerts=None, results=None, seed=None,
                   limits=None, aux_hashes=None, command=None, selection=None,
                   attempt_bounds=None):
    files = build_package(records, raw_bytes=raw_bytes, alerts=alerts, results=results,
                          seed=seed, limits=limits, aux_hashes=aux_hashes, command=command,
                          selection=selection, attempt_bounds=attempt_bounds)
    write_package(out_dir, files)
    return files


def export_file(trace_path, out_dir, *, alerts_path=None, results_path=None, seed=None,
                limits=None, selection=None, attempt_bounds=None):
    raw = Path(trace_path).read_bytes()
    records = trace.read_jsonl(raw.decode("utf-8").splitlines())
    alerts = results = None
    aux_hashes = {}
    if alerts_path is not None:
        alerts_raw = Path(alerts_path).read_bytes()
        alerts = json.loads(alerts_raw.decode("utf-8"))
        aux_hashes["alerts_sha256"] = hashlib.sha256(alerts_raw).hexdigest()
    if results_path is not None:
        results_raw = Path(results_path).read_bytes()
        results = json.loads(results_raw.decode("utf-8"))
        if not isinstance(results, (dict, list)):
            raise ValueError("results JSON must be an object or list")
        aux_hashes["results_sha256"] = hashlib.sha256(results_raw).hexdigest()
    selection = _selection(selection)
    command = _command(seed, alerts_path is not None, results_path is not None, selection)
    return export_records(records, raw, out_dir, alerts=alerts, results=results,
                          seed=seed, limits=limits, aux_hashes=aux_hashes, command=command,
                          selection=selection, attempt_bounds=attempt_bounds)


def _peak_rss_kib():
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def pilot_report():
    """Export synthetic traces (seeds 0, 1) and the real val I0 fixture; measure size/cost."""
    fixtures = Path(__file__).resolve().parent / "tests" / "fixtures" / "trace"
    scenarios = [
        ("synthetic_environment_seed0", "synthetic",
         obs_analyst.synthetic_trace("environment", changed=True, seed=0), 0),
        ("synthetic_action_seed1", "synthetic",
         obs_analyst.synthetic_trace("action", changed=True, seed=1), 1),
        ("i0_val_fixture_seed0", "val", trace.load_jsonl(fixtures / "i0_demo.jsonl"), 0),
    ]
    import tempfile
    rows = {}
    for name, split, records, seed in scenarios:
        raw = "".join(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                      for record in records).encode("utf-8")
        outputs, cpu_ns = [], 0
        for _ in range(2):
            with tempfile.TemporaryDirectory() as folder:
                started = time.process_time_ns()
                files = export_records(records, raw, Path(folder) / "export", seed=seed)
                cpu_ns += time.process_time_ns() - started
                outputs.append(files)
        metrics = json.loads(outputs[0]["metrics.json"])
        evidence = json.loads(outputs[0]["evidence.json"])
        rows[name] = {
            "split": split, "seed": seed, "records": metrics["counts"]["records"],
            "resident_records": metrics["counts"]["resident_records"],
            "evaluator_records": metrics["counts"]["evaluator_records"],
            "alerts": metrics["analyst"]["alerts_total"],
            "fragments": len(evidence["fragments"]),
            "evaluator_truth_records": len(evidence["evaluator"]["records"]),
            "unavailable_markers": len(evidence["unavailable"]["resident"])
                                  + len(evidence["unavailable"]["evaluator"]),
            "package_bytes": sum(len(text.encode("utf-8")) for text in outputs[0].values()),
            "evidence_bytes": len(outputs[0]["evidence.json"].encode("utf-8")),
            "repeats": 2, "deterministic": outputs[0] == outputs[1],
            "cpu_us_per_export": round(cpu_ns / 2000.0, 2),
            "peak_rss_kib": _peak_rss_kib(),
            "experiences": 0, "replays": 0, "updates": 0,
        }
    return {"export_version": EXPORT_VERSION, "schema_version": trace.SCHEMA_VERSION,
            "timing_note": "Docker one-run timings; not citable under parallel load",
            "limits": DEFAULT_LIMITS, "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description="OBS export package for human/external-AI analysis")
    parser.add_argument("--trace", type=Path, help="schema v1 trace JSONL")
    parser.add_argument("--out", type=Path, help="output package directory")
    parser.add_argument("--alerts", type=Path, help="optional analyst alerts JSON")
    parser.add_argument("--results", type=Path, help="optional experiment results JSON")
    parser.add_argument("--seed", type=int, help="optional recorded seed (not used for sampling)")
    parser.add_argument("--event-id", "--select-event", dest="event_id",
                        help="export selected evidence around event_id run:seq")
    parser.add_argument("--run", "--select-run", dest="run",
                        help="select evidence for one run")
    parser.add_argument("--resident", "--select-resident", dest="resident",
                        help="select evidence for one resident")
    parser.add_argument("--attempt-id", "--select-attempt", dest="attempt_id",
                        help="select one complete task attempt")
    parser.add_argument("--tick-range", "--select-ticks", dest="tick_range",
                        help="select records in tick range start:end")
    parser.add_argument("--tick-start", "--start-tick", dest="tick_start", type=int)
    parser.add_argument("--tick-end", "--end-tick", dest="tick_end", type=int)
    parser.add_argument("--pilot", action="store_true", help="print pilot metrics JSON")
    args = parser.parse_args(argv)
    try:
        if args.pilot:
            print(json.dumps(pilot_report(), indent=2, sort_keys=True))
            return 0
        if args.trace is None or args.out is None:
            parser.error("--trace and --out are required")
        selection = {key: value for key, value in (
            ("event_id", args.event_id), ("run", args.run),
            ("resident", args.resident), ("attempt_id", args.attempt_id),
            ("tick_range", args.tick_range), ("tick_start", args.tick_start),
            ("tick_end", args.tick_end)) if value is not None}
        export_file(args.trace, args.out, alerts_path=args.alerts,
                    results_path=args.results, seed=args.seed,
                    selection=selection or None)
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
