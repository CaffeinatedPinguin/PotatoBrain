"""Simple no-AI observation analyst (OBS-005): counters, windows and evidence alerts.

Reads schema v1 trace records, uses resident events only as behavior evidence, ignores evaluator
truth for detection, and reports explicit ``unavailable`` entries for missing or absent data.
The main detector compares window effect sizes to a baseline; ``count_window_control`` is a
simple count/window control over the same extracted evidence.  Stdlib only, no LLM.
"""
from __future__ import annotations
import argparse, io, json, math, random, time
from collections import Counter, defaultdict, deque
from pathlib import Path
from . import trace

SIGNALS = ("environment", "action_distribution", "prediction_quality", "skill_success")
CATEGORICAL = ("environment", "action_distribution")
DEFAULT_WINDOW, DEFAULT_BASELINE = 10, 1
DEFAULT_THRESHOLD, DEFAULT_PERSIST = 0.2, 2
DEFAULT_GTEST_THRESHOLD = 16.0
DEFAULT_CUSUM_THRESHOLD = 4.0
AGGREGATION_GAP = 20
CUSUM_ALLOWANCE = 0.5
CUSUM_GRID = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 30.0)
CALIBRATION_CUSUM_GRID = (4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 30.0,
                          40.0, 50.0, 60.0, 80.0, 100.0)
GTEST_GRID = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 26.0)
WINDOW_GRID = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
DETECTOR_METHODS = ("effect", "count", "gtest", "cusum")
DETECTOR_GRIDS = {"effect": WINDOW_GRID, "count": WINDOW_GRID,
                  "gtest": GTEST_GRID, "cusum": CUSUM_GRID}
DETECTOR_TARGET_RATE = 2.0
FIXTURES = Path(__file__).resolve().parent / "tests" / "fixtures" / "trace"

ALTERNATIVES = {
    "environment": (
        "action selection changed which observations were produced",
        "stochastic observation noise or a rare event",
        "missing or selectively recorded observations",
    ),
    "action_distribution": (
        "forced actions or a tour override changed the executed actions",
        "the task or state sequence changed rather than the policy",
        "stochastic sampling noise in a small window",
    ),
    "prediction_quality": (
        "the environment changed while the prediction model stayed fixed",
        "missing or unmatched prediction records",
        "sampling noise in a small window",
    ),
    "skill_success": (
        "task difficulty or the environment changed",
        "action selection changed, for example exploration or forced actions",
        "prediction model quality changed",
        "sampling noise in a small window",
    ),
}
LIMITATIONS = (
    "window statistic only; correlation is not intention or cause",
    "no evaluator ground truth is used by the detector",
    "score and confidence label are uncalibrated, not a probability",
)
CALIBRATION_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
CALIBRATION_VALIDITY = ("frozen synthetic scenarios only; score is an uncalibrated "
                        "statistic, not a probability")


def _score(prediction, result):
    if not prediction and not result:
        return 1.0
    if len(prediction) != len(result):
        return 0.0
    return sum(int(a == b) for a, b in zip(prediction, result)) / len(prediction)


def calibration_table(points, edges=CALIBRATION_EDGES):
    """Bin (score, actual_changed) points into score ranges with observed frequencies."""
    rows = []
    for index, (lo, hi) in enumerate(zip(edges, edges[1:])):
        last = index == len(edges) - 2
        bucket = [int(bool(actual)) for score, actual in points
                  if lo <= score and (score <= hi if last else score < hi)]
        count, positive = len(bucket), sum(bucket)
        rows.append({"score_range": [lo, hi], "count": count,
                     "actual_changed": positive,
                     "actual_frequency": round(positive / count, 4) if count else None})
    return {"bins": rows, "total": len(points), "validity": CALIBRATION_VALIDITY}


def split_runs(records):
    """Group independent runs by (run, world, resident), in sorted key order."""
    groups = defaultdict(list)
    for record in records:
        groups[(record["run"], record["world"], record["resident"])].append(record)
    return {key: groups[key] for key in sorted(groups)}


def run_gaps(records):
    """Validate one run; a leading sequence offset is not a gap inside that run."""
    gaps = trace.validate(records)
    if records and records[0]["seq"] > 0 and gaps and gaps[0] == (0, records[0]["seq"] - 1):
        gaps = gaps[1:]
    return gaps


def validate_runs(records):
    """Return {(run, world, resident): [(lo, hi), ...]} gaps with run identity.

    A full trace is validated first so missing prefixes and gaps between runs are
    detected; a later run's nonzero seq offset is expected only when the full trace is
    globally sequential.  Independent traces that reset seq/tick per run fall back to
    per-run validation without hiding a missing prefix.
    """
    groups = split_runs(records)
    per_run = {key: [] for key in groups}
    if not groups:
        return per_run
    try:
        global_gaps = trace.validate(records)
    except ValueError:
        for key, items in groups.items():
            per_run[key] = trace.validate(items)
        return per_run
    spans = {key: (min(record["seq"] for record in items),
                   max(record["seq"] for record in items))
             for key, items in groups.items()}
    for lo, hi in global_gaps:
        owner = next((key for key, (first, last) in spans.items()
                      if first < lo and hi < last), None)
        if owner is None:
            following = [(first, key) for key, (first, _) in spans.items() if first > hi]
            owner = min(following)[1] if following else min(spans)
        per_run[owner].append((lo, hi))
    return per_run


def _analysis_gaps(records, groups):
    if len(groups) > 1:
        return validate_runs(records)
    return {key: run_gaps(items) for key, items in groups.items()}


def extract_evidence(records, *, gaps=None):
    """Extract per-signal resident evidence samples plus explicit missing-data markers.

    Prediction events are paired only with a result of the same key and tick in the same
    contiguous sequence segment, using the latest prediction; gaps and missing records break
    pairing and are reported as explicit unavailable data instead of a wrong pair.
    """
    if gaps is None:
        gaps = trace.validate(records)
    signals = {name: [] for name in SIGNALS}
    missing, pending, matched, blocked, goals, evaluator_ignored = [], {}, {}, set(), {}, 0
    wait_ticks = set()
    pairing = {"predictions": 0, "matched": 0, "superseded": 0, "gap_cleared": 0,
               "unmatched_outcomes": 0, "unconsumed": 0}
    prev_seq = None
    for record in records:
        seq = record["seq"]
        if prev_seq is not None and seq > prev_seq + 1:
            pairing["gap_cleared"] += len(pending)
            blocked.update(pending)
            pending.clear()
            matched.clear()
        prev_seq = seq
        kind, type_, view, data = (record["kind"], record["type"], record["view"],
                                   record["data"])
        if kind != "event":
            if view == "evaluator":
                evaluator_ignored += 1
            continue
        if view == "evaluator":
            evaluator_ignored += 1
            continue
        tick = record["tick"]
        if type_ == "unavailable":
            what = data.get("what")
            if (what == "action" and isinstance(data.get("item"), list)
                    and isinstance(data.get("goal"), list)):
                signals["action_distribution"].append(
                    {"seq": seq, "tick": tick, "value": "wait"})
                wait_ticks.add(tick)
            else:
                reason = data.get("reason") or what or "unavailable"
                signal = {"prediction": "prediction_quality",
                          "action": "action_distribution",
                          "result": "environment", "observation": "environment",
                          "reward": "skill_success", "outcome": "skill_success"}.get(
                              what, "missing_data")
                text = f"{what}: {reason}" if what and data.get("reason") else str(reason)
                missing.append({"seq": seq, "tick": tick, "reason": text, "signal": signal})
                key = _key(data)
                if what in ("prediction", "result") and key is not None:
                    pending.pop(key, None)
                    blocked.add(key)
        elif type_ == "prediction":
            if isinstance(data.get("item"), list) and "prediction" in data:
                key = (tuple(data["item"]), data.get("op"))
                pairing["predictions"] += 1
                if key in pending:
                    pairing["superseded"] += 1
                pending[key] = (seq, tick, list(data["prediction"]))
        elif type_ == "observed":
            if isinstance(data.get("result"), list):
                value = tuple(data["result"])
            elif isinstance(data.get("observation"), list):
                value = tuple(data["observation"])
            else:
                value = None
            if value is not None:
                signals["environment"].append({"seq": seq, "tick": tick, "value": value})
            _match_prediction(signals, pending, matched, blocked, data, seq, tick,
                              data.get("result"), "observed", pairing, missing)
        elif type_ == "outcome":
            result = data.get("result")
            _match_prediction(signals, pending, matched, blocked, data, seq, tick,
                              result, "outcome", pairing, missing)
            if "reward" in data and isinstance(data["reward"], int):
                signals["skill_success"].append(
                    {"seq": seq, "tick": tick, "value": int(data["reward"] > 0)})
            elif isinstance(result, list) and isinstance(data.get("item"), list):
                goal = goals.get(tuple(data["item"]))
                if goal is not None:
                    signals["skill_success"].append(
                        {"seq": seq, "tick": tick,
                         "value": int(tuple(result) == goal)})
        elif type_ == "action":
            action = data.get("action")
            if isinstance(action, int) and not isinstance(action, bool):
                signals["action_distribution"].append(
                    {"seq": seq, "tick": tick, "value": action})
            if isinstance(data.get("item"), list) and isinstance(data.get("goal"), list):
                goals[tuple(data["item"])] = tuple(data["goal"])
    pairing["unconsumed"] = len(pending)
    return {"signals": signals, "missing": missing, "gaps": gaps,
            "evaluator_ignored": evaluator_ignored, "pairing": pairing,
            "wait_ticks": wait_ticks}


def _key(data):
    if isinstance(data.get("item"), list):
        return (tuple(data["item"]), data.get("op"))
    return None


def _match_prediction(signals, pending, matched, blocked, data, seq, tick, result, kind,
                      pairing, missing):
    if not isinstance(result, list) or not isinstance(data.get("item"), list):
        return
    key = (tuple(data["item"]), data.get("op"))
    marker = matched.get((key, tick))
    if marker:
        if marker > 1:
            matched[(key, tick)] = marker - 1
        else:
            del matched[(key, tick)]
        return
    prediction = pending.get(key)
    if prediction is not None and prediction[1] == tick:
        prediction_seq, _, values = pending.pop(key)
        blocked.discard(key)
        signals["prediction_quality"].append(
            {"seq": seq, "tick": tick, "value": _score(values, result),
             "prediction_seq": prediction_seq})
        pairing["matched"] += 1
        if kind == "observed":
            matched[(key, tick)] = matched.get((key, tick), 0) + 1
        return
    if kind == "outcome":
        pairing["unmatched_outcomes"] += 1
        if key in blocked:
            blocked.discard(key)
            missing.append({"seq": seq, "tick": tick,
                            "reason": "prediction unavailable or broke at sequence gap",
                            "signal": "prediction_quality"})


def _ticks(items):
    ticks = [item["tick"] for item in items]
    return (min(ticks), max(ticks))


def _distribution(values):
    counts, total = Counter(values), len(values)
    return {key: count / total for key, count in counts.items()}


def _effect(signal, base, window):
    if signal in CATEGORICAL:
        left, right = _distribution(base), _distribution(window)
        return 0.5 * sum(abs(left.get(key, 0.0) - right.get(key, 0.0))
                         for key in set(left) | set(right))
    return abs(sum(window) / len(window) - sum(base) / len(base))


def _count_stat(signal, base, window):
    if signal in CATEGORICAL:
        base_counts, window_counts = Counter(base), Counter(window)
        scale = len(window) / len(base)
        difference = max(abs(window_counts[key] - base_counts[key] * scale)
                         for key in set(base_counts) | set(window_counts))
        return difference / len(window)
    return abs(sum(window) / len(window) - sum(base) / len(base))


def _gtest_stat(base, window):
    """Two-sample G-test (log-likelihood ratio) comparing baseline and window values."""
    base_counts, window_counts = Counter(base), Counter(window)
    nb, nw = len(base), len(window)
    total = nb + nw
    stat = 0.0
    for key in set(base_counts) | set(window_counts):
        b, w = base_counts.get(key, 0), window_counts.get(key, 0)
        together = b + w
        if w:
            stat += w * math.log(w * total / (together * nw))
        if b:
            stat += b * math.log(b * total / (together * nb))
    return 2.0 * stat


def _unavailable(signal, reason, seq_range=None, tick_range=None, seqs=()):
    return {"status": "unavailable", "signal": signal, "reason": reason,
            "seq_range": list(seq_range) if seq_range else None,
            "tick_range": list(tick_range) if tick_range else None,
            "evidence_seqs": list(seqs)}


def _missing_reason(lo, hi, ranges):
    for first, last, reason in ranges:
        if first <= hi and last >= lo:
            return reason
    return None


def _sample_window_runs(samples, window, wait_ticks=()):
    """Chunk samples into fixed windows inside tick runs (only wait ticks may fill gaps)."""
    runs, current, previous = [], [], None
    for item in samples:
        if previous is not None and any(
                tick not in wait_ticks for tick in range(previous + 1, item["tick"])):
            runs.append(current)
            current = []
        current.append(item)
        previous = item["tick"]
    if current:
        runs.append(current)
    return [[run[i:i + window] for i in range(0, len(run) - window + 1, window)]
            for run in runs if len(run) >= window]


def _sample_windows(samples, window, wait_ticks=()):
    return [win for run in _sample_window_runs(samples, window, wait_ticks)
            for win in run]


def _confidence(effect, samples):
    if samples < 2:
        return "low"
    if effect >= 0.5:
        return "high"
    if effect >= DEFAULT_THRESHOLD:
        return "medium"
    return "low"


def _alert(signal, method, items, base_items, effect, statistic, threshold):
    seqs = [item["seq"] for item in items]
    bseqs = [item["seq"] for item in base_items]
    return {
        "kind": "behavior_change", "signal": signal, "method": method, "status": "alert",
        "effect": round(effect, 4), "statistic": round(statistic, 4),
        "score": round(statistic, 4), "score_is_probability": False,
        "threshold": threshold, "confidence": _confidence(effect, len(items)),
        "evidence_seqs": seqs, "baseline_seqs": bseqs,
        "seq_range": [min(seqs), max(seqs)], "tick_range": list(_ticks(items)),
        "uncertainty": {"samples": len(items), "baseline_samples": len(base_items),
                        "effect": round(effect, 4)},
        "alternative_explanations": list(ALTERNATIVES[signal]),
        "limitations": list(LIMITATIONS),
    }


def _detect(records, *, method, window, baseline_windows, threshold, persist,
            collect=None, all_alerts=False, gaps=None, extracted=None):
    if window < 1 or baseline_windows < 1 or persist < 1:
        raise ValueError("window, baseline_windows and persist must be positive")
    if method not in ("effect", "count", "gtest"):
        raise ValueError(f"unknown window method {method!r}")
    if extracted is None:
        extracted = extract_evidence(records, gaps=gaps)
    gap_missing = [(lo, hi, f"sequence gap {lo}-{hi}") for lo, hi in extracted["gaps"]]
    by_signal = defaultdict(list)
    for item in extracted["missing"]:
        by_signal[item.get("signal", "missing_data")].append(
            (item["seq"], item["seq"], item["reason"]))
    alerts, unavailable, summary = [], [], {}
    unavailable += [_unavailable("missing_data", f"sequence gap {lo}-{hi}", (lo, hi))
                    for lo, hi in extracted["gaps"]]
    unavailable += [_unavailable(item.get("signal", "missing_data"), item["reason"],
                                 (item["seq"], item["seq"]),
                                 (item["tick"], item["tick"]), [item["seq"]])
                    for item in extracted["missing"]]
    for signal in SIGNALS:
        missing = (gap_missing + by_signal["missing_data"] + by_signal[signal])
        samples = extracted["signals"][signal]
        window_runs = _sample_window_runs(samples, window,
                                          extracted.get("wait_ticks", ()))
        windows = [win for run in window_runs for win in run]
        if not samples or len(windows) < baseline_windows + 1:
            reason = (f"no {signal} samples" if not samples else
                      "insufficient windows for baseline and change")
            unavailable.append(_unavailable(signal, reason))
            summary[signal] = {"status": "unavailable", "samples": len(samples),
                               "windows": len(windows), "alerts": 0}
            continue
        base_items = [item for win in windows[:baseline_windows] for item in win]
        b_lo, b_hi = min(i["seq"] for i in base_items), max(i["seq"] for i in base_items)
        reason = _missing_reason(b_lo, b_hi, missing)
        if reason:
            unavailable.append(_unavailable(
                signal, f"missing baseline data: {reason}", (b_lo, b_hi),
                _ticks(base_items), [i["seq"] for i in base_items]))
            summary[signal] = {"status": "unavailable", "samples": len(samples),
                               "windows": len(windows), "alerts": 0}
            continue
        base_values = [item["value"] for item in base_items]
        streak, analyzed, alarm_count = [], 0, 0
        skip_baseline, stopped = baseline_windows, False
        for run in window_runs:
            if skip_baseline >= len(run):
                skip_baseline -= len(run)
                continue
            run_windows, skip_baseline = run[skip_baseline:], 0
            streak = []
            for win in run_windows:
                lo, hi = min(i["seq"] for i in win), max(i["seq"] for i in win)
                reason = _missing_reason(lo, hi, missing)
                if reason:
                    unavailable.append(_unavailable(
                        signal, f"missing data in window: {reason}", (lo, hi),
                        _ticks(win), [i["seq"] for i in win]))
                    streak = []
                    continue
                analyzed += 1
                values = [item["value"] for item in win]
                effect = _effect(signal, base_values, values)
                if method == "effect":
                    statistic = effect
                elif method == "count":
                    statistic = _count_stat(signal, base_values, values)
                else:
                    statistic = _gtest_stat(base_values, values)
                if collect is not None:
                    collect.append({"signal": signal, "seq_range": [lo, hi],
                                    "tick_range": list(_ticks(win)),
                                    "score": round(statistic, 4)})
                if statistic >= threshold:
                    streak.append(win)
                    if len(streak) >= persist:
                        items = [item for part in streak for item in part]
                        alerts.append(_alert(signal, method, items, base_items,
                                             effect, statistic, threshold))
                        alarm_count += 1
                        if not all_alerts:
                            stopped = True
                            break
                        streak = []
                else:
                    streak = []
            if stopped:
                break
        summary[signal] = {"status": "ok" if analyzed else "unavailable",
                           "samples": len(samples), "windows": len(windows),
                           "alerts": alarm_count}
    return {"method": method, "alerts": alerts, "unavailable": unavailable,
            "signals": summary}


def _detect_runs(records, *, method, window, baseline_windows, threshold, persist,
                 allowance=CUSUM_ALLOWANCE, all_alerts=False, baseline_mode="mean"):
    groups = split_runs(records)
    if not groups:
        if method == "cusum":
            report = _cusum_extracted(extract_evidence(records), threshold=threshold,
                                      window=window, baseline_windows=baseline_windows,
                                      allowance=allowance, all_alerts=all_alerts,
                                      baseline_mode=baseline_mode)
        else:
            report = _detect(records, method=method, window=window,
                             baseline_windows=baseline_windows, threshold=threshold,
                             persist=persist, all_alerts=all_alerts)
        report["runs"], report["summary"] = [], {
            "runs": 0, "records": 0, "alerts": 0, "unavailable": 0,
            "alerts_by_signal": {}}
        return report
    runs, alerts, unavailable = [], [], []
    merged = {signal: {"status": "unavailable", "samples": 0, "windows": 0, "alerts": 0}
              for signal in SIGNALS}
    gap_map = _analysis_gaps(records, groups)
    for (run, world, resident), items in groups.items():
        if method == "cusum":
            extracted = extract_evidence(items, gaps=gap_map.get((run, world, resident)))
            report = _cusum_extracted(extracted, threshold=threshold, window=window,
                                      baseline_windows=baseline_windows,
                                      allowance=allowance, all_alerts=all_alerts,
                                      baseline_mode=baseline_mode)
        else:
            report = _detect(items, method=method, window=window,
                             baseline_windows=baseline_windows, threshold=threshold,
                             persist=persist, gaps=gap_map.get((run, world, resident)),
                             all_alerts=all_alerts)
        run_alerts = [dict(alert, run=run, world=world, resident=resident)
                      for alert in report["alerts"]]
        run_unavailable = [dict(entry, run=run, world=world, resident=resident)
                           for entry in report["unavailable"]]
        resident_records = sum(1 for record in items if record["view"] == "resident")
        alerts.extend(run_alerts)
        unavailable.extend(run_unavailable)
        for signal in SIGNALS:
            summary = report["signals"][signal]
            merged[signal]["samples"] += summary["samples"]
            merged[signal]["windows"] += summary["windows"]
            merged[signal]["alerts"] += summary["alerts"]
            if summary["status"] == "ok":
                merged[signal]["status"] = "ok"
        runs.append({
            "run": run, "world": world, "resident": resident,
            "records": resident_records, "alerts": len(run_alerts),
            "unavailable": len(run_unavailable), "signals": report["signals"],
        })
    summary = {
        "runs": len(runs), "records": sum(row["records"] for row in runs),
        "alerts": len(alerts), "unavailable": len(unavailable),
        "alerts_by_signal": dict(sorted(Counter(
            alert["signal"] for alert in alerts).items())),
    }
    return {"method": method, "alerts": alerts, "unavailable": unavailable,
            "signals": merged, "runs": runs, "summary": summary}


def detect_changes(records, *, window=DEFAULT_WINDOW,
                   baseline_windows=DEFAULT_BASELINE, threshold=DEFAULT_THRESHOLD,
                   persist=DEFAULT_PERSIST):
    """Main window-effect detector, run independently per (run, world, resident)."""
    return _detect_runs(records, method="effect", window=window,
                        baseline_windows=baseline_windows, threshold=threshold,
                        persist=persist)


def count_window_control(records, *, window=DEFAULT_WINDOW,
                         baseline_windows=DEFAULT_BASELINE,
                         threshold=DEFAULT_THRESHOLD,
                         persist=DEFAULT_PERSIST):
    """Count/window control per run, same evidence, threshold and persistence."""
    return _detect_runs(records, method="count", window=window,
                        baseline_windows=baseline_windows, threshold=threshold,
                        persist=persist)


def gtest_control(records, *, window=DEFAULT_WINDOW,
                  baseline_windows=DEFAULT_BASELINE,
                  threshold=DEFAULT_GTEST_THRESHOLD,
                  persist=DEFAULT_PERSIST):
    """Two-sample G-test/log-likelihood window detector per run on the same evidence."""
    return _detect_runs(records, method="gtest", window=window,
                        baseline_windows=baseline_windows, threshold=threshold,
                        persist=persist)


def _cusum_extracted(extracted, *, threshold, window, baseline_windows,
                     allowance=CUSUM_ALLOWANCE, all_alerts=True,
                     baseline_mode="mean"):
    if window < 1 or baseline_windows < 1 or threshold <= 0 or allowance < 0:
        raise ValueError("invalid CUSUM parameters")
    if baseline_mode not in ("mean", "window_median"):
        raise ValueError(f"unknown CUSUM baseline_mode {baseline_mode!r}")
    gap_missing = [(lo, hi, f"sequence gap {lo}-{hi}") for lo, hi in extracted["gaps"]]
    by_signal = defaultdict(list)
    for item in extracted["missing"]:
        by_signal[item.get("signal", "missing_data")].append(
            (item["seq"], item["seq"], item["reason"]))
    alerts, unavailable, summary = [], [], {}
    unavailable += [_unavailable("missing_data", f"sequence gap {lo}-{hi}", (lo, hi))
                    for lo, hi in extracted["gaps"]]
    unavailable += [_unavailable(item.get("signal", "missing_data"), item["reason"],
                                 (item["seq"], item["seq"]),
                                 (item["tick"], item["tick"]), [item["seq"]])
                    for item in extracted["missing"]]
    for signal in SIGNALS:
        missing = gap_missing + by_signal["missing_data"] + by_signal[signal]
        samples = extracted["signals"][signal]
        window_runs = _sample_window_runs(samples, window,
                                          extracted.get("wait_ticks", ()))
        windows = [win for run in window_runs for win in run]
        if not samples or len(windows) < baseline_windows + 1:
            reason = (f"no {signal} samples" if not samples else
                      "insufficient windows for baseline and change")
            unavailable.append(_unavailable(signal, reason))
            summary[signal] = {"status": "unavailable", "samples": len(samples),
                               "windows": len(windows), "alerts": 0}
            continue
        base_items = [item for win in windows[:baseline_windows] for item in win]
        b_lo, b_hi = min(i["seq"] for i in base_items), max(i["seq"] for i in base_items)
        reason = _missing_reason(b_lo, b_hi, missing)
        if reason:
            unavailable.append(_unavailable(
                signal, f"missing baseline data: {reason}", (b_lo, b_hi),
                _ticks(base_items), [i["seq"] for i in base_items]))
            summary[signal] = {"status": "unavailable", "samples": len(samples),
                               "windows": len(windows), "alerts": 0}
            continue
        base_values = [item["value"] for item in base_items]
        if signal in CATEGORICAL:
            counts, total = Counter(base_values), len(base_values)
            def scalar(value):
                count = counts.get(value, 0)
                return -math.log(count / total) if count else math.log(total + 1)
        else:
            def scalar(value):
                return float(value)
        base_scalars = [scalar(value) for value in base_values]
        if baseline_mode == "window_median":
            means = [sum(base_scalars[i:i + window]) / len(base_scalars[i:i + window])
                     for i in range(0, len(base_scalars), window)
                     if base_scalars[i:i + window]]
            ordered = sorted(means)
            mid = len(ordered) // 2
            mean = (ordered[mid] if len(ordered) % 2 else
                    0.5 * (ordered[mid - 1] + ordered[mid]))
        else:
            mean = sum(base_scalars) / len(base_scalars)
        variance = sum((value - mean) ** 2 for value in base_scalars) / len(base_scalars)
        scale = max(math.sqrt(variance), 0.1)
        alarm_count, skip_baseline, stopped = 0, baseline_windows, False
        for run in window_runs:
            if skip_baseline >= len(run):
                skip_baseline -= len(run)
                continue
            run_windows, skip_baseline = run[skip_baseline:], 0
            high, low, segment = 0.0, 0.0, []
            for win in run_windows:
                lo, hi = min(i["seq"] for i in win), max(i["seq"] for i in win)
                reason = _missing_reason(lo, hi, missing)
                if reason:
                    unavailable.append(_unavailable(
                        signal, f"missing data in window: {reason}", (lo, hi),
                        _ticks(win), [i["seq"] for i in win]))
                    high, low, segment = 0.0, 0.0, []
                    continue
                for item in win:
                    z = (scalar(item["value"]) - mean) / scale
                    high = max(0.0, high + z - allowance)
                    low = max(0.0, low - z - allowance)
                    segment.append(item)
                    if high >= threshold or low >= threshold:
                        statistic = max(high, low)
                        effect = _effect(signal, base_values,
                                         [part["value"] for part in segment])
                        alerts.append(_alert(signal, "cusum", segment, base_items,
                                             effect, statistic, threshold))
                        alarm_count += 1
                        high, low, segment = 0.0, 0.0, []
                        if not all_alerts:
                            stopped = True
                            break
                    elif high == 0.0 and low == 0.0:
                        segment = []
                if stopped:
                    break
            if stopped:
                break
        summary[signal] = {"status": "ok", "samples": len(samples),
                           "windows": len(windows), "alerts": alarm_count}
    return {"method": "cusum", "alerts": alerts, "unavailable": unavailable,
            "signals": summary}


def cusum_detect(records, *, threshold=DEFAULT_CUSUM_THRESHOLD, window=DEFAULT_WINDOW,
                 baseline_windows=DEFAULT_BASELINE, allowance=CUSUM_ALLOWANCE,
                 all_alerts=False, extracted=None, baseline_mode="mean"):
    """Two-sided tabular CUSUM (Page 1954) per run over standardized per-sample evidence."""
    if extracted is not None:
        return _cusum_extracted(extracted, threshold=threshold, window=window,
                                baseline_windows=baseline_windows,
                                allowance=allowance, all_alerts=all_alerts,
                                baseline_mode=baseline_mode)
    return _detect_runs(records, method="cusum", window=window,
                        baseline_windows=baseline_windows, threshold=threshold,
                        persist=DEFAULT_PERSIST, allowance=allowance,
                        all_alerts=all_alerts, baseline_mode=baseline_mode)


def pelt_change_points(values, penalty, min_size=1):
    """Exact offline PELT (Killick et al. 2012, Algorithm 2) on an L2 segment cost.

    Minimises ``sum SSE(segment) + penalty * segments`` with pruning condition
    ``F[s] + C(s, t) + K <= F[t]`` and ``K = 0`` for the L2 cost; returns sorted
    0-based start indices of segments after the first changepoint.
    """
    if penalty <= 0 or min_size < 1:
        raise ValueError("penalty must be positive and min_size at least 1")
    data = [float(value) for value in values]
    n = len(data)
    if n < 2 * min_size:
        return []
    prefix = [0.0] * (n + 1)
    squares = [0.0] * (n + 1)
    for index, value in enumerate(data, 1):
        prefix[index] = prefix[index - 1] + value
        squares[index] = squares[index - 1] + value * value

    def cost(start, end):
        length = end - start
        total = prefix[end] - prefix[start]
        return (squares[end] - squares[start]) - total * total / length

    best_cost = [math.inf] * (n + 1)
    previous = [0] * (n + 1)
    best_cost[0] = -penalty
    candidates = [0]
    for end in range(1, n + 1):
        best, best_start = math.inf, 0
        for start in candidates:
            if end - start < min_size:
                continue
            value = best_cost[start] + cost(start, end) + penalty
            if value < best:
                best, best_start = value, start
        best_cost[end] = best
        previous[end] = best_start
        kept = []
        for start in candidates:
            if end - start < min_size or best_cost[start] + cost(start, end) <= best_cost[end]:
                kept.append(start)
        if best_cost[end] < math.inf:
            kept.append(end)
        candidates = kept
    points, cursor = [], n
    while cursor > 0 and previous[cursor]:
        cursor = previous[cursor]
        points.append(cursor)
    return sorted(points)


PELT_PENALTY_GRID = (8.0, 16.0, 32.0, 64.0, 128.0)
PELT_MIN_SIZE = 10
PELT_TARGET_RATE = 2.0
ONLINE_STABLE = {"threshold": 16.0, "window": DEFAULT_WINDOW, "baseline_windows": 4,
                 "allowance": CUSUM_ALLOWANCE, "baseline_mode": "window_median"}
ONLINE_CONTROL = {"threshold": 30.0, "window": DEFAULT_WINDOW, "baseline_windows": 1,
                  "allowance": CUSUM_ALLOWANCE, "baseline_mode": "mean"}


def _refuse_test(records):
    if any("test" in str(record.get("world", "")).split(":") for record in records):
        raise ValueError("test split is refused; use val or train traces")


def _pelt_series(signal, samples):
    values = [item["value"] for item in samples]
    if signal not in CATEGORICAL:
        return [float(value) for value in values]
    if all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        return [float(value) for value in values]
    keys = [json.dumps(value, sort_keys=True) for value in values]
    order = {key: float(index) for index, key in enumerate(sorted(set(keys)))}
    return [order[key] for key in keys]


def _pelt_extracted_report(extracted, *, penalty, min_size, aggregation_gap):
    change_points, raw_events = {}, []
    for signal in SIGNALS:
        samples = extracted["signals"][signal]
        indices = pelt_change_points(_pelt_series(signal, samples), penalty=penalty,
                                     min_size=min_size)
        change_points[signal] = [
            {"signal": signal, "index": index, "seq": samples[index]["seq"],
             "tick": samples[index]["tick"]} for index in indices]
        for point in change_points[signal]:
            raw_events.append({
                "signal": signal, "method": "pelt",
                "tick_range": [point["tick"], point["tick"]],
                "first_tick_range": [point["tick"], point["tick"]],
                "statistic": 0.0, "threshold": penalty})
    events = aggregate_alerts(raw_events, aggregation_gap)
    return {"mode": "offline", "method": "pelt", "penalty": penalty,
            "min_size": min_size, "raw_points": len(raw_events),
            "raw_events": raw_events, "events": events,
            "events_by_signal": dict(sorted(Counter(
                event["signal"] for event in events).items())),
            "change_points": change_points,
            "change_point_counts": {signal: len(points)
                                    for signal, points in change_points.items()},
            "samples": {signal: len(extracted["signals"][signal]) for signal in SIGNALS}}


def _online_extracted_report(extracted, *, threshold, window, baseline_windows,
                             allowance, baseline_mode, aggregation_gap):
    result = _cusum_extracted(extracted, threshold=threshold, window=window,
                              baseline_windows=baseline_windows, allowance=allowance,
                              all_alerts=True, baseline_mode=baseline_mode)
    events = aggregate_alerts(result["alerts"], aggregation_gap)
    return {"mode": "online", "method": "cusum",
            "settings": {"threshold": threshold, "window": window,
                         "baseline_windows": baseline_windows, "allowance": allowance,
                         "baseline_mode": baseline_mode,
                         "aggregation_gap": aggregation_gap},
            "raw_alerts": len(result["alerts"]), "alerts": result["alerts"],
            "events": events,
            "events_by_signal": dict(sorted(Counter(
                event["signal"] for event in events).items())),
            "signals": result["signals"],
            "unavailable": len(result["unavailable"])}


def online_detection_report(records, *, threshold=30.0, window=DEFAULT_WINDOW,
                            baseline_windows=1, allowance=CUSUM_ALLOWANCE,
                            baseline_mode="mean", aggregation_gap=AGGREGATION_GAP):
    """Online CUSUM alert report; fresh state per (run, world, resident), never offline."""
    _refuse_test(records)
    groups = split_runs(records)
    gap_map = _analysis_gaps(records, groups) if groups else {}
    runs, events = [], []
    for (run, world, resident), items in groups.items():
        extracted = extract_evidence(items, gaps=gap_map.get((run, world, resident)))
        report = _online_extracted_report(
            extracted, threshold=threshold, window=window,
            baseline_windows=baseline_windows, allowance=allowance,
            baseline_mode=baseline_mode, aggregation_gap=aggregation_gap)
        tagged = [dict(alert, run=run, world=world, resident=resident)
                  for alert in report["events"]]
        events.extend(tagged)
        runs.append({
            "run": run, "world": world, "resident": resident,
            "records": sum(1 for r in items if r["view"] == "resident"),
            "raw_alerts": report["raw_alerts"], "events": len(tagged),
            "events_by_signal": report["events_by_signal"],
            "unavailable": report["unavailable"],
            "event_ranges": [[event["signal"], event["tick_range"]] for event in tagged],
            "signals": report["signals"]})
    return {"mode": "online", "method": "cusum", "state_carried_between_runs": False,
            "settings": {"threshold": threshold, "window": window,
                         "baseline_windows": baseline_windows, "allowance": allowance,
                         "baseline_mode": baseline_mode,
                         "aggregation_gap": aggregation_gap},
            "runs": runs, "events": events,
            "summary": {"runs": len(runs), "events": len(events),
                        "events_by_signal": dict(sorted(Counter(
                            event["signal"] for event in events).items()))}}


def offline_pelt_report(records, *, penalty=32.0, min_size=PELT_MIN_SIZE,
                        aggregation_gap=AGGREGATION_GAP):
    """Offline historical PELT report; whole-run series only, fresh per run, never online."""
    _refuse_test(records)
    if penalty <= 0 or min_size < 1:
        raise ValueError("penalty must be positive and min_size at least 1")
    groups = split_runs(records)
    gap_map = _analysis_gaps(records, groups) if groups else {}
    runs, events = [], []
    for (run, world, resident), items in groups.items():
        extracted = extract_evidence(items, gaps=gap_map.get((run, world, resident)))
        report = _pelt_extracted_report(
            extracted, penalty=penalty, min_size=min_size, aggregation_gap=aggregation_gap)
        tagged = [dict(event, run=run, world=world, resident=resident)
                  for event in report["events"]]
        events.extend(tagged)
        runs.append({
            "run": run, "world": world, "resident": resident,
            "records": sum(1 for r in items if r["view"] == "resident"),
            "source_seqs": sorted({point["seq"] for points in
                                   report["change_points"].values() for point in points}),
            "raw_points": report["raw_points"], "events": len(tagged),
            "events_by_signal": report["events_by_signal"],
            "change_points": {signal: [{"seq": point["seq"], "tick": point["tick"]}
                                       for point in points]
                              for signal, points in report["change_points"].items()},
            "change_point_counts": report["change_point_counts"],
            "samples": report["samples"],
            "event_ranges": [[event["signal"], event["tick_range"]] for event in tagged]})
    return {"mode": "offline", "method": "pelt", "state_carried_between_runs": False,
            "settings": {"penalty": penalty, "min_size": min_size,
                         "aggregation_gap": aggregation_gap},
            "runs": runs, "events": events,
            "summary": {"runs": len(runs), "raw_points": sum(r["raw_points"] for r in runs),
                        "events": len(events),
                        "events_by_signal": dict(sorted(Counter(
                            event["signal"] for event in events).items()))}}


SEMANTIC_SIGNALS = ("prediction_error", "failed_plan", "skill_success",
                    "unmet_predicted_consequence")
SIGNAL_CHANGE_EXPECTATIONS = {
    "prediction_error": "increase",
    "failed_plan": "increase",
    "skill_success": "decrease",
    "unmet_predicted_consequence": "increase",
}
SIGNAL_THRESHOLD = 0.2


def _signals_for_run(records, extracted=None):
    if extracted is None:
        extracted = extract_evidence(records, gaps=run_gaps(records))
    signals = {
        "prediction_error": [
            {"seq": item["seq"], "tick": item["tick"], "value": 1.0 - item["value"]}
            for item in extracted["signals"]["prediction_quality"]],
        "skill_success": [dict(item) for item in extracted["signals"]["skill_success"]],
        "failed_plan": [], "unmet_predicted_consequence": []}
    pending, actions, prev_seq = {}, {}, None
    for record in records:
        seq = record["seq"]
        if prev_seq is not None and seq > prev_seq + 1:
            pending.clear()
            actions.clear()
        prev_seq = seq
        if record["kind"] != "event" or record["view"] != "resident":
            continue
        tick, type_, data = record["tick"], record["type"], record["data"]
        if type_ == "prediction" and isinstance(data.get("item"), list) \
                and "prediction" in data:
            key = (tuple(data["item"]), data.get("op"))
            pending.setdefault(key, []).append(
                (seq, tick, tuple(data["prediction"])))
        elif type_ == "action" and isinstance(data.get("action"), int) \
                and not isinstance(data.get("action"), bool):
            signals["failed_plan"].append({"seq": seq, "tick": tick, "value": 0})
            if isinstance(data.get("item"), list):
                actions[(tick, tuple(data["item"]), data["action"])] = seq
        elif type_ == "unavailable" and data.get("what") == "action" \
                and isinstance(data.get("item"), list) \
                and isinstance(data.get("goal"), list):
            signals["failed_plan"].append({"seq": seq, "tick": tick, "value": 1})
        elif type_ in ("observed", "outcome") and isinstance(data.get("result"), list) \
                and isinstance(data.get("item"), list):
            key = (tuple(data["item"]), data.get("op"))
            entries = pending.pop(key, [])
            action_seq = actions.get((tick, key[0], key[1]))
            if action_seq is None or not entries:
                continue
            before = [entry for entry in entries
                      if entry[1] == tick and entry[0] < action_seq]
            if before:
                _, _, prediction = max(before, key=lambda entry: entry[0])
                signals["unmet_predicted_consequence"].append({
                    "seq": seq, "tick": tick,
                    "value": int(prediction != tuple(data["result"]))})
    return signals


def _semantic_signal_samples(records, extracted=None):
    """Resident-only semantic signals per independent run; predictions never cross a run
    or a sequence gap and unmet consequences require a prediction before the action."""
    groups = split_runs(records)
    if len(groups) <= 1:
        return _signals_for_run(records, extracted)
    combined = {name: [] for name in ("prediction_error", "skill_success",
                                      "failed_plan", "unmet_predicted_consequence")}
    for key in sorted(groups):
        sub = _signals_for_run(
            groups[key], extract_evidence(groups[key], gaps=run_gaps(groups[key])))
        for name in combined:
            combined[name].extend(sub[name])
    return combined


def semantic_signal_audit():
    """Known-case check of prediction_error and unmet_predicted_consequence semantics."""
    def build(events):
        buffer = io.StringIO()
        writer = trace.TraceWriter(buffer, "audit", "synthetic:val", "audit",
                                   clock=None, model="audit")
        item, goal = [0, 0], [1, 0]
        for event in events:
            kind, tick, data = event
            if kind == "prediction":
                data = {"item": item, "op": 0, "prediction": data}
            elif kind == "action":
                data = {"item": item, "goal": goal, "action": 0, "proposed": 0,
                        "forced": False}
            elif kind in ("observed", "outcome"):
                data = {"item": item, "op": 0, "result": data}
            elif kind == "unavailable_prediction":
                kind, data = "unavailable", {"item": item, "op": 0,
                                             "what": "prediction"}
            elif kind == "gap":
                writer.gap(0, "audit gap", missing=1)
                continue
            writer.event(kind, tick, data)
        records = trace.read_jsonl(buffer.getvalue().splitlines())
        signals = _semantic_signal_samples(records)
        return {"prediction_error": [round(i["value"], 4)
                                     for i in signals["prediction_error"]],
                "unmet_predicted_consequence": [
                    i["value"] for i in signals["unmet_predicted_consequence"]]}

    result = {}
    specs = {
        "exact_match": [("prediction", 0, [0, 0]), ("action", 0, None),
                        ("outcome", 0, [0, 0])],
        "one_bit_mismatch": [("prediction", 0, [1, 0]), ("action", 0, None),
                             ("outcome", 0, [0, 0])],
        "prediction_after_action": [("action", 0, None), ("prediction", 0, [1, 0]),
                                    ("outcome", 0, [0, 0])],
        "missing_prediction": [("action", 0, None), ("outcome", 0, [0, 0])],
        "unavailable_prediction": [("unavailable_prediction", 0, None),
                                   ("action", 0, None), ("outcome", 0, [0, 0])],
        "observed_without_action": [("prediction", 0, [1, 0]),
                                    ("observed", 0, [0, 0])],
        "gap_breaks_pair": [("prediction", 0, [1, 0]), ("gap", 0, None),
                            ("action", 0, None), ("outcome", 0, [0, 0])],
    }
    expected = {
        "exact_match": {"prediction_error": [0.0],
                        "unmet_predicted_consequence": [0]},
        "one_bit_mismatch": {"prediction_error": [0.5],
                             "unmet_predicted_consequence": [1]},
        "prediction_after_action": {"prediction_error": [0.5],
                                    "unmet_predicted_consequence": []},
        "missing_prediction": {"prediction_error": [],
                               "unmet_predicted_consequence": []},
        "unavailable_prediction": {"prediction_error": [],
                                   "unmet_predicted_consequence": []},
        "observed_without_action": {"prediction_error": [0.5],
                                    "unmet_predicted_consequence": []},
        "gap_breaks_pair": {"prediction_error": [],
                            "unmet_predicted_consequence": []},
    }
    for name, events in specs.items():
        observed = build(events)
        result[name] = {"observed": observed, "expected": expected[name],
                        "matches": observed == expected[name]}
    return {"cases": result, "all_match": all(item["matches"]
                                              for item in result.values()),
            "definitions": {
                "prediction_error": "1 - matched-bit fraction of a logged prediction "
                                    "paired with the same-tick observed/outcome result; "
                                    "unknown (None) predictions are unavailable, not errors",
                "unmet_predicted_consequence": "1 if a logged prediction of the executed "
                                               "(item, op) exists same tick and before the "
                                               "action and differs from the outcome result",
                "discrepancies": [
                    "prediction_error conditions on pairs where a prediction was made; "
                    "missing/unavailable prediction is reported separately and is not an error",
                    "unmet_predicted_consequence only sees traces with an action event and "
                    "same-tick prediction before that action; predicted plans reused on a "
                    "later tick or direct observations without an action event are absent"]}}


def _compare_signal_window(samples, boundary, expected):
    before = [item["value"] for item in samples if item["tick"] < boundary]
    after = [item["value"] for item in samples if item["tick"] >= boundary]
    before_mean = sum(before) / len(before) if before else None
    after_mean = sum(after) / len(after) if after else None
    diff = (round(after_mean - before_mean, 4)
            if before_mean is not None and after_mean is not None else None)
    direction_ok = bool(diff is not None and (
        diff > 0 if expected == "increase" else diff < 0))
    meets = bool(diff is not None and abs(diff) >= SIGNAL_THRESHOLD and direction_ok)
    return {"samples": len(samples), "before_samples": len(before),
            "after_samples": len(after),
            "before_mean": round(before_mean, 4) if before_mean is not None else None,
            "after_mean": round(after_mean, 4) if after_mean is not None else None,
            "diff": diff, "expected": expected, "direction_ok": direction_ok,
            "meets_threshold_0_2": meets}


def _signal_alignment_job(payload):
    (condition, split, world, seed, learn, task_count, change_task_counts,
     runs_dir) = payload
    from . import trace_adapters
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    started = time.process_time_ns()
    if condition == "changed":
        path = runs_dir / f"obs-signal-changed-w{world}-s{seed}.jsonl"
        meta = trace_adapters.write_i0_long_trace(
            path, split=split, index=world, seed=seed, learn=learn,
            task_counts=change_task_counts)
    else:
        path = runs_dir / f"obs-signal-control-w{world}-s{seed}.jsonl"
        meta = write_i0_change_free_trace(
            path, split=split, index=world, seed=seed, learn=learn,
            task_count=task_count)
    meta["generation_cpu_us"] = round(
        (time.process_time_ns() - started) / 1000.0, 2)
    records = trace.load_jsonl(path)
    started = time.process_time_ns()
    extracted = extract_evidence(records)
    signals = _semantic_signal_samples(records, extracted)
    extract_us = round((time.process_time_ns() - started) / 1000.0, 2)
    boundary = (sorted(meta.get("change_ticks") or [])[0]
                if condition == "changed" else meta["ticks"] // 2)
    analysis = {name: _compare_signal_window(signals[name], boundary,
                                             SIGNAL_CHANGE_EXPECTATIONS[name])
                for name in SEMANTIC_SIGNALS}
    row = _run_row(meta, extracted, len(records), path.stat().st_size)
    row.update({
        "condition": condition, "change_tick": boundary,
        "run": f"signal-{condition}-w{world:02d}-s{seed}",
        "extract_cpu_us": extract_us, "generation_cpu_us": meta["generation_cpu_us"],
        "analysis": analysis,
        "signal_counts": {name: len(samples) for name, samples in signals.items()}})
    return row


def signal_alignment_report(runs_dir=Path("lab/runs"), split="val",
                            changed_worlds=tuple(range(12, 18)),
                            changed_seeds=(0,), control_worlds=tuple(range(18, 24)),
                            control_seeds=(0,), learn=32, task_count=120,
                            change_task_counts=(120, 120, 160), workers=1):
    """Check pre-registered semantic signal responses on changed vs control `val` worlds."""
    if split != "val":
        raise ValueError("only val is allowed; train and test are refused")
    if workers < 1:
        raise ValueError("workers must be positive")
    jobs = [("changed", split, world, seed, learn, task_count,
             tuple(change_task_counts), str(Path(runs_dir)))
            for world in changed_worlds for seed in changed_seeds]
    jobs += [("change_free", split, world, seed, learn, task_count,
              tuple(change_task_counts), str(Path(runs_dir)))
             for world in control_worlds for seed in control_seeds]
    if not jobs:
        raise ValueError("no worlds requested")
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            rows = list(pool.map(_signal_alignment_job, jobs))
    else:
        rows = [_signal_alignment_job(job) for job in jobs]
    summary = {}
    for condition in ("changed", "change_free"):
        subset = [row for row in rows if row["condition"] == condition]
        summary[condition] = {}
        for name in SEMANTIC_SIGNALS:
            entries = [row["analysis"][name] for row in subset]
            diffs = [entry["diff"] for entry in entries if entry["diff"] is not None]
            summary[condition][name] = {
                "expected": SIGNAL_CHANGE_EXPECTATIONS[name],
                "worlds": len(subset), "worlds_with_samples": len(diffs),
                "direction_ok_worlds": sum(entry["direction_ok"] for entry in entries),
                "meets_0_2_worlds": sum(entry["meets_threshold_0_2"]
                                        for entry in entries),
                "mean_diff": round(sum(diffs) / len(diffs), 4) if diffs else None,
                "range": [min(diffs), max(diffs)] if diffs else None,
                "ci95": _bootstrap_mean(diffs),
                "per_world_diff": [entry["diff"] for entry in entries]}
    changed_n, control_n = len(changed_worlds or ()), len(control_worlds or ())
    decision = {}
    for name in SEMANTIC_SIGNALS:
        ch, ct = summary["changed"][name], summary["change_free"][name]
        responds = bool(changed_n and ch["direction_ok_worlds"] >= changed_n / 2.0
                        and ch["meets_0_2_worlds"] >= changed_n / 2.0
                        and (not control_n or ct["meets_0_2_worlds"] < control_n / 2.0))
        decision[name] = {
            "registered_expectation": SIGNAL_CHANGE_EXPECTATIONS[name],
            "responds_as_registered": responds,
            "rule": "expected direction and |diff|>=0.2 in >= half changed worlds "
                    "and not in >= half change-free control worlds"}
    return {
        "split": split, "semantic_signals": list(SEMANTIC_SIGNALS),
        "config": {
            "change_expectations": dict(SIGNAL_CHANGE_EXPECTATIONS),
            "threshold": SIGNAL_THRESHOLD,
            "window": "all samples before boundary vs at/after boundary",
            "changed_boundary": "first change tick (A -> B)",
            "change_free_boundary": "ticks // 2 pseudo-boundary",
            "changed_worlds": list(changed_worlds), "changed_seeds": list(changed_seeds),
            "control_worlds": list(control_worlds), "control_seeds": list(control_seeds),
            "learn": learn, "task_count": task_count,
            "change_task_counts": list(change_task_counts), "workers": workers,
            "execution": "independent world worker processes; fresh state per run",
            "split": "val", "test_refused": True},
        "rows": rows, "summary": summary, "decision": decision,
        "peak_rss_note": "process high-water mark, shared across rows"}


def aggregate_alerts(alerts, gap=AGGREGATION_GAP):
    """Merge nearby same-signal alerts, never across different runs."""
    groups = defaultdict(list)
    for alert in alerts:
        has_run = any(key in alert for key in ("run", "world", "resident"))
        identity = ((alert.get("run"), alert.get("world"), alert.get("resident"))
                    if has_run else None)
        groups[(identity, alert["signal"])].append(alert)
    events = []
    for identity, signal in sorted(
            groups, key=lambda item: (item[0] is not None, repr(item[0]), item[1])):
        current = None
        ordered = sorted(groups[(identity, signal)],
                         key=lambda alert: (alert["tick_range"][0], alert["tick_range"][1]))
        for alert in ordered:
            start, end = alert["tick_range"]
            if current is not None and start - current["tick_range"][1] <= gap:
                current["tick_range"][1] = max(current["tick_range"][1], end)
                current["raw_alerts"] += 1
                current["max_statistic"] = max(current["max_statistic"],
                                               alert["statistic"])
            else:
                current = {"signal": signal, "method": alert["method"],
                           "tick_range": [start, end], "raw_alerts": 1,
                           "first_tick_range": [start, end],
                           "max_statistic": alert["statistic"],
                           "threshold": alert["threshold"]}
                if identity is not None:
                    current.update(run=identity[0], world=identity[1],
                                   resident=identity[2])
                events.append(current)
    return events


def rate_per_1000(events, ticks, z=1.96):
    """Rate per 1000 ticks with an approximate Wilson interval for independent trials."""
    if ticks <= 0:
        return {"events": events, "ticks": ticks, "rate": None, "ci95": None}
    p = events / ticks
    denom = 1.0 + z * z / ticks
    center = (p + z * z / (2.0 * ticks)) / denom
    half = z * math.sqrt(p * (1.0 - p) / ticks + z * z / (4.0 * ticks * ticks)) / denom
    return {"events": events, "ticks": ticks,
            "rate": round(1000.0 * p, 3),
            "ci95": [round(1000.0 * max(0.0, center - half), 3),
                     round(1000.0 * (center + half), 3)]}


def bootstrap_rate_per_1000(run_events, run_ticks, resamples=2000, seed=0):
    """Pooled rate per 1000 ticks with a run-level bootstrap percentile interval."""
    if not run_events or len(run_events) != len(run_ticks):
        return {"events": 0, "ticks": 0, "runs": 0, "rate": None,
                "ci95": None, "ci_method": "run bootstrap 95%"}
    events, ticks = sum(run_events), sum(run_ticks)
    if ticks <= 0:
        return {"events": events, "ticks": ticks, "runs": len(run_events),
                "rate": None, "ci95": None, "ci_method": "run bootstrap 95%"}
    rng = random.Random(seed)
    rates = []
    count = len(run_events)
    for _ in range(resamples):
        sampled_events = sampled_ticks = 0
        for _ in range(count):
            position = rng.randrange(count)
            sampled_events += run_events[position]
            sampled_ticks += run_ticks[position]
        rates.append(1000.0 * sampled_events / sampled_ticks)
    rates.sort()
    low = rates[int(0.025 * (resamples - 1))]
    high = rates[int(0.975 * (resamples - 1))]
    return {"events": events, "ticks": ticks, "runs": count,
            "rate": round(1000.0 * events / ticks, 3),
            "ci95": [round(low, 3), round(high, 3)],
            "ci_method": "run bootstrap 95% percentile over independent runs"}


def _behavior_signature(extracted):
    """Behavioral evidence fingerprint used to avoid triple-weighting duplicate runs."""
    return tuple((name, tuple((item["tick"], json.dumps(item["value"], sort_keys=True))
                              for item in extracted["signals"][name]))
                 for name in SIGNALS)


def evidence_review(records):
    """Summarise extracted resident evidence per run, aggregated only after each run."""
    groups = split_runs(records)
    if not groups:
        groups = {None: list(records)}
    evidence = {name: {"samples": 0, "seqs": [], "tick_range": None} for name in SIGNALS}
    pairing = {key: 0 for key in ("predictions", "matched", "superseded", "gap_cleared",
                                  "unmatched_outcomes", "unconsumed")}
    gaps, missing, runs = [], [], []
    resident_events = evaluator_ignored = 0
    gap_map = (_analysis_gaps(records, groups) if groups != {None: list(records)}
               else {})
    for key, items in groups.items():
        extracted = extract_evidence(
            items, gaps=(gap_map.get(key, []) if key else None))
        run_resident = sum(1 for r in items if r.get("kind") == "event"
                           and r.get("view") == "resident")
        run_gaps_list = [list(gap) for gap in extracted["gaps"]]
        gaps.extend(run_gaps_list)
        missing.extend(extracted["missing"])
        resident_events += run_resident
        evaluator_ignored += extracted["evaluator_ignored"]
        for name in SIGNALS:
            run_items = extracted["signals"][name]
            entry = evidence[name]
            entry["samples"] += len(run_items)
            entry["seqs"].extend(item["seq"] for item in run_items)
            if run_items:
                lo, hi = _ticks(run_items)
                if entry["tick_range"] is None:
                    entry["tick_range"] = [lo, hi]
                else:
                    entry["tick_range"] = [min(entry["tick_range"][0], lo),
                                           max(entry["tick_range"][1], hi)]
        for name, value in extracted["pairing"].items():
            pairing[name] = pairing.get(name, 0) + value
        if key is not None:
            run_key = {"run": key[0], "world": key[1], "resident": key[2]}
            runs.append(dict(
                run_key, records=run_resident, resident_events=run_resident,
                evaluator_ignored=extracted["evaluator_ignored"],
                gaps=len(run_gaps_list), missing=len(extracted["missing"]),
                samples={name: len(extracted["signals"][name]) for name in SIGNALS}))
    return {"records": len(records), "resident_events": resident_events,
            "evaluator_ignored": evaluator_ignored, "gaps": gaps,
            "missing": missing, "evidence": evidence, "pairing": pairing, "runs": runs}


_ITEM, _OUT_RESULT = [0, 1, 0, 0], [0, 0]
_RESULT_A, _RESULT_B = [0, 0], [1, 0]
_RESULT_CHANGED, _RESULT_RARE = [1, 1], [9, 9]
KIND_SIGNAL = {"environment": "environment", "action": "action_distribution",
               "prediction": "prediction_quality", "success": "skill_success"}


def _changed_count(window, magnitude):
    return max(0, min(window, int(round(window * magnitude))))


def _phase_arrays(phase, target, changed, onset, magnitude, noise, rare,
                  spread, window, rng):
    active = changed and phase >= onset
    mode = {kind: bool(active and KIND_SIGNAL[kind] == target)
            for kind in ("environment", "action", "prediction", "success")}
    results = [list(_RESULT_A if i % 2 == 0 else _RESULT_B) for i in range(window)]
    if rare:
        results[0] = list(_RESULT_RARE)
    if mode["environment"]:
        for i in range(_changed_count(window, magnitude)):
            results[i] = list(_RESULT_CHANGED)
    rng.shuffle(results)
    actions = [i for i in range(window)] if spread else [i % 2 for i in range(window)]
    if mode["action"]:
        if spread:
            half = window // 2
            actions = [i for i in range(half) for _ in (0, 1)]
            actions += [half] * (window - len(actions))
        else:
            for i in range(_changed_count(window, magnitude)):
                actions[i] = 2
    rng.shuffle(actions)
    correct = [i >= _changed_count(window, magnitude)
               if mode["prediction"] else True for i in range(window)]
    rng.shuffle(correct)
    success = [i >= _changed_count(window, magnitude)
               if mode["success"] else True for i in range(window)]
    rng.shuffle(success)
    if noise:
        for i in range(window):
            if results[i] in (_RESULT_A, _RESULT_B) and rng.random() < noise:
                results[i] = list(_RESULT_B if results[i] == _RESULT_A else _RESULT_A)
            if actions[i] in (0, 1) and rng.random() < noise:
                actions[i] = 1 - actions[i]
            if rng.random() < noise:
                correct[i] = not correct[i]
            if rng.random() < noise:
                success[i] = not success[i]
    return results, actions, correct, success


def synthetic_trace(kind, *, changed=True, seed=0, window=10, phases=6,
                    onset=2, magnitude=1.0, noise=0.0, rare=0, spread=False,
                    missing=False, missing_phase=2):
    """Build a contract-valid synthetic trace with controlled signal changes."""
    if kind not in KIND_SIGNAL:
        raise ValueError(f"unknown synthetic kind {kind!r}")
    if window < 1 or phases < 2 or onset < 0 or missing_phase < 0:
        raise ValueError("invalid synthetic trace dimensions")
    if not 0.0 <= noise <= 1.0:
        raise ValueError("noise must be between 0 and 1")
    target = KIND_SIGNAL[kind]
    rare_count = int(rare) if rare else 0
    rare_phases = set(range(2, phases, 2)[:rare_count])
    rng = random.Random(seed)
    planned = [_phase_arrays(phase, target, changed, onset, magnitude, noise,
                             phase in rare_phases, spread, window, rng)
               for phase in range(phases)]
    buffer = io.StringIO()
    writer = trace.TraceWriter(buffer, f"synthetic-{kind}", "synthetic:val",
                               "analyst-synth", clock=None, model="synthetic-v1")
    drop_tick = missing_phase * window + window // 2 if missing else None
    for tick in range(phases * window):
        phase, index = tick // window, tick % window
        results, actions, correct, success = planned[phase]
        result, action = results[index], actions[index]
        prediction = list(result) if correct[index] else [1 - x for x in result]
        goal = list(_OUT_RESULT) if success[index] else [1, 0]
        writer.event("prediction", tick,
                     {"item": _ITEM, "op": 0, "prediction": prediction})
        if tick == drop_tick:
            writer.gap(tick, "dropped", missing=2, view="resident")
        writer.event("observed", tick,
                     {"item": _ITEM, "op": 0, "result": result})
        writer.event("action", tick,
                     {"item": _ITEM, "goal": goal, "action": action,
                      "proposed": action, "forced": False})
        writer.event("outcome", tick,
                     {"item": _ITEM, "op": action, "result": list(_OUT_RESULT)})
    return trace.read_jsonl(buffer.getvalue().splitlines())


def _peak_rss_kib():
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def pilot_report():
    """Run synthetic scenarios and real `val` fixtures, returning metrics for both methods."""
    window = 10
    scenarios = [
        # name, kind, changed, seed, expected_signal, onset, options
        ("environment_change", "environment", True, 0, "environment", 2, {}),
        ("action_change", "action", True, 1, "action_distribution", 2, {}),
        ("prediction_change", "prediction", True, 2, "prediction_quality", 2, {}),
        ("success_change", "success", True, 3, "skill_success", 2, {}),
        ("unchanged_stochastic_0", "environment", False, 0, None, 2, {}),
        ("unchanged_stochastic_1", "environment", False, 7, None, 2, {}),
        ("rare_event", "environment", False, 5, None, 2, {"rare": 1}),
        ("rare_events_multiple", "environment", False, 11, None, 2,
         {"rare": 2, "phases": 8}),
        ("missing_data", "environment", False, 4, None, 2, {"missing": True}),
        ("missing_baseline", "environment", False, 10, None, 2,
         {"missing": True, "missing_phase": 0}),
        ("near_threshold_above", "prediction", True, 6, "prediction_quality", 2,
         {"magnitude": 0.3}),
        ("near_threshold_below", "environment", True, 8, None, 2,
         {"magnitude": 0.1}),
        ("action_spread_change", "action", True, 12, "action_distribution", 2,
         {"spread": True}),
        ("noisy_unchanged_long", "environment", False, 9, None, 2,
         {"noise": 0.05, "phases": 12}),
        ("held_out_change", "action", True, 101, "action_distribution", 3,
         {"magnitude": 0.5, "phases": 8}),
        ("held_out_unchanged", "environment", False, 103, None, 2, {"phases": 10}),
    ]
    built = []
    for name, kind, changed, seed, expected, onset, options in scenarios:
        records = synthetic_trace(kind, changed=changed, seed=seed, window=window,
                                  onset=onset, **options)
        change_tick = onset * window if changed else None
        built.append((name, kind, changed, expected, change_tick, records))
    methods = {}
    for method in ("effect", "count"):
        started = time.process_time_ns()
        false_alarms = missed_events = near = 0
        delays, effects, per_scenario, confidence = [], [], [], Counter()
        calibration_points = []
        for name, kind, changed, expected, change_tick, records in built:
            report = _detect(records, method=method, window=window, baseline_windows=1,
                             threshold=DEFAULT_THRESHOLD, persist=DEFAULT_PERSIST)
            calibration_details = []
            _detect(records, method=method, window=window, baseline_windows=1,
                    threshold=DEFAULT_THRESHOLD, persist=DEFAULT_PERSIST,
                    collect=calibration_details, all_alerts=True)
            for detail in calibration_details:
                truth = bool(changed and detail["signal"] == KIND_SIGNAL[kind]
                             and detail["tick_range"][0] >= change_tick)
                calibration_points.append((detail["score"], truth))
            matched = ([a for a in report["alerts"] if a["signal"] == expected]
                       if expected else [])
            extra = ([a for a in report["alerts"] if a["signal"] != expected]
                     if expected else list(report["alerts"]))
            missed = int(bool(expected and not matched))
            delay = (matched[0]["tick_range"][1] - change_tick) if matched else None
            if delay is not None:
                delays.append(delay)
            for alert in report["alerts"]:
                confidence[alert["confidence"]] += 1
                effects.append(alert["effect"])
                near += int(alert["effect"] - DEFAULT_THRESHOLD < 0.1)
            false_alarms += len(extra)
            missed_events += missed
            per_scenario.append({
                "name": name, "expected_signal": expected, "missed": missed,
                "false_alarms": len(extra), "delay_ticks": delay,
                "unavailable": len(report["unavailable"]),
                "alerts": [{"signal": a["signal"], "tick_range": a["tick_range"],
                            "score": a["score"], "confidence": a["confidence"],
                            "effect": a["effect"]}
                           for a in report["alerts"]],
            })
        cpu_us = (time.process_time_ns() - started) / 1000.0
        methods[method] = {
            "metrics": {
                "scenarios": len(scenarios), "false_alarms": false_alarms,
                "missed_events": missed_events, "delay_ticks": delays,
                "mean_delay_ticks": (sum(delays) / len(delays)) if delays else None,
                "uncertainty": {"confidence_counts": dict(confidence),
                                "mean_effect": (sum(effects) / len(effects))
                                if effects else None,
                                "alerts_near_threshold": near},
                "score_calibration": calibration_table(calibration_points),
                "cpu_us": round(cpu_us, 2), "peak_rss_kib": _peak_rss_kib(),
            },
            "scenarios": per_scenario,
        }
    real = {}
    for name in ("i0_demo", "e3a_demo"):
        records = trace.load_jsonl(FIXTURES / f"{name}.jsonl")
        report = detect_changes(records, window=10, baseline_windows=1)
        real[name] = {"review": evidence_review(records),
                      "alerts": report["alerts"],
                      "unavailable": report["unavailable"],
                      "signals": report["signals"]}
    return {"split": "val+synthetic",
            "config": {"window": window, "baseline_windows": 1,
                       "threshold": DEFAULT_THRESHOLD, "persist": DEFAULT_PERSIST},
            "methods": methods, "real": real}


def _long_analysis(records, metadata, method):
    started = time.process_time_ns()
    report = _detect(records, method=method, window=DEFAULT_WINDOW,
                     baseline_windows=DEFAULT_BASELINE, threshold=DEFAULT_THRESHOLD,
                     persist=DEFAULT_PERSIST, all_alerts=True)
    cpu_us = (time.process_time_ns() - started) / 1000.0
    alerts = report["alerts"]
    changes = sorted(metadata.get("change_ticks") or [])
    relevant = set(metadata.get("affected_signals") or SIGNALS)
    artifacts = set(metadata.get("artifact_signals") or [])
    false_alarms = missed = delay = None
    crossing, detected_signals, missed_signals, false_alarm_counts = [], [], [], {}
    second_change_signals = []
    if changes:
        boundary = changes[0]
        before = [a for a in alerts if a["tick_range"][1] < boundary]
        after = [a for a in alerts if a["tick_range"][0] >= boundary
                 and a["signal"] in relevant]
        crossing = [a for a in alerts
                    if a["tick_range"][0] < boundary <= a["tick_range"][1]]
        false_alarms, missed = len(before), int(not after)
        false_alarm_counts = dict(Counter(a["signal"] for a in before))
        detected_signals = sorted({a["signal"] for a in after})
        missed_signals = sorted(relevant - set(detected_signals))
        if len(changes) > 1:
            second_change_signals = sorted(
                {a["signal"] for a in alerts if a["tick_range"][0] >= changes[1]})
        delay = min(a["tick_range"][1] - boundary for a in after) if after else None
    reasons = Counter(item["reason"] for item in report["unavailable"])
    return {
        "method": method, "false_alarms": false_alarms, "missed": missed,
        "false_alarm_counts": false_alarm_counts,
        "missed_signals": missed_signals, "artifact_signals": sorted(artifacts),
        "delay_ticks": delay, "primary_change_tick": changes[0] if changes else None,
        "change_ticks": changes, "relevant_signals": sorted(relevant),
        "boundary_crossing_alerts": len(crossing),
        "detected_signals": detected_signals,
        "second_change_signals": second_change_signals,
        "alerts": [
            {"signal": a["signal"], "score": a["score"], "effect": a["effect"],
             "statistic": a["statistic"], "confidence": a["confidence"],
             "tick_range": a["tick_range"]} for a in alerts],
        "signals": report["signals"], "unavailable": len(report["unavailable"]),
        "unavailable_reasons": dict(reasons), "cpu_us": round(cpu_us, 2),
    }


def long_report(runs_dir=Path("lab/runs"), seeds=(0, 1, 2), e5a_seeds=(0, 1, 2),
                i0_task_counts=(120, 120, 160), e5a_episodes=40, i0_learn=32):
    """Run real long I0 and E5a `val` traces through both detectors; per-seed rows."""
    from . import trace_adapters
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        path = runs_dir / f"obs005-long-i0-seed{seed}.jsonl"
        started = time.process_time_ns()
        meta = trace_adapters.write_i0_long_trace(
            path, split="val", index=0, seed=seed, learn=i0_learn,
            task_counts=i0_task_counts)
        generation_us = (time.process_time_ns() - started) / 1000.0
        records = trace.load_jsonl(path)
        review = evidence_review(records)
        analysis = {method: _long_analysis(records, meta, method)
                    for method in ("effect", "count")}
        stats = meta["stats"]
        rows.append({
            "trace": "i0_long", "agent": "i0_context", "seed": seed,
            "ticks": meta["ticks"], "records": len(records),
            "task_counts": meta["task_counts"], "solved": meta["solved"],
            "experiences": {"lived": stats["lived"], "delivered": stats["delivered"],
                            "replays": 0},
            "updates": stats["updates"],
            "predictions": review["pairing"]["predictions"],
            "pairing": review["pairing"], "evaluator_ignored": review["evaluator_ignored"],
            "evidence_samples": {name: review["evidence"][name]["samples"]
                                 for name in SIGNALS},
            "change_ticks": meta["change_ticks"],
            "generation_cpu_us": round(generation_us, 2), "analysis": analysis,
            "memory": {"model": meta["memory"], "trace_bytes": path.stat().st_size,
                       "peak_rss_kib": _peak_rss_kib()},
        })
    for seed in e5a_seeds:
        path = runs_dir / f"obs005-long-e5a-seed{seed}.jsonl"
        started = time.process_time_ns()
        result = trace_adapters.write_e5a_trace(
            path, size=9, split="val", episodes=e5a_episodes, agent="random", seed=seed)
        generation_us = (time.process_time_ns() - started) / 1000.0
        records = trace.load_jsonl(path)
        review = evidence_review(records)
        counts = Counter(r["type"] for r in records
                         if r["kind"] == "event" and r["view"] == "resident")
        metadata = {"change_ticks": []}
        analysis = {method: _long_analysis(records, metadata, method)
                    for method in ("effect", "count")}
        rows.append({
            "trace": "e5a_long", "agent": "random", "seed": seed,
            "episodes": e5a_episodes,
            "ticks": max(r["tick"] for r in records) + 1, "records": len(records),
            "experiences": {"actions": counts["action"], "observed": counts["observed"],
                            "outcomes": counts["outcome"], "replays": 0},
            "updates": 0, "predictions": review["pairing"]["predictions"],
            "pairing": review["pairing"], "evaluator_ignored": review["evaluator_ignored"],
            "evidence_samples": {name: review["evidence"][name]["samples"]
                                 for name in SIGNALS},
            "change_ticks": [], "e5a_result": {
                "success": result.success, "mean_ticks": result.ticks,
                "out_of_view": result.out_of_view},
            "generation_cpu_us": round(generation_us, 2), "analysis": analysis,
            "memory": {"trace_bytes": path.stat().st_size,
                       "peak_rss_kib": _peak_rss_kib()},
        })
    pilot = pilot_report()
    return {
        "split": "val",
        "config": {"window": DEFAULT_WINDOW, "baseline_windows": DEFAULT_BASELINE,
                   "threshold": DEFAULT_THRESHOLD, "persist": DEFAULT_PERSIST,
                   "i0_task_counts": list(i0_task_counts), "i0_learn": i0_learn,
                   "e5a_episodes": e5a_episodes, "seeds": list(seeds),
                   "e5a_seeds": list(e5a_seeds)},
        "peak_rss_note": "process high-water mark, shared across rows",
        "rows": rows,
        "calibration": {method: pilot["methods"][method]["metrics"]["score_calibration"]
                        for method in ("effect", "count")},
    }


def write_i0_change_free_trace(path, *, split="val", index=0, seed=0, learn=32,
                               task_count=120):
    """Write a real I0 val/train trace with one fixed rule set and no change phase."""
    from . import skill, skill_context, skill_i0, skill_tasks, trace_adapters
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'; the test split is refused")
    if learn < 0 or task_count < 0:
        raise ValueError("learn and task_count must be non-negative")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    env = skill.world(split, index)
    stream = skill_context._streams(split, index, learn, 1)[0]
    tasks = skill_tasks.tasks(split, index, skill_i0.DEPTH, task_count, env=env)
    reverse = skill_i0._reverse(env)
    started = time.process_time_ns()
    with path.open("w", encoding="utf-8") as handle:
        writer = trace.TraceWriter(handle, f"i0-change-free-{seed}", f"{split}:{index}",
                                   "i0-context", clock=None, model="i0-context")
        trace_adapters.trace_i0_world(env, writer, tick=0)
        tracer = trace_adapters.I0Trace(writer)
        raw = skill_i0.I0Agent(tracer.wrap_model(skill_context.ContextAgent(seed)),
                               seed=seed, budget=skill_i0.BUDGET)
        agent, meter = tracer.wrap_agent(raw), []
        skill_i0._observe_stream(agent, env, stream, meter)
        solved = sum(int(skill_i0._play_task(agent, env, task, reverse, True, meter)["solved"])
                     for task in tasks)
    generation_us = (time.process_time_ns() - started) / 1000.0
    return {"split": split, "world": index, "seed": seed, "ticks": tracer.tick,
            "task_count": len(tasks), "solved": solved, "change_ticks": [],
            "stats": dict(raw.stats), "memory": skill_context.memory(raw.model.model),
            "generation_cpu_us": round(generation_us, 2)}


def _calibration_detect(extracted, threshold, *, window, baseline_windows, allowance,
                        baseline_mode, aggregation_gap):
    started = time.process_time_ns()
    report = _cusum_extracted(extracted, threshold=threshold, window=window,
                              baseline_windows=baseline_windows, allowance=allowance,
                              all_alerts=True, baseline_mode=baseline_mode)
    cpu_us = (time.process_time_ns() - started) / 1000.0
    return report, aggregate_alerts(report["alerts"], aggregation_gap), round(cpu_us, 2)


def _rate_summary(runs, ticks, threshold, baseline_windows, baseline_mode,
                  total_rows, unique_runs, raw_alerts, by_signal_runs):
    overall = bootstrap_rate_per_1000(runs, ticks)
    return {
        "threshold": threshold, "baseline_windows": baseline_windows,
        "baseline_mode": baseline_mode, "raw_alerts": raw_alerts,
        "events": sum(runs), "ticks": sum(ticks), "runs": total_rows,
        "unique_runs": unique_runs, "rate_per_1000": overall["rate"],
        "ci95": overall["ci95"], "ci_method": overall["ci_method"],
        "by_signal": {signal: bootstrap_rate_per_1000(
            by_signal_runs[signal], ticks) for signal in SIGNALS},
    }


def calibration_report(runs_dir=Path("lab/runs"), train_worlds=(0, 1, 2, 3),
                       train_seeds=(0, 1, 2), val_worlds=tuple(range(20)),
                       val_seeds=(0,), changed_worlds=tuple(range(10)),
                       changed_seeds=(0,), learn=32, task_count=120,
                       change_task_counts=(120, 120, 160), window=DEFAULT_WINDOW,
                       baseline_windows=4, allowance=CUSUM_ALLOWANCE,
                       target_rate=DETECTOR_TARGET_RATE,
                       aggregation_gap=AGGREGATION_GAP,
                       grid=CALIBRATION_CUSUM_GRID,
                       control_threshold=30.0, control_baseline_windows=1):
    """Calibrate stable-baseline CUSUM against current CUSUM on more independent worlds."""
    from . import trace_adapters
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    grid = tuple(grid)
    if not grid or window < 1 or baseline_windows < 1 or control_baseline_windows < 1:
        raise ValueError("invalid calibration parameters")
    train, train_seen = [], {}
    for world in train_worlds:
        for seed in train_seeds:
            path = runs_dir / f"obs-calibration-train-w{world}-s{seed}.jsonl"
            meta = write_i0_change_free_trace(path, split="train", index=world, seed=seed,
                                              learn=learn, task_count=task_count)
            records = trace.load_jsonl(path)
            extracted = extract_evidence(records)
            signature = _behavior_signature(extracted)
            duplicate_of = train_seen.get(signature)
            if duplicate_of is None:
                train_seen[signature] = [world, seed]
            train.append({"meta": meta, "world": world, "seed": seed, "records": len(records),
                          "extracted": extracted, "trace_bytes": path.stat().st_size,
                          "duplicate_of": list(duplicate_of) if duplicate_of else None})
    unique_train = [entry for entry in train if entry["duplicate_of"] is None]
    candidates = []
    for threshold in grid:
        event_counts, ticks_total = Counter(), 0
        for entry in unique_train:
            ticks_total += entry["meta"]["ticks"]
            _, events, _ = _calibration_detect(
                entry["extracted"], threshold, window=window,
                baseline_windows=baseline_windows, allowance=allowance,
                baseline_mode="window_median", aggregation_gap=aggregation_gap)
            for event in events:
                event_counts[event["signal"]] += 1
        total_events = sum(event_counts.values())
        candidates.append({
            "threshold": threshold, "events": total_events, "ticks": ticks_total,
            "rate_per_1000": round(1000.0 * total_events / ticks_total, 3)
            if ticks_total else None,
            "by_signal": dict(event_counts)})
    selected = next((item for item in candidates
                     if item["rate_per_1000"] is not None
                     and item["rate_per_1000"] <= target_rate), candidates[-1])
    stable_threshold = selected["threshold"]
    control_counts, control_ticks = Counter(), 0
    for entry in unique_train:
        control_ticks += entry["meta"]["ticks"]
        _, events, _ = _calibration_detect(
            entry["extracted"], control_threshold, window=window,
            baseline_windows=control_baseline_windows, allowance=allowance,
            baseline_mode="mean", aggregation_gap=aggregation_gap)
        for event in events:
            control_counts[event["signal"]] += 1
    train_selection = {
        "stable": {
            "threshold": stable_threshold, "events": selected["events"],
            "ticks": selected["ticks"], "runs": len(train),
            "unique_runs": len(unique_train),
            "rate_per_1000": selected["rate_per_1000"],
            "by_signal": selected["by_signal"], "grid": candidates},
        "control": {
            "threshold": control_threshold,
            "baseline_windows": control_baseline_windows, "baseline_mode": "mean",
            "events": sum(control_counts.values()), "ticks": control_ticks,
            "runs": len(train), "unique_runs": len(unique_train),
            "rate_per_1000": round(1000.0 * sum(control_counts.values()) / control_ticks, 3)
            if control_ticks else None,
            "by_signal": dict(control_counts)},
    }
    config = {
        "window": window, "baseline_windows": baseline_windows,
        "stable_baseline_mode": "window_median", "allowance_sigma": allowance,
        "control_baseline_windows": control_baseline_windows,
        "control_baseline_mode": "mean", "control_threshold": control_threshold,
        "target_rate_per_1000": target_rate, "aggregation_gap_ticks": aggregation_gap,
        "threshold_grid": list(grid), "thresholds": {
            "stable": stable_threshold, "control": control_threshold},
        "train_worlds": list(train_worlds), "train_seeds": list(train_seeds),
        "val_worlds": list(val_worlds), "val_seeds": list(val_seeds),
        "changed_worlds": list(changed_worlds), "changed_seeds": list(changed_seeds),
        "learn": learn, "task_count": task_count,
        "change_task_counts": list(change_task_counts),
        "relevant_signals": ["prediction_quality", "skill_success"],
        "artifact_signals": ["environment"], "split": "train+val",
        "cpu_scope": "detector only on already extracted resident evidence",
    }
    val_rows, val_seen = [], {}
    val_totals = {method: {"runs": [], "raw": 0, "by_signal": {s: [] for s in SIGNALS}}
                  for method in ("stable", "control")}
    val_ticks = []
    for world in val_worlds:
        for seed in val_seeds:
            path = runs_dir / f"obs-calibration-val-w{world}-s{seed}.jsonl"
            meta = write_i0_change_free_trace(path, split="val", index=world, seed=seed,
                                              learn=learn, task_count=task_count)
            records = trace.load_jsonl(path)
            started = time.process_time_ns()
            extracted = extract_evidence(records)
            extract_us = round((time.process_time_ns() - started) / 1000.0, 2)
            signature = _behavior_signature(extracted)
            duplicate_of = val_seen.get(signature)
            unique = duplicate_of is None
            if unique:
                val_seen[signature] = [world, seed]
                val_ticks.append(meta["ticks"])
            row = _run_row(meta, extracted, len(records), path.stat().st_size)
            row["duplicate_of"] = list(duplicate_of) if duplicate_of else None
            row["extract_cpu_us"] = extract_us
            row["analysis"] = {}
            settings = {"stable": (stable_threshold, baseline_windows, "window_median"),
                        "control": (control_threshold, control_baseline_windows, "mean")}
            for method, (threshold, windows, mode) in settings.items():
                report, events, cpu_us = _calibration_detect(
                    extracted, threshold, window=window, baseline_windows=windows,
                    allowance=allowance, baseline_mode=mode,
                    aggregation_gap=aggregation_gap)
                counts = Counter(event["signal"] for event in events)
                row["analysis"][method] = {
                    "threshold": threshold, "events": len(events),
                    "raw_alerts": len(report["alerts"]),
                    "events_by_signal": dict(counts),
                    "event_ranges": [[event["signal"], event["tick_range"]]
                                     for event in events],
                    "cpu_us": cpu_us}
                if unique:
                    totals = val_totals[method]
                    totals["runs"].append(len(events))
                    totals["raw"] += len(report["alerts"])
                    for signal in SIGNALS:
                        totals["by_signal"][signal].append(counts.get(signal, 0))
            val_rows.append(row)
    val_summary = {
        method: _rate_summary(
            val_totals[method]["runs"], val_ticks,
            stable_threshold if method == "stable" else control_threshold,
            baseline_windows if method == "stable" else control_baseline_windows,
            "window_median" if method == "stable" else "mean",
            len(val_rows), len(val_ticks), val_totals[method]["raw"],
            val_totals[method]["by_signal"])
        for method in ("stable", "control")
    }
    changed_rows = []
    for world in changed_worlds:
        for seed in changed_seeds:
            path = runs_dir / f"obs-calibration-changed-w{world}-s{seed}.jsonl"
            started = time.process_time_ns()
            meta = trace_adapters.write_i0_long_trace(
                path, split="val", index=world, seed=seed, learn=learn,
                task_counts=change_task_counts)
            meta["generation_cpu_us"] = round((time.process_time_ns() - started) / 1000.0, 2)
            records = trace.load_jsonl(path)
            started = time.process_time_ns()
            extracted = extract_evidence(records)
            extract_us = round((time.process_time_ns() - started) / 1000.0, 2)
            row = _run_row(meta, extracted, len(records), path.stat().st_size)
            row.update(task_counts=meta["task_counts"], solved=meta["solved"],
                       change_ticks=meta["change_ticks"], extract_cpu_us=extract_us,
                       analysis={})
            changes = sorted(meta.get("change_ticks") or [])
            relevant = sorted(set(meta.get("affected_signals") or SIGNALS))
            settings = {"stable": (stable_threshold, baseline_windows, "window_median"),
                        "control": (control_threshold, control_baseline_windows, "mean")}
            for method, (threshold, windows, mode) in settings.items():
                report, events, cpu_us = _calibration_detect(
                    extracted, threshold, window=window, baseline_windows=windows,
                    allowance=allowance, baseline_mode=mode,
                    aggregation_gap=aggregation_gap)
                metrics = _long_detector_metrics(events, report["alerts"], meta)
                boundary = changes[0] if changes else None
                delays = {}
                for signal in relevant:
                    after = [event for event in events
                             if boundary is not None and event["tick_range"][0] >= boundary
                             and event["signal"] == signal]
                    delays[signal] = (min(event["first_tick_range"][1] - boundary
                                          for event in after) if after else None)
                metrics.update(
                    threshold=threshold, sensitivity=(len(metrics["detected_signals"])
                                                      / len(relevant)) if relevant else None,
                    delay_by_signal=delays, cpu_us=cpu_us)
                row["analysis"][method] = metrics
            changed_rows.append(row)
    by_world = []
    for world in changed_worlds:
        subset = [row for row in changed_rows if row["world"] == world]
        entry = {"world": world, "runs": len(subset),
                 "seeds": [row["seed"] for row in subset]}
        for method in ("stable", "control"):
            analyses = [row["analysis"][method] for row in subset]
            sensitivities = [item["sensitivity"] for item in analyses
                             if item["sensitivity"] is not None]
            delays = [item["delay_ticks"] for item in analyses
                      if item["delay_ticks"] is not None]
            entry[method] = {
                "false_alarms": sum(item["false_alarms"] or 0 for item in analyses),
                "sensitivity": (sum(sensitivities) / len(sensitivities))
                if sensitivities else None,
                "delay_ticks": (sum(delays) / len(delays)) if delays else None,
                "detected_signals": sorted({s for item in analyses
                                            for s in item["detected_signals"]}),
                "missed_signals": sorted({s for item in analyses
                                          for s in item["missed_signals"]}),
            }
        by_world.append(entry)
    stable_analyses = [row["analysis"]["stable"] for row in changed_rows]
    sensitivities = [item["sensitivity"] for item in stable_analyses
                     if item["sensitivity"] is not None]
    skill_misses = sum(1 for item in stable_analyses
                       if "skill_success" in item["missed_signals"])
    half = len(stable_analyses) / 2.0
    low_sens = sum(1 for value in sensitivities if value < 0.5)
    triggered = bool(stable_analyses) and (low_sens >= half or skill_misses >= half)
    pelt_decision = {
        "triggered": triggered,
        "rule": "sensitivity < 0.5 in >= half of changed worlds OR skill_success missed "
                "in >= half of changed worlds",
        "changed_runs": len(stable_analyses),
        "sensitivity_below_half_runs": low_sens,
        "skill_success_missed_runs": skill_misses,
    }
    return {
        "split": "train+val", "config": config,
        "train_rows": [{"world": entry["world"], "seed": entry["seed"],
                        "ticks": entry["meta"]["ticks"], "records": entry["records"],
                        "duplicate_of": entry["duplicate_of"],
                        "trace_bytes": entry["trace_bytes"]} for entry in train],
        "train_selection": train_selection,
        "val_change_free_summary": val_summary,
        "val_change_free_rows": val_rows,
        "val_changed_rows": changed_rows,
        "changed_by_world": by_world,
        "pelt_decision": pelt_decision,
        "peak_rss_note": "process high-water mark, shared across rows",
    }


def _bootstrap_mean(values, resamples=2000, seed=0):
    if not values:
        return None
    rng, count = random.Random(seed), len(values)
    means = sorted(sum(values[rng.randrange(count)] for _ in range(count)) / count
                   for _ in range(resamples))
    return [round(means[int(0.025 * (resamples - 1))], 4),
            round(means[int(0.975 * (resamples - 1))], 4)]


def _pelt_metrics(events, raw_alerts, meta):
    metrics = _long_detector_metrics(events, raw_alerts, meta)
    changes = sorted(meta.get("change_ticks") or [])
    relevant = sorted(set(meta.get("affected_signals") or SIGNALS))
    boundary = changes[0] if changes else None
    delays = {}
    for signal in relevant:
        after = [event for event in events
                 if boundary is not None and event["tick_range"][0] >= boundary
                 and event["signal"] == signal]
        delays[signal] = (min(event["first_tick_range"][1] - boundary
                              for event in after) if after else None)
    metrics.update(sensitivity=(len(metrics["detected_signals"]) / len(relevant))
                   if relevant else None, delay_by_signal=delays)
    return metrics


def pelt_report(runs_dir=Path("lab/runs"), train_worlds=(0, 1),
                train_seeds=(0, 1), val_worlds=tuple(range(12)),
                val_seeds=(0,), changed_worlds=tuple(range(12, 18)),
                changed_seeds=(0,), learn=32, task_count=120,
                change_task_counts=(120, 120, 160), window=DEFAULT_WINDOW,
                aggregation_gap=AGGREGATION_GAP, penalty_grid=PELT_PENALTY_GRID,
                min_size=PELT_MIN_SIZE, target_rate=PELT_TARGET_RATE):
    """Evaluate offline PELT and online CUSUM controls on real train/val traces."""
    from . import trace_adapters
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    penalty_grid = tuple(float(value) for value in penalty_grid)
    if not penalty_grid or window < 1 or min_size < 1:
        raise ValueError("invalid PELT report parameters")
    stable = dict(ONLINE_STABLE, window=window)
    control = dict(ONLINE_CONTROL, window=window)
    methods = ("stable", "control", "pelt")
    train_entries, train_seen = [], {}
    for world in train_worlds:
        for seed in train_seeds:
            path = runs_dir / f"obs-pelt-train-w{world}-s{seed}.jsonl"
            meta = write_i0_change_free_trace(path, split="train", index=world, seed=seed,
                                              learn=learn, task_count=task_count)
            records = trace.load_jsonl(path)
            extracted = extract_evidence(records)
            signature = _behavior_signature(extracted)
            duplicate_of = train_seen.get(signature)
            if duplicate_of is None:
                train_seen[signature] = [world, seed]
            row = _run_row(meta, extracted, len(records), path.stat().st_size)
            row.update(world=world, seed=seed,
                       duplicate_of=list(duplicate_of) if duplicate_of else None)
            train_entries.append({"meta": meta, "row": row, "extracted": extracted,
                                  "duplicate_of": duplicate_of})
    unique_train = [entry for entry in train_entries if entry["duplicate_of"] is None]
    candidates = []
    for penalty in penalty_grid:
        counts, ticks_total = Counter(), 0
        for entry in unique_train:
            ticks_total += entry["meta"]["ticks"]
            report = _pelt_extracted_report(entry["extracted"], penalty=penalty,
                                            min_size=min_size,
                                            aggregation_gap=aggregation_gap)
            for event in report["events"]:
                counts[event["signal"]] += 1
        total = sum(counts.values())
        candidates.append({"penalty": penalty, "events": total, "ticks": ticks_total,
                           "rate_per_1000": (round(1000.0 * total / ticks_total, 3)
                                             if ticks_total else None),
                           "by_signal": dict(counts)})
    selected = next((item for item in candidates
                     if item["rate_per_1000"] is not None
                     and item["rate_per_1000"] <= target_rate), candidates[-1])
    penalty = selected["penalty"]
    train_selection = {
        "penalty": penalty, "events": selected["events"], "ticks": selected["ticks"],
        "runs": len(train_entries), "unique_runs": len(unique_train),
        "rate_per_1000": selected["rate_per_1000"], "by_signal": selected["by_signal"],
        "grid": candidates, "min_size": min_size, "aggregation_gap": aggregation_gap,
        "target_rate": target_rate}

    def detect(name, extracted, aggregation):
        started = time.process_time_ns()
        if name == "pelt":
            result = _pelt_extracted_report(
                extracted, penalty=penalty, min_size=min_size,
                aggregation_gap=aggregation)
        else:
            settings = stable if name == "stable" else control
            result = _online_extracted_report(
                extracted, threshold=settings["threshold"], window=settings["window"],
                baseline_windows=settings["baseline_windows"],
                allowance=settings["allowance"], baseline_mode=settings["baseline_mode"],
                aggregation_gap=aggregation)
        cpu_us = round((time.process_time_ns() - started) / 1000.0, 2)
        return result, cpu_us

    val_rows, val_seen, val_ticks = [], {}, []
    totals = {name: {"runs": [], "by_signal": {s: [] for s in SIGNALS}, "raw": 0}
              for name in methods}
    for world in val_worlds:
        for seed in val_seeds:
            path = runs_dir / f"obs-pelt-val-w{world}-s{seed}.jsonl"
            meta = write_i0_change_free_trace(path, split="val", index=world, seed=seed,
                                              learn=learn, task_count=task_count)
            records = trace.load_jsonl(path)
            started = time.process_time_ns()
            extracted = extract_evidence(records)
            extract_us = round((time.process_time_ns() - started) / 1000.0, 2)
            signature = _behavior_signature(extracted)
            duplicate_of = val_seen.get(signature)
            unique = duplicate_of is None
            if unique:
                val_seen[signature] = [world, seed]
                val_ticks.append(meta["ticks"])
            row = _run_row(meta, extracted, len(records), path.stat().st_size)
            row.update(world=world, seed=seed, extract_cpu_us=extract_us,
                       duplicate_of=list(duplicate_of) if duplicate_of else None,
                       analysis={})
            for name in methods:
                result, cpu_us = detect(name, extracted, aggregation_gap)
                events = result["events"]
                counts = Counter(event["signal"] for event in events)
                raw = (result["raw_points"] if name == "pelt"
                       else result["raw_alerts"])
                row["analysis"][name] = {
                    "mode": result["mode"], "events": len(events), "raw": raw,
                    "events_by_signal": dict(sorted(counts.items())),
                    "event_ranges": [[event["signal"], event["tick_range"]]
                                     for event in events],
                    "cpu_us": cpu_us}
                if name == "pelt":
                    row["analysis"][name].update(penalty=penalty, min_size=min_size,
                                                 change_point_counts=result[
                                                     "change_point_counts"])
                else:
                    row["analysis"][name]["threshold"] = result["settings"]["threshold"]
                if unique:
                    totals[name]["runs"].append(len(events))
                    totals[name]["raw"] += raw
                    for signal in SIGNALS:
                        totals[name]["by_signal"][signal].append(counts.get(signal, 0))
            val_rows.append(row)
    val_summary = {}
    for name in methods:
        overall = bootstrap_rate_per_1000(totals[name]["runs"], val_ticks)
        extra = ({"penalty": penalty, "min_size": min_size} if name == "pelt"
                 else {"threshold": (stable if name == "stable" else control)["threshold"],
                       "baseline_mode": (stable if name == "stable"
                                         else control)["baseline_mode"],
                       "baseline_windows": (stable if name == "stable"
                                            else control)["baseline_windows"]})
        val_summary[name] = {
            **extra, "method": "pelt" if name == "pelt" else "cusum",
            "raw": totals[name]["raw"], "events": overall["events"],
            "ticks": overall["ticks"], "runs": len(val_rows),
            "unique_runs": len(val_ticks), "rate_per_1000": overall["rate"],
            "ci95": overall["ci95"], "ci_method": overall["ci_method"],
            "by_signal": {signal: bootstrap_rate_per_1000(
                totals[name]["by_signal"][signal], val_ticks) for signal in SIGNALS}}

    changed_rows = []
    for world in changed_worlds:
        for seed in changed_seeds:
            path = runs_dir / f"obs-pelt-changed-w{world}-s{seed}.jsonl"
            started = time.process_time_ns()
            meta = trace_adapters.write_i0_long_trace(
                path, split="val", index=world, seed=seed, learn=learn,
                task_counts=change_task_counts)
            meta["generation_cpu_us"] = round(
                (time.process_time_ns() - started) / 1000.0, 2)
            records = trace.load_jsonl(path)
            started = time.process_time_ns()
            extracted = extract_evidence(records)
            extract_us = round((time.process_time_ns() - started) / 1000.0, 2)
            row = _run_row(meta, extracted, len(records), path.stat().st_size)
            row.update(world=world, seed=seed, task_counts=meta["task_counts"],
                       solved=meta["solved"], change_ticks=meta["change_ticks"],
                       extract_cpu_us=extract_us, analysis={})
            relevant = sorted(set(meta.get("affected_signals") or SIGNALS))
            for name in methods:
                result, cpu_us = detect(name, extracted, aggregation_gap)
                events = result["events"]
                raw_alerts = result["raw_events"] if name == "pelt" else result["alerts"]
                metrics = _pelt_metrics(events, raw_alerts, meta)
                metrics.update(cpu_us=cpu_us, mode=result["mode"],
                               events_by_signal=result["events_by_signal"],
                               raw=result["raw_points"] if name == "pelt"
                               else result["raw_alerts"])
                if name == "pelt":
                    metrics.update(penalty=penalty, min_size=min_size,
                                   change_point_counts=result["change_point_counts"])
                else:
                    metrics.update(threshold=result["settings"]["threshold"],
                                   baseline_windows=result["settings"]["baseline_windows"],
                                   baseline_mode=result["settings"]["baseline_mode"])
                metrics["relevant_signals"] = relevant
                row["analysis"][name] = metrics
            changed_rows.append(row)
    by_world = []
    for world in changed_worlds:
        subset = [row for row in changed_rows if row["world"] == world]
        entry = {"world": world, "runs": len(subset),
                 "seeds": [row["seed"] for row in subset]}
        for name in methods:
            analyses = [row["analysis"][name] for row in subset]
            sensitivities = [item["sensitivity"] for item in analyses
                             if item["sensitivity"] is not None]
            delays = [item["delay_ticks"] for item in analyses
                      if item["delay_ticks"] is not None]
            entry[name] = {
                "false_alarms": sum(item["false_alarms"] or 0 for item in analyses),
                "sensitivity": (sum(sensitivities) / len(sensitivities)
                                if sensitivities else None),
                "delay_ticks": (sum(delays) / len(delays)) if delays else None,
                "detected_signals": sorted({signal for item in analyses
                                            for signal in item["detected_signals"]}),
                "missed_signals": sorted({signal for item in analyses
                                          for signal in item["missed_signals"]})}
        by_world.append(entry)
    changed_summary = {}
    for name in methods:
        analyses = [row["analysis"][name] for row in changed_rows]
        sensitivities = [item["sensitivity"] for item in analyses
                         if item["sensitivity"] is not None]
        delays = [item["delay_ticks"] for item in analyses
                  if item["delay_ticks"] is not None]
        changed_summary[name] = {
            "method": "pelt" if name == "pelt" else "cusum",
            "runs": len(changed_rows),
            "false_alarms": sum(item["false_alarms"] or 0 for item in analyses),
            "sensitivity_mean": (sum(sensitivities) / len(sensitivities)
                                 if sensitivities else None),
            "sensitivity_range": ([min(sensitivities), max(sensitivities)]
                                  if sensitivities else None),
            "sensitivity_ci95": _bootstrap_mean(sensitivities),
            "delay_ticks_mean": (sum(delays) / len(delays)) if delays else None,
            "delay_ticks_range": ([min(delays), max(delays)] if delays else None),
            "delay_ticks_ci95": _bootstrap_mean(delays),
            "delays": delays,
            "detected_worlds": sum(1 for value in sensitivities if value > 0),
            "detected_signals": sorted({signal for item in analyses
                                        for signal in item["detected_signals"]}),
            "missed_signals": sorted({signal for item in analyses
                                      for signal in item["missed_signals"]})}
    return {
        "split": "train+val",
        "config": {
            "window": window, "aggregation_gap_ticks": aggregation_gap,
            "stable": dict(stable), "control": dict(control),
            "pelt": {"penalty_grid": list(penalty_grid), "selected_penalty": penalty,
                     "min_size": min_size, "target_rate_per_1000": target_rate},
            "train_worlds": list(train_worlds), "train_seeds": list(train_seeds),
            "val_worlds": list(val_worlds), "val_seeds": list(val_seeds),
            "changed_worlds": list(changed_worlds), "changed_seeds": list(changed_seeds),
            "learn": learn, "task_count": task_count,
            "change_task_counts": list(change_task_counts),
            "relevant_signals": ["prediction_quality", "skill_success"],
            "artifact_signals": ["environment"],
            "mode_separation": {
                "online": "online_detection_report / _online_extracted_report (CUSUM)",
                "offline": "offline_pelt_report / _pelt_extracted_report (PELT)",
                "state_carried_between_runs": False},
            "cpu_scope": "resident trace generation, extract_evidence and detector CPU separate; "
                         "timings not citable under parallel load",
            "split": "train+val"},
        "train_rows": [entry["row"] for entry in train_entries],
        "train_selection": train_selection,
        "online": {"mode": "online", "method": "cusum",
                   "strong_control": "control (mean, 10-sample baseline, threshold 30.0)",
                   "second_control": "stable (window_median, 4-window baseline, threshold 16.0)",
                   "val_change_free": {name: val_summary[name]
                                       for name in ("stable", "control")},
                   "val_changed": {name: changed_summary[name]
                                   for name in ("stable", "control")}},
        "offline": {"mode": "offline", "method": "pelt",
                    "val_change_free": val_summary["pelt"],
                    "val_changed": changed_summary["pelt"]},
        "val_change_free_rows": val_rows,
        "val_changed_rows": changed_rows,
        "changed_by_world": by_world,
        "peak_rss_note": "process high-water mark, shared across rows"}


def _detector_alerts(extracted, method, threshold, *, window, baseline_windows,
                     persist, all_alerts=True, baseline_mode="mean",
                     allowance=CUSUM_ALLOWANCE):
    if method == "cusum":
        return _cusum_extracted(extracted, threshold=threshold, window=window,
                                baseline_windows=baseline_windows,
                                allowance=allowance, all_alerts=all_alerts,
                                baseline_mode=baseline_mode)
    return _detect(None, method=method, window=window,
                   baseline_windows=baseline_windows, threshold=threshold,
                   persist=persist, all_alerts=all_alerts, extracted=extracted)


def _run_row(meta, extracted, records_count, trace_bytes):
    stats = meta["stats"]
    return {
        "split": meta["split"], "world": meta["world"], "seed": meta["seed"],
        "ticks": meta["ticks"], "records": records_count,
        "experiences": {"lived": stats["lived"], "delivered": stats["delivered"],
                        "replays": 0},
        "updates": stats["updates"], "predictions": stats.get("predictions", 0),
        "generation_cpu_us": meta.get("generation_cpu_us"),
        "pairing": extracted["pairing"],
        "evaluator_ignored": extracted["evaluator_ignored"],
        "evidence_samples": {name: len(extracted["signals"][name]) for name in SIGNALS},
        "memory": {"model": meta.get("memory"), "trace_bytes": trace_bytes,
                   "peak_rss_kib": _peak_rss_kib()},
    }


def _long_detector_metrics(events, raw_alerts, meta):
    changes = sorted(meta.get("change_ticks") or [])
    relevant = set(meta.get("affected_signals") or SIGNALS)
    if not changes:
        return {"false_alarms": None, "missed": None, "delay_ticks": None,
                "detected_signals": [], "missed_signals": sorted(relevant),
                "events": len(events), "raw_alerts": len(raw_alerts),
                "false_alarm_counts": {}, "raw_false_alarm_counts": {},
                "boundary_crossing_events": 0}
    boundary = changes[0]
    before = [event for event in events if event["tick_range"][1] < boundary]
    after = [event for event in events
             if event["tick_range"][0] >= boundary and event["signal"] in relevant]
    crossing = [event for event in events
                if event["tick_range"][0] < boundary <= event["tick_range"][1]]
    raw_before = [alert for alert in raw_alerts if alert["tick_range"][1] < boundary]
    detected = sorted({event["signal"] for event in after})
    return {
        "false_alarms": len(before),
        "raw_false_alarms": len(raw_before),
        "false_alarm_counts": dict(Counter(event["signal"] for event in before)),
        "raw_false_alarm_counts": dict(Counter(a["signal"] for a in raw_before)),
        "missed": int(not after), "delay_ticks":
            min(event["first_tick_range"][1] - boundary for event in after)
            if after else None,
        "detected_signals": detected,
        "missed_signals": sorted(relevant - set(detected)),
        "boundary_crossing_events": len(crossing),
        "events": len(events), "raw_alerts": len(raw_alerts),
        "events_after_change": len([event for event in events
                                    if event["tick_range"][0] >= boundary]),
        "alert_counts_by_signal": dict(Counter(alert["signal"] for alert in raw_alerts)),
    }


def detector_report(runs_dir=Path("lab/runs"), train_worlds=(0, 1, 2, 3),
                    val_worlds=(1, 2, 3, 4), seeds=(0, 1, 2), learn=32,
                    task_count=120, change_seeds=(0, 1, 2),
                    change_task_counts=(120, 120, 160), window=DEFAULT_WINDOW,
                    baseline_windows=DEFAULT_BASELINE, persist=DEFAULT_PERSIST,
                    target_rate=DETECTOR_TARGET_RATE,
                    aggregation_gap=AGGREGATION_GAP, grids=None):
    """Compare window, G-test and CUSUM detectors on independent change-free runs."""
    from . import trace_adapters
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    grids = DETECTOR_GRIDS if grids is None else grids
    train, train_seen = [], {}
    for world in train_worlds:
        for seed in seeds:
            path = runs_dir / f"obs005-detectors-train-w{world}-s{seed}.jsonl"
            meta = write_i0_change_free_trace(path, split="train", index=world,
                                              seed=seed, learn=learn,
                                              task_count=task_count)
            records = trace.load_jsonl(path)
            extracted = extract_evidence(records)
            signature = _behavior_signature(extracted)
            duplicate_of = train_seen.get(signature)
            if duplicate_of is None:
                train_seen[signature] = [world, seed]
            train.append({"meta": meta, "records": len(records),
                          "extracted": extracted,
                          "trace_bytes": path.stat().st_size,
                          "duplicate_of": list(duplicate_of) if duplicate_of else None})
    unique_train = [entry for entry in train if entry["duplicate_of"] is None]
    thresholds, train_selection = {}, {}
    for method in DETECTOR_METHODS:
        grid = grids[method]
        candidates = []
        for threshold in grid:
            event_counts, ticks_total = Counter(), 0
            for entry in unique_train:
                ticks_total += entry["meta"]["ticks"]
                result = _detector_alerts(
                    entry["extracted"], method, threshold, window=window,
                    baseline_windows=baseline_windows, persist=persist)
                for event in aggregate_alerts(result["alerts"], aggregation_gap):
                    event_counts[event["signal"]] += 1
            total_events = sum(event_counts.values())
            candidates.append({
                "threshold": threshold, "events": total_events,
                "ticks": ticks_total,
                "rate_per_1000": round(1000.0 * total_events / ticks_total, 3)
                if ticks_total else None,
                "by_signal": dict(event_counts)})
        selected = next((item for item in candidates
                         if item["rate_per_1000"] is not None
                         and item["rate_per_1000"] <= target_rate), candidates[-1])
        thresholds[method] = selected["threshold"]
        train_selection[method] = {"threshold": selected["threshold"],
                                   "events": selected["events"],
                                   "ticks": selected["ticks"],
                                   "runs": len(train),
                                   "unique_runs": len(unique_train),
                                   "rate_per_1000": selected["rate_per_1000"],
                                   "by_signal": selected["by_signal"],
                                   "grid": candidates}
    val_rows, val_totals = [], {}
    val_run_ticks, val_seen = [], {}
    for method in DETECTOR_METHODS:
        val_totals[method] = {"events": 0, "raw_alerts": 0,
                              "by_signal": Counter(), "runs": [],
                              "runs_by_signal": {signal: [] for signal in SIGNALS}}
    for world in val_worlds:
        for seed in seeds:
            path = runs_dir / f"obs005-detectors-val-w{world}-s{seed}.jsonl"
            meta = write_i0_change_free_trace(path, split="val", index=world,
                                              seed=seed, learn=learn,
                                              task_count=task_count)
            records = trace.load_jsonl(path)
            extracted = extract_evidence(records)
            signature = _behavior_signature(extracted)
            duplicate_of = val_seen.get(signature)
            if duplicate_of is None:
                val_seen[signature] = [world, seed]
                val_run_ticks.append(meta["ticks"])
            unique = duplicate_of is None
            row = _run_row(meta, extracted, len(records), path.stat().st_size)
            row["duplicate_of"] = list(duplicate_of) if duplicate_of else None
            row["analysis"] = {}
            for method in DETECTOR_METHODS:
                started = time.process_time_ns()
                fresh = extract_evidence(records)
                result = _detector_alerts(
                    fresh, method, thresholds[method], window=window,
                    baseline_windows=baseline_windows, persist=persist)
                cpu_us = (time.process_time_ns() - started) / 1000.0
                events = aggregate_alerts(result["alerts"], aggregation_gap)
                counts = Counter(event["signal"] for event in events)
                row["analysis"][method] = {
                    "threshold": thresholds[method],
                    "raw_alerts": len(result["alerts"]), "events": len(events),
                    "events_by_signal": dict(counts),
                    "event_ranges": [[event["signal"], event["tick_range"]]
                                     for event in events],
                    "cpu_us": round(cpu_us, 2)}
                if unique:
                    val_totals[method]["events"] += len(events)
                    val_totals[method]["raw_alerts"] += len(result["alerts"])
                    val_totals[method]["runs"].append(len(events))
                    for signal in SIGNALS:
                        count = counts.get(signal, 0)
                        val_totals[method]["runs_by_signal"][signal].append(count)
                        if count:
                            val_totals[method]["by_signal"][signal] += count
            val_rows.append(row)
    val_summary = {}
    val_unique_ticks = sum(val_run_ticks)
    for method in DETECTOR_METHODS:
        totals = val_totals[method]
        overall = bootstrap_rate_per_1000(totals["runs"], val_run_ticks)
        val_summary[method] = {
            "threshold": thresholds[method],
            "raw_alerts": totals["raw_alerts"],
            "events": totals["events"], "ticks": val_unique_ticks,
            "runs": len(val_rows), "unique_runs": len(val_run_ticks),
            "rate_per_1000": overall["rate"], "ci95": overall["ci95"],
            "ci_method": overall["ci_method"],
            "by_signal": {signal: bootstrap_rate_per_1000(
                totals["runs_by_signal"][signal], val_run_ticks)
                for signal in SIGNALS},
        }
    changed_rows = []
    for seed in change_seeds:
        path = runs_dir / f"obs005-detectors-changed-seed{seed}.jsonl"
        started = time.process_time_ns()
        meta = trace_adapters.write_i0_long_trace(
            path, split="val", index=0, seed=seed, learn=learn,
            task_counts=change_task_counts)
        generation_us = (time.process_time_ns() - started) / 1000.0
        meta["generation_cpu_us"] = round(generation_us, 2)
        records = trace.load_jsonl(path)
        extracted = extract_evidence(records)
        row = _run_row(meta, extracted, len(records), path.stat().st_size)
        row["task_counts"] = meta["task_counts"]
        row["solved"] = meta["solved"]
        row["change_ticks"] = meta["change_ticks"]
        row["analysis"] = {}
        for method in DETECTOR_METHODS:
            started = time.process_time_ns()
            fresh = extract_evidence(records)
            result = _detector_alerts(
                fresh, method, thresholds[method], window=window,
                baseline_windows=baseline_windows, persist=persist)
            cpu_us = (time.process_time_ns() - started) / 1000.0
            events = aggregate_alerts(result["alerts"], aggregation_gap)
            metrics = _long_detector_metrics(events, result["alerts"], meta)
            metrics["cpu_us"] = round(cpu_us, 2)
            metrics["threshold"] = thresholds[method]
            row["analysis"][method] = metrics
        changed_rows.append(row)
    return {
        "split": "train+val",
        "config": {
            "window": window, "baseline_windows": baseline_windows,
            "persist": persist, "target_rate_per_1000": target_rate,
            "aggregation_gap_ticks": aggregation_gap,
            "aggregation_rule": ("same-signal alerts merge when the next starts "
                                 "within gap ticks after the current merged end"),
            "cusum_allowance_sigma": CUSUM_ALLOWANCE,
            "threshold_grids": {method: list(grids[method])
                                for method in DETECTOR_METHODS},
            "thresholds": thresholds,
            "train_worlds": list(train_worlds), "val_worlds": list(val_worlds),
            "seeds": list(seeds), "learn": learn, "task_count": task_count,
            "train_rows": len(train), "train_unique_runs": len(unique_train),
            "val_rows": len(val_rows), "val_unique_runs": len(val_run_ticks),
            "rate_interval": "run-level bootstrap 95% over unique trajectories",
            "cpu_scope": "extract_evidence(records) + detector (same scope as _long_analysis)",
            "change_seeds": list(change_seeds),
            "change_task_counts": list(change_task_counts)},
        "train_selection": train_selection,
        "val_change_free_summary": val_summary,
        "val_change_free_rows": val_rows,
        "val_changed_rows": changed_rows,
        "peak_rss_note": "process high-water mark, shared across rows",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="OBS-005 simple trace analyst")
    parser.add_argument("--trace", type=Path,
                        help="JSONL trace; omit to run the synthetic+val pilot")
    parser.add_argument("--long", action="store_true",
                        help="run the long real I0/E5a val trace experiment")
    parser.add_argument("--detectors", action="store_true",
                        help="compare window, G-test and CUSUM detectors on change-free runs")
    parser.add_argument("--calibration", action="store_true",
                        help="calibrate stable-baseline CUSUM on train/val change-free runs")
    parser.add_argument("--pelt", action="store_true",
                        help="evaluate offline PELT and online CUSUM on real train/val traces")
    parser.add_argument("--signals", action="store_true",
                        help="check semantic signal alignment on changed vs control val worlds")
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel world workers for --signals")
    parser.add_argument("--runs-dir", type=Path, default=Path("lab/runs"))
    parser.add_argument("--method", choices=("effect", "count", "gtest", "cusum"),
                        default="effect")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--baseline", type=int, default=DEFAULT_BASELINE)
    parser.add_argument("--threshold", type=float, default=None,
                        help="method threshold; defaults 0.2 effect/count, 16 gtest, 4 cusum")
    parser.add_argument("--persist", type=int, default=DEFAULT_PERSIST)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    modes = (int(args.long) + int(args.detectors) + int(args.calibration)
             + int(args.pelt) + int(args.signals) + int(args.trace is not None))
    if modes > 1:
        raise SystemExit("choose one of --long, --detectors, --calibration, --pelt, "
                         "--signals or --trace")
    if args.long:
        result = long_report(runs_dir=args.runs_dir)
    elif args.detectors:
        result = detector_report(runs_dir=args.runs_dir)
    elif args.calibration:
        result = calibration_report(runs_dir=args.runs_dir)
    elif args.pelt:
        result = pelt_report(runs_dir=args.runs_dir)
    elif args.signals:
        result = signal_alignment_report(runs_dir=args.runs_dir, workers=args.workers)
    elif args.trace is None:
        result = pilot_report()
    else:
        records = trace.load_jsonl(args.trace)
        if any("test" in str(record.get("world", "")).split(":") for record in records):
            raise SystemExit("test split is refused; use val or synthetic traces")
        threshold = args.threshold
        if threshold is None:
            threshold = (DEFAULT_THRESHOLD if args.method in ("effect", "count")
                         else DEFAULT_GTEST_THRESHOLD if args.method == "gtest"
                         else DEFAULT_CUSUM_THRESHOLD)
        if args.method == "effect":
            result = detect_changes(records, window=args.window,
                                    baseline_windows=args.baseline,
                                    threshold=threshold, persist=args.persist)
        elif args.method == "count":
            result = count_window_control(records, window=args.window,
                                          baseline_windows=args.baseline,
                                          threshold=threshold, persist=args.persist)
        elif args.method == "gtest":
            result = gtest_control(records, window=args.window,
                                   baseline_windows=args.baseline,
                                   threshold=threshold, persist=args.persist)
        else:
            result = cusum_detect(records, window=args.window,
                                  baseline_windows=args.baseline,
                                  threshold=threshold)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
