"""Simple no-AI observation analyst (OBS-005): counters, windows and evidence alerts.

Reads schema v1 trace records, uses resident events only as behavior evidence, ignores evaluator
truth for detection, and reports explicit ``unavailable`` entries for missing or absent data.
The main detector compares window effect sizes to a baseline; ``count_window_control`` is a
simple count/window control over the same extracted evidence.  Stdlib only, no LLM.
"""
from __future__ import annotations
import argparse, io, json, random, time
from collections import Counter, defaultdict, deque
from pathlib import Path
from . import trace

SIGNALS = ("environment", "action_distribution", "prediction_quality", "skill_success")
CATEGORICAL = ("environment", "action_distribution")
DEFAULT_WINDOW, DEFAULT_BASELINE = 10, 1
DEFAULT_THRESHOLD, DEFAULT_PERSIST = 0.2, 2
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
    "sampling uncertainty is not a calibrated probability",
)


def _score(prediction, result):
    if not prediction and not result:
        return 1.0
    if len(prediction) != len(result):
        return 0.0
    return sum(int(a == b) for a, b in zip(prediction, result)) / len(prediction)


def extract_evidence(records):
    """Extract per-signal resident evidence samples plus explicit missing-data markers."""
    gaps = trace.validate(records)
    signals = {name: [] for name in SIGNALS}
    missing, pending, goals, evaluator_ignored = [], defaultdict(deque), {}, 0
    for record in records:
        kind, type_, view, data = (record["kind"], record["type"], record["view"],
                                   record["data"])
        if kind != "event":
            if view == "evaluator":
                evaluator_ignored += 1
            continue
        if view == "evaluator":
            evaluator_ignored += 1
            continue
        seq, tick = record["seq"], record["tick"]
        if type_ == "unavailable":
            what = data.get("what")
            reason = data.get("reason") or what or "unavailable"
            signal = {"prediction": "prediction_quality", "action": "action_distribution",
                      "result": "environment", "observation": "environment",
                      "reward": "skill_success", "outcome": "skill_success"}.get(
                          what, "missing_data")
            text = f"{what}: {reason}" if what and data.get("reason") else str(reason)
            missing.append({"seq": seq, "tick": tick, "reason": text, "signal": signal})
        elif type_ == "prediction":
            if isinstance(data.get("item"), list) and "prediction" in data:
                pending[(tuple(data["item"]), data.get("op"))].append(
                    (seq, list(data["prediction"])))
        elif type_ == "observed":
            if isinstance(data.get("result"), list):
                value = tuple(data["result"])
            elif isinstance(data.get("observation"), list):
                value = tuple(data["observation"])
            else:
                value = None
            if value is not None:
                signals["environment"].append({"seq": seq, "tick": tick, "value": value})
            _match_prediction(signals, pending, data, seq, tick, data.get("result"))
        elif type_ == "outcome":
            result = data.get("result")
            _match_prediction(signals, pending, data, seq, tick, result)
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
    return {"signals": signals, "missing": missing, "gaps": gaps,
            "evaluator_ignored": evaluator_ignored}


def _match_prediction(signals, pending, data, seq, tick, result):
    if not isinstance(result, list) or not isinstance(data.get("item"), list):
        return
    queue = pending.get((tuple(data["item"]), data.get("op")))
    if queue:
        prediction_seq, prediction = queue.popleft()
        signals["prediction_quality"].append(
            {"seq": seq, "tick": tick, "value": _score(prediction, result),
             "prediction_seq": prediction_seq})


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
        "threshold": threshold, "confidence": _confidence(effect, len(items)),
        "evidence_seqs": seqs, "baseline_seqs": bseqs,
        "seq_range": [min(seqs), max(seqs)], "tick_range": list(_ticks(items)),
        "uncertainty": {"samples": len(items), "baseline_samples": len(base_items),
                        "effect": round(effect, 4)},
        "alternative_explanations": list(ALTERNATIVES[signal]),
        "limitations": list(LIMITATIONS),
    }


def _detect(records, *, method, window, baseline_windows, threshold, persist):
    if window < 1 or baseline_windows < 1 or persist < 1:
        raise ValueError("window, baseline_windows and persist must be positive")
    extracted = extract_evidence(records)
    missing = [(lo, hi, f"sequence gap {lo}-{hi}") for lo, hi in extracted["gaps"]]
    missing += [(item["seq"], item["seq"], item["reason"])
                for item in extracted["missing"]]
    alerts, unavailable, summary = [], [], {}
    unavailable += [_unavailable("missing_data", f"sequence gap {lo}-{hi}", (lo, hi))
                    for lo, hi in extracted["gaps"]]
    unavailable += [_unavailable(item.get("signal", "missing_data"), item["reason"],
                                 (item["seq"], item["seq"]),
                                 (item["tick"], item["tick"]), [item["seq"]])
                    for item in extracted["missing"]]
    for signal in SIGNALS:
        samples = extracted["signals"][signal]
        windows = [samples[i:i + window]
                   for i in range(0, len(samples) - window + 1, window)]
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
        streak, analyzed, alerted = [], 0, False
        for win in windows[baseline_windows:]:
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
            statistic = effect if method == "effect" else _count_stat(
                signal, base_values, values)
            if statistic >= threshold:
                streak.append(win)
                if len(streak) >= persist:
                    items = [item for part in streak for item in part]
                    alerts.append(_alert(signal, method, items, base_items,
                                         effect, statistic, threshold))
                    alerted = True
                    break
            else:
                streak = []
        summary[signal] = {"status": "ok" if analyzed else "unavailable",
                           "samples": len(samples), "windows": len(windows),
                           "alerts": int(alerted)}
    return {"method": method, "alerts": alerts, "unavailable": unavailable,
            "signals": summary}


def detect_changes(records, *, window=DEFAULT_WINDOW,
                   baseline_windows=DEFAULT_BASELINE, threshold=DEFAULT_THRESHOLD,
                   persist=DEFAULT_PERSIST):
    """Main window-effect detector with persistence; returns evidence-linked alerts."""
    return _detect(records, method="effect", window=window,
                   baseline_windows=baseline_windows, threshold=threshold,
                   persist=persist)


def count_window_control(records, *, window=DEFAULT_WINDOW,
                         baseline_windows=DEFAULT_BASELINE,
                         threshold=DEFAULT_THRESHOLD,
                         persist=DEFAULT_PERSIST):
    """Simple count/window control over the same evidence, threshold and persistence."""
    return _detect(records, method="count", window=window,
                   baseline_windows=baseline_windows, threshold=threshold,
                   persist=persist)


def evidence_review(records):
    """Summarise extracted resident evidence, ignored evaluator records and gaps."""
    extracted = extract_evidence(records)
    evidence = {}
    for name in SIGNALS:
        items = extracted["signals"][name]
        evidence[name] = {"samples": len(items), "seqs": [item["seq"] for item in items],
                          "tick_range": list(_ticks(items)) if items else None}
    return {"records": len(records),
            "resident_events": sum(1 for r in records
                                   if r.get("kind") == "event"
                                   and r.get("view") == "resident"),
            "evaluator_ignored": extracted["evaluator_ignored"],
            "gaps": [list(gap) for gap in extracted["gaps"]],
            "missing": list(extracted["missing"]), "evidence": evidence}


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
        change_tick = onset * window if expected else None
        built.append((name, expected, change_tick, records))
    methods = {}
    for method, runner in (("effect", detect_changes),
                           ("count", count_window_control)):
        started = time.process_time_ns()
        false_alarms = missed_events = near = 0
        delays, effects, per_scenario, confidence = [], [], [], Counter()
        for name, expected, change_tick, records in built:
            report = runner(records, window=window, baseline_windows=1,
                            threshold=DEFAULT_THRESHOLD, persist=DEFAULT_PERSIST)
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
                            "confidence": a["confidence"], "effect": a["effect"]}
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="OBS-005 simple trace analyst")
    parser.add_argument("--trace", type=Path,
                        help="JSONL trace; omit to run the synthetic+val pilot")
    parser.add_argument("--method", choices=("effect", "count"), default="effect")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--baseline", type=int, default=DEFAULT_BASELINE)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--persist", type=int, default=DEFAULT_PERSIST)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.trace is None:
        result = pilot_report()
    else:
        records = trace.load_jsonl(args.trace)
        if any("test" in str(record.get("world", "")).split(":") for record in records):
            raise SystemExit("test split is refused; use val or synthetic traces")
        runner = detect_changes if args.method == "effect" else count_window_control
        result = runner(records, window=args.window, baseline_windows=args.baseline,
                        threshold=args.threshold, persist=args.persist)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
