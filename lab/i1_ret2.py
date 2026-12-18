"""RET2 contextual memory vs overwrite under a limited relearning budget (``val`` only).

Thin analysis over the existing RET1 benchmark (``lab.i1_retention``): the same builders
(``minimal`` latent-cause default, ``current`` TrackedContext strong control, ``overwrite``
ModelAgent baseline and marked evaluation-only ``ceiling`` oracle) run A->B->A, A->B->C->A
and repeated A<->B with checkpoints 0/1/2/4/8/16/32/64/128 observations.  RET2 adds no
learner or memory mechanism; it measures return-phase recovery curves, the learning AUC
(0..16 limited budget and full 0..128), retention of A rules not yet re-observed since the
return separately from re-observed rules, wrong context choices and interference.
``test`` is refused by the API and the CLI.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

from lab import i1_retention as ret
from lab.env import SPLITS

CHECKPOINTS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
EARLY_BUDGET = 16
SCENARIOS = {name: ret.SCENARIOS[name]
             for name in ("A_B_A", "A_B_C_A", "A_B_repeat")}
SCENARIO_NAMES = tuple(SCENARIOS)
ARMS, AGENT_ARMS, ORACLE_ARMS = ret.ARMS, ret.AGENT_ARMS, ret.ORACLE_ARMS
TARGET, INCONCLUSIVE, STRATA = ret.TARGET, ret.INCONCLUSIVE, ret.STRATA
UNSEEN_CHECKPOINT = 4
PAIRS = (("minimal", "overwrite"), ("current", "overwrite"),
         ("minimal", "current"), ("minimal", "ceiling"))
SUMMARY_METRICS = (
    "baseline_accuracy", "baseline_task", "return_start_accuracy", "return_start_task",
    "forgetting_accuracy", "forgetting_task", "recovery_experiences",
    "recovery_to_baseline_experiences", "early_auc", "learning_auc",
    "unseen_accuracy_0", "unseen_accuracy_1", "unseen_accuracy_2",
    "unseen_accuracy_4", "unseen_accuracy_8", "seen_accuracy_1", "seen_accuracy_2",
    "seen_accuracy_4", "seen_accuracy_8", "unseen_minus_seen_4",
    "wrong_context_choices", "wrong_context_share", "ambiguous_context_choices",
    "unselected_context_choices", "switches_delta", "fresh_recovery_experiences",
    "fresh_return_end_accuracy", "fresh_return_end_task", "relearning_gain_accuracy",
    "relearning_gain_task", "intervening_interference_accuracy",
    "intervening_interference_task", "return_end_accuracy", "return_end_task",
    "final_task_success",
)
PAIRED_METRICS = (
    "return_start_accuracy", "return_start_task", "recovery_experiences",
    "recovery_to_baseline_experiences",
    "early_auc", "learning_auc", "unseen_accuracy_0", "unseen_accuracy_4",
    "seen_accuracy_4", "unseen_minus_seen_4", "forgetting_accuracy",
    "forgetting_task", "wrong_context_share", "intervening_interference_accuracy",
    "intervening_interference_task", "relearning_gain_accuracy",
    "relearning_gain_task", "return_end_accuracy", "return_end_task",
)
UNKNOWN = ret.UNKNOWN


def _auc(points):
    points = [(x, y) for x, y in points if y is not None]
    if len(points) < 2:
        return points[0][1] if points else None
    span = points[-1][0] - points[0][0]
    if span <= 0:
        return None
    return sum((b[0] - a[0]) * (a[1] + b[1]) / 2.0
               for a, b in zip(points, points[1:])) / span


def _first(curve, field, target, key=None):
    for entry in curve:
        value = entry[field] if key is None else entry[field][key]
        if value is not None and value >= target:
            return entry["experiences"]
    return None


def _split_accuracy(entry):
    by_op = entry["probe_by_op"]["A"]
    observed = set(entry["observed_ops"])
    seen = [value for op, value in by_op.items() if op in observed]
    unseen = [value for op, value in by_op.items() if op not in observed]
    return (sum(unseen) / len(unseen) if unseen else None,
            sum(seen) / len(seen) if seen else None, len(unseen), len(seen))


def _return_entry(row, position, base_end, return_index):
    phase = row["phases"][position]
    prev = row["phases"][position - 1]
    curve = []
    for c in phase["checkpoints"]:
        unseen, seen, n_unseen, n_seen = _split_accuracy(c)
        curve.append({
            "experiences": c["experiences"], "probe_accuracy": c["probe"]["A"],
            "task_success": c["task_success"], "unseen_accuracy": unseen,
            "seen_accuracy": seen, "unseen_ops": n_unseen, "seen_ops": n_seen,
            "context_choice": c["context_choice"], "contexts": c["contexts"],
            "switches": c["switches"],
        })
    fresh = phase["fresh"]["checkpoints"]
    at = {entry["experiences"]: entry for entry in curve}
    unseen_at = {k: at[k]["unseen_accuracy"] if k in at else None for k in (0, 1, 2, 4, 8)}
    seen_at = {k: at[k]["seen_accuracy"] if k in at else None for k in (1, 2, 4, 8)}
    choices = [c["context_choice"] for c in curve if c["context_choice"] is not None]
    wrong = choices.count("wrong")
    prev_tag = prev["tag"]
    prev_end = prev["checkpoints"][-1]
    prev_fresh = prev["fresh"]["checkpoints"][-1]
    metrics = {
        "baseline_accuracy": base_end["probe"]["A"],
        "baseline_task": base_end["task_success"],
        "return_start_accuracy": curve[0]["probe_accuracy"],
        "return_start_task": curve[0]["task_success"],
        "return_end_accuracy": curve[-1]["probe_accuracy"],
        "return_end_task": curve[-1]["task_success"],
        "forgetting_accuracy": base_end["probe"]["A"] - curve[0]["probe_accuracy"],
        "forgetting_task": base_end["task_success"] - curve[0]["task_success"],
        "recovery_experiences": _first(
            curve, "probe_accuracy", TARGET),
        "recovery_to_baseline_experiences": _first(
            curve, "probe_accuracy", base_end["probe"]["A"] - INCONCLUSIVE),
        "early_auc": _auc([(c["experiences"], c["probe_accuracy"])
                           for c in curve if c["experiences"] <= EARLY_BUDGET]),
        "learning_auc": _auc([(c["experiences"], c["probe_accuracy"]) for c in curve]),
        "unseen_accuracy_0": unseen_at[0], "unseen_accuracy_1": unseen_at[1],
        "unseen_accuracy_2": unseen_at[2], "unseen_accuracy_4": unseen_at[4],
        "unseen_accuracy_8": unseen_at[8],
        "seen_accuracy_1": seen_at[1], "seen_accuracy_2": seen_at[2],
        "seen_accuracy_4": seen_at[4], "seen_accuracy_8": seen_at[8],
        "unseen_minus_seen_4": (
            None if unseen_at[4] is None or seen_at[4] is None
            else unseen_at[4] - seen_at[4]),
        "wrong_context_choices": wrong if choices else None,
        "wrong_context_share": wrong / len(choices) if choices else None,
        "ambiguous_context_choices": choices.count("ambiguous") if choices else None,
        "unselected_context_choices": (
            choices.count("unselected") if choices else None),
        "switches_delta": (curve[-1]["switches"] - curve[0]["switches"]
                           if choices else None),
        "fresh_recovery_experiences": _first(
            [{"experiences": c["experiences"], "probe_accuracy": c["probe"]["A"]}
             for c in fresh], "probe_accuracy", TARGET),
        "fresh_return_end_accuracy": fresh[-1]["probe"]["A"],
        "fresh_return_end_task": fresh[-1]["task_success"],
        "relearning_gain_accuracy": curve[-1]["probe_accuracy"] - fresh[-1]["probe"]["A"],
        "relearning_gain_task": curve[-1]["task_success"] - fresh[-1]["task_success"],
        "intervening_interference_accuracy": (
            prev_end["probe"][prev_tag] - prev_fresh["probe"][prev_tag]),
        "intervening_interference_task": (
            prev_end["task_success"] - prev_fresh["task_success"]),
        "final_task_success": row["metrics"].get("final_task_success"),
    }
    return {"return_index": return_index, "position": position, "after_phase": prev_tag,
            "curve": curve, "metrics": metrics}


def _annotate(row):
    phases = row["phases"]
    base_end = phases[0]["checkpoints"][-1]
    returns, index = [], 0
    for position in range(1, len(phases)):
        if phases[position]["tag"] != "A" or phases[position - 1]["tag"] == "A":
            continue
        returns.append(_return_entry(row, position, base_end, index))
        index += 1
    row["ret2"] = {"returns": returns}


def _summarize(rows, seeds, scenarios, arms):
    summary = []
    for seed in seeds:
        for scenario in scenarios:
            for arm in arms:
                group = [row for row in rows if row["seed"] == seed
                         and row["scenario"] == scenario and row["arm"] == arm]
                if not group:
                    continue
                count = max(len(row["ret2"]["returns"]) for row in group)
                for return_index in range(count):
                    items = [row["ret2"]["returns"][return_index] for row in group
                             if len(row["ret2"]["returns"]) > return_index]
                    summary.append({
                        "seed": seed, "scenario": scenario, "arm": arm,
                        "return_index": return_index, "meta": ret._meta(arm),
                        "runs": len(items),
                        "metrics": {
                            key: ret._stat([item["metrics"].get(key) for item in items])
                            for key in SUMMARY_METRICS},
                        "counters": {
                            key: ret._stat([row["counters"].get(key) for row in group])
                            for key in ret.COUNTER_KEYS},
                        "memory": {
                            key: ret._stat([row["memory"].get(key) for row in group])
                            for key in ret.MEMORY_KEYS},
                    })
    return summary


def _paired(rows, seeds, scenarios):
    paired_rows = []
    by_key = {(row["world"], row["seed"], row["scenario"], row["arm"]): row
              for row in rows}
    for world in sorted({row["world"] for row in rows}):
        for seed in seeds:
            for scenario in scenarios:
                for left, right in PAIRS:
                    a = by_key.get((world, seed, scenario, left))
                    b = by_key.get((world, seed, scenario, right))
                    if a is None or b is None:
                        continue
                    count = min(len(a["ret2"]["returns"]), len(b["ret2"]["returns"]))
                    for return_index in range(count):
                        ma = a["ret2"]["returns"][return_index]["metrics"]
                        mb = b["ret2"]["returns"][return_index]["metrics"]
                        diffs = {}
                        for key in PAIRED_METRICS:
                            x, y = ma.get(key), mb.get(key)
                            diffs[key] = None if x is None or y is None else x - y
                        paired_rows.append({
                            "world": world, "seed": seed, "scenario": scenario,
                            "return_index": return_index,
                            "pair": f"{left}_minus_{right}", "stratum": a["stratum"],
                            "metrics": diffs,
                        })
    paired_summary = []
    for seed in seeds:
        for scenario in scenarios:
            return_count = max((row["return_index"] for row in paired_rows
                                if row["seed"] == seed and row["scenario"] == scenario),
                               default=-1) + 1
            for return_index in range(return_count):
                for left, right in PAIRS:
                    name = f"{left}_minus_{right}"
                    group = [row for row in paired_rows if row["seed"] == seed
                             and row["scenario"] == scenario
                             and row["return_index"] == return_index
                             and row["pair"] == name]
                    if not group:
                        continue

                    def block(subset):
                        return {"n": len(subset),
                                "metrics": {
                                    key: ret._stat([row["metrics"].get(key)
                                                    for row in subset])
                                    for key in PAIRED_METRICS}}
                    paired_summary.append({
                        "seed": seed, "scenario": scenario,
                        "return_index": return_index, "pair": name,
                        "all": block(group),
                        "by_stratum": {
                            stratum: block([row for row in group
                                            if row["stratum"] == stratum])
                            for stratum in STRATA},
                    })
    return paired_rows, paired_summary


def _validate(split, scenarios, arms, checkpoints):
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    scenarios, arms = tuple(scenarios), tuple(arms)
    if not scenarios or any(name not in SCENARIOS for name in scenarios):
        raise ValueError(f"unknown scenario; available: {', '.join(SCENARIO_NAMES)}")
    if not arms or any(name not in ARMS for name in arms):
        raise ValueError(f"unknown arm; available: {', '.join(ARMS)}")
    checkpoints = ret._validate_checkpoints(checkpoints)
    return scenarios, arms, checkpoints


def run(scenario, arm, world=0, seed=0, split="val", checkpoints=CHECKPOINTS):
    """One world-seed RET2 row (annotated with return-phase curves and metrics)."""
    scenarios, arms, checkpoints = _validate(split, (scenario,), (arm,), checkpoints)
    row = ret.run(scenarios[0], arms[0], world=world, seed=seed, split=split,
                  checkpoints=checkpoints)
    _annotate(row)
    return row


def evaluate(split="val", worlds=8, seeds=(0, 1, 2), scenarios=SCENARIO_NAMES,
             arms=ARMS, checkpoints=CHECKPOINTS, workers=1, commit=UNKNOWN,
             dirty=UNKNOWN, image=UNKNOWN):
    """Run RET2 on train/val only; ``test`` is refused by the API and CLI."""
    scenarios, arms, checkpoints = _validate(split, scenarios, arms, checkpoints)
    seeds = tuple(seeds)
    if (not isinstance(worlds, int) or worlds < 1 or not seeds
            or any(not isinstance(seed, int) for seed in seeds)
            or not isinstance(workers, int) or workers < 1):
        raise ValueError("invalid worlds, seeds or workers")
    started = time.process_time()
    report = ret.evaluate(split, worlds, seeds, scenarios, arms, checkpoints,
                          workers, commit, dirty, image)
    for row in report["rows"]:
        _annotate(row)
    summary = _summarize(report["rows"], seeds, scenarios, arms)
    paired_rows, paired_summary = _paired(report["rows"], seeds, scenarios)
    report["experiment"] = "ret2"
    report["ret2"] = {
        "checkpoints": list(checkpoints), "early_budget": EARLY_BUDGET,
        "unseen_checkpoint": UNSEEN_CHECKPOINT, "target": TARGET,
        "inconclusive": INCONCLUSIVE, "strata": list(STRATA),
        "pairs": [f"{left}_minus_{right}" for left, right in PAIRS],
        "settings": {
            "stream": "RET1 matched delivered 32-pair stream repeated to 128; no noise",
            "unseen_rule": "A operation not present in return-A observations up to checkpoint",
            "early_auc": "trapezoid under return-A probe accuracy over 0..16 experiences / 16",
            "learning_auc": "trapezoid under return-A probe accuracy over 0..128 experiences / 128",
            "wrong_context_share": "wrong context choices / non-null return checkpoints",
        },
        "summary": summary, "paired_rows": paired_rows,
        "paired_summary": paired_summary,
    }
    report["cpu_s"] = time.process_time() - started
    return report


def render_report(report, include_curves=True):
    """Deterministic markdown tables rendered from the RET2 JSON report."""
    def f(value, digits=3):
        return "-" if value is None else f"{value:.{digits}f}"

    def span(stat, digits=3):
        if stat["median"] is None:
            return "-"
        if stat["min"] == stat["max"]:
            return f"{stat['min']:.{digits}f}"
        return f"{stat['min']:.{digits}f}..{stat['max']:.{digits}f}"

    def md(cells):
        return "| " + " | ".join(str(cell) for cell in cells) + " |"

    ret2 = report["ret2"]
    lines = [
        f"split={report['split']} worlds={report['worlds']} seeds={report['seeds']} "
        f"scenarios={report['scenarios']} arms={report['arms']} "
        f"checkpoints={ret2['checkpoints']} oracle={report['oracle']} "
        f"commit={report['manifest']['commit']} dirty={report['manifest']['dirty']}",
        "",
        "Arms: " + ", ".join(
            f"{arm} agent={'yes' if report['settings']['arms'][arm]['agent'] else 'no'} "
            f"oracle={'yes' if report['settings']['arms'][arm]['oracle'] else 'no'}"
            for arm in report["arms"]) + ".",
        "",
    ]
    strata = report.get("strata_rows", [])
    if strata:
        counts = {name: sum(1 for row in strata if row["stratum"] == name)
                  for name in STRATA}
        lines += [f"Fresh stratum counts by minimal fresh A task success: {counts}.",
                  md(["world", "seed", "fresh_task", "stratum"]),
                  md(["---"] * 4)]
        for row in strata:
            lines.append(md([row["world"], row["seed"],
                             f(row["fresh_task_success"]), row["stratum"]]))
        lines.append("")
    lines += [
        "Per-seed return summary (median and min..max over worlds; shared-host CPU "
        "is not citable). start=return-A checkpoint 0 (all rules unseen since return); "
        "rec_exp=first checkpoint A probe >= 0.8; early_auc/learning_auc=area under "
        "return-A probe curve over 0..16 / 0..128; unseen4/seen4=accuracy at checkpoint 4 "
        "on A operations not yet / already re-observed since return; wrong=wrong "
        "context-choice share over non-null checkpoints; interf=previous phase "
        "experienced-minus-fresh end accuracy; end=return-A end probe accuracy.",
        md(["seed", "scenario", "arm", "ret", "start", "start_task", "rec_exp",
            "rec_base", "early_auc", "auc", "unseen4", "seen4", "wrong",
            "forget", "interf", "end", "end_task", "experiences", "updates",
            "predictions", "replays", "cpu_us", "state_bytes", "oracle"]),
        md(["---"] * 24),
    ]
    for entry in ret2["summary"]:
        m, c = entry["metrics"], entry["counters"]
        lines.append(md([
            entry["seed"], entry["scenario"], entry["arm"], entry["return_index"],
            f"{f(m['return_start_accuracy']['median'])} "
            f"({span(m['return_start_accuracy'])})",
            f(m["return_start_task"]["median"]),
            span(m["recovery_experiences"], 0),
            span(m["recovery_to_baseline_experiences"], 0),
            f(m["early_auc"]["median"]), f(m["learning_auc"]["median"]),
            f(m["unseen_accuracy_4"]["median"]), f(m["seen_accuracy_4"]["median"]),
            f(m["wrong_context_share"]["median"]),
            f(m["forgetting_accuracy"]["median"]),
            f(m["intervening_interference_accuracy"]["median"]),
            f"{f(m['return_end_accuracy']['median'])} "
            f"({span(m['return_end_accuracy'])})",
            f(m["return_end_task"]["median"]),
            span(c["experiences"], 0), span(c["updates"], 0),
            span(c["predictions"], 0), span(c["replays"], 0),
            span(c["cpu_us"], 0), span(c["state_bytes"], 0),
            "yes" if entry["meta"]["oracle"] else "no",
        ]))
    lines += ["", "Per-seed unseen vs re-observed A-rule accuracy (median over worlds; "
              "u=operations not yet re-observed at checkpoint, s=already re-observed).",
              md(["seed", "scenario", "arm", "ret", "u0", "u1", "u2", "u4", "u8",
                  "s1", "s2", "s4", "s8"]),
              md(["---"] * 13)]
    for entry in ret2["summary"]:
        m = entry["metrics"]
        lines.append(md([
            entry["seed"], entry["scenario"], entry["arm"], entry["return_index"],
            f(m["unseen_accuracy_0"]["median"]),
            f(m["unseen_accuracy_1"]["median"]),
            f(m["unseen_accuracy_2"]["median"]),
            f(m["unseen_accuracy_4"]["median"]),
            f(m["unseen_accuracy_8"]["median"]),
            f(m["seen_accuracy_1"]["median"]),
            f(m["seen_accuracy_2"]["median"]),
            f(m["seen_accuracy_4"]["median"]),
            f(m["seen_accuracy_8"]["median"]),
        ]))
    lines += ["", "Per-seed memory per scenario/arm (median min..max over worlds).",
              md(["seed", "scenario", "arm", "contexts", "causes", "pairs", "log"]),
              md(["---"] * 7)]
    seen = set()
    for entry in ret2["summary"]:
        key = (entry["seed"], entry["scenario"], entry["arm"])
        if key in seen:
            continue
        seen.add(key)
        mem = entry["memory"]
        lines.append(md([entry["seed"], entry["scenario"], entry["arm"],
                         span(mem["contexts"], 1), span(mem["causes"], 1),
                         span(mem["pairs"], 1), span(mem["log"], 1)]))
    lines += ["", "Per-seed paired differences by fresh stratum (left minus right; "
              "median (min..max), n worlds; differences < 0.2 inconclusive).",
              md(["seed", "scenario", "ret", "pair", "stratum", "n", "start",
                  "start_task", "early_auc", "auc", "unseen4", "seen4", "wrong",
                  "forget", "interf", "end", "end_task"]),
              md(["---"] * 17)]
    for entry in ret2["paired_summary"]:
        for stratum in ("all",) + STRATA:
            block = entry["all"] if stratum == "all" else entry["by_stratum"][stratum]
            if not block["n"]:
                continue
            m = block["metrics"]
            lines.append(md([
                entry["seed"], entry["scenario"], entry["return_index"],
                entry["pair"], stratum, block["n"],
                f"{f(m['return_start_accuracy']['median'])} "
                f"({span(m['return_start_accuracy'])})",
                f"{f(m['return_start_task']['median'])} "
                f"({span(m['return_start_task'])})",
                f(m["early_auc"]["median"]), f(m["learning_auc"]["median"]),
                f(m["unseen_accuracy_4"]["median"]), f(m["seen_accuracy_4"]["median"]),
                f(m["wrong_context_share"]["median"]),
                f(m["forgetting_accuracy"]["median"]),
                f(m["intervening_interference_accuracy"]["median"]),
                f(m["return_end_accuracy"]["median"]),
                f(m["return_end_task"]["median"]),
            ]))
    if include_curves:
        lines += ["", "Per world-seed return curves (experiences: probe accuracy; "
                  "unseen/seen rule accuracy; context choices).",
                  md(["world", "seed", "scenario", "arm", "ret", "curve",
                      "unseen_seen", "choices"]),
                  md(["---"] * 8)]
        for row in report["rows"]:
            for item in row["ret2"]["returns"]:
                curve = ";".join(
                    f"{c['experiences']}:{f(c['probe_accuracy'], 2)}"
                    for c in item["curve"])
                split = ";".join(
                    f"{c['experiences']}:{f(c['unseen_accuracy'], 2)}/"
                    f"{f(c['seen_accuracy'], 2)}"
                    for c in item["curve"])
                choices = ",".join(str(c["context_choice"]) for c in item["curve"])
                lines.append(md([
                    row["world"], row["seed"], row["scenario"], row["arm"],
                    item["return_index"], curve, split, choices]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m lab.i1_ret2",
                                     description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--scenarios", default=",".join(SCENARIO_NAMES))
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--checkpoints", default=",".join(map(str, CHECKPOINTS)))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    parser.add_argument("--markdown", help="optional rendered markdown output")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        scenarios = [part.strip() for part in args.scenarios.split(",") if part.strip()]
        arms = [part.strip() for part in args.arms.split(",") if part.strip()]
        checkpoints = [int(part) for part in args.checkpoints.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, seeds, scenarios, arms,
                          checkpoints, args.jobs, args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.i1_ret2: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    if args.markdown:
        target = Path(args.markdown)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_report(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
