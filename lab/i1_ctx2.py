"""CTX2 decisive ablations on the frozen CAL7 ``partial`` family (``val`` only).

Thin adapter over the existing NT4 runner/protocol (``lab.i1_nt4`` -> ``lab.i1_nt3``),
the frozen CAL7 ``partial`` family (``lab.i1_nt2b``/``lab.i1_calibration_partial``),
existing memory models (``LatentModel``, ``ModelAgent``, ``TrackedContext``) and the
existing CTX1 single-factor models (``AblationLatentModel`` early switch,
``NoLogContext``).  It compares adaptation, retention and memory cost of earlier
reaction to contradiction and separates knowledge loss from temporary lack of access
to the old context with one marked privileged diagnostic copy.  Checkpoint 64 is
fixed from the NT4 train selection; ``test`` is refused by API and CLI; no default
runtime file is changed.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import sys
from pathlib import Path

from lab import i1_ctx1 as ctx1
from lab import i1_env, i1_life, i1_nt2b as nt2b, i1_nt3 as nt3, i1_nt4 as nt4
from lab.env import SPLITS
from lab.skill_agents import ModelAgent
from lab.skill_belief import TrackedContext
from lab.skill_context import _exact
from lab.skill_latent_life import LatentModel
from lab.skill_tasks import shortest_path

LEVEL = "partial"
MAIN_CHECKPOINT = 64
SCENARIOS = nt4.SCENARIOS
ARMS = ("A_minimal", "B_fresh", "C_overwrite", "E_early_context",
        "a_first_contradiction", "c_no_log_context")
MECHANISM_ARMS = tuple(name for name in ARMS if name != "B_fresh")
AGENT_CONDITIONS = ARMS
DIAG_OLD_CONTEXT = "diag_old_context"
DIAGNOSTIC_CONDITIONS = ("diag_remove_old_conflicting", "diag_zero_old_knowledge",
                         "diag_diagnostic_model", "diag_ceiling", DIAG_OLD_CONTEXT)
PRIVILEGED_CONDITIONS = DIAGNOSTIC_CONDITIONS
ORACLE_CONDITIONS = ("diag_remove_old_conflicting", "diag_diagnostic_model",
                     "diag_ceiling", DIAG_OLD_CONTEXT)
CONDITIONS = ARMS + DIAGNOSTIC_CONDITIONS
UNKNOWN = "unknown"
ARM_DESCRIPTIONS = {
    "A_minimal": "existing minimal resident: LatentModel capacity 4",
    "B_fresh": "same minimal fresh architecture with identical B and return streams",
    "C_overwrite": "existing ModelAgent (last result overwrites immediately)",
    "E_early_context": "existing TrackedContext (immediate switch/create on contradiction)",
    "a_first_contradiction": "CTX1 AblationLatentModel(early=True): first-contradiction switch",
    "c_no_log_context": "CTX1 NoLogContext: TrackedContext without observation log/history",
}
DIAGNOSTIC_DESCRIPTIONS = {
    "diag_remove_old_conflicting": "privileged NT2 copy: remove old entries contradicting target",
    "diag_zero_old_knowledge": "NT2 copy: fresh minimal model replaying the main-budget B obs",
    "diag_diagnostic_model": "privileged NT2 copy: TrueRules(target) with the same planner",
    "diag_ceiling": "privileged evaluation-only TrueRules(target) ceiling",
    DIAG_OLD_CONTEXT: (
        "privileged copy of E_early_context at main with the old-world context made "
        "active (chosen by old-world truth on held-out pairs); separates lost knowledge "
        "from temporary lack of access to the stored old context"),
}
_PATCHED_ATTRS = (
    "ARM_CONDITIONS", "MECHANISM_ARMS", "CONDITIONS", "AGENT_CONDITIONS",
    "PRIVILEGED_CONDITIONS", "ORACLE_CONDITIONS", "DIAGNOSTIC_CONDITIONS",
    "_model_for", "_run_world",
)
_ORIGINAL_RUN_WORLD = nt4._run_world


def _meta(name):
    return {"agent": name in AGENT_CONDITIONS,
            "diagnostic": name in DIAGNOSTIC_CONDITIONS,
            "privileged": name in PRIVILEGED_CONDITIONS,
            "oracle": name in ORACLE_CONDITIONS}


def _model_for(name, seed):
    if name in ("A_minimal", "B_fresh"):
        return LatentModel(seed, capacity=4)
    if name == "C_overwrite":
        return ModelAgent(seed)
    if name == "E_early_context":
        return TrackedContext(seed)
    if name == "a_first_contradiction":
        return ctx1.AblationLatentModel(seed, capacity=4, early=True)
    if name == "c_no_log_context":
        return ctx1.NoLogContext(seed)
    raise ValueError(f"unknown arm model {name!r}")


def _select_old_context(model, old_env, pairs):
    """Privileged selection of the stored context that best matches the old world."""
    members = list(getattr(model, "models", ()) or ())
    current = getattr(model, "current", None)
    if not members:
        return None, {"old_context_available": False, "old_contexts": 0,
                      "old_context_index": None, "old_context_correct": 0,
                      "old_context_current_before": current}
    best_index, best_score = 0, None
    for index, member in enumerate(members):
        correct = sum(1 for item, op in pairs
                      if _exact(member, item, op) == old_env.apply(item, op))
        score = (correct, -abs(index - (current if isinstance(current, int) else 0)))
        if best_score is None or score > best_score:
            best_index, best_score = index, score
    return best_index, {"old_context_available": True, "old_contexts": len(members),
                        "old_context_index": best_index,
                        "old_context_correct": best_score[0],
                        "old_context_current_before": current}


def _force_old_context(agent, old_env, pairs):
    model = getattr(agent, "model", None)
    index, info = _select_old_context(model, old_env, pairs)
    if index is not None and hasattr(model, "models"):
        model.current = index
    return info


def _run_world(split, index, seeds, level, main):
    """Reuse NT4's world runner; attach the old-context copy diagnostic to E."""
    saved_diagnostics = nt4.DIAGNOSTIC_CONDITIONS
    nt4.DIAGNOSTIC_CONDITIONS = tuple(
        name for name in saved_diagnostics if name != DIAG_OLD_CONTEXT)
    captures = []
    original_protocol = nt3._run_protocol

    def protocol_hook(agent, *args, **kwargs):
        model = getattr(agent, "model", None)
        obs_b = args[8] if len(args) > 8 else kwargs.get("obs_b")
        if obs_b is not None and type(model) is TrackedContext:
            captured = []
            step_before = nt3._step_observe

            def step_hook(a, item, op, result, counters, idx):
                elapsed = step_before(a, item, op, result, counters, idx)
                if a is agent and idx == main and not captured:
                    captured.append(copy.deepcopy(a))
                return elapsed

            nt3._step_observe = step_hook
            try:
                result = original_protocol(agent, *args, **kwargs)
            finally:
                nt3._step_observe = step_before
            captures.append(captured[0] if captured else None)
            return result
        return original_protocol(agent, *args, **kwargs)

    nt3._run_protocol = protocol_hook
    try:
        rows = _ORIGINAL_RUN_WORLD(split, index, seeds, level, main)
    finally:
        nt3._run_protocol = original_protocol
        nt4.DIAGNOSTIC_CONDITIONS = saved_diagnostics
    env = i1_env.world(split, index)
    pool = i1_env.a_tasks(split, index, i1_env.A_TASKS + i1_env.A_ASSESS, env.rules)
    assess_tasks = pool[i1_env.A_TASKS:i1_env.A_TASKS + i1_env.A_ASSESS]
    old_paths = [shortest_path(env.rules, task.start, task.goal) or []
                 for task in assess_tasks]
    probes = i1_env.heldout_pairs(split, index, i1_life.CHANGE_PROBES)
    changed = [pair for pair in probes
               if env.rules.apply(*pair) != env.changed.apply(*pair)]
    unchanged = [pair for pair in probes if pair not in set(changed)]
    detour = nt2b.ADAPTER.task_world(level, split, index)
    detour_tasks = nt2b.ADAPTER.tasks_for_level(level, split, index, i1_life.NEW_TASKS)
    detour_paths = [shortest_path(detour, task.start, task.goal) or []
                    for task in detour_tasks]
    if len(captures) != len(rows):
        raise RuntimeError("E old-context snapshot count differs from row count")
    for row, snapshot in zip(rows, captures):
        if snapshot is None:
            raise RuntimeError("E old-context snapshot missing at main checkpoint")
        if row["scenario"] == "change":
            target_env, target_tasks, target_paths = detour, detour_tasks, detour_paths
        else:
            target_env, target_tasks, target_paths = env.rules, assess_tasks, old_paths
        agent = copy.deepcopy(snapshot)
        info = _force_old_context(agent, env.rules, probes)
        metrics = nt3._measure_at(
            agent, target_env, target_tasks, target_paths, env.rules, assess_tasks,
            env.changed, unchanged, changed)
        metrics.update(info)
        metrics.update(_meta(DIAG_OLD_CONTEXT))
        row["diagnostics"][DIAG_OLD_CONTEXT] = metrics
        row["conditions"][DIAG_OLD_CONTEXT] = {
            **metrics, "diagnostic_cpu_us": metrics["eval_cpu_us"]}
    return rows


@contextlib.contextmanager
def _patched_nt4():
    saved = {name: getattr(nt4, name) for name in _PATCHED_ATTRS}
    try:
        nt4.ARM_CONDITIONS = ARMS
        nt4.MECHANISM_ARMS = MECHANISM_ARMS
        nt4.CONDITIONS = CONDITIONS
        nt4.AGENT_CONDITIONS = AGENT_CONDITIONS
        nt4.PRIVILEGED_CONDITIONS = PRIVILEGED_CONDITIONS
        nt4.ORACLE_CONDITIONS = ORACLE_CONDITIONS
        nt4.DIAGNOSTIC_CONDITIONS = DIAGNOSTIC_CONDITIONS
        nt4._model_for = _model_for
        nt4._run_world = _run_world
        yield
    finally:
        for name, value in saved.items():
            setattr(nt4, name, value)


def _stat(values):
    return nt3._stat(values)


def _old_context_summary(rows, seeds):
    out = []
    for scenario in SCENARIOS:
        for seed in seeds:
            group = [row for row in rows
                     if row["scenario"] == scenario and row["seed"] == seed]
            if not group:
                continue
            conditions = {}
            for name in CONDITIONS:
                values = [row["conditions"][name] for row in group]
                entry = {
                    "solved_rate": _stat([value.get("solved_rate") for value in values]),
                    "old_task_rate": _stat([value.get("old_task_rate") for value in values]),
                    "probe_unchanged": _stat([value.get("probe_unchanged")
                                              for value in values]),
                }
                if name == DIAG_OLD_CONTEXT:
                    entry.update({
                        "old_context_index": _stat([value.get("old_context_index")
                                                    for value in values]),
                        "old_contexts": _stat([value.get("old_contexts")
                                               for value in values]),
                        "available": sum(int(value.get("old_context_available", False))
                                         for value in values),
                    })
                conditions[name] = entry
            gains = [row["conditions"][DIAG_OLD_CONTEXT].get("old_task_rate")
                     - row["conditions"]["E_early_context"].get("old_task_rate")
                     for row in group
                     if row["conditions"][DIAG_OLD_CONTEXT].get("old_task_rate") is not None
                     and row["conditions"]["E_early_context"].get("old_task_rate") is not None]
            probe_gains = [row["conditions"][DIAG_OLD_CONTEXT].get("probe_unchanged")
                           - row["conditions"]["E_early_context"].get("probe_unchanged")
                           for row in group
                           if row["conditions"][DIAG_OLD_CONTEXT].get("probe_unchanged") is not None
                           and row["conditions"]["E_early_context"].get("probe_unchanged") is not None]
            out.append({"scenario": scenario, "seed": seed, "runs": len(group),
                        "conditions": conditions,
                        "old_context_gain_old_task": _stat(gains),
                        "old_context_gain_probe": _stat(probe_gains)})
    return out


def evaluate(split="val", worlds=10, seeds=(0, 1, 2), workers=1, level=LEVEL,
             main_checkpoint=MAIN_CHECKPOINT, commit=UNKNOWN, dirty=UNKNOWN,
             image=UNKNOWN):
    """Run CTX2 on train/val only; ``test`` is refused."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    if level != LEVEL:
        raise ValueError(f"ctx2 runs only the frozen {LEVEL!r} family")
    if main_checkpoint != MAIN_CHECKPOINT:
        raise ValueError(f"ctx2 keeps the NT4 train-selected checkpoint {MAIN_CHECKPOINT}")
    with _patched_nt4():
        report = nt4.evaluate(split, worlds, seeds, workers, level,
                              main_checkpoint, commit, dirty, image)
    report.update({
        "experiment": "ctx2",
        "family": nt2b.CALIBRATION["family"],
        "level_calibrated": True,
        "parents": {"runner": "lab.i1_nt4", "protocol": "lab.i1_nt3",
                    "adapter": "lab.i1_nt2b",
                    "family": "lab.i1_calibration_partial",
                    "arms_reused": "lab.i1_ctx1"},
        "conditions": list(CONDITIONS),
        "agents": list(AGENT_CONDITIONS),
        "diagnostic": list(DIAGNOSTIC_CONDITIONS),
        "privileged": list(PRIVILEGED_CONDITIONS),
        "oracle": list(ORACLE_CONDITIONS),
        "mechanism_arms": list(MECHANISM_ARMS),
        "main_checkpoint": main_checkpoint,
        "main_checkpoint_source": (
            "fixed at 64 from the NT4 train-selected rule; not chosen on val"),
        "arms": dict(ARM_DESCRIPTIONS),
        "diagnostics": dict(DIAGNOSTIC_DESCRIPTIONS),
        "old_context_summary": _old_context_summary(report["rows"], tuple(seeds)),
    })
    report["settings"].update({
        "family": "partial_gadgets", "depth": 4, "gadgets": 2,
        "calibration_source": "cal7",
        "main_checkpoint": main_checkpoint,
        "level_source": "frozen CAL7 partial; NT4 main checkpoint 64 fixed, no val tuning",
        "old_context_diagnostic": (
            "privileged copy of E at main with old-world context active"),
    })
    return report


def _f(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def _span(stat, digits=3):
    if stat is None or stat.get("median") is None:
        return "-"
    if stat["min"] == stat["max"]:
        return f"{stat['min']:.{digits}f}"
    return f"{stat['min']:.{digits}f}..{stat['max']:.{digits}f}"


def _md(cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def _render_old_context(report):
    lines = ["", "Old-context access vs knowledge-loss diagnostic at main checkpoint "
             "(privileged copy of E_early_context with the old-world context made "
             "active; per-seed medians over worlds and per-world rows).",
             _md(["scenario", "seed",
                  "E_old_task", "diag_old_task", "gain_old_task",
                  "E_probe", "diag_probe", "gain_probe",
                  "diag_solved", "diag_index", "diag_contexts", "available"]),
             _md(["---"] * 12)]
    for entry in report.get("old_context_summary", []):
        conditions = entry["conditions"]
        diag = conditions[DIAG_OLD_CONTEXT]
        lines.append(_md([
            entry["scenario"], entry["seed"],
            _f(conditions["E_early_context"]["old_task_rate"]["median"]),
            _f(diag["old_task_rate"]["median"]),
            _f(entry["old_context_gain_old_task"]["median"]),
            _f(conditions["E_early_context"]["probe_unchanged"]["median"]),
            _f(diag["probe_unchanged"]["median"]),
            _f(entry["old_context_gain_probe"]["median"]),
            _f(diag["solved_rate"]["median"]),
            _f(diag["old_context_index"]["median"], 1),
            _f(diag["old_contexts"]["median"], 1),
            f"{diag['available']}/{entry['runs']}"]))
    lines += ["", "Per-world-seed old-context diagnostic (E actual vs privileged old "
              "context copy).",
              _md(["scenario", "world", "seed", "stratum", "E_old_task",
                   "diag_old_task", "E_probe", "diag_probe", "diag_solved",
                   "diag_index", "diag_ctx", "diag_current_before",
                   "main_checkpoint"]),
              _md(["---"] * 13)]
    for row in report["rows"]:
        cond = row["conditions"]
        diag = cond[DIAG_OLD_CONTEXT]
        lines.append(_md([
            row["scenario"], row["world"], row["seed"], row["stratum"],
            _f(cond["E_early_context"].get("old_task_rate")),
            _f(diag.get("old_task_rate")),
            _f(cond["E_early_context"].get("probe_unchanged")),
            _f(diag.get("probe_unchanged")),
            _f(diag.get("solved_rate")),
            diag.get("old_context_index"), diag.get("old_contexts"),
            diag.get("old_context_current_before"), row["main_checkpoint"]]))
    return lines


def render_report(report):
    """Render CTX2 old-context diagnostic plus the reused NT4 tables."""
    with _patched_nt4():
        reused = nt4.render_report(report)
    header = (f"experiment={report.get('experiment', 'ctx2')} "
              f"level={report['level']} family={report.get('family')} "
              f"calibrated={report.get('level_calibrated')} "
              f"main_checkpoint={report['main_checkpoint']} "
              f"main_checkpoint_source={report.get('main_checkpoint_source')}")
    return "\n".join([header, ""] + _render_old_context(report) + ["", reused])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.i1_ctx2",
                                     description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--jobs", type=int, default=1,
                        help="parallel world workers (default 1)")
    parser.add_argument("--level", default=LEVEL)
    parser.add_argument("--main-checkpoint", type=int, default=MAIN_CHECKPOINT)
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON report")
    parser.add_argument("--markdown", default=None,
                        help="optional path to write render_report(report)")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    try:
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        report = evaluate(args.split, args.worlds, seeds, args.jobs, args.level,
                          args.main_checkpoint, args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.i1_ctx2: {error}", file=sys.stderr)
        return 2
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    if args.markdown:
        rendered = Path(args.markdown)
        rendered.parent.mkdir(parents=True, exist_ok=True)
        rendered.write_text(render_report(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
