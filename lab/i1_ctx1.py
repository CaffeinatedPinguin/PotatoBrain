"""CTX1: minimal ablations isolating the NT3 ``E_early_context`` improvement (``val`` only).

Thin runner/analysis layer over the existing NT3 protocol (``lab.i1_nt3``), the frozen
CAL7 ``partial`` family (``lab.i1_calibration_partial`` via the small adapter in
``lab.i1_nt2b``), existing ``LatentModel`` (``lab.skill_latent_life``) and existing
``TrackedContext`` (``lab.skill_belief``).  Each ablation arm changes exactly one
mechanism/parameter of the baseline latent-cause memory or of the tracked-context
control; there is no new learner, no new dependency, no default-runtime change and no
agent oracle.  ``test`` is refused by the API and the CLI.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path

from lab import i1_calibration as cal
from lab import i1_nt2b as nt2b
from lab import i1_nt3 as nt3
from lab.env import SPLITS
from lab.skill_agent import PlanningAgent
from lab.skill_agents import ModelAgent
from lab.skill_belief import TrackedContext
from lab.skill_context import _exact
from lab.skill_latent_life import LatentModel

LEVEL = "partial"
UNKNOWN = "unknown"
DIAGNOSTIC_CONDITIONS = nt3.DIAGNOSTIC_CONDITIONS
PRIVILEGED_CONDITIONS = nt3.PRIVILEGED_CONDITIONS
ORACLE_CONDITIONS = nt3.ORACLE_CONDITIONS
ARMS = (
    "A_minimal",
    "B_fresh",
    "E_early_context",
    "a_first_contradiction",
    "b_old_before_new",
    "c_no_log_context",
    "d_no_replay_context",
    "e_weighted_old_context",
    "f_large_capacity",
)
MECHANISM_ARMS = tuple(name for name in ARMS if name != "B_fresh")
AGENT_CONDITIONS = ARMS
CONDITIONS = ARMS + DIAGNOSTIC_CONDITIONS
ABLATIONS = {
    "A_minimal": "baseline existing LatentModel capacity 4",
    "B_fresh": "same minimal fresh architecture with identical streams",
    "E_early_context": "existing TrackedContext strong control",
    "a_first_contradiction": "(a) switch moment: latent model switches on first exact contradiction",
    "b_old_before_new": "(b) creation rule: reuse a matching old cause before considering a new cause",
    "c_no_log_context": "(c) history/log: TrackedContext with no observation log/history",
    "d_no_replay_context": "(d) replay: TrackedContext keeps log but disables source repair/replay",
    "e_weighted_old_context": "(e) old selection: TrackedContext picks highest-weight old context",
    "f_large_capacity": "(f) memory limit: LatentModel with capacity 64 instead of 4",
}
_ORIGINAL_MODEL_FOR = nt3._model_for
_PATCHED_ATTRS = (
    "cal", "_model_for", "ARM_CONDITIONS", "MECHANISM_ARMS",
    "DIAGNOSTIC_CONDITIONS", "AGENT_CONDITIONS", "PRIVILEGED_CONDITIONS",
    "ORACLE_CONDITIONS", "CONDITIONS", "LEVEL",
)


class PartialCal7(nt2b._PartialCal):
    """CAL7 adapter with the Wilson helper used by the reused NT3 report."""

    _wilson = staticmethod(cal._wilson)


ADAPTER = PartialCal7()


class AblationLatentModel(LatentModel):
    """Existing LatentModel with one diagnostic rule toggled (never both)."""

    def __init__(self, seed: int = 0, *, early: bool = False,
                 old_before_new: bool = False, **kwargs) -> None:
        if early and old_before_new:
            raise ValueError("only one ablation flag may be set")
        super().__init__(seed, **kwargs)
        self.ablation_early = bool(early)
        self.ablation_old_before_new = bool(old_before_new)

    def observe(self, item, op, result) -> None:
        self.tick += 1
        key = (op, item)
        if not self.causes:
            cause = self._append_cause()
            cause.observe(item, op, result)
            cause.weight, cause.last = 1, self.tick
            return
        active = self.causes[self.active]
        stored = _exact(active.model, item, op)
        if stored is None or stored == result:
            active.observe(item, op, result)
            self._touch(active)
            self.pending.pop(key, None)
            return
        m = self.pending.get(key, 0) + 1
        self.pending[key] = m
        ratio = math.log((1.0 - self.noise_prior) / self.noise_prior)
        best_log, choice = -math.inf, None
        for index, cause in enumerate(self.causes):
            if index == self.active or _exact(cause.model, item, op) != result:
                continue
            score = math.log(cause.weight / max(1, active.weight)) + m * ratio
            if score > best_log:
                best_log, choice = score, index
        if not (self.ablation_old_before_new and choice is not None):
            new_score = math.log(self.alpha / max(1, active.weight)) + m * ratio
            if new_score > best_log:
                best_log, choice = new_score, "new"
        gate = (self.ablation_early
                or (m >= self.min_evidence and best_log > math.log(self.odds)))
        if gate:
            if choice == "new":
                target = self._append_cause()
                self.creates += 1
            else:
                self.active = choice
                target = self.causes[choice]
            self.switches += 1
            self.pending.clear()
            target.observe(item, op, result)
            self._touch(target)
        else:
            self._touch(active)
            self.rejected += 1


class NoReplayContext(TrackedContext):
    """TrackedContext that keeps its log/history but disables source repair and replay."""

    def _switch(self, index: int) -> None:
        self.switches += 1
        item, op, result = self.log[index]
        source = self.current
        target = next((i for i, model in enumerate(self.models)
                       if i != source and _exact(model, item, op) == result), None)
        if target is None:
            self.models.append(ModelAgent(self._seed + len(self.models)))
            self.histories.append([])
            self.starts.append(index)
            self.current = len(self.models) - 1
            return
        self.current = target
        self.starts[target] = index


class NoLogContext(TrackedContext):
    """TrackedContext without the observation log/history (so no repair/replay either)."""

    def observe(self, item, op, result) -> None:
        agent = self.models[self.current]
        stored = _exact(agent, item, op)
        if stored is not None and stored != result:
            self._switch_item(item, op, result)
            agent = self.models[self.current]
        agent.observe(item, op, result)
        PlanningAgent.observe(self, item, op, result)

    def _switch_item(self, item, op, result) -> None:
        self.switches += 1
        source = self.current
        target = next((i for i, model in enumerate(self.models)
                       if i != source and _exact(model, item, op) == result), None)
        if target is None:
            self.models.append(ModelAgent(self._seed + len(self.models)))
            self.histories.append([])
            self.starts.append(0)
            self.current = len(self.models) - 1
            return
        self.current = target
        self.starts[target] = 0


class WeightedOldContext(TrackedContext):
    """TrackedContext selecting the highest-weight matching old context, not the first."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.weights = [0]

    def observe(self, item, op, result) -> None:
        super().observe(item, op, result)
        self.weights[self.current] += 1

    def _switch(self, index: int) -> None:
        self.switches += 1
        source = self.current
        item, op, result = self.log[index]
        candidates = [i for i, model in enumerate(self.models)
                      if i != source and _exact(model, item, op) == result]
        target = (max(candidates, key=lambda i: (self.weights[i], -i))
                  if candidates else None)
        if target is None:
            self.models.append(ModelAgent(self._seed + len(self.models)))
            self.histories.append([])
            self.starts.append(index)
            self.weights.append(0)
            self.current = len(self.models) - 1
            return
        moved = [j for j in range(self.starts[source], index)
                 if _exact(self.models[target], self.log[j][0], self.log[j][1])
                 == self.log[j][2]]
        if moved:
            self.replays += len(self.histories[source])
            drop = set(moved)
            self.histories[source] = [j for j in self.histories[source]
                                      if j not in drop]
            self.models[source] = ModelAgent(self._seed + source)
            for j in self.histories[source]:
                self.models[source].observe(*self.log[j])
            self.histories[target].extend(moved)
            for j in moved:
                self.models[target].observe(*self.log[j])
        self.current = target
        self.starts[target] = index


def _model_for(name: str, seed: int):
    if name in ("A_minimal", "B_fresh"):
        return LatentModel(seed, capacity=4)
    if name == "E_early_context":
        return TrackedContext(seed)
    if name == "a_first_contradiction":
        return AblationLatentModel(seed, capacity=4, early=True)
    if name == "b_old_before_new":
        return AblationLatentModel(seed, capacity=4, old_before_new=True)
    if name == "c_no_log_context":
        return NoLogContext(seed)
    if name == "d_no_replay_context":
        return NoReplayContext(seed)
    if name == "e_weighted_old_context":
        return WeightedOldContext(seed)
    if name == "f_large_capacity":
        return LatentModel(seed, capacity=64)
    return _ORIGINAL_MODEL_FOR(name, seed)


@contextlib.contextmanager
def _patched_nt3():
    saved = {name: getattr(nt3, name) for name in _PATCHED_ATTRS}
    try:
        nt3.cal = ADAPTER
        nt3._model_for = _model_for
        nt3.ARM_CONDITIONS = ARMS
        nt3.MECHANISM_ARMS = MECHANISM_ARMS
        nt3.DIAGNOSTIC_CONDITIONS = DIAGNOSTIC_CONDITIONS
        nt3.AGENT_CONDITIONS = AGENT_CONDITIONS
        nt3.PRIVILEGED_CONDITIONS = PRIVILEGED_CONDITIONS
        nt3.ORACLE_CONDITIONS = ORACLE_CONDITIONS
        nt3.CONDITIONS = CONDITIONS
        nt3.LEVEL = LEVEL
        yield
    finally:
        for name, value in saved.items():
            setattr(nt3, name, value)


def evaluate(split="val", worlds=6, seeds=(0, 1, 2), workers=1, level=LEVEL,
             commit=UNKNOWN, dirty=UNKNOWN, image=UNKNOWN):
    """Run CTX1 on train/val only; ``test`` is refused."""
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    if level != LEVEL:
        raise ValueError(f"ctx1 runs only the frozen {LEVEL!r} family")
    with _patched_nt3():
        report = nt3.evaluate(split, worlds, seeds, workers, level, commit, dirty,
                              image)
    report["experiment"] = "ctx1"
    report["family"] = "partial_gadgets"
    report["level_calibrated"] = True
    report["parents"] = {"runner": "lab.i1_nt3",
                         "family": "lab.i1_calibration_partial",
                         "adapter": "lab.i1_nt2b"}
    report["ablations"] = dict(ABLATIONS)
    report["settings"].update({
        "family": "partial_gadgets", "depth": 4,
        "calibration_source": "cal7",
        "level_source": "frozen CAL7 partial family from main; no val tuning",
    })
    return report


def render_report(report):
    """Render the reused NT3 tables with the CTX1 condition patch active."""
    with _patched_nt3():
        header = (f"experiment={report.get('experiment', 'ctx1')} "
                  f"level={report['level']} family={report.get('family')} "
                  f"calibrated={report.get('level_calibrated')}")
        return header + "\n\n" + nt3.render_report(report)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.i1_ctx1",
                                     description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--worlds", type=int, default=6)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--jobs", type=int, default=1,
                        help="parallel world workers (default 1)")
    parser.add_argument("--level", default=LEVEL)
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
                          args.commit, args.dirty, args.image)
    except ValueError as error:
        print(f"lab.i1_ctx1: {error}", file=sys.stderr)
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
