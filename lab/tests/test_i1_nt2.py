"""NT2 calibrated stage-6 negative-transfer diagnosis: mechanisms and refusal."""
from __future__ import annotations

import contextlib
import copy
import io
import pickle
import tempfile
import unittest
from pathlib import Path

from lab import i1_calibration as cal
from lab import i1_life, i1_nt2 as nt2
from lab.skill_i0 import I0Agent, TrueRules
from lab.skill_tasks import shortest_path


def _state_without_model(agent):
    clone = copy.deepcopy(agent)
    clone.model = None
    return pickle.dumps(clone, protocol=4)


class NT2MechanismTest(unittest.TestCase):
    def test_filter_conflicting_and_zero_old_knowledge_work_on_copies_only(self):
        detour = cal.task_world(nt2.LEVEL, "val", 0)
        tasks = cal.tasks_for_level(nt2.LEVEL, "val", 0, i1_life.NEW_TASKS)
        agent = i1_life._i1e_fresh_transition("minimal", detour, 0)
        item = tasks[0].start
        op = next(op_id for op_id in range(8)
                  if detour.apply(item, op_id) != item)
        truth = detour.apply(item, op)
        wrong = item
        agent.model.observe(item, op, wrong)
        other_item, other_op = tasks[0].goal, 1
        other_truth = detour.apply(other_item, other_op)
        agent.model.observe(other_item, other_op, other_truth)
        self.assertEqual(agent.model.predict(item, op), wrong)
        ablated = copy.deepcopy(agent)
        nt2._filter_conflicting(ablated, detour)
        self.assertNotEqual(ablated.model.predict(item, op), wrong)
        self.assertEqual(agent.model.predict(item, op), wrong)
        self.assertEqual(agent.model.predict(other_item, other_op), other_truth)
        self.assertEqual(
            len(ablated.model.causes[0].model._results.get(op, {})), 0)
        for cause in ablated.model.causes:
            for op_id, op_table in cause.model._results.items():
                for state, result in op_table.items():
                    self.assertEqual(result, detour.apply(state, op_id))
        observations = [(item, op, truth), (other_item, other_op, other_truth)]
        zero = nt2._zero_old_knowledge(agent, detour, 0, observations)
        self.assertIsNot(zero.model, agent.model)
        self.assertNotEqual(agent.model.predict(item, op), truth)
        for state, op_id, result in observations:
            self.assertEqual(zero.model.predict(state, op_id), result)
        self.assertEqual(agent.model.predict(item, op), wrong)

    def test_ablations_change_only_model_field_on_the_copy(self):
        detour = cal.task_world(nt2.LEVEL, "val", 0)
        task = cal.tasks_for_level(nt2.LEVEL, "val", 0, 1)[0]
        agent = i1_life._i1e_fresh_transition("minimal", detour, 0)
        item, op = task.start, 0
        truth = detour.apply(item, op)
        agent.model.observe(item, op, tuple(1 - bit for bit in truth))
        agent.model.observe(task.goal, 1, detour.apply(task.goal, 1))
        self.assertEqual(agent.model.predict(item, op), tuple(1 - bit for bit in truth))
        agent.start_task()
        self.assertIsNotNone(agent.thinker)
        base_state = _state_without_model(agent)
        ablated = copy.deepcopy(agent)
        nt2._filter_conflicting(ablated, detour)
        self.assertEqual(_state_without_model(ablated), base_state)
        self.assertIsNot(ablated.model, ablated.thinker.model.model)
        self.assertIsNot(ablated.model, agent.model)
        observations = [(item, op, truth)]
        zero = nt2._zero_old_knowledge(agent, detour, 0, observations)
        self.assertEqual(_state_without_model(zero), base_state)
        self.assertIsNot(zero.model, agent.model)
        diag = nt2._diagnostic_model(agent, detour)
        self.assertEqual(_state_without_model(diag), base_state)
        self.assertIsInstance(diag.model, TrueRules)
        self.assertNotIsInstance(agent.model, TrueRules)
        self.assertIn("only agent.model", nt2.ABLATION_DESCRIPTIONS[
            "remove_old_conflicting"])
        self.assertIn("only agent.model", nt2.ABLATION_DESCRIPTIONS[
            "zero_old_knowledge"])
        self.assertIn("only agent.model", nt2.ABLATION_DESCRIPTIONS[
            "diagnostic_model"])

    def test_remove_old_conflicting_is_privileged_oracle_and_cpu_split(self):
        detour = cal.task_world(nt2.LEVEL, "val", 0)
        tasks = cal.tasks_for_level(nt2.LEVEL, "val", 0, i1_life.NEW_TASKS)
        meta = nt2._meta("remove_old_conflicting")
        self.assertFalse(meta["agent"])
        self.assertTrue(meta["diagnostic"])
        self.assertTrue(meta["privileged"])
        self.assertTrue(meta["oracle"])
        for name in nt2.AGENT_CONDITIONS:
            self.assertFalse(nt2._meta(name)["oracle"])
            self.assertTrue(nt2._meta(name)["agent"])
            self.assertFalse(nt2._meta(name)["privileged"])
        for name in nt2.PRIVILEGED_CONDITIONS:
            self.assertTrue(nt2._meta(name)["privileged"])
            self.assertTrue(nt2._meta(name)["oracle"])
        self.assertFalse(nt2._meta("zero_old_knowledge")["privileged"])
        self.assertFalse(nt2._meta("zero_old_knowledge")["oracle"])
        s1, s2, s5 = {"cpu_us": 1.0}, {"cpu_us": 2.0}, {"cpu_us": 3.0}
        stage6 = {"counters": {"organism_cpu_us": 4.0,
                               "diagnostic_cpu_us": 10.0, "cpu_us": 14.0}}
        totals = nt2._cpu_totals(s1, s2, s5, stage6)
        self.assertEqual(totals["organism_cpu_us"], 10.0)
        self.assertEqual(totals["diagnostic_cpu_us"], 10.0)
        self.assertEqual(totals["cpu_us"], 20.0)
        pre = {"cpu_us": 7.5, "solved_rate": 1.0}
        cond = nt2._condition_metrics("fresh", None, detour, tasks, [], pre)
        self.assertEqual(cond["diagnostic_cpu_us"], 7.5)
        self.assertTrue(cond["agent"])
        base = i1_life._i1e_fresh_transition("minimal", detour, 0)
        diag = nt2._diagnostic_model(base, detour)
        self.assertIsInstance(diag.model, TrueRules)
        ceiling = I0Agent(TrueRules(detour), 0)
        metrics = nt2._measure(ceiling, detour, tasks)
        self.assertEqual(metrics["solved_rate"], 1.0)
        self.assertEqual(metrics["prediction_mismatch"], 0)
        self.assertEqual(metrics["prediction_missing"], 0)
        self.assertGreater(metrics["nodes"], 0)
        paths = [shortest_path(detour, task.start, task.goal) for task in tasks]
        self.assertTrue(all(path is not None for path in paths))
        path_metrics = nt2._path_metrics(ceiling, detour, tasks, paths)
        self.assertEqual(path_metrics["path_rate"], 1.0)
        self.assertEqual(path_metrics["path_wrong"], 0)

    def test_paired_differences_and_strata(self):
        self.assertEqual(nt2._stratum(0.0), "floor")
        self.assertEqual(nt2._stratum(1.0), "ceiling")
        self.assertEqual(nt2._stratum(0.5), "other")
        rates = {name: 0.0 for name in nt2.CONDITIONS}
        rates.update({"fresh": 1.0, "experienced_minimal": 0.25,
                      "minimal_extra": 0.0, "with_skills": 0.5})
        paired = nt2._paired_block(rates)
        self.assertEqual(paired["stratum"], "ceiling")
        self.assertEqual(paired["vs_fresh"]["experienced_minimal"], -0.75)
        self.assertEqual(paired["vs_fresh"]["with_skills"], -0.5)
        self.assertEqual(paired["vs_minimal"]["minimal_extra"], -0.25)
        self.assertEqual(paired["vs_minimal"]["with_skills"], 0.25)
        self.assertEqual(paired["vs_minimal"]["fresh"], 0.75)

    def _fake_life(self):
        def stage5(task_hash, verification_hash, full_hash):
            return {"task_stream_hash": task_hash,
                    "verification_stream_hash": verification_hash,
                    "full_stream_hash": full_hash,
                    "actions_before_verification": 3,
                    "ticks_before_verification": 3,
                    "experiences_before_verification": 3,
                    "verification_observations": 2,
                    "verification_updates": 1,
                    "verification_actions": 2,
                    "verification_ticks": 2,
                    "verification_experiences": 2,
                    "experiences": 5, "actions": 2, "ticks": 2}
        def stage6(hash_value, fresh_own=64, own=64):
            return {"observation_hash_experienced": hash_value,
                    "observation_hash_match": True,
                    "counters": {"experiences": own, "own": own,
                                 "delivered": 0},
                    "fresh": {"experiences": 64, "own": fresh_own}}
        base = {"stage5": stage5("t", "e3b0", "t"),
                "stage6": stage6("m")}
        skills = {"stage5": stage5("t", "v", "f"),
                  "stage6": stage6("s")}
        extra = {"stage5": stage5("t", "v", "f"),
                 "stage6": stage6("s")}
        return {"minimal": base, "with_skills": skills, "minimal_extra": extra}

    def test_stream_and_budget_checks_report_required_and_informational(self):
        life = self._fake_life()
        checks = nt2._stream_checks(life)
        self.assertTrue(checks["required_ok"])
        self.assertTrue(checks["task_match"] and checks["pre_budget_match"])
        self.assertTrue(checks["verification_match"]
                        and checks["verification_budget_match"])
        self.assertTrue(checks["stage6_skills_extra_match"])
        self.assertFalse(checks["stage6_minimal_skills_match"])
        self.assertFalse(checks["stage6_minimal_extra_match"])
        self.assertTrue(checks["stage6_budget_match"]
                        and checks["fresh_hash_match"]
                        and checks["fresh_budget_match"])
        bad = self._fake_life()
        bad["minimal_extra"]["stage5"]["task_stream_hash"] = "other"
        self.assertFalse(nt2._stream_checks(bad)["required_ok"])
        bad = self._fake_life()
        bad["minimal_extra"]["stage5"]["verification_experiences"] = 3
        self.assertFalse(nt2._stream_checks(bad)["required_ok"])
        bad = self._fake_life()
        bad["with_skills"]["stage6"]["observation_hash_experienced"] = "other"
        self.assertFalse(nt2._stream_checks(bad)["stage6_skills_extra_match"])
        self.assertFalse(nt2._stream_checks(bad)["required_ok"])
        bad = self._fake_life()
        bad["with_skills"]["stage6"]["fresh"]["own"] = 63
        self.assertFalse(nt2._stream_checks(bad)["required_ok"])

    def test_zero_old_knowledge_replays_observations_like_fresh(self):
        detour = cal.task_world(nt2.LEVEL, "val", 0)
        task = cal.tasks_for_level(nt2.LEVEL, "val", 0, 1)[0]
        observations = [(task.start, 0, detour.apply(task.start, 0))]
        fresh = i1_life._i1e_fresh_transition("minimal", detour, 0)
        for item, op, result in observations:
            fresh.model.observe(item, op, result)
        base = i1_life._i1e_fresh_transition("minimal", detour, 1)
        zero = nt2._zero_old_knowledge(base, detour, 0, observations)
        self.assertEqual(zero.model.predict(task.start, 0),
                         fresh.model.predict(task.start, 0))
        self.assertEqual(len(zero.model.causes), 1)
        self.assertEqual(len(fresh.model.causes), 1)
        self.assertIsNone(base.model.predict(task.start, 0))

    def test_render_report_shows_roles_cpu_and_strata(self):
        stat = {"median": 0.0, "min": 0.0, "max": 0.0, "n": 1}
        conditions = {name: {
            "solved_rate": 0.0, "path_rate": 0.0, "path_missing": 0,
            "path_wrong": 0, "known_exact": 0, "conflicting_exact": 0,
            "contexts": 1, "nodes": 0, "skill_uses": 0, "skills_library": 0,
            "diagnostic_cpu_us": 1.0, **nt2._meta(name)} for name in nt2.CONDITIONS}
        retention = {"old_task_before": 0.0, "old_task_after": 0.0,
                     "old_unchanged_before": 0.0, "old_unchanged_after": 0.0,
                     "old_changed_before": 0.0, "old_changed_after": 0.0,
                     "skills_library_before": 0, "skills_library_after": 0}
        stage6 = {
            "before": {"solved_rate": 0.0},
            "after": {"solved_rate": 0.0, "prediction_mismatch": 0,
                      "path_rate": 0.0, "nodes": 0, "skill_uses": 0},
            "fresh": {"solved_rate": 0.0}, "curve": [{"experiences": 0,
                                                      "solved_rate": 0.0}],
            "recovery_experiences": None, "match_fresh_experiences": None,
            "retention": retention,
            "acquisition": {"model_before": {"conflicting_exact": 0},
                            "model_after": {"conflicting_exact": 0}},
            "counters": {"experiences": 0, "own": 0, "delivered": 0,
                         "updates": 0, "predictions": 0, "replays": 0,
                         "organism_cpu_us": 0.0, "diagnostic_cpu_us": 0.0,
                         "cpu_us": 0.0},
        }
        life = {name: {"stage6": stage6, "skills": None,
                       "counter_totals": {"experiences": 0, "own": 0,
                                          "delivered": 0, "updates": 0,
                                          "predictions": 0, "replays": 0,
                                          "organism_cpu_us": 0.0,
                                          "diagnostic_cpu_us": 0.0,
                                          "cpu_us": 0.0, "state_bytes": 0,
                                          "memory": {"transition": {},
                                                     "latent": {}}}}
                for name in nt2.LIFE_VARIANTS}
        paired = {"stratum": "floor", "fresh_rate": 0.0,
                  "vs_fresh": {name: 0.0 for name in nt2.VS_FRESH},
                  "vs_minimal": {name: 0.0 for name in nt2.VS_MINIMAL}}
        hashes = {key: True for key in (
            "task_match", "pre_budget_match", "verification_match",
            "verification_budget_match", "stage6_skills_extra_match",
            "stage6_minimal_skills_match", "stage6_minimal_extra_match",
            "stage6_budget_match", "fresh_hash_match", "fresh_budget_match",
            "required_ok")}
        hashes.update({key: "0" * 12 for key in (
            "task_stream_hash", "verification_stream_hash", "full_stream_hash",
            "stage6_hash_minimal", "stage6_hash_with_skills")})
        row = {"world": 0, "seed": 0, "conditions": conditions, "life": life,
               "paired": paired, "hashes": hashes}
        summary_conditions = {name: {
            "solved_rate": stat, "path_rate": stat, "nodes": stat,
            "skill_uses": stat, "skills_library": stat,
            "diagnostic_cpu_us": stat, **nt2._meta(name)}
            for name in nt2.CONDITIONS}
        summary_variants = {name: {
            "before_rate": stat, "after_rate": stat, "fresh_rate": stat,
            "experiences": stat, "updates": stat, "predictions": stat,
            "replays": stat, "organism_cpu_us": stat,
            "diagnostic_cpu_us": stat, "cpu_us": stat, "state_bytes": stat,
            "recovery_experiences": stat, "old_task_after": stat,
            "skills_library": stat} for name in nt2.LIFE_VARIANTS}
        summary = {"seed": 0, "runs": 1, "conditions": summary_conditions,
                   "variants": summary_variants,
                   "differences": {name: stat for name in nt2.DIFFERENCES},
                   "paired": {"by_stratum": {
                       stratum: {"n": 1 if stratum == "floor" else 0,
                                 "vs_fresh": {name: stat for name in nt2.VS_FRESH},
                                 "vs_minimal": {name: stat for name in nt2.VS_MINIMAL}}
                       for stratum in nt2.STRATA}}}
        report = {"split": "val", "worlds": 1, "seeds": [0],
                  "level": nt2.LEVEL, "level_calibrated": True,
                  "life_variants": list(nt2.LIFE_VARIANTS),
                  "conditions": list(nt2.CONDITIONS), "rows": [row],
                  "summary": [summary]}
        text = nt2.render_report(report)
        self.assertNotIn("pending", text)
        for marker in (
                "remove_old_conflicting agent=no diagnostic=yes privileged=yes oracle=yes",
                "Paired differences vs fresh per world-seed",
                "Paired differences vs experienced minimal per world-seed",
                "Per-seed paired vs fresh by stratum",
                "Per-seed paired vs experienced minimal by stratum",
                "organism_cpu_us", "diagnostic_cpu_us",
                "stage6_minimal_skills_match", "oracle"):
            self.assertIn(marker, text)

    def test_refusal_and_invalid_arguments(self):
        with self.assertRaises(ValueError):
            nt2.evaluate("test", 1, seeds=(0,))
        with self.assertRaises(ValueError):
            nt2.evaluate("val", 0, seeds=(0,))
        with self.assertRaises(ValueError):
            nt2.evaluate("val", 1, seeds=(0,), workers=0)
        with self.assertRaises(ValueError):
            nt2.evaluate("val", 1, seeds=(0,), level="missing_level")
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = nt2.main(["--split", "test", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
            missing = Path(tmp) / "missing.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = nt2.main(["--split", "val", "--level", "missing_level",
                                 "--out", str(missing)])
            self.assertNotEqual(code, 0)
            self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
