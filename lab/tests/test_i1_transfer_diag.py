"""NT1 negative-transfer diagnosis: mechanisms, refusal, copies and val pilot."""
from __future__ import annotations

import atexit
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from lab import i1_env, i1_life, i1_transfer_diag as td
from lab.skill_i0 import TrueRules


class TransferDiagMechanismTest(unittest.TestCase):
    def setUp(self):
        self.detour = i1_env.new_problem_world("val", 0)
        self.task = i1_env.new_problem_tasks("val", 0, 1)[0]
        self.items = [self.task.start, self.task.goal,
                      tuple(1 - bit for bit in self.task.start)]
        self.old_agent = i1_life._transition_agent("resident", self.detour, 0)
        model = self.old_agent.model
        item0, item1 = self.items[0], self.items[1]
        truth0 = self.detour.apply(item0, 0)
        truth1 = self.detour.apply(item1, 1)
        self.conflict = tuple(1 - bit for bit in truth0)
        model.observe(item0, 0, self.conflict)
        model.observe(item1, 1, truth1)
        self.prior_count = len(model.log)
        self.observations = [(item0, 0, truth0), (item1, 1, truth1)]
        for item, op, result in self.observations:
            self.old_agent.observe(item, op, result)

    def test_remove_conflicting_filters_only_old_conflicting_samples_on_copy(self):
        original_log = list(self.old_agent.model.log)
        original_models = copy.deepcopy(self.old_agent.model.models)
        copy_agent = copy.deepcopy(self.old_agent)
        td._remove_conflicting(copy_agent, self.detour, self.prior_count)
        old_context = copy_agent.model.models[0]
        self.assertEqual(old_context.predict(*self.observations[1][:2]),
                         self.observations[1][2])
        self.assertNotEqual(old_context.predict(self.items[0], 0), self.conflict)
        self.assertEqual(copy_agent.model.models[1].predict(self.items[0], 0),
                         self.observations[0][2])
        for member in copy_agent.model.models:
            for op, table in member._results.items():
                for item, result in table.items():
                    self.assertEqual(result, self.detour.apply(item, op))
        self.assertEqual(self.old_agent.model.log, original_log)
        self.assertEqual(self.old_agent.model.models[0]._results[0][self.items[0]],
                         self.conflict)
        self.assertEqual(self.old_agent.model.models[0].predict(self.items[0], 0),
                         original_models[0].predict(self.items[0], 0))

    def test_zero_context_replays_new_observations_on_copy_without_touching_original(self):
        original_contexts = len(self.old_agent.model.models)
        original_log = len(self.old_agent.model.log)
        copy_agent = td._condition_agent(
            "zero_context", self.old_agent, self.old_agent, self.old_agent,
            self.detour, self.observations, self.prior_count)
        self.assertIsNot(copy_agent.model, self.old_agent.model)
        self.assertEqual(len(copy_agent.model.models), 1)
        self.assertEqual(len(copy_agent.model.log), len(self.observations))
        for item, op, result in self.observations:
            self.assertEqual(copy_agent.model.predict(item, op), result)
        self.assertEqual(len(self.old_agent.model.models), original_contexts)
        self.assertEqual(len(self.old_agent.model.log), original_log)

    def test_full_budget_diagnostic_model_and_condition_metadata(self):
        budget = self.old_agent.budget
        full = td._condition_agent(
            "full_budget", self.old_agent, self.old_agent, self.old_agent,
            self.detour, self.observations, self.prior_count)
        self.assertEqual(full.budget, td.MAX_NODES)
        self.assertGreater(full.budget, budget)
        self.assertEqual(self.old_agent.budget, budget)
        diag = td._condition_agent(
            "diagnostic_model", self.old_agent, self.old_agent, self.old_agent,
            self.detour, self.observations, self.prior_count)
        self.assertIsInstance(diag.model, TrueRules)
        self.assertTrue(td._condition_meta("diagnostic_model")["diagnostic"])
        self.assertTrue(td._condition_meta("diagnostic_model")["privileged"])
        self.assertFalse(td._condition_meta("diagnostic_model")["agent"])
        for name in td.AGENT_CONDITIONS:
            self.assertTrue(td._condition_meta(name)["agent"])
            self.assertFalse(td._condition_meta(name)["privileged"])
            copy_agent = td._condition_agent(
                name, self.old_agent, self.old_agent, self.old_agent,
                self.detour, self.observations, self.prior_count)
            self.assertNotIsInstance(copy_agent.model, TrueRules)
        self.assertFalse(td._condition_meta("fresh_zero")["agent"])

    def test_trace_divergence_reports_first_prediction_and_decision_tick(self):
        fresh = [
            {"tick": 0, "item": (0, 0), "op": 0, "pred": (1, 0), "result": (1, 0)},
            {"tick": 1, "item": (1, 0), "op": 1, "pred": (1, 1), "result": (1, 1)},
        ]
        experienced = copy.deepcopy(fresh)
        experienced[1]["op"] = 2
        same_prediction = td._trace_divergence(experienced, fresh,
                                               lambda item, op: fresh[0]["pred"]
                                               if op == 0 else None)
        self.assertIsNotNone(same_prediction["decision"])
        self.assertEqual(same_prediction["decision"]["tick"], 1)
        self.assertEqual(same_prediction["decision"]["experienced"], 2)
        self.assertEqual(same_prediction["prediction"]["tick"], 1)
        self.assertIsNone(same_prediction["prediction"]["experienced"])
        bad_prediction = td._trace_divergence(
            fresh, fresh, lambda item, op: (1, 1) if op == 0 else (1, 1))
        self.assertIsNone(bad_prediction["decision"])
        self.assertEqual(bad_prediction["prediction"]["tick"], 0)


class TransferDiagReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "val.json"
            cls.code = td.main(["--split", "val", "--worlds", "1", "--seeds", "0",
                                "--jobs", "1", "--out", str(output)])
            cls.report = json.loads(output.read_text(encoding="utf-8")) if cls.code == 0 else {}

    def test_report_rows_conditions_first_divergence_and_refusal(self):
        self.assertEqual(self.code, 0)
        self.assertEqual((self.report["split"], self.report["worlds"]), ("val", 1))
        self.assertEqual(len(self.report["rows"]), 1)
        self.assertEqual(len(self.report["summary"]), 1)
        row = self.report["rows"][0]
        self.assertEqual(set(row["conditions"]), set(td.CONDITIONS))
        self.assertEqual(set(row["causes"]), set(td.CAUSES))
        self.assertTrue({"acquisition_step", "task", "decision", "prediction"}
                        <= set(row["first_divergence"]))
        self.assertEqual(row["acquisition"]["experiences"], i1_life.NEW_LEARN)
        self.assertEqual(row["counters"]["delivered"], 0)
        self.assertGreater(row["counters"]["experiences"], 0)
        self.assertGreater(row["counters"]["updates"], 0)
        self.assertGreaterEqual(row["counters"]["state_bytes"], 0)
        self.assertGreaterEqual(row["conditions"]["fresh_zero"]["solved_rate"],
                                0.0)
        self.assertGreaterEqual(row["conditions"]["fresh"]["solved_rate"],
                                row["conditions"]["experienced"]["solved_rate"])
        self.assertEqual(sum(row["conditions"]["fresh"]["cause_counts"].values()),
                         i1_life.NEW_TASKS)
        self.assertFalse(row["conditions"]["diagnostic_model"]["agent"])
        self.assertTrue(row["conditions"]["diagnostic_model"]["privileged"])
        self.assertTrue(row["conditions"]["diagnostic_model"]["diagnostic"])
        self.assertTrue(row["conditions"]["experienced"]["agent"])
        self.assertFalse(row["conditions"]["fresh_zero"]["agent"])
        text = td.render_report_diag(self.report)
        self.assertNotIn("pending", text)
        for marker in ("Condition solved rate", "cause gains", "first divergence",
                       "State before and after", "Stage-5 change", "Counters",
                       "medians and per-world ranges"):
            self.assertIn(marker, text)
        with self.assertRaises(ValueError):
            td.evaluate("test", 1, seeds=(0,))
        with self.assertRaises(ValueError):
            td.evaluate("val", 0, seeds=(0,))
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = td.main(["--split", "test", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())

    def test_parallel_world_workers_keep_world_order_and_determinism(self):
        report = td.evaluate("val", worlds=2, seeds=(0,), workers=2)
        self.assertEqual([row["world"] for row in report["rows"]], [0, 1])
        self.assertEqual(len(report["summary"]), 1)
        single = td._diag_world("val", 1, (0,))
        self.assertEqual(report["rows"][1]["conditions"]["experienced"]["solved"],
                         single[0]["conditions"]["experienced"]["solved"])
        self.assertEqual(report["rows"][1]["first_divergence"],
                         single[0]["first_divergence"])


class TransferDiagPilotTest(unittest.TestCase):
    def test_val_pilot_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "transfer-diag-val.json"
            code = td.main([
                "--split", "val", "--worlds", "5", "--seeds", "0,1,2",
                "--jobs", "2", "--commit", "unknown", "--dirty", "yes",
                "--image", "python:3.13.18-slim", "--out", str(output)])
            self.assertEqual(code, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(report["rows"]), 5 * 3)
            self.assertEqual(len(report["summary"]), 3)
            text = td.render_report_diag(report)
            atexit.register(lambda: print("\n=== I1 TRANSFER DIAG PILOT ===\n" + text))
            self.assertNotIn("pending", text)
            for marker in ("Condition solved rate", "cause gains",
                           "first divergence", "State before and after",
                           "Stage-5 change", "Counters", "medians and per-world ranges"):
                self.assertIn(marker, text)
            for row in report["rows"]:
                self.assertEqual(set(row["conditions"]), set(td.CONDITIONS))
                self.assertEqual(row["counters"]["delivered"], 0)
                self.assertTrue(row["conditions"]["diagnostic_model"]["diagnostic"])
                self.assertFalse(row["conditions"]["diagnostic_model"]["agent"])


if __name__ == "__main__":
    unittest.main()
