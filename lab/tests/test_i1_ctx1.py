"""CTX1 ablations: mechanism differences, protocol reuse, roles and refusal."""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lab import i1_ctx1 as ctx1
from lab import i1_nt3 as nt3
from lab.skill_belief import TrackedContext
from lab.skill_latent_life import LatentModel


def _item(mask: int):
    return tuple((mask >> bit) & 1 for bit in range(8))


class CTX1MechanismTest(unittest.TestCase):
    def test_factory_builds_existing_models_and_one_factor_ablations(self):
        expected = {
            "A_minimal": LatentModel,
            "B_fresh": LatentModel,
            "E_early_context": TrackedContext,
            "a_first_contradiction": ctx1.AblationLatentModel,
            "b_old_before_new": ctx1.AblationLatentModel,
            "c_no_log_context": ctx1.NoLogContext,
            "d_no_replay_context": ctx1.NoReplayContext,
            "e_weighted_old_context": ctx1.WeightedOldContext,
            "f_large_capacity": LatentModel,
        }
        self.assertEqual(set(expected), set(ctx1.ARMS))
        for name, cls in expected.items():
            model = ctx1._model_for(name, 0)
            self.assertIsInstance(model, cls)
            self.assertIsNone(model.predict(_item(0), 0))
        self.assertEqual(ctx1._model_for("A_minimal", 0).capacity, 4)
        self.assertEqual(ctx1._model_for("f_large_capacity", 0).capacity, 64)
        with self.assertRaises(ValueError):
            ctx1.AblationLatentModel(0, early=True, old_before_new=True)

    def test_a_first_contradiction_switches_one_observation_earlier(self):
        item, op = _item(3), 2
        truth, wrong = _item(5), _item(13)
        base = ctx1._model_for("A_minimal", 0)
        early = ctx1._model_for("a_first_contradiction", 0)
        for model in (base, early):
            model.observe(item, op, truth)
        base.observe(item, op, wrong)
        early.observe(item, op, wrong)
        self.assertEqual(base.predict(item, op), truth)
        self.assertEqual(base.creates, 0)
        self.assertEqual(early.predict(item, op), wrong)
        self.assertEqual(early.creates, 1)
        self.assertEqual(len(early.causes), 2)
        self.assertEqual(early.causes[0].model.predict(item, op), truth)
        base.observe(item, op, wrong)
        self.assertEqual(base.predict(item, op), wrong)
        self.assertEqual(base.creates, 1)

    def test_b_old_before_new_reuses_matching_old_cause(self):
        item, op = _item(7), 1
        truth, wrong = _item(9), _item(2)
        base = ctx1._model_for("A_minimal", 0)
        old_first = ctx1._model_for("b_old_before_new", 0)
        for model in (base, old_first):
            for _ in range(2):
                model.observe(item, op, truth)   # cause 0, weight 2 -> 3
            for _ in range(2):
                model.observe(item, op, wrong)   # cause 1 active, weight 1 -> 2
            self.assertEqual(model.creates, 1)
            self.assertEqual(model.active, 1)
            for _ in range(2):
                model.observe(item, op, truth)
        # Baseline prefers a new cause because alpha=4 > old cause weight=3,
        # while the creation-rule ablation reuses the matching old cause.
        self.assertEqual(base.creates, 2)
        self.assertEqual(len(base.causes), 3)
        self.assertEqual(old_first.creates, 1)
        self.assertEqual(len(old_first.causes), 2)
        self.assertEqual(old_first.active, 0)
        self.assertEqual(old_first.predict(item, op), truth)

    def _context_sequence(self, model):
        p, q = _item(1), _item(2)
        a, b, c = _item(3), _item(4), _item(5)
        model.observe(p, 0, a)
        model.observe(q, 0, b)   # context 0 stores both pairs
        model.observe(p, 0, c)   # new context 1
        model.observe(q, 0, b)
        model.observe(p, 0, a)   # return to context 0; q,b moved/replayed in E
        return model

    def test_c_d_history_log_and_replay_isolated(self):
        p, q = _item(1), _item(2)
        a, b = _item(3), _item(4)
        full = self._context_sequence(ctx1._model_for("E_early_context", 0))
        no_replay = self._context_sequence(
            ctx1._model_for("d_no_replay_context", 0))
        no_log = self._context_sequence(ctx1._model_for("c_no_log_context", 0))
        self.assertEqual(len(full.log), 5)
        self.assertEqual(len(no_replay.log), 5)
        self.assertEqual(len(no_log.log), 0)
        self.assertEqual(len(no_log.histories), len(no_log.models))
        self.assertEqual(full.replays, 2)
        self.assertEqual(no_replay.replays, 0)
        self.assertEqual(no_log.replays, 0)
        for model in (full, no_replay, no_log):
            self.assertEqual(model.current, 0)
            self.assertEqual(model.predict(p, 0), a)
            self.assertEqual(model.predict(q, 0), b)
        # Full repair removed q= b from the source context 1; no-replay/no-log did not.
        self.assertIsNone(full.models[1]._results.get(0, {}).get(q))
        self.assertEqual(no_replay.models[1]._results.get(0, {}).get(q), b)
        self.assertEqual(no_log.models[1]._results.get(0, {}).get(q), b)

    def test_e_weighted_old_selection_differs_only_when_old_contexts_match(self):
        p, q, s, t = _item(1), _item(2), _item(3), _item(4)
        a, c, b, d, e1, e2, z = (_item(5), _item(6), _item(7), _item(8),
                                 _item(9), _item(10), _item(11))
        first = ctx1._model_for("E_early_context", 0)
        weighted = ctx1._model_for("e_weighted_old_context", 0)
        for model in (first, weighted):
            model.observe(p, 0, a)       # ctx0
            model.observe(p, 0, c)       # ctx1
            model.observe(q, 0, b)
            model.observe(s, 0, d)
            for _ in range(3):
                model.observe(q, 0, b)   # ctx1 weight becomes higher
            model.observe(p, 0, a)       # back to ctx0
            model.observe(s, 0, d)       # ctx0 also stores s=d
            model.observe(t, 0, e1)
            model.observe(t, 0, e2)      # ctx2
            model.observe(s, 0, z)
            model.observe(s, 0, d)       # both ctx0 and ctx1 store d
        self.assertEqual(len(first.models), 3)
        self.assertEqual(len(weighted.models), 3)
        self.assertEqual(first.current, 0)
        self.assertEqual(weighted.current, 1)
        self.assertEqual(first.predict(s, 0), d)
        self.assertEqual(weighted.predict(s, 0), d)

    def test_f_capacity_limit_evicts_only_bounded_latent_model(self):
        item, op = _item(0), 0
        results = [_item(mask) for mask in (1, 2, 4, 8, 16)]
        base = ctx1._model_for("A_minimal", 0)
        large = ctx1._model_for("f_large_capacity", 0)
        for result in results:
            for model in (base, large):
                model.observe(item, op, result)
                model.observe(item, op, result)
        self.assertEqual(len(base.causes), 4)
        self.assertEqual(base.evictions, 1)
        self.assertEqual(base.creates, 4)
        self.assertEqual(len(large.causes), 5)
        self.assertEqual(large.evictions, 0)
        self.assertEqual(large.creates, 4)

    def test_condition_metadata_marks_diagnostics_and_oracles(self):
        self.assertEqual(ctx1.CONDITIONS,
                         ctx1.ARMS + ctx1.DIAGNOSTIC_CONDITIONS)
        self.assertEqual(set(ctx1.ABLATIONS), set(ctx1.ARMS))
        with ctx1._patched_nt3():
            for name in ctx1.AGENT_CONDITIONS:
                meta = nt3._meta(name)
                self.assertTrue(meta["agent"])
                self.assertFalse(meta["diagnostic"] or meta["privileged"]
                                 or meta["oracle"])
            for name in ctx1.DIAGNOSTIC_CONDITIONS:
                meta = nt3._meta(name)
                self.assertFalse(meta["agent"])
                self.assertTrue(meta["diagnostic"] and meta["privileged"])
            for name in ctx1.ORACLE_CONDITIONS:
                self.assertTrue(nt3._meta(name)["oracle"])


class CTX1EvaluateTest(unittest.TestCase):
    def test_one_world_end_to_end_schema_streams_and_render(self):
        saved = (nt3.ARM_CONDITIONS, nt3.MECHANISM_ARMS, nt3.CONDITIONS,
                 nt3.cal, nt3._model_for, nt3.LEVEL)
        with mock.patch.multiple(nt3, B_OBS=2, CHUNKS=(1, 2), RETURN_OBS=1):
            report = ctx1.evaluate("val", 1, seeds=(0,), workers=1,
                                   commit="test", dirty="yes", image="test")
        self.assertEqual(saved,
                         (nt3.ARM_CONDITIONS, nt3.MECHANISM_ARMS, nt3.CONDITIONS,
                          nt3.cal, nt3._model_for, nt3.LEVEL))
        self.assertEqual(report["experiment"], "ctx1")
        self.assertEqual(report["level"], "partial")
        self.assertEqual(report["family"], "partial_gadgets")
        self.assertTrue(report["level_calibrated"])
        self.assertEqual(report["conditions"], list(ctx1.CONDITIONS))
        self.assertEqual(report["ablations"], ctx1.ABLATIONS)
        self.assertEqual(len(report["rows"]), 2)
        self.assertEqual({row["scenario"] for row in report["rows"]},
                         set(nt3.SCENARIOS))
        for row in report["rows"]:
            self.assertEqual(set(row["conditions"]), set(ctx1.CONDITIONS))
            self.assertEqual(row["target_tasks"],
                             4 if row["scenario"] == "change" else 8)
            hashes = {row["life"][name]["protocol"]["acquisition"]["stream_hash"]
                      for name in ctx1.ARMS}
            self.assertEqual(hashes, {row["stream_hash"]})
            self.assertEqual(
                {row["life"][name]["protocol"]["return_phase"]["acquisition"]
                 ["stream_hash"] for name in ctx1.ARMS},
                {row["return_hash"]})
            for name in ctx1.MECHANISM_ARMS:
                self.assertIn(name, row["life"])
                self.assertEqual(
                    row["life"][name]["protocol"]["checkpoints"][-1]
                    ["experiences"], 2)
            self.assertFalse(nt3._meta("diag_ceiling")["agent"])
            self.assertTrue(nt3._meta("diag_ceiling")["oracle"])
        text = ctx1.render_report(report)
        self.assertNotIn("pending", text)
        for marker in ("experiment=ctx1", "family=partial_gadgets",
                       "a_first_contradiction", "b_old_before_new",
                       "c_no_log_context", "d_no_replay_context",
                       "e_weighted_old_context", "f_large_capacity",
                       "diag_ceiling agent=no diagnostic=yes",
                       "descriptive Wilson 95% intervals"):
            self.assertIn(marker, text)

    def test_refusal_and_invalid_arguments(self):
        with self.assertRaises(ValueError):
            ctx1.evaluate("test", 1, seeds=(0,))
        with self.assertRaises(ValueError):
            ctx1.evaluate("val", 0, seeds=(0,))
        with self.assertRaises(ValueError):
            ctx1.evaluate("val", 1, seeds=(0,), level="detour6")
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = ctx1.main(["--split", "test", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
            missing = Path(tmp) / "missing.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = ctx1.main(["--split", "val", "--level", "detour6",
                                  "--out", str(missing)])
            self.assertNotEqual(code, 0)
            self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
