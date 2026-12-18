"""CTX2 ablations: arm mechanism differences, old-context diagnostic, schema and refusal."""
from __future__ import annotations

import contextlib
import io
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from lab import i1_ctx1 as ctx1
from lab import i1_ctx2 as ctx2
from lab import i1_env, i1_nt3 as nt3, i1_nt4 as nt4
from lab.skill_agents import ModelAgent
from lab.skill_belief import TrackedContext
from lab.skill_latent_life import LatentModel


def _item(mask: int):
    return tuple((mask >> bit) & 1 for bit in range(8))


class CTX2MechanismTest(unittest.TestCase):
    def test_factory_reuses_existing_models_and_ctx1_ablations(self):
        expected = {
            "A_minimal": LatentModel,
            "B_fresh": LatentModel,
            "C_overwrite": ModelAgent,
            "E_early_context": TrackedContext,
            "a_first_contradiction": ctx1.AblationLatentModel,
            "c_no_log_context": ctx1.NoLogContext,
        }
        self.assertEqual(set(expected), set(ctx2.ARMS))
        for name, cls in expected.items():
            model = ctx2._model_for(name, 0)
            self.assertIsInstance(model, cls)
            self.assertIsNone(model.predict(_item(0), 0))
        self.assertEqual(ctx2._model_for("A_minimal", 0).capacity, 4)
        self.assertTrue(ctx2._model_for("a_first_contradiction", 0).ablation_early)
        with self.assertRaises(ValueError):
            ctx2._model_for("unknown_arm", 0)

    def test_early_reaction_and_no_log_differ_from_baseline_and_E(self):
        item, op = _item(3), 2
        truth, wrong = _item(5), _item(13)
        base = ctx2._model_for("A_minimal", 0)
        early = ctx2._model_for("a_first_contradiction", 0)
        for model in (base, early):
            model.observe(item, op, truth)
            model.observe(item, op, wrong)
        self.assertEqual(base.predict(item, op), truth)
        self.assertEqual(base.creates, 0)
        self.assertEqual(early.predict(item, op), wrong)
        self.assertEqual(early.creates, 1)
        self.assertEqual(len(early.causes), 2)
        full = ctx2._model_for("E_early_context", 0)
        no_log = ctx2._model_for("c_no_log_context", 0)
        for model in (full, no_log):
            model.observe(item, op, truth)
            model.observe(item, op, wrong)
        self.assertEqual(full.predict(item, op), wrong)
        self.assertEqual(no_log.predict(item, op), wrong)
        self.assertEqual(len(full.models), 2)
        self.assertEqual(len(no_log.models), 2)
        self.assertEqual(len(full.log), 2)
        self.assertEqual(len(no_log.log), 0)
        self.assertEqual(full.models[0].predict(item, op), truth)
        self.assertEqual(no_log.models[0].predict(item, op), truth)
        over = ctx2._model_for("C_overwrite", 0)
        over.observe(item, op, truth)
        over.observe(item, op, wrong)
        self.assertEqual(over.predict(item, op), wrong)
        self.assertEqual(len(over._results.get(op, {})), 1)

    def test_old_context_diagnostic_forces_old_context_on_copy(self):
        old_env = i1_env.world("val", 0).rules
        target_env = ctx2.nt2b.ADAPTER.task_world("partial", "val", 0)
        pairs = [(task.start, op)
                 for task in ctx2.nt2b.ADAPTER.tasks_for_level("partial", "val", 0, 4)
                 for op in range(8)]
        pairs += i1_env.heldout_pairs("val", 0, 16)
        model = TrackedContext(0)
        old_member, new_member = ModelAgent(0), ModelAgent(1)
        for item, op in pairs:
            old_truth = old_env.apply(item, op)
            old_member.observe(item, op, old_truth)
            new_truth = target_env.apply(item, op)
            new_member.observe(item, op, new_truth)
        model.models = [old_member, new_member]
        model.histories = [[], []]
        model.starts = [0, 0]
        model.current = 1
        agent = types.SimpleNamespace(model=model)
        index, info = ctx2._select_old_context(model, old_env, pairs)
        self.assertEqual(index, 0)
        self.assertTrue(info["old_context_available"])
        self.assertEqual(info["old_context_current_before"], 1)
        self.assertEqual(model.current, 1)
        forced = ctx2._force_old_context(agent, old_env, pairs)
        self.assertEqual(model.current, 0)
        self.assertEqual(forced["old_context_index"], 0)
        item, op = pairs[0]
        self.assertEqual(model.predict(item, op), old_env.apply(item, op))
        empty = TrackedContext(0)
        empty.models, empty.current = [], None
        missing_index, missing = ctx2._select_old_context(empty, old_env, pairs)
        self.assertIsNone(missing_index)
        self.assertFalse(missing["old_context_available"])

    def test_condition_metadata_marks_new_diagnostic_privileged(self):
        self.assertEqual(ctx2.CONDITIONS,
                         ctx2.ARMS + ctx2.DIAGNOSTIC_CONDITIONS)
        self.assertIn("a_first_contradiction", ctx2.AGENT_CONDITIONS)
        self.assertIn("c_no_log_context", ctx2.AGENT_CONDITIONS)
        for name in ctx2.AGENT_CONDITIONS:
            meta = ctx2._meta(name)
            self.assertTrue(meta["agent"])
            self.assertFalse(meta["diagnostic"] or meta["privileged"]
                             or meta["oracle"])
        meta = ctx2._meta(ctx2.DIAG_OLD_CONTEXT)
        self.assertFalse(meta["agent"])
        self.assertTrue(meta["diagnostic"] and meta["privileged"] and meta["oracle"])
        self.assertIn("old-world context", ctx2.DIAGNOSTIC_DESCRIPTIONS[
            ctx2.DIAG_OLD_CONTEXT])
        with ctx2._patched_nt4():
            self.assertTrue(ctx2.nt4._meta(ctx2.DIAG_OLD_CONTEXT)["privileged"])
            self.assertEqual(ctx2.nt4.CONDITIONS, ctx2.CONDITIONS)


class CTX2EvaluateTest(unittest.TestCase):
    def test_one_world_end_to_end_schema_old_context_and_render(self):
        def light_prior(name, env, split, index, seed, stream, heldout, life_tasks,
                        assess_tasks, reverse_old, probes, pool_items):
            resident = nt4._arm_resident(name, env, seed)
            return resident, {
                "architecture": nt4.i1_life._i1e_signature(resident),
                "stage1": {}, "stage2": {}, "stage5": {},
                "counters": {key: 0 for key in
                             ("lived", "own", "delivered", "updates",
                              "predictions")},
                "replays": 0, "organism_cpu_us": 0.0}

        with mock.patch.multiple(nt4, B_OBS=2, CHUNKS=(1, 2), RETURN_OBS=1), \
                mock.patch.object(ctx2, "MAIN_CHECKPOINT", 1), \
                mock.patch.object(nt3, "_prior_life", side_effect=light_prior):
            report = ctx2.evaluate("val", 1, seeds=(0,), workers=1,
                                   main_checkpoint=1, commit="test", dirty="yes",
                                   image="test")
        self.assertEqual(report["experiment"], "ctx2")
        self.assertEqual(report["level"], "partial")
        self.assertEqual(report["family"], "partial_gadgets")
        self.assertTrue(report["level_calibrated"])
        self.assertEqual(report["main_checkpoint"], 1)
        self.assertEqual(report["conditions"], list(ctx2.CONDITIONS))
        self.assertEqual(report["arms"], ctx2.ARM_DESCRIPTIONS)
        self.assertEqual(len(report["rows"]), 2)
        self.assertEqual({row["scenario"] for row in report["rows"]},
                         set(ctx2.SCENARIOS))
        for row in report["rows"]:
            self.assertEqual(set(row["conditions"]), set(ctx2.CONDITIONS))
            hashes = {row["life"][name]["protocol"]["acquisition"]["stream_hash"]
                      for name in ctx2.ARMS}
            self.assertEqual(hashes, {row["stream_hash"]})
            self.assertEqual(
                {row["life"][name]["protocol"]["return_phase"]["acquisition"]
                 ["stream_hash"] for name in ctx2.ARMS},
                {row["return_hash"]})
            for name in ctx2.MECHANISM_ARMS:
                self.assertIn(name, row["life"])
                self.assertIn("self_acquisition", row["life"][name])
                self.assertEqual(
                    row["life"][name]["protocol"]["checkpoints"][-1]["experiences"], 2)
            self.assertTrue(row["life"]["B_fresh"]["self_acquisition"]["same_as_main"])
            diag = row["conditions"][ctx2.DIAG_OLD_CONTEXT]
            self.assertEqual(diag, {**row["diagnostics"][ctx2.DIAG_OLD_CONTEXT],
                                    "diagnostic_cpu_us": diag["eval_cpu_us"]})
            self.assertFalse(diag["agent"])
            self.assertTrue(diag["diagnostic"] and diag["privileged"]
                            and diag["oracle"])
            self.assertTrue(diag["old_context_available"])
            self.assertEqual(diag["old_context_index"], 0)
            self.assertEqual(diag["old_context_current_before"], 0)
        self.assertEqual(set(report["old_context_summary"][0]["conditions"]),
                         set(ctx2.CONDITIONS))
        text = ctx2.render_report(report)
        self.assertNotIn("pending", text)
        for marker in ("experiment=ctx2", "family=partial_gadgets",
                       "main_checkpoint=1", "Old-context access vs knowledge-loss",
                       "a_first_contradiction", "c_no_log_context",
                       "diag_old_context agent=no diagnostic=yes privileged=yes "
                       "oracle=yes", "Main evaluation budget: 1 B observations"):
            self.assertIn(marker, text)

    def test_refusal_and_invalid_arguments(self):
        for call in (
                lambda: ctx2.evaluate("test", 1, seeds=(0,)),
                lambda: ctx2.evaluate("val", 0, seeds=(0,)),
                lambda: ctx2.evaluate("val", 1, seeds=(0,), workers=0),
                lambda: ctx2.evaluate("val", 1, seeds=(0,), level="detour6"),
                lambda: ctx2.evaluate("val", 1, seeds=(0,), main_checkpoint=32)):
            with self.assertRaises(ValueError):
                call()
        with tempfile.TemporaryDirectory() as tmp:
            for args, name in (
                    (["--split", "test"], "refused.json"),
                    (["--split", "val", "--level", "detour6"], "bad-level.json"),
                    (["--split", "val", "--main-checkpoint", "32"], "bad-cp.json")):
                target = Path(tmp) / name
                with contextlib.redirect_stderr(io.StringIO()):
                    code = ctx2.main(args + ["--out", str(target)])
                self.assertNotEqual(code, 0)
                self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
