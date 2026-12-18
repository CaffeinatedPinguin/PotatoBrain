"""NT4 partial-family replication: mechanisms, budget selection, streams and refusal."""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lab import i1_calibration_partial as partial
from lab import i1_env, i1_life, i1_nt2b as nt2b, i1_nt3 as nt3, i1_nt4 as nt4
from lab.skill_agents import ModelAgent
from lab.skill_belief import TrackedContext
from lab.skill_latent_life import LatentModel
from lab.skill_tasks import shortest_path


class NT4MechanismTest(unittest.TestCase):
    def _setup(self):
        world = partial.task_world("val", 0)
        task = partial.tasks_for_level("val", 0, 1)[0]
        item, op = task.start, 0
        truth = world.apply(item, op)
        wrong = tuple(1 - bit for bit in truth)
        self.assertNotEqual(truth, wrong)
        return world, task, item, op, truth, wrong

    def test_existing_models_keep_their_registered_update_behaviour(self):
        _, _, item, op, truth, wrong = self._setup()
        # A: existing latent-cause baseline rejects one contradiction, then switches/creates.
        base = nt4._model_for("A_minimal", 0)
        self.assertIsInstance(base, LatentModel)
        base.observe(item, op, truth)
        base.observe(item, op, wrong)
        self.assertEqual(base.predict(item, op), truth)
        base.observe(item, op, wrong)
        self.assertNotEqual(base.predict(item, op), truth)
        self.assertGreaterEqual(base.switches + base.creates, 1)
        # overwrite: existing ModelAgent replaces on the first contradiction.
        over = nt4._model_for("C_overwrite", 0)
        self.assertIsInstance(over, ModelAgent)
        over.observe(item, op, truth)
        self.assertEqual(over.predict(item, op), truth)
        over.observe(item, op, wrong)
        self.assertEqual(over.predict(item, op), wrong)
        # E: existing TrackedContext switches/creates on first exact contradiction and
        # preserves the old context's rule.
        early = nt4._model_for("E_early_context", 0)
        self.assertIsInstance(early, TrackedContext)
        early.observe(item, op, truth)
        early.observe(item, op, wrong)
        self.assertNotEqual(early.predict(item, op), truth)
        self.assertGreaterEqual(early.switches, 1)
        self.assertEqual(len(early.models), 2)
        self.assertEqual(early.models[0].predict(item, op), truth)

    def test_builders_attach_models_and_share_the_transition(self):
        world, task, _, _, _, _ = self._setup()
        expected = {"A_minimal": LatentModel, "B_fresh": LatentModel,
                    "C_overwrite": ModelAgent, "E_early_context": TrackedContext}
        for name, cls in expected.items():
            fresh = nt4._fresh_transition(name, world, 0)
            self.assertIsInstance(fresh.model, cls)
            self.assertEqual(fresh.budget, nt4.i1_life.skill_i0.BUDGET)
            self.assertIsNone(fresh.model.predict(task.start, 0))
        env = i1_env.world("val", 0)
        for name in nt4.MECHANISM_ARMS:
            resident = nt4._arm_resident(name, env, 0)
            self.assertIsInstance(resident.transition.model,
                                  expected[name])
            self.assertIs(resident.acquirer.transition, resident.transition)

    def test_shared_partial_stream_is_public_and_deterministic(self):
        world, task, _, _, _, _ = self._setup()
        saved = nt4._patch()
        try:
            first = nt3._generate_stream(world, 0, task.start, 8)
            second = nt3._generate_stream(world, 0, task.start, 8)
        finally:
            nt4._restore(saved)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 8)
        self.assertEqual(first[0][0], task.start)
        for previous, following in zip(first, first[1:]):
            self.assertEqual(previous[2], following[0])
        for item, op, result in first:
            self.assertEqual(result, world.apply(item, op))

    def test_select_main_checkpoint_rule_and_saturation_recording(self):
        def rows(rates_by_chunk):
            keys = list(rates_by_chunk)
            return [{"world": i, "seed": 0,
                     "rates": {key: rates_by_chunk[key][i] for key in keys}}
                    for i in range(len(rates_by_chunk[keys[0]]))]
        # chunk 16 is floor, 32 is non-saturated near 0.5, 64 has ceiling majority,
        # 128 is ceiling: 32 is selected as the only qualifying non-saturated chunk.
        chosen = nt4.select_main_checkpoint(rows({
            "16": [0.0, 0.0, 0.0, 0.0],
            "32": [0.5, 0.5, 0.25, 0.75],
            "64": [1.0, 1.0, 0.5, 1.0],
            "128": [1.0, 1.0, 1.0, 1.0]}), (16, 32, 64, 128))
        self.assertEqual(chosen["selected_main_checkpoint"], 32)
        self.assertTrue(chosen["non_saturated"])
        self.assertEqual(chosen["chunks"]["16"]["floor"], 4)
        self.assertEqual(chosen["chunks"]["128"]["ceiling"], 4)
        # Tie on |pooled - 0.5| and both qualifying: smaller checkpoint wins.
        tie = nt4.select_main_checkpoint(rows({
            "16": [0.25, 0.75, 0.5, 0.5],
            "32": [0.75, 0.25, 0.5, 0.5]}), (16, 32))
        self.assertEqual(tie["selected_main_checkpoint"], 16)
        # No non-saturated chunk: majority ceiling is recorded, not hidden.
        saturated = nt4.select_main_checkpoint(rows({
            "16": [1.0, 1.0, 1.0, 0.0],
            "32": [1.0, 1.0, 1.0, 1.0]}), (16, 32))
        self.assertFalse(saturated["non_saturated"])
        self.assertEqual(saturated["chunks"]["32"]["ceiling"], 4)
        self.assertIn("selected_main_checkpoint", saturated)

    def test_train_budget_and_refusal(self):
        with mock.patch.multiple(nt4, B_OBS=2, CHUNKS=(1, 2)):
            report = nt4.train_budget("train", 1, (0,), workers=1, commit="test",
                                      dirty="yes", image="test")
        self.assertEqual(report["experiment"], "nt4_train_budget")
        self.assertEqual(len(report["rows"]), 1)
        self.assertEqual(set(report["rows"][0]["rates"]), {"1", "2"})
        self.assertEqual(report["rows"][0]["steps"], 2)
        self.assertIn(report["selection"]["selected_main_checkpoint"], (1, 2))
        text = nt4.render_train_budget(report)
        self.assertIn("selected_main_checkpoint=", text)
        for bad in ("val", "test"):
            with self.assertRaises(ValueError):
                nt4.train_budget(bad, 1, (0,))

    def test_condition_metadata_marks_diagnostics_and_oracles(self):
        for name in nt4.AGENT_CONDITIONS:
            meta = nt4._meta(name)
            self.assertTrue(meta["agent"] and not meta["diagnostic"]
                            and not meta["privileged"] and not meta["oracle"])
        for name in nt4.DIAGNOSTIC_CONDITIONS:
            meta = nt4._meta(name)
            self.assertFalse(meta["agent"])
            self.assertTrue(meta["diagnostic"] and meta["privileged"])
        for name in nt4.ORACLE_CONDITIONS:
            self.assertTrue(nt4._meta(name)["oracle"])
        self.assertFalse(nt4._meta("diag_zero_old_knowledge")["oracle"])
        self.assertEqual(set(nt4.AGENT_CONDITIONS) | set(nt4.DIAGNOSTIC_CONDITIONS),
                         set(nt4.CONDITIONS))
        self.assertEqual(nt4.nt2b.ADAPTER.task_world("partial", "val", 0),
                         partial.task_world("val", 0))
        self.assertEqual(len(nt4.nt2b.ADAPTER.tasks_for_level("partial", "val", 0, 4)), 4)

    def test_one_world_end_to_end_schema_snapshot_streams_and_render(self):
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
                mock.patch.object(nt3, "_prior_life", side_effect=light_prior):
            report = nt4.evaluate("val", 1, seeds=(0,), workers=1,
                                  main_checkpoint=1, commit="test", dirty="yes",
                                  image="test")
        self.assertEqual(len(report["rows"]), 2)
        self.assertEqual(report["main_checkpoint"], 1)
        self.assertEqual({row["scenario"] for row in report["rows"]},
                         set(nt4.SCENARIOS))
        for row in report["rows"]:
            self.assertEqual(row["main_checkpoint"], 1)
            self.assertEqual(set(row["conditions"]), set(nt4.CONDITIONS))
            self.assertEqual(row["target_tasks"],
                             4 if row["scenario"] == "change" else 8)
            hashes = {row["life"][name]["protocol"]["acquisition"]["stream_hash"]
                      for name in nt4.ARM_CONDITIONS}
            self.assertEqual(hashes, {row["stream_hash"]})
            self.assertEqual(
                {row["life"][name]["protocol"]["return_phase"]["acquisition"]
                 ["stream_hash"] for name in nt4.ARM_CONDITIONS},
                {row["return_hash"]})
            a_cp = next(cp for cp in row["life"]["A_minimal"]["protocol"]
                        ["checkpoints"] if cp["experiences"] == 1)
            self.assertEqual(row["conditions"]["A_minimal"]["solved_rate"],
                             a_cp["solved_rate"])
            self.assertEqual([cp["experiences"] for cp in
                              row["life"]["A_minimal"]["protocol"]["checkpoints"]],
                             [0, 1, 2])
            self.assertEqual(len(row["life"]["A_minimal"]["self_acquisition"]
                                 ["checkpoints"]), 3)
            self.assertTrue(row["life"]["B_fresh"]["self_acquisition"]
                            ["same_as_main"])
            self.assertFalse(nt4._meta("diag_ceiling")["agent"])
            self.assertTrue(nt4._meta("diag_ceiling")["oracle"])
            self.assertEqual(row["conditions"]["diag_ceiling"]["solved_rate"], 1.0)
            self.assertEqual(row["conditions"]["diag_ceiling"]["solved_rate"],
                             row["diagnostics"]["diag_ceiling"]["solved_rate"])
            self.assertEqual(row["stratum"],
                             nt3._stratum(row["conditions"]["B_fresh"]["solved_rate"]))
            self.assertGreater(row["peak_rss_kib"], 0)
            for name in nt4.MECHANISM_ARMS:
                self.assertIn(name, row["life"])
                self.assertIn("prior", row["life"][name])
                self.assertIn("self_acquisition", row["life"][name])
        for scenario in nt4.SCENARIOS:
            strata = report["strata_by_scenario"][scenario]
            self.assertEqual(set(strata), set(nt4.STRATA))
            self.assertEqual(sum(block["n"] for block in strata.values()), 1)
        text = nt4.render_report(report)
        self.assertNotIn("pending", text)
        for marker in ("diag_remove_old_conflicting agent=no diagnostic=yes "
                       "privileged=yes oracle=yes",
                       "Main evaluation budget: 1 B observations",
                       "Condition solved rate at main checkpoint per world-seed",
                       "Checkpoint curves 0/16/32/64/128",
                       "Retention, acquisition and model changes per seed per arm",
                       "Pooled condition rates at main checkpoint",
                       "Paired effects by fresh-rate stratum",
                       "Retention-loss and memory-growth checks",
                       "Per-seed experienced/updates/prediction/replay/CPU",
                       "self_main", "oracle"):
            self.assertIn(marker, text)

    def test_refusal_and_invalid_arguments(self):
        for call in (
                lambda: nt4.evaluate("test", 1, seeds=(0,)),
                lambda: nt4.evaluate("val", 0, seeds=(0,)),
                lambda: nt4.evaluate("val", 1, seeds=(0,), workers=0),
                lambda: nt4.evaluate("val", 1, seeds=(0,), level="detour6"),
                lambda: nt4.evaluate("val", 1, seeds=(0,), main_checkpoint=3),
                lambda: nt4.train_budget("test", 1, seeds=(0,))):
            with self.assertRaises(ValueError):
                call()
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = nt4.main(["--split", "test", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
            bad_budget = Path(tmp) / "bad-budget.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = nt4.main(["--mode", "train-budget", "--split", "val",
                                 "--out", str(bad_budget)])
            self.assertNotEqual(code, 0)
            self.assertFalse(bad_budget.exists())
            bad_level = Path(tmp) / "bad-level.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = nt4.main(["--split", "val", "--level", "detour6",
                                 "--out", str(bad_level)])
            self.assertNotEqual(code, 0)
            self.assertFalse(bad_level.exists())


if __name__ == "__main__":
    unittest.main()
