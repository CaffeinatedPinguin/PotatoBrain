"""NT3 self-limited negative transfer: mechanisms, streams and refusal."""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lab import i1_calibration as cal
from lab import i1_env, i1_life, i1_nt3 as nt3
from lab.skill_belief import BeliefAgent, TrackedContext
from lab.skill_latent_life import LatentModel
from lab.skill_noise import WindowAgent
from lab.skill_tasks import shortest_path


class NT3MechanismTest(unittest.TestCase):
    def _setup(self):
        detour = cal.task_world(nt3.LEVEL, "val", 0)
        task = cal.tasks_for_level(nt3.LEVEL, "val", 0, 1)[0]
        item, op = task.start, 0
        truth = detour.apply(item, op)
        wrong = tuple(1 - bit for bit in truth)
        self.assertNotEqual(truth, wrong)
        return detour, task, item, op, truth, wrong

    def test_existing_mechanisms_change_only_on_their_registered_evidence(self):
        detour, task, item, op, truth, wrong = self._setup()
        # A: existing latent-cause baseline rejects one contradiction, then switches/creates.
        base = nt3._model_for("A_minimal", 0)
        self.assertIsInstance(base, LatentModel)
        base.observe(item, op, truth)
        self.assertEqual(base.predict(item, op), truth)
        base.observe(item, op, wrong)
        self.assertEqual(base.predict(item, op), truth)
        base.observe(item, op, wrong)
        self.assertNotEqual(base.predict(item, op), truth)
        self.assertGreaterEqual(base.switches + base.creates, 1)

        # C: existing per-pair trust is lowered on contradiction, not immediately replaced.
        trust = nt3._model_for("C_trust", 0)
        self.assertIsInstance(trust, BeliefAgent)
        trust.observe(item, op, truth)
        trust.observe(item, op, truth)
        trust.observe(item, op, wrong)
        self.assertEqual(trust.predict(item, op), truth)
        self.assertGreaterEqual(trust.rejected, 1)

        # D: existing local window updates the pair only after repeated equal new results.
        repeat = nt3._model_for("D_repeat_update", 0)
        self.assertIsInstance(repeat, WindowAgent)
        for _ in range(4):
            repeat.observe(item, op, truth)
        repeat.observe(item, op, wrong)
        repeat.observe(item, op, wrong)
        self.assertEqual(repeat.predict(item, op), truth)
        self.assertEqual(repeat.changes, 0)
        repeat.observe(item, op, wrong)
        self.assertEqual(repeat.predict(item, op), wrong)
        self.assertEqual(repeat.changes, 1)

        # E: existing context mechanism switches/creates on the first exact contradiction
        # and preserves the old context rule.
        early = nt3._model_for("E_early_context", 0)
        self.assertIsInstance(early, TrackedContext)
        early.observe(item, op, truth)
        early.observe(item, op, wrong)
        self.assertNotEqual(early.predict(item, op), truth)
        self.assertGreaterEqual(early.switches, 1)
        self.assertEqual(len(early.models), 2)
        self.assertEqual(early.models[0].predict(item, op), truth)

    def test_fresh_and_prior_builders_attach_the_selected_model(self):
        detour, task, _, _, _, _ = self._setup()
        for name, cls in (("A_minimal", LatentModel), ("B_fresh", LatentModel),
                          ("C_trust", BeliefAgent),
                          ("D_repeat_update", WindowAgent),
                          ("E_early_context", TrackedContext)):
            fresh = nt3._fresh_transition(name, detour, 0)
            self.assertIsInstance(fresh.model, cls)
            self.assertEqual(fresh.budget, nt3.i1_life.skill_i0.BUDGET)
            self.assertIsNone(fresh.model.predict(task.start, 0))
        env = i1_env.world("val", 0)
        for name in nt3.MECHANISM_ARMS:
            resident = nt3._arm_resident(name, env, 0)
            self.assertIsInstance(resident.transition.model,
                                  type(nt3._model_for(name, 0)))
            self.assertIs(resident.acquirer.transition, resident.transition)

    def test_shared_stream_is_deterministic_public_observation_sequence(self):
        detour, task, _, _, _, _ = self._setup()
        first = nt3._generate_stream(detour, 0, task.start, 8)
        second = nt3._generate_stream(detour, 0, task.start, 8)
        self.assertEqual(first, second)
        self.assertEqual(i1_life._observation_hash(first),
                         i1_life._observation_hash(second))
        self.assertEqual(first[0][0], task.start)
        for previous, following in zip(first, first[1:]):
            self.assertEqual(previous[2], following[0])
        for item, op, result in first:
            self.assertEqual(result, detour.apply(item, op))

    def test_protocol_checkpoints_stream_hash_and_return_copy(self):
        detour, task, _, _, _, _ = self._setup()
        env = i1_env.world("val", 0)
        pool = i1_env.a_tasks("val", 0, i1_env.A_TASKS + i1_env.A_ASSESS, env.rules)
        assess_tasks = pool[i1_env.A_TASKS:i1_env.A_TASKS + i1_env.A_ASSESS]
        reverse = i1_life._reverse(env.rules)
        old_paths = [shortest_path(env.rules, t.start, t.goal) or []
                     for t in assess_tasks]
        probes = i1_env.heldout_pairs("val", 0, i1_life.CHANGE_PROBES)
        changed = [pair for pair in probes
                   if env.rules.apply(*pair) != env.changed.apply(*pair)]
        obs_b = nt3._generate_stream(detour, 0, task.start, 2)
        obs_return = nt3._generate_stream(env.rules, 11, assess_tasks[-1].start, 1)
        with mock.patch.multiple(nt3, B_OBS=2, CHUNKS=(1, 2), RETURN_OBS=1):
            agent = nt3._fresh_transition("A_minimal", detour, 0)
            result, at_128 = nt3._run_protocol(
                agent, detour, [task], [shortest_path(detour, task.start, task.goal)],
                env.rules, assess_tasks, env.changed, probes, changed, obs_b,
                obs_return, 0, keep_at_128=True)
            self.assertEqual([cp["experiences"] for cp in result["checkpoints"]],
                             [0, 1, 2])
            self.assertEqual(result["acquisition"]["steps"], 2)
            self.assertEqual(result["acquisition"]["experiences"], 2)
            self.assertEqual(result["acquisition"]["stream_hash"],
                             i1_life._observation_hash(obs_b))
            self.assertEqual(result["return_phase"]["acquisition"]["stream_hash"],
                             i1_life._observation_hash(obs_return))
            self.assertEqual(result["return_phase"]["checkpoint"]["experiences"], 1)
            self.assertIsNotNone(at_128)
            self.assertIsNot(at_128, agent)
            self.assertIsNone(at_128.thinker)
            # Self-directed acquisition chooses its own valid stream on copies.
            own_agent = nt3._fresh_transition("A_minimal", detour, 0)
            own, _ = nt3._run_protocol(
                own_agent, detour, [task],
                [shortest_path(detour, task.start, task.goal)],
                env.rules, assess_tasks, env.changed, probes, changed, None,
                obs_return, 0)
            self.assertEqual(own["acquisition"]["steps"], 2)
            self.assertEqual(len(own["acquisition"]["stream_hash"]), 64)
            self.assertEqual(own["acquisition"]["experiences"], 2)

    def test_fresh_strata_classification(self):
        self.assertEqual(nt3._stratum(0.0), "floor")
        self.assertEqual(nt3._stratum(1.0), "ceiling")
        self.assertEqual(nt3._stratum(0.25), "other")
        self.assertEqual(nt3._stratum(None), "other")
        self.assertEqual(nt3.STRATA, ("floor", "ceiling", "other"))

    def test_condition_metadata_marks_diagnostics_and_oracles(self):
        for name in nt3.AGENT_CONDITIONS:
            meta = nt3._meta(name)
            self.assertTrue(meta["agent"] and not meta["diagnostic"]
                            and not meta["privileged"] and not meta["oracle"])
        for name in nt3.DIAGNOSTIC_CONDITIONS:
            meta = nt3._meta(name)
            self.assertFalse(meta["agent"])
            self.assertTrue(meta["diagnostic"] and meta["privileged"])
        for name in nt3.ORACLE_CONDITIONS:
            self.assertTrue(nt3._meta(name)["oracle"])
        self.assertFalse(nt3._meta("diag_zero_old_knowledge")["oracle"])
        self.assertEqual(set(nt3.AGENT_CONDITIONS) | set(nt3.DIAGNOSTIC_CONDITIONS),
                         set(nt3.CONDITIONS))

    def test_one_world_end_to_end_schema_streams_and_render(self):
        with mock.patch.multiple(nt3, B_OBS=2, CHUNKS=(1, 2), RETURN_OBS=1):
            report = nt3.evaluate("val", 1, seeds=(0,), workers=1,
                                  commit="test", dirty="yes", image="test")
        self.assertEqual(len(report["rows"]), 2)
        scenarios = {row["scenario"] for row in report["rows"]}
        self.assertEqual(scenarios, set(nt3.SCENARIOS))
        for row in report["rows"]:
            self.assertEqual(set(row["conditions"]), set(nt3.CONDITIONS))
            self.assertEqual(row["target_tasks"],
                             4 if row["scenario"] == "change" else 8)
            hashes = {row["life"][name]["protocol"]["acquisition"]["stream_hash"]
                      for name in nt3.ARM_CONDITIONS}
            self.assertEqual(hashes, {row["stream_hash"]})
            self.assertEqual(
                {row["life"][name]["protocol"]["return_phase"]["acquisition"]["stream_hash"]
                 for name in nt3.ARM_CONDITIONS}, {row["return_hash"]})
            self.assertEqual(
                row["life"]["A_minimal"]["protocol"]["checkpoints"][-1]["experiences"], 2)
            self.assertFalse(nt3._meta("diag_ceiling")["agent"])
            self.assertTrue(nt3._meta("diag_ceiling")["oracle"])
            self.assertEqual(
                row["stratum"],
                nt3._stratum(row["conditions"]["B_fresh"]["solved_rate"]))
            for name in nt3.MECHANISM_ARMS:
                self.assertIn(name, row["life"])
                self.assertIn("prior", row["life"][name])
                self.assertIn("self_acquisition", row["life"][name])
        for scenario in nt3.SCENARIOS:
            strata = report["strata_by_scenario"][scenario]
            self.assertEqual(set(strata), set(nt3.STRATA))
            self.assertEqual(sum(block["n"] for block in strata.values()), 1)
        text = nt3.render_report(report)
        self.assertNotIn("pending", text)
        for marker in ("diag_remove_old_conflicting agent=no diagnostic=yes "
                       "privileged=yes oracle=yes",
                       "Condition solved rate at 128 B observations",
                       "Checkpoint curves 0/16/32/64/128",
                       "Retention, memory and acquisition per seed per arm",
                       "Per-seed experienced/updates/prediction/replay/CPU",
                       "Overall paired summaries per scenario",
                       "Paired differences by fresh-rate stratum",
                       "descriptive Wilson 95% intervals",
                       "self_final", "oracle"):
            self.assertIn(marker, text)

    def test_refusal_and_invalid_arguments(self):
        with self.assertRaises(ValueError):
            nt3.evaluate("test", 1, seeds=(0,))
        with self.assertRaises(ValueError):
            nt3.evaluate("val", 0, seeds=(0,))
        with self.assertRaises(ValueError):
            nt3.evaluate("val", 1, seeds=(0,), workers=0)
        with self.assertRaises(ValueError):
            nt3.evaluate("val", 1, seeds=(0,), level="missing_level")
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = nt3.main(["--split", "test", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
            missing = Path(tmp) / "missing.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = nt3.main(["--split", "val", "--level", "missing_level",
                                 "--out", str(missing)])
            self.assertNotEqual(code, 0)
            self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
