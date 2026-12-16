"""Tests for integrated latent-cause life and per-context successor-feature screening."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from lab import skill_latent_life
from lab.skill import world
from lab.skill_i0 import TrueRules
from lab.skill_needs import needs_task
from lab.skill_tasks import practice
from lab import skill_sf


class LatentLifeMechanismTest(unittest.TestCase):
    def test_learners_have_no_environment_and_ceiling_is_marked(self):
        env = world("val", 0)
        for name in skill_latent_life.AGENTS:
            agent = skill_latent_life._model(name, 0, env)
            if name == "ceiling":
                self.assertIsInstance(agent, TrueRules)
                self.assertTrue(hasattr(agent, "env"))
            else:
                self.assertIsNone(getattr(agent, "env", None))
        latent = skill_latent_life._model("latent", 0, env)
        self.assertEqual(latent.current, 0)
        self.assertEqual(len(latent.models), 1)
        latent.observe((0,) * 8, 0, (1,) + (0,) * 7)
        self.assertEqual(len(latent.models), 1)
        self.assertTrue(hasattr(latent.models[0], "_results"))

    def test_life_resident_task_success_fresh_and_capacity_one(self):
        report = skill_latent_life.evaluate_life(
            "val", worlds=1, seeds=(0, 1), scenarios=("rare",),
            agents=("overwrite", "latent", "latent_cap1", "ceiling"))
        rows = report["rows"]
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertEqual(row["experiences"], 288)
            self.assertIn("task_success_after", row)
            self.assertIn("task_success_fresh", row)
            self.assertGreaterEqual(row["task_success_after"], 0.0)
            self.assertGreaterEqual(row["task_success_fresh"], 0.0)
            if row["agent"] == "latent":
                self.assertEqual(row["replays"], 0)
                self.assertEqual(row["memory"]["log"], 0)
                self.assertLessEqual(row["memory"]["causes"], 4)
            if row["agent"] == "latent_cap1":
                self.assertLessEqual(row["memory"]["causes"], 1)
            if row["agent"] == "ceiling":
                self.assertTrue(row["ceiling"])
                self.assertEqual(row["task_success_after"], 1.0)
                self.assertEqual(row["task_success_fresh"], 1.0)
                self.assertEqual(row["prediction"], 1.0)
        summary = {(s["scenario"], s["agent"]): s for s in report["summary"]}
        self.assertEqual(set(summary[("rare", "latent")]["per_seed"]), {"0", "1"})
        self.assertEqual(summary[("rare", "latent")]["runs"], 2)

    def test_many_contexts_evict_old_rule_under_limited_memory(self):
        report = skill_latent_life.evaluate_life(
            "val", worlds=1, seeds=(0,), scenarios=("contexts",),
            agents=("latent_cap2", "latent"))
        rows = {row["agent"]: row for row in report["rows"]}
        row = rows["latent_cap2"]
        self.assertGreaterEqual(row["evictions"], 1)
        self.assertGreaterEqual(row["evicted_count"], 1)
        self.assertLessEqual(row["memory"]["causes"], 2)
        labels = {e["context"] for e in row["evicted_causes"]}
        self.assertTrue(labels)
        self.assertTrue(labels <= {"A", "C1", "C2", "C3", "C4", "C5"})
        self.assertEqual(row["evicted_old_rule"],
                         sum(e["stored_old_rule"] for e in row["evicted_causes"]))
        summary = {s["agent"]: s for s in report["summary"]}
        self.assertGreaterEqual(
            sum(summary["latent_cap2"]["evicted_label_counts"].values()), 1)

    def test_sf_cache_key_invalidates_task_representation_weights(self):
        manager = skill_latent_life._SFManager("latent_sf", 0, latent_capacity=2)
        task, other = needs_task("val", 0), needs_task("val", 1)
        self.assertNotEqual(task, other)
        pairs, env = practice("val", 0, 8), world("val", 0)
        for step in range(24):
            item, op = pairs[step % len(pairs)]
            manager.observe(item, op, env.apply(item, op))
        first = manager.bundle(task, max_level=1)
        self.assertIs(manager.bundle(task, max_level=1), first)
        self.assertEqual((manager.builds, manager.reuses), (1, 1))
        manager.bundle(task, max_level=1, representation="alternate")
        self.assertEqual(manager.builds, 2)
        manager.bundle(task, max_level=1, weights=(1.0, 0.0, 0.0))
        self.assertEqual(manager.builds, 3)
        manager.bundle(other, max_level=1)
        self.assertEqual(manager.builds, 4)

    def test_evicted_context_drops_sf_tables_and_recreation_uses_new_id(self):
        manager = skill_latent_life._SFManager("latent_sf", 0, latent_capacity=2)
        item, task = (0,) * 8, needs_task("val", 0)
        results = [(1,) + (0,) * 7, (0, 1) + (0,) * 6, (0, 0, 1) + (0,) * 5]
        for _ in range(12):
            manager.observe(item, 0, results[0])
        manager.bundle(task, max_level=1)
        cold = manager.agent.causes[0].cid
        self.assertIn(("cause", cold), [key[0] for key in manager._cache])
        for result in results[1:]:
            for _ in range(3):
                manager.observe(item, 0, result)
            manager.bundle(task, max_level=1)
        self.assertGreaterEqual(manager.prunes, 1)
        self.assertNotIn(cold, [cause.cid for cause in manager.agent.causes])
        self.assertNotIn(("cause", cold), [key[0] for key in manager._cache])
        builds = manager.builds
        manager.bundle(task, max_level=1)
        self.assertEqual(manager.builds, builds)  # current context cached, no orphan reuse
        self.assertEqual(manager.reuses, 1)
        for _ in range(3):
            manager.observe(item, 0, results[0])
        self.assertNotIn(cold, [cause.cid for cause in manager.agent.causes])
        self.assertGreater(max(cause.cid for cause in manager.agent.causes), cold)
        for key in manager._cache:
            self.assertIn(key[0][1], {c.cid for c in manager.agent.causes})

    def test_sf_manager_save_resume_keeps_ids_cache_and_policies(self):
        from lab import skill_save
        manager = skill_latent_life._SFManager("latent_sf", 0, latent_capacity=2)
        item, task, env = (0,) * 8, needs_task("val", 0), world("val", 0)
        old, new = (1,) + (0,) * 7, (0, 1) + (0,) * 6
        for _ in range(12):
            manager.observe(item, 0, old)
        manager.bundle(task, max_level=1)
        for _ in range(3):
            manager.observe(item, 0, new)
        manager.bundle(task, max_level=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latent-sf.json"
            resident = skill_save.Resident(manager, env)
            saved = skill_save.state_hash(resident)
            skill_save.save(path, resident)
            loaded = skill_save.load_exact(path)
            self.assertEqual(skill_save.state_hash(loaded), saved)
            restored = loaded.agent
            self.assertEqual([c.cid for c in restored.agent.causes],
                             [c.cid for c in manager.agent.causes])
            self.assertEqual([c.version for c in restored.agent.causes],
                             [c.version for c in manager.agent.causes])
            self.assertEqual(set(key[0] for key in restored._cache),
                             set(key[0] for key in manager._cache))
            self.assertEqual((restored.builds, restored.reuses, restored.switches,
                              restored.prunes),
                             (manager.builds, manager.reuses, manager.switches,
                              manager.prunes))
            weights = skill_latent_life.SF_WEIGHTS[0][1]
            original, copy_bundle = manager.bundle(task, max_level=1), restored.bundle(
                task, max_level=1)
            self.assertEqual(bytes(original["policy"]), bytes(copy_bundle["policy"]))
            self.assertEqual(
                skill_sf.rollout(env, task, original["cache"], weights,
                                 action_map=original["policy"], ticks=8, max_level=1)["score"],
                skill_sf.rollout(env, task, copy_bundle["cache"], weights,
                                 action_map=copy_bundle["policy"], ticks=8,
                                 max_level=1)["score"])
            for _ in range(3):
                manager.observe(item, 0, old)
                restored.observe(item, 0, old)
            self.assertEqual(skill_latent_life._semantic_hash(manager, env),
                             skill_latent_life._semantic_hash(restored, env))

    def test_integrated_long_problem_solving_continuity_and_refusal(self):
        report = skill_latent_life.evaluate_integrated(
            "val", worlds=1, seeds=(0,),
            arms=("overwrite", "context", "latent", "fresh", "ceiling"),
            long_a=24, long_b=8, context_phase=8, transition_tasks=1,
            continuity=True)
        self.assertEqual(report["split"], "val")
        continuity = report["continuity_summary"]
        self.assertTrue(continuity["all_mid_hash_match"])
        self.assertTrue(continuity["all_state_hash_match"])
        self.assertTrue(continuity["all_actions_match"])
        rows = report["rows"]
        self.assertEqual(len(rows), 1 * 1 * 5 * (3 + 7))
        for row in rows:
            if row["agent"] == "latent":
                self.assertEqual(row["replays"], 0)
                self.assertGreater(row["sf_cells"], 0)
            if row["agent"] == "ceiling":
                self.assertTrue(row["privileged"])
                self.assertEqual(row["experiences"], 0)
                self.assertEqual(row["transition_success"], 1.0)
            if row["agent"] == "fresh":
                self.assertEqual(row["experiences"], 0)
        summary = {(s["scenario"], s["agent"], s["phase"]): s for s in report["summary"]}
        self.assertIn(("long", "latent", "A2"), summary)
        self.assertIn(("contexts", "latent", "A2"), summary)
        with self.assertRaises(ValueError):
            skill_latent_life.evaluate_integrated(
                "test", worlds=1, seeds=(0,), arms=("latent",), continuity=False)
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            code = skill_latent_life.main([
                "--split", "test", "--suite", "integrated", "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())

    def test_integrated_many_contexts_reports_evictions_and_no_orphan_sf(self):
        report = skill_latent_life.evaluate_integrated(
            "val", worlds=1, seeds=(0,), arms=("latent_cap2",),
            long_a=8, long_b=4, context_phase=96, transition_tasks=1,
            continuity=False)
        final = [row for row in report["rows"]
                 if row["scenario"] == "contexts" and row["phase"] == "A2"]
        self.assertEqual(len(final), 1)
        row = final[0]
        self.assertGreaterEqual(row["evictions"], 1)
        self.assertGreaterEqual(row["sf_prunes"], 1)
        self.assertTrue(row["evicted_causes"])
        labels = {entry["context"] for entry in row["evicted_causes"]}
        self.assertTrue(labels <= {"A", "C1", "C2", "C3", "C4", "C5"})
        active = set(row["active_cids"])
        self.assertTrue(active)
        for key in row["sf_cache_keys"]:
            if key and key[0] == "cause":
                self.assertIn(key[1], active)
        summary = {(s["scenario"], s["agent"], s["phase"]): s for s in report["summary"]}
        labels = summary[("contexts", "latent_cap2", "A2")]["evicted_label_counts"]
        self.assertGreaterEqual(sum(labels.values()), 1)

    def test_sf_switch_reuse_stale_and_refresh_mechanisms(self):
        split, index = "val", 0
        env_a = world(split, index)
        task = needs_task(split, index)
        env_b = skill_sf.changed_world(env_a, task)
        pairs = practice(split, index, 16)

        def feed(manager, env):
            for step in range(48):
                item, op = pairs[step % len(pairs)]
                manager.observe(item, op, env.apply(item, op))

        built = {}
        for arm in ("latent_sf", "stale_sf", "refresh_sf"):
            manager = skill_latent_life._SFManager(arm, 0)
            feed(manager, env_a)
            first = manager.bundle(task, max_level=1)
            feed(manager, env_b)
            second = manager.bundle(task, max_level=1)
            feed(manager, env_a)
            third = manager.bundle(task, max_level=1)
            built[arm] = (manager, first, second, third)
            if arm == "latent_sf":
                self.assertIsNot(first, second)
                self.assertIs(first, third)
                self.assertGreaterEqual(manager.reuses, 1)
                self.assertGreaterEqual(manager.switches, 1)
                self.assertEqual(manager.builds, 2)
            elif arm == "stale_sf":
                self.assertIs(first, second)
                self.assertIs(first, third)
                self.assertEqual(manager.builds, 1)
            else:
                self.assertIsNot(first, second)
                self.assertIsNot(second, third)
                self.assertEqual(manager.builds, 3)
        self.assertNotEqual(built["latent_sf"][1]["source_index"],
                            built["latent_sf"][2]["source_index"])
        self.assertEqual(built["stale_sf"][1]["source_index"],
                         built["stale_sf"][2]["source_index"])


class LCSFMechanismTest(unittest.TestCase):
    def _manager(self, **kwargs):
        manager = skill_latent_life._SFManager("latent_sf", 0, **kwargs)
        env = world("val", 0)
        for item, op in practice("val", 0, 24):
            manager.observe(item, op, env.apply(item, op))
        return manager, env, needs_task("val", 0)

    def test_weight_change_reuses_consequences_and_recomputes_policy_only(self):
        manager, _, task = self._manager()
        before = manager.bundle(task, max_level=1, weights=skill_latent_life.skill_sf_i0.W_BEFORE)
        self.assertEqual(manager.consequence_builds, 1)
        self.assertEqual(manager.policy_builds, 1)
        after = manager.bundle(task, max_level=1, weights=skill_latent_life.skill_sf_i0.W_AFTER)
        self.assertEqual(manager.consequence_builds, 1)
        self.assertEqual(manager.policy_builds, 2)
        self.assertIs(before["tables"], after["tables"])
        self.assertIs(before["cache"], after["cache"])
        self.assertIsNot(before["policy"], after["policy"])

    def test_cache_bounded_across_tasks_and_weights_with_lru_eviction(self):
        manager, _, task = self._manager(cache_capacity=2, weight_capacity=2)
        other = needs_task("val", 1)
        third = needs_task("val", 2)
        manager.bundle(task, max_level=1)
        manager.bundle(other, max_level=1)
        manager.bundle(third, max_level=1)
        self.assertLessEqual(len(manager._cache), 2)
        self.assertGreaterEqual(manager.cache_evictions, 1)
        weights = ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
        for weight in weights:
            manager.bundle(third, max_level=1, weights=weight)
        key = next(key for key in manager._cache
                   if key[1][0] == third.start and key[1][1] == tuple(third.bits))
        entry = manager._cache[key]
        self.assertLessEqual(len(entry["policies"]), 2)
        self.assertGreaterEqual(manager.policy_evictions, 1)
        self.assertEqual(manager.consequence_builds, 3)

    def test_stepwise_budget_never_blocks_and_matches_unlimited(self):
        manager, _, task = self._manager(tick_budget=64)
        budget = 64
        first = manager.bundle(task, max_level=1, budget=0)
        self.assertFalse(first["ready"])
        self.assertIn(first["policy"][0], (0, 1))
        ticks = 0
        while ticks < 5000:
            nodes = manager.advance(budget)
            self.assertLessEqual(nodes, budget)
            bundle = manager.bundle(task, max_level=1, budget=0)
            self.assertIn(bundle["policy"][0], (0, 1))
            ticks += 1
            if bundle["ready"]:
                break
        self.assertTrue(bundle["ready"])
        self.assertGreater(manager.fallback_requests, 0)
        self.assertEqual(manager.advance_max <= budget, True)
        full_bundle = skill_latent_life.skill_sf_i0._model_bundle(
            manager._active_model().predict, task, 1)
        full_solve = skill_latent_life.skill_sf_i0._solve_full(full_bundle)
        expected = skill_latent_life.skill_sf.gpi_policy(
            full_bundle["nexts"], full_solve["tables"], skill_latent_life.skill_sf.BASES,
            skill_latent_life.SF_WEIGHTS[0][1])
        self.assertEqual(list(bundle["policy"]), list(expected))

    def test_partial_stepwise_job_saves_and_resumes_exactly(self):
        from lab import skill_save
        manager, env, task = self._manager(tick_budget=16)
        manager.bundle(task, max_level=1, budget=0)
        manager.advance(16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lcsf.json"
            saved = skill_save.state_hash(skill_save.Resident(manager, env))
            skill_save.save(path, skill_save.Resident(manager, env))
            loaded = skill_save.load_exact(path)
            self.assertEqual(skill_save.state_hash(loaded), saved)
            original, restored = manager, loaded.agent
            for _ in range(4000):
                n1, n2 = original.advance(64), restored.advance(64)
                self.assertEqual(n1, n2)
                b1 = original.bundle(task, max_level=1, budget=0)
                b2 = restored.bundle(task, max_level=1, budget=0)
                if b1["ready"] or b2["ready"]:
                    break
            self.assertTrue(b1["ready"] and b2["ready"])
            self.assertEqual(list(b1["policy"]), list(b2["policy"]))

    def test_frequent_knowledge_changes_terminate_with_approximation(self):
        env, task = world("val", 0), needs_task("val", 0)
        manager = skill_latent_life._SFManager(
            "latent_sf", 0, tick_budget=32, restart_limit=2, settle_ticks=4)
        pairs = practice("val", 0, 24)
        item0, op0 = pairs[0]
        for _ in range(12):
            manager.observe(item0, op0, env.apply(item0, op0))
        manager.bundle(task, max_level=1, budget=0)
        fresh = [(it, op) for it, op in pairs if (it, op) != (item0, op0)]
        ticks = position = 0
        ready = approximate = False
        while ticks < 6000:
            if ticks % 3 == 0 and position < len(fresh):
                item, op = fresh[position]
                position += 1
                manager.observe(item, op, env.apply(item, op))
            nodes = manager.advance(32)
            self.assertLessEqual(nodes, 32)
            bundle = manager.bundle(task, max_level=1, budget=0)
            ticks += 1
            if bundle["ready"]:
                ready, approximate = True, bool(bundle["approximate"])
                break
        self.assertTrue(ready)
        self.assertLessEqual(manager.job_restarts, 2)
        self.assertGreaterEqual(manager.forced_finishes, 1)
        self.assertGreaterEqual(manager.approximate_completions, 1)
        self.assertIn(approximate, (True, False))

    def test_advance_suspends_inactive_context_job_and_uses_only_active_model(self):
        env, task = world("val", 0), needs_task("val", 0)
        manager = skill_latent_life._SFManager("latent_sf", 0, tick_budget=32)
        item, op = (0,) * 8, 0
        old, new = (1,) + (0,) * 7, (0, 1) + (0,) * 6
        for _ in range(12):
            manager.observe(item, op, old)
        manager.bundle(task, max_level=1, budget=0)
        key_old = manager._context_key()
        ckey_old = next(key for key in manager._cache if key[0] == key_old)
        entry_old = manager._cache[ckey_old]
        nodes_before = sum(entry_old["job_state"]["nodes"].values())
        code_before = entry_old["job_state"]["transitions"]["code"]
        for _ in range(3):
            manager.observe(item, op, new)
        self.assertNotEqual(manager._context_key(), key_old)
        self.assertEqual(manager.advance(32), 0)
        self.assertEqual(sum(entry_old["job_state"]["nodes"].values()), nodes_before)
        self.assertEqual(entry_old["job_state"]["transitions"]["code"], code_before)
        for _ in range(2):
            manager.observe(item, op, old)
        self.assertEqual(manager._context_key(), key_old)
        nodes = manager.advance(32)
        self.assertGreater(nodes, 0)
        self.assertLessEqual(nodes, 32)
        self.assertGreater(sum(entry_old["job_state"]["nodes"].values()), nodes_before)

    def test_bundle_combined_budget_passes_remaining_to_gpi(self):
        env, task = world("val", 0), needs_task("val", 0)
        manager = skill_latent_life._SFManager("latent_sf", 0, tick_budget=32)
        for item, op in practice("val", 0, 24):
            manager.observe(item, op, env.apply(item, op))
        manager.bundle(task, max_level=1, budget=0)
        entry = next(iter(manager._cache.values()))
        job = skill_latent_life.skill_sf_i0.BudgetSFJob(
            manager._active_model().predict, task, 1,
            skill_latent_life.skill_sf.BASES,
            skill_latent_life.SF_WEIGHTS[0][1])
        while not job.done:
            job.step(1 << 20)
        total = sum(job.nodes.values())
        original = manager._finish_job

        def finish_without_policy(target, finished, model, version):
            original(target, finished, model, version)
            target["policies"].clear()

        manager._finish_job = finish_without_policy
        budget = total + 7
        manager.bundle(task, max_level=1, budget=budget)
        self.assertLessEqual(manager.last_nodes, budget)
        self.assertGreater(manager.last_nodes, total)
        self.assertIsNotNone(entry["policy_job"])
        self.assertEqual(entry["policy_job"]["index"], 7)

    def test_reselected_weight_keeps_cached_policy(self):
        manager, _, task = self._manager()
        weights_a = skill_latent_life.skill_sf_i0.W_BEFORE
        weights_b = skill_latent_life.skill_sf_i0.W_AFTER
        first = manager.bundle(task, max_level=1, weights=weights_a)
        manager.bundle(task, max_level=1, weights=weights_b)
        builds, reuses = manager.policy_builds, manager.reuses
        again = manager.bundle(task, max_level=1, weights=weights_a)
        self.assertIs(again, first)
        self.assertEqual(manager.policy_builds, builds)
        self.assertEqual(manager.reuses, reuses + 1)
        self.assertEqual(len(manager._cache[next(iter(manager._cache))]["policies"]), 2)

    def test_sync_paths_are_explicit_diagnostic_only(self):
        sync_manager, _, task = self._manager()
        sync_bundle = sync_manager.bundle(task, max_level=1)
        self.assertTrue(sync_bundle["diagnostic_sync"])
        self.assertGreater(sync_manager.diagnostic_sync_calls, 0)
        async_manager, _, task = self._manager(tick_budget=64)
        async_manager.bundle(task, max_level=1, budget=0)
        async_manager.advance(64)
        async_manager.bundle(task, max_level=1, budget=0)
        self.assertEqual(async_manager.diagnostic_sync_calls, 0)

    def test_approximate_completion_is_not_current_or_exact(self):
        env, task = world("val", 0), needs_task("val", 0)
        manager = skill_latent_life._SFManager(
            "latent_sf", 0, tick_budget=512, restart_limit=1, settle_ticks=100000)
        pairs = practice("val", 0, 20)
        item0, op0 = pairs[0]
        result0 = env.apply(item0, op0)
        for _ in range(12):
            manager.observe(item0, op0, result0)
        manager.bundle(task, max_level=1, budget=0)
        for index in (1, 2):
            item, op = pairs[index]
            manager.observe(item, op, env.apply(item, op))
            manager.advance(512)
        bundle = None
        for _ in range(1000):
            manager.advance(512)
            bundle = manager.bundle(task, max_level=1, budget=0)
            if bundle.get("ready"):
                break
        self.assertTrue(bundle["ready"])
        self.assertTrue(bundle["approximate"])
        self.assertFalse(bundle["exact"])
        self.assertFalse(bundle["current"])
        self.assertGreaterEqual(manager.forced_finishes, 1)
        self.assertGreaterEqual(manager.approximate_completions, 1)

    def test_lcsf_metrics_report_sf_usage_and_whole_structure_bytes(self):
        report = skill_latent_life.evaluate_lcsf(
            "val", worlds=1, seeds=(0,), ticks=16, max_level=1, budget=64, period=8,
            checks=False, arms=("weighted_plan", "full_sf", "local_sf", "lcsf", "oracle"))
        rows = {row["arm"]: row for row in report["rows"]}
        self.assertEqual(rows["weighted_plan"]["sf_used_ticks"], 0)
        self.assertEqual(rows["full_sf"]["sf_used_ticks"], 16)
        self.assertEqual(rows["local_sf"]["sf_used_ticks"], 16)
        self.assertEqual(rows["lcsf"]["sf_used_ticks"] + rows["lcsf"]["fallback_ticks"], 16)
        self.assertGreater(rows["full_sf"]["memory_bytes"], 0)
        self.assertGreater(rows["local_sf"]["memory_bytes"], 0)
        self.assertGreater(rows["full_sf"]["memory_bytes"],
                           rows["local_sf"]["memory_bytes"])
        self.assertGreater(rows["lcsf"]["memory_bytes"], 0)
        self.assertIn("local_memory_bytes_ratio", report["calibration"])
        self.assertIn("memory_bytes", report["summary"][0])
        parallel = skill_latent_life.evaluate_lcsf(
            "val", worlds=2, seeds=(0,), ticks=4, max_level=1, budget=64, period=8,
            checks=False, arms=("weighted_plan",), workers=2)
        self.assertEqual({row["world"] for row in parallel["rows"]}, {0, 1})

    def test_lcsf_suite_reports_mechanisms_and_refuses_test(self):
        report = skill_latent_life.evaluate_lcsf(
            "val", worlds=1, seeds=(0,), ticks=16, max_level=1, budget=64, period=8,
            checks=True)
        self.assertEqual(report["split"], "val")
        self.assertTrue(report["rows"])
        self.assertTrue(all(report["mechanism"][key] for key in (
            "decision_ok", "budget_ok", "same_tables", "task_ok", "weight_ok",
            "progress_terminated", "progress_budget_ok", "progress_restarts_bounded")))
        self.assertEqual(report["mechanism"]["revalue_consequence_recomputed_max"], 0)
        self.assertIn("ceiling_separates_controls", report["calibration"])
        with self.assertRaises(ValueError):
            skill_latent_life.evaluate_lcsf("test", worlds=1, seeds=(0,), checks=False)
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            code = skill_latent_life.main([
                "--split", "test", "--suite", "lcsf", "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())


class LatentLifeEvaluateTest(unittest.TestCase):
    def test_sf_evaluate_rows_per_seed_and_refusal(self):
        report = skill_latent_life.evaluate_sf(
            "val", worlds=1, seeds=(0, 1), arms=("fresh_sf", "ceiling"))
        self.assertEqual(len(report["rows"]), 1 * 2 * 2 * 3)
        for row in report["rows"]:
            self.assertIn("task_score", row)
            self.assertIn("alive", row)
            if row["arm"] == "ceiling":
                self.assertTrue(row["ceiling"])
                self.assertEqual(row["experiences"], 0)
                self.assertGreaterEqual(row["task_score"], 0.0)
            elif row["arm"] == "fresh_sf":
                self.assertEqual(row["experiences"], 0)
                self.assertEqual(row["model_pairs"], 0)
                self.assertEqual(row["prediction"], 0.0)
            else:
                self.assertGreater(row["experiences"], 0)
        summary = {(s["arm"], s["phase"]): s for s in report["summary"]}
        self.assertEqual(set(summary[("fresh_sf", "B")]["per_seed"]), {"0", "1"})
        with self.assertRaises(ValueError):
            skill_latent_life.evaluate_sf("test", worlds=1, seeds=(0,), arms=("fresh_sf",))
        with self.assertRaises(ValueError):
            skill_latent_life.evaluate_life("test", worlds=1, seeds=(0,),
                                            scenarios=("rare",), agents=("latent",))
        with self.assertRaises(ValueError):
            skill_latent_life.evaluate("val", suite="unknown")

    def test_cli_refuses_test_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, refused = Path(tmp) / "life.json", Path(tmp) / "refused.json"
            code = skill_latent_life.main([
                "--split", "val", "--worlds", "1", "--sf-worlds", "1", "--seeds", "0",
                "--scenarios", "rare", "--agents", "latent", "--sf-agents", "fresh_sf",
                "--suite", "life", "--out", str(out)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["split"], "val")
            code = skill_latent_life.main([
                "--split", "test", "--worlds", "1", "--sf-worlds", "1", "--seeds", "0",
                "--scenarios", "rare", "--agents", "latent", "--sf-agents", "fresh_sf",
                "--suite", "both", "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())

if __name__ == "__main__":
    unittest.main()
