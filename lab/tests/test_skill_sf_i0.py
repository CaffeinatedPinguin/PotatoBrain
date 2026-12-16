"""SF-I0 integration: resumable solve, shared budget, changing weights, costs, features, save, refusal."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lab import skill_i0, skill_latent_life, skill_sf, skill_sf_i0 as sf_i0
from lab.skill import world
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import needs_task
from lab.skill_tasks import practice, tasks


def _model(index=0, pairs=96, max_level=3):
    env, task = world("val", index), needs_task("val", index)
    model = FeatureModelAgent(0)
    for item, op in practice("val", index, pairs):
        model.observe(item, op, env.apply(item, op))
    model.prepare()
    return env, task, model


class ResumableTest(unittest.TestCase):
    def test_fresh_import_has_no_circular_dependency(self):
        proc = subprocess.run(
            [sys.executable, "-c", "from lab import skill_sf_i0"],
            cwd=str(Path(__file__).resolve().parents[2]),
            capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_needs_phase_excludes_revalue_time_from_tick_meter(self):
        class FakeSource:
            last_revalue_ns = 0

            def choose(self, agent, task, item, levels, pre_levels, lengths, paths,
                       rng, turn, tick, path_nodes=0):
                self.last_revalue_ns = 50_000
                return 0

        env, task, model = _model(pairs=8, max_level=2)
        agent = skill_i0.I0Agent(model, seed=0, budget=6)
        source, meter, path_meter = FakeSource(), [], skill_i0._PathMeter()
        with mock.patch.object(skill_i0.time, "process_time_ns",
                               side_effect=[0, 10_000, 100_000, 120_000]):
            skill_i0._needs_phase(agent, env, "val", 0, 0, meter, path_meter,
                                  source=source, ticks=1, max_level=2)
        self.assertEqual(meter, [70_000])
        self.assertAlmostEqual(path_meter.fields()["cpu_needs_us_mean"], 40.0)

    def test_deferred_solve_equals_unlimited_and_respects_budget(self):
        env, task, model = _model(pairs=24, max_level=2)
        bundle = sf_i0._model_bundle(model.predict, task, 2)
        check = sf_i0._deferred_check(bundle, budget=5)
        self.assertTrue(check["equal_unlimited"])
        self.assertTrue(check["nodes_le_budget"])
        self.assertLessEqual(check["nodes_max_per_tick"], 5)
        self.assertGreater(check["steps"], 1)
        self.assertGreater(check["nodes"], 0)

    def test_shared_budget_with_i0_thinker_never_exceeds_limit(self):
        env, task, model = _model(pairs=24, max_level=2)
        agent = sf_i0.SFI0Agent(model, seed=0, budget=6)
        agent.prepare_sf(task, weights=sf_i0.W_BEFORE, max_level=2)
        agent.step_sf(3)
        self.assertIsNotNone(agent.sf_job)
        goal_task = tasks("val", 0, 2, 1)[0]
        agent.start_task()
        item = goal_task.start
        for _ in range(40):
            op = agent.decide(item, goal_task.goal)
            thinker_nodes = sum(agent.last_path_nodes.values())
            self.assertLessEqual(thinker_nodes + agent.sf_last_tick_nodes, agent.budget)
            if op is not None:
                item = env.apply(item, op)
        self.assertGreater(agent.sf_solve_nodes, 3)

    def test_sf_hook_charges_shared_tick_budget_with_verification(self):
        env, task, model = _model(pairs=24, max_level=2)
        agent = sf_i0.SFI0Agent(model, seed=0, budget=6)
        agent.prepare_sf(task, weights=sf_i0.W_BEFORE, max_level=2)
        goal_task = tasks("val", 0, 2, 1)[0]
        agent.start_task()
        item, saw_sf = goal_task.start, False
        for _ in range(20):
            op = agent.decide(item, goal_task.goal)
            self.assertLessEqual(agent._tick_nodes, agent.budget)
            self.assertLessEqual(sum(agent.last_path_nodes.values()) +
                                 agent.last_verify_nodes +
                                 agent.sf_last_tick_nodes, agent.budget)
            self.assertGreaterEqual(agent._tick_nodes, agent.sf_last_tick_nodes)
            saw_sf = saw_sf or agent.sf_last_tick_nodes > 0
            if op is not None:
                item = env.apply(item, op)
        self.assertTrue(saw_sf)

    def test_needs_source_respects_shared_budget_and_counts_deferred(self):
        env, task, model = _model(pairs=24, max_level=2)
        bundle = sf_i0._model_bundle(model.predict, task, 2)
        solve = sf_i0._solve_full(bundle)
        agent = sf_i0.SFI0Agent(model, seed=0, budget=4)
        agent.attach_sf(bundle, solve, weights=sf_i0.W_BEFORE)
        source = sf_i0.NeedsArmSource("sf_i0", 12, 6, 2)
        source.bind(agent)
        meter, path_meter = [], skill_i0._PathMeter()
        needs = skill_i0._needs_phase(agent, env, "val", 0, 0, meter, path_meter,
                                      source=source, ticks=12, max_level=2)
        fields = path_meter.fields()
        self.assertIn("deferred", needs)
        self.assertLessEqual(fields["nodes_needs_max"], agent.budget)
        self.assertLessEqual(fields["nodes_max_per_tick"], agent.budget)
        self.assertLessEqual(source.combined_nodes_max_per_tick, agent.budget)

    def test_partial_sf_resident_saves_and_resumes_identically(self):
        env, task, model = _model(pairs=24, max_level=2)
        bundle = sf_i0._model_bundle(model.predict, task, 2)
        check = sf_i0._save_resume_check(env, task, model, bundle, "val", 0, 2)
        for key in ("hash_match", "step_match", "tables_match", "policy_match",
                    "needs_match", "state_hash_after_match"):
            self.assertTrue(check[key], key)

    def test_budget_job_matches_full_solve_and_shares_one_budget(self):
        env, task, model = _model(pairs=24, max_level=2)
        bundle = sf_i0._model_bundle(model.predict, task, 2)
        solve = sf_i0._solve_full(bundle)
        check = sf_i0._budget_job_check(
            task, model, 2, sf_i0.HARD_WEIGHTS, bundle, solve, budget=7)
        self.assertTrue(check["budget_ok"])
        self.assertTrue(check["equal_tables"])
        self.assertTrue(check["equal_policy"])
        self.assertGreater(check["job_ticks"], 1)
        self.assertGreater(check["prep_nodes"], 0)
        self.assertGreater(check["solve_nodes"], 0)
        self.assertGreater(check["gpi_nodes"], 0)
        self.assertEqual(check["total_nodes"], check["prep_nodes"] + check["solve_nodes"]
                         + check["gpi_nodes"] + check["update_nodes"])
        self.assertLessEqual(check["max_tick_nodes"], 7)

    def test_partial_budget_sf_invalidated_on_knowledge_change(self):
        env, task, model = _model(pairs=24, max_level=2)
        stream = practice("val", 0, 24)
        env_b = skill_sf.changed_world(env, task)
        model_b = copy.deepcopy(model)
        for item, op in stream:
            model_b.observe(item, op, env_b.apply(item, op))
        model_b.prepare()
        bundle_b = sf_i0._model_bundle(model_b.predict, task, 2)
        solve_b = sf_i0._solve_full(bundle_b)
        check = sf_i0._invalidation_check(
            task, model, env_b, stream, 2, sf_i0.HARD_WEIGHTS, bundle_b, solve_b, budget=5)
        for key in ("partial_before", "invalidated", "budget_ok", "equal_tables",
                    "equal_policy", "multi_tick"):
            self.assertTrue(check[key], key)
        self.assertGreater(check["invalidations"], 0)
        self.assertGreater(check["generation_after"], check["generation_before"])
        self.assertEqual(check["update_nodes"], check["invalidations"])
        self.assertLessEqual(check["max_tick_nodes"], 5)

    def test_budget_update_charges_all_pending_restarts_within_budget(self):
        env, task, model = _model(pairs=24, max_level=2)
        job = sf_i0.BudgetSFJob(
            model.predict, task, max_level=2, weights=sf_i0.HARD_WEIGHTS)
        for _ in range(4):
            job.restart()
        job.step(2)
        self.assertEqual(job.last_breakdown["update"], 2)
        self.assertEqual(job.last_nodes, 2)
        self.assertEqual(sum(job.last_breakdown.values()), 2)
        job.step(5)
        self.assertEqual(job.nodes["update"], 4)
        self.assertGreaterEqual(job.cpu_ns["update"], 0)
        while not job.done:
            job.step(13)
            self.assertLessEqual(job.last_nodes, 13)

    def test_budgeted_needs_source_answers_every_tick_within_budget(self):
        env, task, model = _model(pairs=24, max_level=2)
        bundle = sf_i0._model_bundle(model.predict, task, 2)
        solve = sf_i0._solve_full(bundle)
        agent = sf_i0.SFI0Agent(model, seed=0, budget=8)
        agent.prepare_sf_budget(task, weights=sf_i0.HARD_WEIGHTS, max_level=2)
        source = sf_i0.NeedsArmSource(
            "sf_budget", 8, 8, 2, sf_i0.HARD_WEIGHTS, sf_i0.HARD_WEIGHTS)
        source.bind(agent)
        meter, path_meter = [], skill_i0._PathMeter()
        skill_i0._needs_phase(agent, env, "val", 0, 0, meter, path_meter,
                              source=source, ticks=8, max_level=2)
        fields = path_meter.fields()
        self.assertLessEqual(source.combined_nodes_max_per_tick, agent.budget)
        self.assertLessEqual(fields["nodes_max_per_tick"], agent.budget)
        self.assertLessEqual(agent.sf_budget_max_per_tick, agent.budget)
        self.assertGreater(agent.sf_budget_nodes, 0)
        self.assertEqual(source.fallback_ticks, 8)
        self.assertGreater(sum(meter), 0)

    def test_truncated_local_policy_is_table_free_and_chooses_better_future(self):
        nexts = [(1, 2), (1, 1), (2, 2)]
        features = [(0, 0, 0), (0, 1, 0), (0, 0, 0)]
        actions = {name: bytearray([0, 0, 0]) for name in skill_sf.BASES}
        policy = skill_sf.TruncatedLocalPolicy(
            nexts, actions, features, skill_sf.BASES, (0.0, 1.0, 0.0), horizon=4)
        self.assertNotIn("tables", policy.__dict__)
        self.assertEqual(policy[0], 0)
        self.assertEqual(policy.calls, 1)
        self.assertGreater(policy.work, 0)
        self.assertEqual(policy.memory_cells(), 1)
        full = skill_sf.gpi_policy(
            nexts, {name: [[0.0, 0.0, 0.0] for _ in nexts] for name in skill_sf.BASES},
            skill_sf.BASES, (0.0, 1.0, 0.0))
        self.assertEqual(len(full), len(nexts))

    def test_followup_reports_all_questions_and_refuses_test(self):
        report = sf_i0.evaluate_sf2(
            "val", 1, seeds=(0,), practice_pairs=8, ticks=6, max_level=1,
            scaling_levels=(1,))
        self.assertEqual(report["experiment"], "sf2_followup")
        self.assertEqual(report["split"], "val")
        self.assertTrue(report["rows"])
        self.assertTrue(report["budget_rows"])
        self.assertTrue(report["consistency_rows"])
        self.assertTrue(report["scaling_rows"])
        self.assertIn("sf_i0_minus_weighted_plan", report["calibration"])
        self.assertIn("ceiling_saturated", report["calibration"])
        self.assertIn("ceiling_separates_controls", report["calibration"])
        for entry in report["scaling_summary"]:
            self.assertIn("ceiling_saturated", entry)
            self.assertIn("floor", entry)
        self.assertTrue(report["consistency_summary"]["all_true"])
        self.assertTrue(any(row.get("kind") == "budget_job" for row in report["budget_rows"]))
        job = next(row for row in report["budget_rows"] if row.get("kind") == "budget_job")
        self.assertTrue(job["budget_ok"] and job["equal_tables"] and job["equal_policy"])
        with tempfile.TemporaryDirectory() as directory:
            refused = Path(directory) / "refused.json"
            code = sf_i0.main(["--experiment", "sf2", "--split", "test",
                               "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())
            with self.assertRaises(ValueError):
                sf_i0.evaluate_sf2("test", 1, seeds=(0,), practice_pairs=4, ticks=4,
                                   max_level=1, scaling_levels=(1,))


class IntegrationTest(unittest.TestCase):
    def test_report_mechanism_controls_costs_features_and_refusal(self):
        report = sf_i0.evaluate("val", 1, seeds=(0,), practice_pairs=24, ticks=16,
                                max_level=2, change_jitter=4)
        self.assertEqual(report["arms"], list(sf_i0.ARMS))
        self.assertEqual({row["arm"] for row in report["rows"]}, set(sf_i0.ARMS))
        self.assertEqual({row["seed"] for row in report["rows"]}, {0})
        by_arm = {row["arm"]: row for row in report["rows"]}
        for row in report["rows"]:
            self.assertEqual(row["privileged"], row["arm"] == "oracle")
            self.assertEqual(row["replays"], 0)
            self.assertGreaterEqual(row["score"], 0.0)
            self.assertGreaterEqual(row["act_cpu_us"], 0.0)
            self.assertIn("nodes_max_per_tick", row)
            for key in sf_i0.METRICS:
                self.assertIn(key, row)
        self.assertEqual(by_arm["oracle"]["experiences"], 0)
        self.assertGreater(by_arm["sf_i0"]["shared_updates"], 0)
        self.assertGreater(by_arm["sf_i0"]["memory_cells"], 0)
        self.assertGreater(by_arm["sf_i0"]["state_bytes"], 0)
        self.assertGreater(by_arm["sf_i0"]["solve_cpu_us"], 0.0)
        self.assertGreater(by_arm["sf_i0"]["prep_cpu_us"], 0.0)
        self.assertGreater(by_arm["sf_i0"]["initial_revalue_cpu_us"], 0.0)
        self.assertGreater(by_arm["fixed"]["plan_nodes"], 0)
        for row in report["rows"]:
            self.assertGreaterEqual(row["combined_nodes_max_per_tick"],
                                    row["nodes_max_per_tick"])
            self.assertLessEqual(row["score"], by_arm["oracle"]["score"] + 1e-9)
        self.assertLessEqual(by_arm["sf_i0"]["sf_nodes_max_per_tick"], sf_i0.BUDGET)
        self.assertIn("oracle_below_one", report["calibration"])
        self.assertIn("sf_i0_minus_oracle", report["calibration"])
        self.assertTrue(all(row["equal_unlimited"] and row["nodes_le_budget"]
                            for row in report["deferred_rows"]))
        self.assertTrue(all(check["hash_match"] and check["needs_match"]
                            for check in report["save_resume"]))
        update = report["update_rows"][0]
        self.assertEqual(update["update_experiences"], 24)
        self.assertGreater(update["model_updates"], 0)
        self.assertGreaterEqual(update["changed_cells"], 0)
        feature = report["feature_rows"][0]
        self.assertEqual(feature["computable_experiences"], 0)
        self.assertEqual(feature["new_experiences"], 24)
        self.assertTrue(feature["old_columns_identical"])
        self.assertEqual(feature["old_policies_identical"], feature["old_policies_total"])
        self.assertTrue(feature["new_old_columns_identical"])
        self.assertEqual(feature["new_old_policies_identical"],
                         feature["new_old_policies_total"])
        self.assertGreater(feature["new_model_updates"], 0)
        self.assertGreater(feature["computable_old_score"], 0.0)
        self.assertGreater(feature["new_old_score"], 0.0)
        self.assertGreater(feature["computable_oracle_score"], 0.0)
        self.assertGreater(feature["new_old_oracle_score"], 0.0)
        summary = {row["arm"]: row for row in report["summary"]}
        self.assertIn("per_seed", summary["sf_i0"])
        self.assertIn("0", summary["sf_i0"]["per_seed"])

    def test_changed_feature_needs_new_experience(self):
        env, task, model_a = _model(pairs=96, max_level=2)
        env_b = skill_sf.changed_world(env, task)
        model_b = copy.deepcopy(model_a)
        stream = practice("val", 0, 96)
        for item, op in stream:
            model_b.observe(item, op, env_b.apply(item, op))
        model_b.prepare()
        _, old_codes, _ = sf_i0._new_feature_vectors(model_a, 2)
        _, new_codes, _ = sf_i0._new_feature_vectors(model_b, 2)
        truth = [float(skill_sf._code(env_b.apply(skill_sf._item(code), 0)))
                 for code in range(256)]
        old_wrong = sum(a != b for a, b in zip(old_codes, truth))
        new_wrong = sum(a != b for a, b in zip(new_codes, truth))
        self.assertGreater(old_wrong, 0)
        self.assertLess(new_wrong, old_wrong)
        bundle_a = sf_i0._model_bundle(model_a.predict, task, 2)
        bundle_b = sf_i0._model_bundle(model_b.predict, task, 2)
        solve_a, solve_b = sf_i0._solve_full(bundle_a), sf_i0._solve_full(bundle_b)
        self.assertNotEqual(solve_a["tables"], solve_b["tables"])
        true_a, true_cache_a = skill_sf.model_transitions(env.apply, task)
        true_nexts_a, _ = skill_sf.state_tables(true_a, task, 2)
        true_b, true_cache_b = skill_sf.model_transitions(env_b.apply, task)
        true_nexts_b, _ = skill_sf.state_tables(true_b, task, 2)
        features = sf_i0._feature_checks(
            bundle_a, solve_a["tables"], bundle_b, solve_b["tables"], model_a,
            model_b, env, env_b, 96, 96, 1.0, 2, task, 8,
            true_nexts_a, true_cache_a, true_nexts_b, true_cache_b,
            solve_b["solve_cpu_us"])
        self.assertEqual(features["computable_experiences"], 0)
        self.assertEqual(features["new_experiences"], 96)
        self.assertEqual(features["new_extra_experiences"], 0)
        self.assertTrue(features["old_columns_identical"])
        self.assertEqual(features["old_policies_identical"],
                         features["old_policies_total"])
        self.assertTrue(features["new_old_columns_identical"])
        self.assertEqual(features["new_old_policies_identical"],
                         features["new_old_policies_total"])
        self.assertGreater(features["new_bytes"], 0)
        self.assertGreater(features["computable_oracle_score"], 0.0)
        self.assertGreater(features["new_old_oracle_score"], 0.0)
        self.assertGreater(features["new_old_score"], 0.0)
        self.assertLessEqual(features["new_old_score"],
                             features["new_old_oracle_score"] + 1e-9)

    def test_cli_writes_report_and_refuses_test(self):
        with tempfile.TemporaryDirectory() as directory:
            output, refused = Path(directory) / "run.json", Path(directory) / "no.json"
            code = sf_i0.main([
                "--split", "val", "--worlds", "1", "--seeds", "0", "--practice", "8",
                "--ticks", "6", "--max-level", "2", "--change-jitter", "2",
                "--out", str(output)])
            self.assertEqual(code, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["split"], "val")
            self.assertEqual(report["ticks"], 6)
            self.assertEqual(sf_i0.main(["--split", "test", "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())
            with self.assertRaises(ValueError):
                sf_i0.evaluate("test", 1, seeds=(0,), practice_pairs=4, ticks=4,
                               max_level=2)


class SFCompareTest(unittest.TestCase):
    def test_sf_compare_mechanism_usage_cost_memory_quality_and_refusal(self):
        report = skill_latent_life.evaluate_sf_compare(
            "val", worlds=1, seeds=(0,), practice_pairs=16, ticks=24, max_level=2,
            budget=64, period=4, commit="local", dirty="yes",
            image="python:3.13.18-slim")
        self.assertEqual(report["experiment"], "sf_compare")
        self.assertEqual(report["revision"], 2)
        self.assertEqual(report["split"], "val")
        self.assertEqual(report["seeds"], [0])
        self.assertEqual(len(report["rows"]), 6)
        ticks = report["ticks"]
        by_arm = {row["arm"]: row for row in report["rows"]}
        self.assertEqual(set(by_arm), set(skill_latent_life.LCSF_ARMS))
        for row in report["rows"]:
            self.assertEqual(row["replays"], 0)
            self.assertEqual(row["privileged"], row["arm"] == "oracle")
            self.assertTrue(row["policy_ticks_accounted"])
            self.assertEqual(row["unaccounted_ticks"], 0)
            self.assertEqual(row["budget_scope"],
                             skill_latent_life.SFC_BUDGET_SCOPE)
            self.assertTrue(row["per_tick_work_measured"])
            self.assertFalse(row["off_tick_work_bounded"])
            self.assertTrue(row["unbounded_work"])
            self.assertIsInstance(row["unmeasured_work"], list)
            self.assertEqual(row["budget_ok"],
                             row["budget_nodes_max"] <= row["budget"])
            self.assertGreaterEqual(row["budget_nodes_max"] + 1e-9, max(
                row["planner_nodes_max_per_tick"],
                row["sf_update_nodes_max_per_tick"],
                row["policy_rebuild_nodes_max_per_tick"],
                row["local_policy_work_max_per_tick"]))
            self.assertGreaterEqual(row["planner_cpu_us"] + 1e-9,
                                    row["planner_path_cpu_us"])
            self.assertGreaterEqual(row["other_tick_cpu_us"], 0.0)
            self.assertLessEqual(row["cpu_us_mean"], row["cpu_us_p95"] + 1e-9)
            self.assertLessEqual(row["cpu_us_p95"], row["cpu_us_max"] + 1e-9)
            self.assertGreaterEqual(row["cpu_us_mean"], 0.0)
            self.assertAlmostEqual(row["act_cpu_us"],
                                   row["cpu_us_mean"] * ticks, places=5)
            self.assertAlmostEqual(row["score"], row["success_rate"], places=9)
            self.assertEqual(row["success_ticks"],
                             int(round(row["success_rate"] * ticks)))
            self.assertEqual(row["ticks"], ticks)
        self.assertEqual(by_arm["full_sf"]["sf_used_ticks"], ticks)
        self.assertEqual(by_arm["full_sf"]["fallback_ticks"], 0)
        self.assertGreater(by_arm["full_sf"]["solve_nodes"], 0)
        self.assertGreater(by_arm["full_sf"]["sf_update_nodes_total"], 0)
        self.assertGreater(by_arm["full_sf"]["sf_update_cpu_us"], 0.0)
        self.assertGreater(by_arm["full_sf"]["policy_rebuild_count"], 0)
        self.assertGreater(by_arm["full_sf"]["planner_path_cpu_us"], 0.0)
        self.assertGreater(by_arm["full_sf"]["memory_bytes"], 0)
        self.assertEqual(by_arm["local_sf"]["sf_used_ticks"], ticks)
        self.assertEqual(by_arm["local_sf"]["fallback_ticks"], 0)
        self.assertEqual(by_arm["local_sf"]["local_calls"], ticks)
        self.assertGreater(by_arm["local_sf"]["local_work"], 0)
        self.assertGreater(by_arm["local_sf"]["local_policy_eval_cpu_us"], 0.0)
        self.assertGreater(by_arm["local_sf"]["policy_rebuild_count"], 0)
        self.assertGreater(by_arm["local_sf"]["memory_bytes"], 0)
        self.assertLess(by_arm["local_sf"]["memory_bytes"],
                        by_arm["full_sf"]["memory_bytes"])
        self.assertEqual(by_arm["lcsf"]["sf_used_ticks"]
                         + by_arm["lcsf"]["fallback_ticks"], ticks)
        self.assertGreater(by_arm["lcsf"]["solve_nodes"], 0)
        self.assertGreater(by_arm["lcsf"]["manager_feed_cpu_us"], 0.0)
        self.assertGreater(by_arm["lcsf"]["manager_advance_cpu_us"], 0.0)
        self.assertGreaterEqual(by_arm["lcsf"]["manager_other_cpu_us"], 0.0)
        self.assertGreater(by_arm["lcsf"]["memory_bytes"], 0)
        for arm in ("weighted_plan", "replan"):
            self.assertEqual(by_arm[arm]["sf_used_ticks"], 0)
            self.assertEqual(by_arm[arm]["fallback_ticks"], 0)
            self.assertEqual(by_arm[arm]["simple_planner_ticks"], ticks)
            self.assertEqual(by_arm[arm]["experiences"], 16)
            self.assertGreater(by_arm[arm]["planner_cpu_us"], 0.0)
            self.assertEqual(by_arm[arm]["sf_update_cpu_us"], 0.0)
            self.assertEqual(by_arm[arm]["policy_rebuild_cpu_us"], 0.0)
        self.assertEqual(by_arm["weighted_plan"]["memory_bytes"], 0)
        self.assertEqual(by_arm["weighted_plan"]["planner_dp_cpu_us"], 0.0)
        self.assertEqual(by_arm["replan"]["simple_planner_ticks"], ticks)
        self.assertGreater(by_arm["replan"]["planner_dp_cpu_us"], 0.0)
        self.assertGreater(by_arm["replan"]["planner_dp_nodes_total"], 0)
        self.assertGreater(by_arm["replan"]["memory_bytes"], 0)
        self.assertEqual(by_arm["oracle"]["oracle_ticks"], ticks)
        self.assertEqual(by_arm["oracle"]["experiences"], 0)
        self.assertGreater(by_arm["oracle"]["oracle_build_cpu_us"], 0.0)
        self.assertIn("privileged_true_rule_build_off_tick",
                      by_arm["oracle"]["unbounded_work"])
        mechanism = report["mechanism"]
        for key in ("policy_ticks_accounted", "budget_accounting_present",
                    "budget_columns_consistent", "budget_components_le_total",
                    "work_labels_present", "unbounded_work_declared",
                    "separated_cost_counters_present", "replays_zero",
                    "privileged_only_oracle", "oracle_experiences_zero",
                    "learned_experiences_equal", "full_sf_uses_sf_all_ticks",
                    "local_sf_uses_local_all_ticks",
                    "lcsf_sf_plus_fallback_equals_ticks",
                    "planner_arms_not_sf"):
            self.assertTrue(mechanism[key], key)
        self.assertEqual(set(mechanism["budget_over_budget_arms"]),
                         {arm for arm, row in by_arm.items()
                          if not row["budget_ok"]})
        self.assertEqual(mechanism["max_within_world_seed_score_spread"], 0.0)
        accounting = report["budget_accounting"]
        self.assertEqual(set(accounting), set(by_arm))
        for arm, entry in accounting.items():
            self.assertEqual(entry["budget"], 64)
            self.assertEqual(entry["budget_scope"],
                             skill_latent_life.SFC_BUDGET_SCOPE)
            self.assertFalse(entry["off_tick_work_bounded"])
            self.assertTrue(entry["off_tick_unbounded_work"])
            self.assertIsInstance(entry["unmeasured_work"], list)
            self.assertIn("planner_cpu_us_median",
                          entry["separated_cost_counters"])
            self.assertIn("sf_update_cpu_us_median",
                          entry["separated_cost_counters"])
            self.assertIn("policy_rebuild_cpu_us_median",
                          entry["separated_cost_counters"])
        summary_by_arm = {row["arm"]: row for row in report["summary"]}
        for arm, row in summary_by_arm.items():
            self.assertEqual(row["budget_scope"],
                             skill_latent_life.SFC_BUDGET_SCOPE)
            self.assertFalse(row["off_tick_work_bounded"])
            self.assertTrue(row["unbounded_work"])
            self.assertIsInstance(row["unmeasured_work"], list)
        calibration = report["calibration"]
        self.assertIn("oracle", calibration)
        self.assertIn("best_simple_control_arm", calibration)
        self.assertIn("ceiling_separates_controls", calibration)
        self.assertIn("full_sf_benefit_ge_0_2", calibration)
        self.assertIn("local_lighter_candidate", calibration)
        self.assertLess(calibration["local_memory_bytes_ratio"], 1.0)
        self.assertGreater(by_arm["oracle"]["score"], 0.0)
        uncertainty = report["uncertainty"]
        self.assertEqual(len(uncertainty["arms"]["full_sf"]["per_world"]), 1)
        world_row = uncertainty["arms"]["full_sf"]["per_world"][0]
        self.assertEqual(world_row["world"], 0)
        self.assertEqual(world_row["min"], world_row["max"])
        difference = uncertainty["differences"]["full_sf_minus_weighted_plan"]
        self.assertEqual(difference["n"], 1)
        self.assertEqual(len(difference["ci95"]), 2)
        self.assertIn("full_sf_uses_sf_all_ticks", mechanism)
        self.assertTrue(mechanism["full_sf_uses_sf_all_ticks"])
        self.assertEqual(report["manifest"]["commit"], "local")
        self.assertEqual(report["manifest"]["dirty"], "yes")

    def test_sf_compare_budget_counts_planner_and_sf_work_for_every_arm(self):
        report = skill_latent_life.evaluate_sf_compare(
            "val", worlds=1, seeds=(0,), practice_pairs=16, ticks=24, max_level=2,
            budget=64, period=4, commit="local", dirty="yes",
            image="python:3.13.18-slim")
        rows = {row["arm"]: row for row in report["rows"]}
        self.assertGreater(rows["weighted_plan"]["planner_nodes_max_per_tick"], 0)
        self.assertGreater(rows["full_sf"]["planner_path_cpu_us"], 0.0)
        self.assertGreater(rows["local_sf"]["planner_path_cpu_us"], 0.0)
        self.assertGreater(rows["replan"]["planner_path_cpu_us"], 0.0)
        self.assertGreater(rows["full_sf"]["policy_rebuild_nodes_total"], 0)
        self.assertGreater(rows["lcsf"]["sf_update_nodes_total"]
                           + rows["lcsf"]["policy_rebuild_nodes_total"], 0)
        for arm, row in rows.items():
            self.assertEqual(row["budget_ok"],
                             row["budget_nodes_max"] <= row["budget"])
            self.assertIsInstance(row["budget_over_ticks"], int)
            self.assertGreaterEqual(row["budget_over_ticks"], 0)
            if not row["budget_ok"]:
                self.assertGreater(row["budget_over_ticks"], 0)
                self.assertGreater(row["budget_nodes_max"], row["budget"])
        self.assertFalse(rows["replan"]["budget_ok"])
        self.assertGreater(rows["replan"]["budget_nodes_max"],
                           rows["replan"]["budget"])
        self.assertFalse(rows["full_sf"]["budget_ok"])
        self.assertIn(
            "planner_nodes_total_median",
            report["budget_accounting"]["replan"]["separated_cost_counters"])
        self.assertGreaterEqual(
            rows["weighted_plan"]["off_tick_unbounded_cpu_us"], 0.0)
        self.assertFalse(rows["weighted_plan"]["off_tick_work_bounded"])
        self.assertTrue(rows["weighted_plan"]["unbounded_work"])

    def test_sf_compare_refuses_test_split_in_api_and_cli(self):
        with self.assertRaises(ValueError):
            skill_latent_life.evaluate_sf_compare(
                "test", worlds=1, seeds=(0,), practice_pairs=4, ticks=8,
                max_level=1)
        with self.assertRaises(ValueError):
            skill_latent_life.evaluate("test", worlds=1, seeds=(0,), suite="sf-compare")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "refused.json"
            code = skill_latent_life.main([
                "--split", "test", "--suite", "sf-compare", "--out", str(output)])
            self.assertEqual(code, 2)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
