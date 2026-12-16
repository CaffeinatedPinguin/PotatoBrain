"""Acquisition experiment: shared-memory mechanism, calibration, fairness and refusal."""
import atexit
import json
import sys
import tempfile
import unittest
from pathlib import Path
from lab import acquire, i1_life, long_life
from lab.skill import composition_world
from lab.skill_agents import ModelAgent
from lab.skill_tasks import shortest_path

SMALL_SUITE = acquire.CAL_SUITES[0][0]


class AcquisitionMechanismTest(unittest.TestCase):
    def test_acquirers_reuse_one_shared_resident_model_and_are_deterministic(self):
        env = composition_world("val", 0)
        start = acquire._start_item("val", 0)
        for arm in acquire.OWN_ARMS:
            agent = long_life._make_agent("context", env, 0)
            acquirer = acquire._make_acquirer(arm, 0, agent)
            self.assertIs(getattr(acquirer, "transition", agent), agent)
            self.assertFalse(hasattr(acquirer, "memory"))
            observations, half, cpu_ns = acquire._acquire_own(
                agent, env, acquirer, start, 8)
            self.assertEqual(len(observations), 8)
            self.assertGreaterEqual(cpu_ns, 0)
            self.assertIsNot(half, agent)
            self.assertEqual(agent.stats.get("own"), 8)
            self.assertEqual(agent.stats.get("delivered", 0), 0)
            self.assertGreater(agent.stats.get("updates"), 0)
            self.assertGreater(long_life._memory_info(agent)["observations"], 0)
            self.assertTrue(all(0 <= op < 8 for _, op, _ in observations))
            again_agent = long_life._make_agent("context", env, 0)
            again = acquire._make_acquirer(arm, 0, again_agent)
            observations2, _, _ = acquire._acquire_own(
                again_agent, env, again, start, 8)
            self.assertEqual(long_life._ll3_hash(observations),
                             long_life._ll3_hash(observations2))
        self.assertIsInstance(acquire._make_acquirer("random", 0, agent), i1_life.RandomExplorer)
        self.assertIsInstance(acquire._make_acquirer("self", 0, agent), i1_life.SelfAcquirer)
        self.assertIsInstance(acquire._make_acquirer("gap_voi", 0, agent),
                              i1_life.GapVoiAcquirer)
        self.assertIsInstance(acquire._make_acquirer("diversity", 0, agent),
                              acquire.DiversityAcquirer)
        self.assertIsInstance(acquire._make_acquirer("disagreement", 0, agent),
                              acquire.DisagreementAcquirer)
        with self.assertRaises(ValueError):
            acquire._make_acquirer("unknown", 0, agent)

    def test_rule_split_seen_unseen_overall_and_comparable_cpu_timing(self):
        env = composition_world("val", 0)
        item0 = acquire._start_item("val", 0)

        class _ExactSeen:
            def predict(self, item, op):
                return env.apply(item, op) if item == item0 else None

        split = acquire._rule_accuracies(_ExactSeen(), {item0}, env)
        total_states = len(acquire.items())
        self.assertEqual(split["rule_seen_state_accuracy"], 1.0)
        self.assertEqual(split["rule_unseen_state_accuracy"], 0.0)
        self.assertEqual(split["rule_seen_states"], 1)
        self.assertEqual(split["rule_unseen_states"], total_states - 1)
        self.assertAlmostEqual(split["rule_overall_accuracy"],
                               1.0 / total_states)
        agent = long_life._make_agent("context", env, 0)
        acquirer = acquire._make_acquirer("self", 0, agent)
        timing = {}
        acquire._acquire_own(agent, env, acquirer, item0, 4, timings=timing)
        self.assertEqual(timing["acquire_ns"],
                         timing["policy_ns"] + timing["update_ns"])
        self.assertGreater(timing["policy_ns"], 0)
        self.assertGreater(timing["update_ns"], 0)
        delivered_agent = long_life._make_agent("context", env, 0)
        delivered_timing = {}
        stream = acquire.composition_practice("val", 0, 4)
        observations, _, _ = acquire._deliver_observations(
            delivered_agent, env, stream, 4, timings=delivered_timing)
        self.assertEqual(len(observations), 4)
        self.assertEqual(delivered_timing["policy_ns"], 0)
        self.assertEqual(delivered_timing["acquire_ns"],
                         delivered_timing["update_ns"])
        self.assertGreater(delivered_timing["update_ns"], 0)

    def test_diversity_counts_and_disagreement_leaf_use_existing_model_data(self):
        env = composition_world("val", 0)
        item = acquire._start_item("val", 0)
        result = env.apply(item, 0)
        learner = ModelAgent(0)
        self.assertGreaterEqual(acquire._leaf_disagreement(learner, item, 0), 2.0)
        learner.observe(item, 0, result)
        learner.prepare()
        self.assertEqual(acquire._leaf_disagreement(learner, item, 0), 0.0)
        self.assertGreater(acquire._state_counts(learner).get(item, 0), 0)
        self.assertGreater(acquire._outgoing_counts(learner).get(item, 0), 0)
        self.assertIn(acquire._outgoing_counts(learner).get(item, 0), (1,))
        agent = long_life._make_agent("context", env, 0)
        agent.observe(item, 0, result)
        counts = acquire._state_counts(agent.model)
        self.assertGreater(counts.get(item, 0), 0)

    def test_graded_suite_is_bounded_disjoint_and_deterministic(self):
        for world in (0, 1):
            env = composition_world("val", world)
            transfer = acquire.transfer_info("val", world)
            for name, buckets in acquire.CAL_SUITES:
                suite = acquire.graded_tasks("val", world, name)
                self.assertEqual(len(suite), sum(count for _, count in buckets))
                self.assertEqual({task.depth for task in suite},
                                 {depth for depth, _ in buckets})
                self.assertLessEqual(sum(task.depth for task in suite),
                                     acquire.CAL_BUDGET)
                keys = {(task.start, task.goal) for task in suite}
                self.assertEqual(len(keys), len(suite))
                for _, tasks_list, _ in transfer.values():
                    self.assertFalse(keys & {(task.start, task.goal)
                                             for task in tasks_list})
                for task in suite:
                    self.assertEqual(len(shortest_path(env, task.start, task.goal)),
                                     task.depth)
                path_pairs = long_life._path_pairs(env, suite)
                self.assertLessEqual(len(path_pairs), acquire.CAL_BUDGET)
                self.assertEqual([ (t.start, t.goal) for t in suite],
                                 [(t.start, t.goal) for t in
                                  acquire.graded_tasks("val", world, name)])
        self.assertIn("chain", transfer)
        self.assertIn("open", transfer)
        self.assertIn("changed", transfer)

    def test_calibration_criterion_and_refusals(self):
        calibration = acquire.calibrate_acquisition("train", worlds=1, seed=0, jobs=1)
        self.assertEqual(calibration["experiment"], "acquisition-calibration")
        self.assertEqual(calibration["split"], "train")
        self.assertEqual(calibration["budgets"], list(acquire.CAL_BUDGETS))
        self.assertEqual(calibration["criterion"]["low_exclusive"], 0.0)
        self.assertEqual(calibration["criterion"]["high_exclusive"], 1.0)
        self.assertEqual(calibration["suites"], [name for name, _ in acquire.CAL_SUITES])
        self.assertEqual(len(calibration["rows"]), 1)
        self.assertIn(calibration["selected_suite"], calibration["suites"])
        self.assertIn(calibration["selected_budget"], calibration["budgets"])
        key = acquire._candidate_key(calibration["selected_budget"],
                                     calibration["selected_suite"])
        selected = calibration["summary"][key]
        if calibration["calibrated"]:
            self.assertTrue(selected["all_between"])
            self.assertTrue(all(0.0 < rate < 1.0
                                for rate in selected["rates"]))
        else:
            self.assertFalse(selected["all_between"])
        self.assertTrue(all(entry["budget"] in calibration["budgets"]
                            for entry in calibration["summary"].values()))
        for split in ("val", "test"):
            with self.assertRaises(ValueError):
                acquire.calibrate_acquisition(split, worlds=1)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "refused.json"
            code = acquire.main(["--calibrate", "--split", "test", "--worlds", "1",
                                 "--seeds", "0", "--out", str(out)])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())

    def test_evaluate_fields_fairness_cli_and_refusal(self):
        report = acquire.evaluate_acquisition(
            "val", worlds=1, seeds=(0,), budget=8, suite_name=SMALL_SUITE, jobs=1)
        self.assertEqual(report["experiment"], "acquisition")
        self.assertEqual(report["split"], "val")
        self.assertEqual(report["suite"], SMALL_SUITE)
        self.assertEqual(len(report["rows"]),
                         1 * 1 * len(acquire.ARMS))
        rows = {row["arm"]: row for row in report["rows"]}
        self.assertEqual(set(rows), set(acquire.ARMS))
        for arm, row in rows.items():
            self.assertEqual(row["experiences"], 8)
            self.assertEqual(row["replays"], 0)
            self.assertIsInstance(row["memory"], dict)
            self.assertGreater(row["persistent_bytes"], 0)
            self.assertGreater(row["state_bytes"], 0)
            self.assertGreaterEqual(row["planning_bytes"], 0)
            self.assertTrue(0.0 <= row["final_rate"] <= 1.0)
            self.assertTrue(0.0 <= row["half_rate"] <= 1.0)
            self.assertAlmostEqual(row["experience_gain"],
                                   row["final_rate"] - row["half_rate"])
            self.assertLessEqual(row["unique_pairs"], row["experiences"])
            self.assertTrue(row["probes_privileged"])
            self.assertTrue(0.0 <= row["observed_path_coverage"] <= 1.0)
            self.assertEqual(len(row["sequence_hash"]), 64)
            self.assertEqual(set(row["transfer"]),
                             set(acquire.TRANSFER_FAMILIES))
            self.assertTrue(all(0.0 <= rate <= 1.0
                                for rate in row["transfer"].values()))
            if arm in acquire.OWN_ARMS:
                self.assertEqual((row["source"], row["diagnostic"], row["privileged"]),
                                 ("own", False, False))
                self.assertEqual(row["actions"], 8)
                self.assertEqual(row["own"], 8)
                self.assertEqual(row["delivered"], 0)
            else:
                self.assertEqual((row["source"], row["diagnostic"]), ("delivered", True))
                self.assertEqual(row["actions"], 0)
                self.assertEqual(row["own"], 0)
                self.assertEqual(row["delivered"], 8)
                self.assertEqual(row["privileged"], arm == "delivered_coverage")
            self.assertGreaterEqual(row["updates"], 0)
            self.assertGreater(row["cpu_us_total"], 0.0)
            self.assertTrue(0.0 <= row["full_model_rate"] <= 1.0)
            self.assertEqual(row["rule_seen_states"] + row["rule_unseen_states"],
                             len(acquire.items()))
            self.assertTrue(0.0 <= row["rule_seen_state_accuracy"] <= 1.0)
            self.assertTrue(0.0 <= row["rule_unseen_state_accuracy"] <= 1.0)
            self.assertAlmostEqual(
                row["rule_overall_accuracy"],
                (row["rule_seen_states"] * row["rule_seen_state_accuracy"]
                 + row["rule_unseen_states"] * row["rule_unseen_state_accuracy"])
                / len(acquire.items()))
            self.assertAlmostEqual(row["cpu_acquire_us"],
                                   row["cpu_policy_us"] + row["cpu_observe_update_us"])
            self.assertGreaterEqual(row["cpu_observe_update_us"], 0.0)
            if arm in acquire.OWN_ARMS:
                self.assertGreaterEqual(row["cpu_policy_us"], 0.0)
            else:
                self.assertEqual(row["cpu_policy_us"], 0.0)
                self.assertEqual(row["cpu_acquire_us"], row["cpu_observe_update_us"])
        self.assertEqual(len(report["summary"]), len(acquire.ARMS))
        for ceiling in report["ceilings"]:
            self.assertTrue(ceiling["privileged"])
            self.assertTrue(all(0.0 <= rate <= 1.0
                                for rate in ceiling["tasks"].values()))
        rendered = acquire.render_report(report)
        self.assertNotIn("pending", rendered.lower())
        self.assertIn("Per-world/seed rows", rendered)
        self.assertIn("Per-seed summary", rendered)
        for split in ("test", "train"):
            with self.assertRaises(ValueError):
                acquire.evaluate_acquisition(split, worlds=1, seeds=(0,),
                                             budget=8, suite_name=SMALL_SUITE)
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            code = acquire.main([
                "--split", "test", "--worlds", "1", "--seeds", "0", "--budget", "8",
                "--suite-name", SMALL_SUITE, "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())
            accepted = Path(tmp) / "ok.json"
            code = acquire.main([
                "--split", "val", "--worlds", "1", "--seeds", "0", "--budget", "4",
                "--suite-name", SMALL_SUITE, "--out", str(accepted)])
            self.assertEqual(code, 0)
            saved = json.loads(accepted.read_text(encoding="utf-8"))
            self.assertEqual(saved["split"], "val")
            self.assertEqual(len(saved["rows"]), len(acquire.ARMS))


class AcquisitionPilotTest(unittest.TestCase):
    def test_zz_acquisition_pilot_export(self):
        calibration = acquire.calibrate_acquisition(
            "train", worlds=8, seed=0, jobs=4)
        report = acquire.evaluate_acquisition(
            "val", worlds=6, seeds=(0, 1), calibration=calibration, jobs=4,
            commit="uncommitted", dirty="yes", image="python:3.13.18-slim")
        self.assertEqual(report["budget"], calibration["selected_budget"])
        self.assertEqual(len(report["rows"]),
                         6 * 2 * len(acquire.ARMS))
        for row in report["rows"]:
            if row["arm"] == "delivered_coverage":
                self.assertTrue(row["privileged"])
            else:
                self.assertFalse(row["privileged"])
            if row["arm"] in acquire.OWN_ARMS:
                self.assertEqual(row["actions"], report["budget"])
                self.assertEqual(row["experiences"], report["budget"])
            else:
                self.assertEqual(row["actions"], 0)
                self.assertEqual(row["experiences"], report["budget"])
        for ceiling in report["ceilings"]:
            self.assertTrue(ceiling["privileged"])
        selected_key = acquire._candidate_key(
            calibration["selected_budget"], calibration["selected_suite"])
        cal_compact = {
            key: [round(entry["mean"], 4) if entry["mean"] is not None else None,
                  round(entry["min"], 4) if entry["min"] is not None else None,
                  round(entry["max"], 4) if entry["max"] is not None else None,
                  entry["all_between"]]
            for key, entry in calibration["summary"].items()}
        lines = ["ACQ-CAL " + json.dumps({
            "budgets": calibration["budgets"],
            "selected_budget": calibration["selected_budget"],
            "selected_suite": calibration["selected_suite"],
            "calibrated": calibration["calibrated"],
            "selected_rates": calibration["summary"][selected_key]["rates"],
            "summary": cal_compact,
        }, separators=(",", ":"), sort_keys=True)]
        lines.append("ACQ-CEIL " + json.dumps(
            [[entry["world"], entry["tasks"]] for entry in report["ceilings"]],
            separators=(",", ":"), sort_keys=True))
        summary_keys = (
            "arm", "runs", "source", "diagnostic", "privileged", "final_rate",
            "final_rate_min", "final_rate_max", "half_rate", "experience_gain",
            "rule_probe_accuracy", "path_prediction", "observed_path_coverage",
            "no_plan_rate", "large_budget_rate", "full_model_rate", "actions",
            "experiences", "unique_pairs", "unique_states", "distinct_ops",
            "updates", "predictions", "replays", "cpu_us_total", "cpu_us_acq",
            "cpu_us_mean", "persistent_bytes", "planning_bytes", "state_bytes",
            "rule_seen_state_accuracy", "rule_unseen_state_accuracy",
            "rule_overall_accuracy", "rule_seen_states", "rule_unseen_states",
            "cpu_acquire_us", "cpu_policy_us", "cpu_observe_update_us",
            "transfer_chain", "transfer_open", "transfer_changed",
            "transfer_chain_min", "transfer_chain_max", "transfer_open_min",
            "transfer_open_max", "transfer_changed_min", "transfer_changed_max")
        for entry in report["summary"]:
            compact_entry = {}
            for key in summary_keys:
                value = entry.get(key)
                if isinstance(value, float):
                    value = round(value, 4)
                compact_entry[key] = value
            lines.append("ACQ-SUMMARY " + json.dumps(compact_entry,
                                                     separators=(",", ":"),
                                                     sort_keys=True))
        lines.append("ACQ-ROW-HEADER arm,w,s,actions,exp,own,del,uniq,ustates,dops,"
                     "updates,pred,replays,half,final,gain,rule,path,fstored,fwrong,"
                     "cov,noplan,large,full,tchain,topen,tchanged,cpu_total,cpu_acq,"
                     "cpu_mean,pers,plan,state,ctx,obs,log,priv,diag,rseen,runseen,"
                     "rall,rseenst,cpu_pol,cpu_upd")
        for world in range(report["worlds"]):
            for seed in report["seeds"]:
                row_strings = []
                for row in report["rows"]:
                    if row["world"] != world or row["seed"] != seed:
                        continue
                    memory = row["memory"]
                    transfer = row["transfer"]
                    values = [
                        row["arm"], row["world"], row["seed"], row["actions"],
                        row["experiences"], row["own"], row["delivered"],
                        row["unique_pairs"], row["unique_states"], row["distinct_ops"],
                        row["updates"], row["predictions"], row["replays"],
                        row["half_rate"], row["final_rate"], row["experience_gain"],
                        row["rule_probe_accuracy"], row["path_prediction"],
                        row["facts_in_state"], row["facts_wrong"],
                        row["observed_path_coverage"], row["no_plan_rate"],
                        row["large_budget_rate"], row["full_model_rate"],
                        transfer.get("chain"), transfer.get("open"),
                        transfer.get("changed"), round(row["cpu_us_total"], 1),
                        round(row["cpu_us_acq"], 1), round(row["cpu_us_mean"], 1),
                        row["persistent_bytes"], row["planning_bytes"],
                        row["state_bytes"], memory.get("contexts"),
                        memory.get("observations"), memory.get("log"),
                        int(row["privileged"]), int(row["diagnostic"]),
                        row["rule_seen_state_accuracy"],
                        row["rule_unseen_state_accuracy"],
                        row["rule_overall_accuracy"], row["rule_seen_states"],
                        round(row["cpu_policy_us"], 1),
                        round(row["cpu_observe_update_us"], 1)]
                    row_strings.append(",".join(
                        f"{value:.4f}" if isinstance(value, float) else str(value)
                        for value in values))
                lines.append("ACQ-WS %s %s %s" % (world, seed, ";".join(row_strings)))
        lines.append("ACQ-PILOT-END")
        atexit.register(lambda: print("\n".join(lines), file=sys.stdout, flush=True))


if __name__ == "__main__":
    unittest.main()
