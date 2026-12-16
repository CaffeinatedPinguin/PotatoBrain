"""Mechanism, diagnostic separation, control and refusal tests for SF diagnostics."""
import json
import tempfile
import unittest
from pathlib import Path

from lab import skill_sf, skill_sf_features as base, skill_sf_literature as diag
from lab.skill import world
from lab.skill_needs import needs_task


class DiagnosticsMechanismTest(unittest.TestCase):
    def test_observe_transitions_are_observations_only_and_match_stream(self):
        max_level = 2
        env, task = world("val", 0), needs_task("val", 0)
        first = base.observe_transitions(env, task, max_level, 16, 123)
        second = base.observe_transitions(env, task, max_level, 16, 123)
        longer = base.observe_transitions(env, task, max_level, 32, 123)
        self.assertEqual(first, second)
        self.assertEqual(first, longer[:16])
        self.assertEqual(base.observe_stream(env, task, max_level, 16, 123),
                         [(left, right) for left, _, right in first])
        self.assertTrue(all(0 <= left < (1 << 8) * 9 and 0 <= op < 8
                            and 0 <= right < (1 << 8) * 9
                            for left, op, right in first))

    def test_prediction_r2_recovers_linear_target(self):
        train_x = [[float(x), float(x * x), float(x % 3)] for x in range(40)]
        train_y = [[2.0 * x[0] - 0.5 * x[1] + 1.0, x[2] - x[0]]
                   for x in train_x]
        eval_x = [[float(x), float(x * x), float(x % 3)] for x in range(40, 60)]
        eval_y = [[2.0 * x[0] - 0.5 * x[1] + 1.0, x[2] - x[0]]
                  for x in eval_x]
        result = diag.prediction_r2(train_x, train_y, eval_x, eval_y)
        self.assertGreater(result["train_r2"], 0.99)
        self.assertGreater(result["eval_r2"], 0.99)

    def test_supervised_encoder_represents_known_level_features(self):
        max_level = 2
        total = diag.total_states(max_level)
        features = [base.raw_observation(state, max_level) for state in range(total)]
        targets = []
        for state in range(total):
            code, rem = divmod(state, (max_level + 1) ** 2)
            l0, l1 = divmod(rem, max_level + 1)
            d0, d1 = max(l0 - 1, 0), max(l1 - 1, 0)
            targets.append((float(d0 > 0 and d1 > 0), float(d0 > 0),
                            float(d1 > 0)))
        W, mean = diag.supervised_encoder(features, targets)
        phi = base.features_from_encoder(W, max_level, mean)
        for column in range(3):
            _, r2 = base._r2(phi, [row[column] for row in targets])
            self.assertGreater(r2, 0.99)

    def test_shared_sf_gpi_supports_wide_features(self):
        nexts = [(0, 1), (1, 0)]
        actions = {"need0": bytearray([0, 0]), "need1": bytearray([1, 1])}
        features = [(1.0, 0.0, 0.5, 2.0, -1.0),
                    (0.0, 1.0, 0.25, -1.0, 3.0)]
        tables, times = skill_sf.successors(nexts, actions, features,
                                            bases=("need0", "need1"), dim=5)
        self.assertEqual(len(tables["need0"][0]), 5)
        self.assertTrue(all(value >= 0.0 for value in times.values()))
        weights = (1.0, 0.5, 2.0, 3.0, -1.0)
        action = skill_sf.gpi_policy(nexts, tables, ("need0", "need1"), weights)
        for state, (n0, n1) in enumerate(nexts):
            best, choice = None, 0
            for name in ("need0", "need1"):
                for need, nxt in ((0, n0), (1, n1)):
                    value = tables[name][nxt]
                    score = sum(value[d] * weights[d] for d in range(5))
                    if best is None or score > best:
                        best, choice = score, need
            self.assertEqual(action[state], choice)

    def test_action_conditioned_prediction_beats_state_only(self):
        # Next observation contains both the state and the additive action outcome.
        pairs = []
        states = [[float(i == s) for s in range(4)] for i in range(4)]
        actions = [[1.0, 0.0], [0.0, 1.0]]
        for s in range(4):
            for action in range(2):
                pairs.append((states[s], actions[action],
                              states[s] + actions[action]))
        state_train = [(x, y) for x, _, y in pairs]
        action_train = [(x + a, y) for x, a, y in pairs]
        Ws, ms = base.learn_predictive_features(state_train, dim=4)
        Wa, ma = base.learn_predictive_features(action_train, dim=4)
        state_r2 = diag.prediction_r2(
            [base.encode(Ws, x, ms) for x, _ in state_train],
            [y for _, y in state_train],
            [base.encode(Ws, x, ms) for x, _ in state_train],
            [y for _, y in state_train])["eval_r2"]
        action_r2 = diag.prediction_r2(
            [base.encode(Wa, x, ma) for x, _ in action_train],
            [y for _, y in action_train],
            [base.encode(Wa, x, ma) for x, _ in action_train],
            [y for _, y in action_train])["eval_r2"]
        self.assertGreater(action_r2, state_r2 + 0.2)
        self.assertGreater(action_r2, 0.9)


class EvaluateDiagnosticsTest(unittest.TestCase):
    OPTIONS = None

    @classmethod
    def _options(cls):
        total = diag.total_states(2)
        return dict(worlds=1, model_seeds=(0,), rollout_seeds=(0,), practice_pairs=8,
                    ticks=4, max_level=2, feature_budget=8, widths=(3,),
                    readout_samples=(4, total), arms=diag.DIAG_ARMS,
                    objective_widths=(3,), objective_eval=16,
                    opt_configs=((1, 0.2),), coverage_budgets=(4, 8))

    def test_diagnostics_report_separation_controls_and_costs(self):
        options = self._options()
        total = diag.total_states(2)
        report = diag.evaluate_diagnostics("val", **options)
        self.assertEqual(report["total_states"], total)
        self.assertEqual(report["readout_samples"][1], total)
        self.assertEqual(set(report["arms"]), set(diag.DIAG_ARMS))
        self.assertGreaterEqual(report["peak_rss_kib"], 0)
        self.assertGreaterEqual(report["cpu_s"], 0)
        rows = report["rows"]
        self.assertEqual({row["arm"] for row in rows}, set(diag.DIAG_ARMS))
        self.assertEqual({row["weight"] for row in rows},
                         {name for name, _ in skill_sf.WEIGHTS})
        self.assertTrue(all("model_seed" in row for row in rows))
        for row in rows:
            arm, width = row["arm"], row["feature_width"]
            self.assertEqual(row["replays"], 0)
            self.assertEqual(row["privileged"], arm == "oracle")
            self.assertEqual(row["provided_features"], arm == "provided")
            self.assertEqual(row["feature_supervision"], arm == "supervised_features")
            self.assertEqual(row["provided_knowledge"],
                             diag._knowledge(arm))
            for field in ("score", "alive"):
                self.assertGreaterEqual(row[field], 0.0)
                self.assertLessEqual(row[field], 1.0 + 1e-9)
            for field in ("experiences", "total_interactions", "updates",
                          "shared_updates", "memory_cells", "replays",
                          "readout_states", "readout_unique_states",
                          "feature_learn_cpu_us", "feature_prepare_cpu_us",
                          "readout_cpu_us", "solve_cpu_us", "shared_cpu_us",
                          "act_cpu_us"):
                self.assertGreaterEqual(row[field], 0.0)
            if arm in diag.READOUT_ARMS:
                self.assertIn(row["readout_states"], options["readout_samples"])
                self.assertEqual(row["supervision_states"], row["readout_states"])
                self.assertLessEqual(row["readout_unique_states"], row["readout_states"])
                if row["readout_states"] == total:
                    self.assertEqual(row["readout_source"], "all_states")
                    self.assertTrue(row["readout_privileged"])
                    self.assertEqual(row["readout_unique_states"], total)
                    self.assertEqual(row["reward_readout_experiences"], 0)
                else:
                    self.assertEqual(row["readout_source"], "observation_stream")
                    self.assertFalse(row["readout_privileged"])
                    self.assertEqual(row["reward_readout_experiences"],
                                     row["readout_states"])
                self.assertEqual(row["supervision"], True)
                self.assertEqual(len(row["feature_r2"]), 3)
                if arm == "linear_features":
                    self.assertEqual(row["feature_budget"], 8)
                    self.assertEqual(row["feature_experiences"], 8)
                    self.assertEqual(row["feature_probe_examples"], 0)
                    self.assertEqual(row["experiences"],
                                     8 + 8 + row["reward_readout_experiences"])
                elif arm == "supervised_features":
                    self.assertEqual(row["feature_probe_examples"], 8)
                    self.assertEqual(row["feature_experiences"], 8)
                else:
                    self.assertEqual(row["feature_experiences"], 0)
                    self.assertEqual(row["feature_budget"], None)
                    self.assertEqual(width, 3)
            else:
                self.assertEqual(row["readout_states"], 0)
                self.assertEqual(row["readout_unique_states"], 0)
                self.assertFalse(row["readout_supervision"])
                self.assertEqual(row["experiences"], row["total_interactions"])
                if arm == "provided":
                    self.assertEqual(width, 3)
                    self.assertAlmostEqual(row["reward_r2"], 1.0, places=6)
                    self.assertAlmostEqual(row["feature_r2_need0"], 1.0, places=6)
                elif arm == "oracle":
                    self.assertEqual(row["experiences"], 0)
                    self.assertGreater(row["memory_cells"], 0)
                elif arm == "table_value":
                    self.assertEqual(row["experiences"],
                                     8 + skill_sf.TD_EPISODES * 4)
                else:
                    self.assertEqual(row["experiences"], 8)
        coverage = report["coverage"]
        self.assertTrue(any(row["kind"] == "feature_stream" for row in coverage))
        self.assertTrue(any(row["kind"] == "readout_stream" for row in coverage))
        self.assertTrue(any(row["kind"] == "readout_all_states" and
                            row["unique_states"] == total for row in coverage))
        for row in coverage:
            self.assertGreaterEqual(row["unique_states"], 1)
            self.assertLessEqual(row["unique_states"], row["states_seen"])
        self.assertIn("mix", report["calibration"])
        cal = report["calibration"]["mix"]
        self.assertIn("oracle_below_one", cal)
        self.assertIn("provided_minus_linear_features_w3_r4", cal)
        self.assertIn("inconclusive_provided_linear_features_w3_r4", cal)
        objective = report["objective"]
        self.assertEqual({row["kind"] for row in objective},
                         {"state_only", "action_conditioned"})
        self.assertTrue(all(row["eval_pairs"] == 16 for row in objective))
        self.assertEqual(len(report["objective_summary"]), 2)
        self.assertEqual(len(report["optimization_rows"]), 1)
        opt = report["optimization_rows"][0]
        self.assertEqual((opt["epochs"], opt["lr"]), (1, 0.2))
        self.assertTrue(all(key in opt for key in
                            ("train_next_r2", "train_next_mse", "feature_learn_cpu_us")))
        self.assertIn("optimization_summary", report)
        self.assertTrue(any(entry["readout_states"] == total
                            for entry in report["summary"]))

    def test_refuses_test_split_and_invalid_settings(self):
        options = self._options()
        with self.assertRaises(ValueError):
            diag.evaluate_diagnostics("test", **options)
        bad = dict(options, readout_samples=(diag.total_states(2) + 1,))
        with self.assertRaises(ValueError):
            diag.evaluate_diagnostics("val", **bad)
        bad = dict(options, widths=(0,))
        with self.assertRaises(ValueError):
            diag.evaluate_diagnostics("val", **bad)

    def test_cli_writes_report_and_refuses_test(self):
        with tempfile.TemporaryDirectory() as directory:
            output, refused = Path(directory) / "run.json", Path(directory) / "no.json"
            total = diag.total_states(2)
            args = ["--worlds", "1", "--model-seeds", "0", "--rollout-seeds", "0",
                    "--practice", "8", "--ticks", "4", "--max-level", "2",
                    "--feature-budget", "8", "--widths", "3",
                    "--readout-states", f"4,{total}",
                    "--arms", "provided,linear_features,supervised_features,oracle"]
            self.assertEqual(diag.main(args + ["--out", str(output)]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["ticks"], 4)
            self.assertEqual(report["readout_samples"], [4, total])
            self.assertEqual({row["arm"] for row in report["rows"]},
                             {"provided", "linear_features", "supervised_features",
                              "oracle"})
            self.assertEqual(diag.main(["--split", "test", "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())



class Diagnostics2Test(unittest.TestCase):
    def test_ridge_readout_shrinks_solution_and_keeps_linear_fit(self):
        states = list(range(12))
        phi = [[1.0, float(s), float(s) + (0.01 if s % 2 else -0.01)]
               for s in states]
        targets = [2.0 * row[0] - 0.5 * row[1] + 1.0 for row in phi]
        w0 = diag.ridge_readout(phi, targets, states, 0.0)
        self.assertEqual(w0, base.limited_readout(phi, targets, states))
        w1 = diag.ridge_readout(phi, targets, states, 0.1)
        self.assertLess(sum(x * x for x in w1), sum(x * x for x in w0))
        self.assertGreater(base._r2(phi, targets, w1)[1], 0.9)

    def test_stream_coverage_counts_unique_states_and_state_actions(self):
        transitions = [(5, 0, 6), (5, 0, 7), (5, 1, 8), (6, 0, 9), (5, 0, 10)]
        self.assertEqual(diag.stream_coverage(transitions, 3), (1, 2))
        self.assertEqual(diag.stream_coverage(transitions, 4), (2, 3))
        self.assertEqual(diag.stream_coverage(transitions, 5), (2, 3))

    def test_additive_encoding_fails_known_interaction_and_bilinear_learns(self):
        train, eval_pairs = [], []
        for _ in range(2):
            for state in (0.0, 1.0):
                for action in (0, 1):
                    target = state if action == 0 else 1.0 - state
                    train.append(([state], action, [target]))
        for state, action, target in (
                (0.0, 0, 0.0), (1.0, 0, 1.0), (0.0, 1, 1.0), (1.0, 1, 0.0)):
            eval_pairs.append(([state], action, [target]))
        result = diag.action_encoding_r2(train, eval_pairs)
        self.assertLess(result["state_only"]["eval_next_r2"], 0.5)
        self.assertLess(result["action_conditioned"]["eval_next_r2"], 0.5)
        self.assertGreater(result["bilinear_action"]["eval_next_r2"], 0.9)
        self.assertGreater(result["bilinear_action"]["eval_next_r2"],
                           result["action_conditioned"]["eval_next_r2"] + 0.5)
        self.assertGreater(result["bilinear_action"]["feature_params_cells"], 0)

    def test_diagnostics2_reports_ridges_coverage_interaction_and_refuses_test(self):
        total = diag.total_states(2)
        options = dict(
            worlds=1, model_seeds=(0,), rollout_seeds=(0,), practice_pairs=8,
            ticks=4, max_level=2, feature_budget=8, readout_samples=(4, total),
            readout_ridges=(0.0, 0.1),
            readout_arms=("random_features", "linear_features",
                          "supervised_features"),
            readout_widths=(3,), coverage_budgets=(4, 8), interaction_eval=8,
            control_arms=("provided", "needs_plan", "oracle"))
        report = diag.evaluate_diagnostics2("val", **options)
        self.assertEqual(report["experiment"], "diagnostics2")
        self.assertEqual({row["readout_ridge"] for row in report["readout_rows"]},
                         {0.0, 0.1})
        self.assertEqual({entry["readout_ridge"]
                          for entry in report["readout_summary"]}, {0.0, 0.1})
        for row in report["readout_rows"]:
            self.assertEqual(row["replays"], 0)
            if row["readout_states"] == total:
                self.assertTrue(row["readout_privileged"])
                self.assertEqual(row["readout_source"], "all_states")
        self.assertTrue(any(entry["arm"] == "provided"
                            for entry in report["control_summary"]))
        self.assertTrue(any(entry["arm"] == "oracle" and entry["privileged"]
                            for entry in report["control_summary"]))
        coverage = report["coverage"]
        self.assertTrue(all("unique_state_actions" in row for row in coverage))
        for row in coverage:
            self.assertGreaterEqual(row["unique_state_actions"],
                                    row["unique_states"])
            self.assertLessEqual(row["unique_state_actions"],
                                 row["states_seen"] * 8)
            if row["kind"] != "readout_all_states":
                self.assertLessEqual(row["unique_state_actions"],
                                     row["states_seen"])
            self.assertLessEqual(row["unique_state_actions"],
                                 row["total_state_actions"])
        all_states = [row for row in coverage if row["kind"] == "readout_all_states"]
        self.assertTrue(all(row["unique_state_actions"] == total * 8
                            and row["privileged"] for row in all_states))
        self.assertEqual({row["kind"] for row in report["interaction"]},
                         set(diag.INTERACTION_KINDS))
        self.assertTrue(all(row["train_experiences"] == 8 and row["replays"] == 0
                            and row["feature_params_cells"] > 0
                            for row in report["interaction"]))
        self.assertEqual(len(report["interaction_summary"]),
                         len(diag.INTERACTION_KINDS))
        with self.assertRaises(ValueError):
            diag.evaluate_diagnostics2("test", **options)
        bad = dict(options, readout_ridges=(-0.1,))
        with self.assertRaises(ValueError):
            diag.evaluate_diagnostics2("val", **bad)

    def test_diagnostics2_cli_writes_report_and_refuses_test(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run2.json"
            refused = Path(directory) / "no2.json"
            total = diag.total_states(2)
            args = ["--experiment", "diagnostics2", "--worlds", "1",
                    "--model-seeds", "0", "--rollout-seeds", "0", "--practice", "8",
                    "--ticks", "4", "--max-level", "2", "--feature-budget", "8",
                    "--widths", "3", "--readout-states", f"4,{total}",
                    "--readout-ridges", "0,0.1", "--coverage-budgets", "4,8",
                    "--arms", "linear_features,supervised_features"]
            self.assertEqual(diag.main(args + ["--out", str(output)]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["experiment"], "diagnostics2")
            self.assertEqual(report["readout_ridges"], [0.0, 0.1])
            self.assertEqual(diag.main(["--experiment", "diagnostics2",
                                        "--split", "test", "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())


if __name__ == "__main__":
    unittest.main()
