"""Tiny mechanism, control, determinism and refusal tests for learned SF features."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from lab import skill_sf, skill_sf_features as sf_features
from lab.skill import world
from lab.skill_needs import needs_task


class FeatureMechanismTest(unittest.TestCase):
    def test_predictive_encoder_recovers_latent_direction(self):
        rng = random.Random(7)
        pairs = []
        for _ in range(160):
            z0, z1 = rng.gauss(0, 1), rng.gauss(0, 1)
            current = [z0, z1, 0.5 * z0, z1, 0.0]
            nxt = [z0, z1, -z0, 0.0, 0.2 * z1]
            pairs.append((current, nxt))
        W, mean = sf_features.learn_predictive_features(pairs, dim=2)
        self.assertEqual((len(W), len(W[0])), (5, 2))
        features = [sf_features.encode(W, current, mean) for current, _ in pairs]
        z0 = [current[0] for current, _ in pairs]
        z1 = [current[1] for current, _ in pairs]
        _, r2_0 = sf_features.least_squares(features, z0)
        _, r2_1 = sf_features.least_squares(features, z1)
        self.assertGreater(r2_0, 0.99)
        self.assertGreater(r2_1, 0.99)

    def test_predictive_encoder_centers_nonzero_mean(self):
        rng = random.Random(11)
        pairs = []
        for _ in range(240):
            z0, z1 = rng.gauss(0, 1), rng.gauss(0, 1)
            current = [50.0 + z0, 50.0 + z1, 0.5 * z0, -0.5 * z1, 0.0]
            nxt = [50.0 + 2.0 * z0, 50.0 - z1, 0.0, 0.0, 0.0]
            pairs.append((current, nxt))
        W, mean = sf_features.learn_predictive_features(pairs, dim=2)
        sample_mean = sum(current[0] for current, _ in pairs) / len(pairs)
        self.assertAlmostEqual(mean[0], sample_mean, places=9)
        features = [sf_features.encode(W, current, mean) for current, _ in pairs]
        z0 = [current[0] - 50.0 for current, _ in pairs]
        z1 = [current[1] - 50.0 for current, _ in pairs]
        _, r2_0 = sf_features.least_squares(features, z0)
        _, r2_1 = sf_features.least_squares(features, z1)
        self.assertGreater(r2_0, 0.99)
        self.assertGreater(r2_1, 0.99)

    def test_least_squares_intercept_centered_r2(self):
        features = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        target = [5.0 + 2.0 * f[0] + 3.0 * f[1] for f in features]
        weights, r2 = sf_features.least_squares(features, target)
        self.assertAlmostEqual(weights[0], 2.0, places=8)
        self.assertAlmostEqual(weights[1], 3.0, places=8)
        self.assertAlmostEqual(r2, 1.0, places=8)

    def test_raw_observation_and_stream_are_observations_only(self):
        max_level = 2
        self.assertEqual(len(sf_features.raw_observation(0, max_level)),
                         sf_features.raw_dims(max_level))
        state = 5 * 9 + 2 * 3 + 1
        raw = sf_features.raw_observation(state, max_level)
        self.assertEqual(raw[:8], [float((5 >> bit) & 1) for bit in range(8)])
        self.assertEqual(sum(raw[8:]), 1.0)
        self.assertEqual(raw[8 + 2 * 3 + 1], 1.0)
        env, task = world("val", 0), needs_task("val", 0)
        first = sf_features.observe_stream(env, task, max_level, 16, 123)
        second = sf_features.observe_stream(env, task, max_level, 16, 123)
        longer = sf_features.observe_stream(env, task, max_level, 32, 123)
        self.assertEqual(first, second)
        self.assertEqual(first, longer[:16])
        self.assertTrue(all(0 <= left < (1 << 8) * 9 and 0 <= right < (1 << 8) * 9
                            for left, right in first))


class EvaluateTest(unittest.TestCase):
    OPTIONS = dict(worlds=1, model_seeds=(0,), rollout_seeds=(0,), practice_pairs=8,
                   ticks=4, max_level=2, feature_budgets=(8,))

    def test_report_controls_costs_and_feature_quality(self):
        first = sf_features.evaluate("val", **self.OPTIONS)
        self.assertEqual(first["max_level"], 2)
        self.assertEqual(first["feature_budgets"], [8])
        self.assertIn("peak_rss_kib", first)
        self.assertGreaterEqual(first["peak_rss_kib"], 0)
        self.assertEqual(set(first["arm_peak_rss_kib"]), set(sf_features.ARMS))
        rows = first["rows"]
        self.assertEqual({r["arm"] for r in rows}, set(sf_features.ARMS))
        self.assertEqual({r["weight"] for r in rows},
                         {name for name, _ in skill_sf.WEIGHTS})
        states = (1 << 8) * 9
        for row in rows:
            self.assertEqual(row["replays"], 0)
            self.assertEqual(row["privileged"], row["arm"] == "oracle")
            self.assertEqual(row["provided_features"], row["arm"] == "provided")
            self.assertEqual(row["supervision"],
                             row["arm"] in ("random_features", "learned_features"))
            self.assertEqual(row["supervision_states"],
                             states if row["supervision"] else 0)
            expected_knowledge = {"provided": "features+weights", "oracle": "true_rules",
                                  "random_features": "full_state_reward_readout",
                                  "learned_features": "full_state_reward_readout"}
            self.assertEqual(row["provided_knowledge"],
                             expected_knowledge.get(row["arm"], "task_weights"))
            for field in ("experiences", "total_interactions", "updates", "memory_cells",
                          "feature_learn_cpu_us", "feature_prepare_cpu_us", "solve_cpu_us",
                          "shared_cpu_us", "act_cpu_us"):
                self.assertGreaterEqual(row[field], 0.0)
            if row["arm"] == "learned_features":
                self.assertEqual((row["practice_experiences"], row["feature_experiences"]),
                                 (8, 8))
                self.assertEqual(row["experiences"], 16)
                self.assertEqual(row["feature_budget"], 8)
                self.assertEqual(row["feature_params_cells"], 17 * 3 + 17)
            elif row["arm"] == "random_features":
                self.assertEqual((row["experiences"], row["feature_experiences"]), (8, 0))
            elif row["arm"] == "table_value":
                self.assertEqual(row["experiences"], 8 + skill_sf.TD_EPISODES * 4)
            elif row["arm"] == "oracle":
                self.assertEqual((row["experiences"], row["total_interactions"]), (0, 0))
                self.assertGreater(row["memory_cells"], 0)
        provided = [r for r in rows if r["arm"] == "provided"]
        self.assertTrue(all(abs(r["reward_r2"] - 1.0) < 1e-6 for r in provided))
        self.assertTrue(all(abs(r["feature_r2_need0"] - 1.0) < 1e-6 for r in provided))
        self.assertTrue(all(0.0 <= row["score"] <= 1.0 + 1e-9 for row in rows))
        self.assertIn("mix", first["calibration"])
        self.assertIsInstance(first["calibration"]["mix"]["oracle_below_one"], bool)
        self.assertIn("learned_by_budget", first["calibration"]["mix"])
        with self.assertRaises(ValueError):
            sf_features.evaluate("test", **self.OPTIONS)

    def test_arm_filter_and_cli_writes_report_and_refuses_test(self):
        with tempfile.TemporaryDirectory() as directory:
            output, refused = Path(directory) / "run.json", Path(directory) / "no.json"
            args = ["--worlds", "1", "--model-seeds", "0", "--rollout-seeds", "0",
                    "--practice", "8", "--ticks", "4", "--max-level", "2",
                    "--feature-budgets", "8", "--arms", "learned_features,oracle"]
            self.assertEqual(sf_features.main(args + ["--out", str(output)]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["ticks"], 4)
            self.assertEqual(report["feature_budgets"], [8])
            self.assertEqual({r["arm"] for r in report["rows"]},
                             {"learned_features", "oracle"})
            self.assertEqual(sf_features.main(["--split", "test", "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())


if __name__ == "__main__":
    unittest.main()
