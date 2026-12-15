"""Tests for SF extension: append-only columns, retention, controls, save/resume, refusal."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lab import skill_sf, skill_sf_extend as ext
from lab.skill import world
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import needs_task
from lab.skill_save import SaveError, state_hash
from lab.skill_tasks import practice


class MechanismTest(unittest.TestCase):
    def test_feature_vectors_and_threshold(self):
        features = ext.feature_vectors(3)
        self.assertEqual(len(features), (1 << 8) * 16)
        count, level2 = 4, 16
        def at(code, l0, l1):
            return features[code * level2 + l0 * count + l1]
        self.assertEqual(at(0, 3, 3), (1, 1, 1, 1, 1, 1))
        self.assertEqual(at(0, 3, 1), (0, 1, 0, 0, 1, 0))
        self.assertEqual(at(0, 1, 3), (0, 0, 1, 0, 0, 1))
        self.assertEqual(at(0, 2, 2), (1, 1, 1, 0, 0, 0))

    def test_extend_tables_preserves_old_columns_and_appends_fixed_point(self):
        nexts = [(1, 0), (0, 1), (2, 2)]
        actions = {name: bytearray([i % 2 for i in range(3)]) for name in ext.BASES}
        old_features = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        features = [(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
                    (0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
                    (0.0, 0.0, 1.0, 0.0, 0.0, 1.0)]
        old_tables, _ = skill_sf.successors(nexts, actions, old_features, ext.BASES)
        combined, times = ext.extend_tables(nexts, actions, old_tables, features)
        self.assertEqual(set(times), set(ext.BASES))
        for name in ext.BASES:
            nxt = [nexts[s][actions[name][s]] for s in range(len(nexts))]
            for state in range(len(nexts)):
                for d in range(3):
                    self.assertEqual(combined[name][state][d], old_tables[name][state][d])
                for d in range(6):
                    expected = (features[state][d]
                                + ext.GAMMA * combined[name][nxt[state]][d])
                    self.assertAlmostEqual(combined[name][state][d], expected)
        old_policy = ext.gpi_policy(nexts, old_tables, ext.BASES, (1.0, 0.0, 0.0))
        new_policy = ext.gpi_policy(nexts, combined, ext.BASES, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(bytes(old_policy), bytes(new_policy))

    def test_rollout_matches_skill_sf_for_old_weight_and_oracle(self):
        env, task = world("val", 0), needs_task("val", 0)
        model = FeatureModelAgent(0)
        for item, op in practice("val", 0, 32):
            model.observe(item, op, env.apply(item, op))
        model.prepare()
        item_next, cache = skill_sf.model_transitions(model.predict, task)
        nexts, _ = skill_sf.state_tables(item_next, task, 3)
        actions = skill_sf.base_actions(nexts, cache, 3)
        old_tables, _ = skill_sf.successors(nexts, actions,
                                            [(f[0], f[1], f[2]) for f in
                                             ext.feature_vectors(3)], ext.BASES)
        policy = ext.gpi_policy(nexts, old_tables, ext.BASES, (1.0, 0.0, 0.0))
        got = ext.rollout(env, task, cache, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                          action_map=policy, ticks=8, max_level=3)
        expected = skill_sf.rollout(env, task, cache, (1.0, 0.0, 0.0),
                                    action_map=skill_sf.gpi_policy(
                                        nexts, old_tables, ext.BASES, (1.0, 0.0, 0.0)),
                                    ticks=8, max_level=3)
        self.assertAlmostEqual(got["score"], expected["score"])
        self.assertAlmostEqual(got["alive"], expected["alive"])

    def test_extended_state_saves_and_restores_through_skill_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, task = world("val", 0), needs_task("val", 0)
            model = FeatureModelAgent(0)
            for item, op in practice("val", 0, 16):
                model.observe(item, op, env.apply(item, op))
            model.prepare()
            item_next, cache = skill_sf.model_transitions(model.predict, task)
            nexts, _ = skill_sf.state_tables(item_next, task, 2)
            features = ext.feature_vectors(2)
            old_feat, _ = ext.split_features(features)
            actions = skill_sf.base_actions(nexts, cache, 2)
            old_tables, _ = skill_sf.successors(nexts, actions, old_feat, ext.BASES)
            tables, _ = ext.extend_tables(nexts, actions, old_tables, features)
            path = Path(tmp) / "extended.json"
            resident = ext.save_extended(path, env, model, task, tables, cache=cache,
                                         weights=ext.WEIGHT_MAP)
            self.assertTrue(path.read_text(encoding="utf-8").startswith("{"))
            agent, loaded_env, state = ext.load_extended(path)
            self.assertEqual(loaded_env.rules, env.rules)
            self.assertEqual(state["features"], list(ext.FEATURES))
            self.assertEqual(state["bits"], task.bits)
            self.assertEqual(state["start"], task.start)
            self.assertEqual(state["tables"], tables)
            self.assertEqual(state["cache"].cache, cache.cache)
            self.assertIs(state["cache"].predict.__self__, agent)
            from lab.skill_save import load as save_load
            self.assertEqual(state_hash(save_load(path)), state_hash(resident))
            for item, op in practice("val", 0, 8):
                self.assertEqual(agent.predict(item, op), model.predict(item, op))
            weights = ext.WEIGHT_MAP["buffer"]
            policy = ext.gpi_policy(nexts, state["tables"], ext.BASES, weights)
            got = ext.rollout(loaded_env, task, state["cache"], weights,
                              action_map=policy, ticks=8, max_level=2)
            expected = ext.rollout(env, task, cache, weights,
                                   action_map=ext.gpi_policy(nexts, tables, ext.BASES, weights),
                                   ticks=8, max_level=2)
            self.assertEqual(got, expected)
            broken = Path(tmp) / "no_state.json"
            from lab.skill_save import Resident, save
            save(broken, Resident(model, env))
            with self.assertRaises(SaveError):
                ext.load_extended(broken)


class EvaluateTest(unittest.TestCase):
    def test_report_mechanism_controls_costs_and_refusal(self):
        report = ext.evaluate("val", 1, rollout_seeds=(0,), practice_pairs=16,
                              extension_pairs=8, ticks=6, max_level=3,
                              arms=("extend_before", "extend", "reset", "reset_full",
                                    "separate", "plan", "value_scratch", "oracle"))
        rows = report["results"]
        names = {r["strategy"] for r in rows}
        self.assertEqual(names, set(report["selected_arms"]))
        self.assertEqual({r["weight"] for r in rows}, set(report["weights"]))
        self.assertEqual(report["retention"]["policy_checks"], len(ext.OLD_NAMES))
        self.assertEqual(report["retention"]["policies_identical"], len(ext.OLD_NAMES))
        self.assertEqual(report["retention"]["max_score_diff"], 0.0)
        for row in rows:
            self.assertEqual(row["rollout_seed"], 0)
            self.assertEqual(row["privileged"], row["strategy"] == "oracle")
            for key in ext.METRICS:
                self.assertIn(key, row)
                self.assertGreaterEqual(row[key], 0.0)
            if row["strategy"] in ("plan", "fixed", "greedy", "random"):
                self.assertEqual(row["shared_updates"], 0)
            if row["weight"] in ext.OLD_NAMES:
                before = next(r for r in rows if r["strategy"] == "extend_before"
                              and r["weight"] == row["weight"])
                after = next(r for r in rows if r["strategy"] == "extend"
                             and r["weight"] == row["weight"])
                self.assertEqual(before["score"], after["score"])
            if row["strategy"] == "extend":
                self.assertEqual(row["experiences"], 16)
                self.assertEqual(row["extension_experiences"], 0)
                self.assertLess(row["extension_updates"], row["shared_updates"])
                self.assertAlmostEqual(row["model_fit_cpu_us"], report["model_cpu_us"])
            if row["strategy"] == "reset":
                self.assertEqual(row["experiences"], 8)
                self.assertEqual(row["replays"], 0)
                self.assertEqual(row["extension_updates"], row["shared_updates"])
                self.assertEqual(row["model_fit_cpu_us"], 0.0)
            if row["strategy"] == "reset_full":
                self.assertEqual(row["experiences"], 24)
                self.assertEqual(row["replays"], 16)
                self.assertEqual(row["model_fit_cpu_us"], 0.0)
        groups = {}
        for row in rows:
            groups.setdefault(row["weight"], []).append(row)
        for group in groups.values():
            ceiling = max(r["score"] for r in group if r["strategy"] == "oracle")
            for row in group:
                self.assertGreaterEqual(ceiling + 1e-9, row["score"])
        self.assertIn("healthy", report["calibration"])
        self.assertIn("buffer", report["calibration"])
        with self.assertRaises(ValueError):
            ext.evaluate("test", 1, rollout_seeds=(0,), ticks=4)

    def test_cli_writes_arm_report_and_refuses_test(self):
        with tempfile.TemporaryDirectory() as directory:
            output, refused = Path(directory) / "run.json", Path(directory) / "no.json"
            self.assertEqual(ext.main(["--worlds", "1", "--rollout-seeds", "0",
                                       "--practice", "8", "--extension", "4", "--ticks", "4",
                                       "--arm", "oracle", "--out", str(output)]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["ticks"], 4)
            self.assertEqual(report["rollout_seeds"], [0])
            self.assertEqual({r["strategy"] for r in report["results"]}, {"oracle"})
            self.assertGreater(report["peak_rss_kib"], 0)
            self.assertEqual(ext.main(["--split", "test", "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())

    def test_per_arm_refuses_test_and_propagates_child_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            refused = Path(directory) / "refused.json"
            self.assertEqual(ext.main(["--split", "test", "--per-arm-rss",
                                       "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())
            failed = Path(directory) / "failed.json"
            fake = subprocess.CompletedProcess(["child"], 2, stdout="", stderr="boom")
            with mock.patch.object(ext.subprocess, "run", return_value=fake):
                self.assertEqual(ext.main(["--worlds", "1", "--rollout-seeds", "0",
                                           "--practice", "4", "--extension", "4",
                                           "--ticks", "2", "--per-arm-rss",
                                           "--out", str(failed)]), 2)
            self.assertFalse(failed.exists())


if __name__ == "__main__":
    unittest.main()
