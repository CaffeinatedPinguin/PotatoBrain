"""W9 mechanism, refusal, calibration and report tests."""
import copy
import tempfile
import types
import unittest
from pathlib import Path

from lab import i1_w9, long_life, skill_i0
from lab.skill_i0r import _clean_stale
from lab.skill_tasks import practice
from lab.skill_transfer import target_world

BASE_COMMIT = "9e3eb61624a821d8535e2c535e6dc93696726a2d"
IMAGE = "python:3.13.18-slim"


class I1W9Test(unittest.TestCase):
    def test_plan_agent_boundaries_and_ceiling_marked(self):
        plan = i1_w9._new_plan("val", 0)
        self.assertEqual(len(plan["pairs"]), i1_w9.NEW_LEARN)
        self.assertEqual(len(plan["probes"]), i1_w9.PROBE_PAIRS)
        self.assertEqual(len(plan["tasks"]), i1_w9.NEW_TASKS)
        self.assertEqual(plan["env"].rules,
                         target_world("val", 0, i1_w9.NEW_CHANGED).rules)
        self.assertEqual(len(i1_w9._stream_hash(plan)), 64)
        for variant in i1_w9.VARIANTS:
            resident = long_life._new_runner("val", 0, 0, variant)
            self.assertNotIsInstance(resident.agent.model, skill_i0.TrueRules)
            fresh = long_life._make_agent(variant, plan["env"], 0)
            self.assertNotIsInstance(fresh.model, skill_i0.TrueRules)
        self.assertIsInstance(skill_i0.I0Agent(skill_i0.TrueRules(plan["env"]), 0).model,
                              skill_i0.TrueRules)

    def test_test_split_refused_by_api_and_cli(self):
        for split in ("test", "train"):
            with self.assertRaises(ValueError):
                i1_w9.evaluate(split, worlds=1, seeds=(0,), budget=8)
        for split in ("val", "test"):
            with self.assertRaises(ValueError):
                i1_w9.calibrate(split, worlds=1, seed=0, budgets=(8,))
        with self.assertRaises(ValueError):
            i1_w9.evaluate("val", worlds=1, seeds=(0,), budget=7)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "refused.json"
            code = i1_w9.main([
                "--split", "test", "--worlds", "1", "--seeds", "0",
                "--variants", "overwrite", "--lengths", "8", "--budget", "8",
                "--steps", "0,8", "--out", str(out)])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())
            refused_cal = Path(tmp) / "refused-cal.json"
            code = i1_w9.main([
                "--split", "val", "--calibrate", "--worlds", "1", "--seeds", "0",
                "--budgets", "8", "--steps", "0,8", "--out", str(refused_cal)])
            self.assertEqual(code, 2)
            self.assertFalse(refused_cal.exists())

    def test_select_budget_rule(self):
        budgets = (8, 16, 24, 32)
        selected, calibrated = i1_w9._select_budget(
            {"8": 0.0, "16": 0.6, "24": 0.75, "32": 0.9}, budgets)
        self.assertEqual((selected, calibrated), (16, True))
        selected, calibrated = i1_w9._select_budget(
            {"8": 0.1, "16": 0.8, "24": 0.2, "32": 0.19}, budgets)
        self.assertEqual((selected, calibrated), (24, True))
        selected, calibrated = i1_w9._select_budget(
            {"8": 0.0, "16": 0.9, "24": 0.95, "32": 0.99}, budgets)
        self.assertEqual((selected, calibrated), (16, False))
        self.assertEqual(i1_w9._select_budget(
            {"8": None, "16": None, "24": None, "32": None}, budgets),
            (None, False))

    def test_conflict_cleanup_capacity_and_curve_mechanisms(self):
        plan = i1_w9._new_plan("val", 0)
        small = {**plan, "pairs": plan["pairs"][:8], "probes": plan["probes"][:4],
                 "tasks": plan["tasks"][:1]}
        env_a = target_world("val", 0, 0)
        old_pairs = practice("val", 0, 16)
        agent = long_life._make_agent("overwrite", env_a, 0)
        for item, op in old_pairs:
            skill_i0._observe(agent, item, op, env_a.apply(item, op))
        stats = i1_w9._pair_stats(agent.model, small["pairs"], small["env"])
        self.assertGreater(stats["wrong"], 0)
        wrapped = long_life._wrap_agent("overwrite", copy.deepcopy(agent.model), 0)
        cleaned, removed = _clean_stale(wrapped, small["env"])
        self.assertGreater(removed, 0)
        remaining_wrong = sum(
            int(table[item] != small["env"].apply(item, op))
            for op, table in cleaned.model._results.items()
            for item in table)
        self.assertEqual(remaining_wrong, 0)
        curve = i1_w9._learn_curve(
            copy.deepcopy(agent), "overwrite", 0, small, (0, 8), 8,
            old={"env": env_a, "held": small["tasks"], "rev": small["rev"]})
        self.assertEqual([entry["experiences"] for entry in curve["curve"]], [0, 8])
        self.assertGreater(curve["updates_during"], 0)
        self.assertGreater(curve["model_bytes_after"],
                           curve["model_bytes_before"])
        self.assertLessEqual(curve["curve"][1]["facts_stored"], 1.0)
        model = long_life._LatentModel(0, capacity=1)
        latent_agent = long_life._wrap_agent("latent", model, 0)
        snapshot = types.SimpleNamespace(agent=latent_agent)
        fresh = i1_w9._fresh_arm("latent", 0, small, (0, 8), 8)
        probe = i1_w9._probe(snapshot, "latent", 0, small, (0, 8), 8, fresh, None)
        self.assertEqual(probe["capacity"]["capacity_before"], 1)
        self.assertEqual(probe["capacity"]["capacity_after"], 9)
        self.assertTrue(probe["capacity"]["privileged"])
        self.assertTrue(probe["clean"]["privileged"])
        self.assertEqual(model.capacity, 1)

    def test_small_evaluate_outputs_and_report_render(self):
        saved = (i1_w9.NEW_TASKS, i1_w9.PROBE_PAIRS, i1_w9.NEW_LEARN)
        i1_w9.NEW_TASKS, i1_w9.PROBE_PAIRS, i1_w9.NEW_LEARN = 1, 4, 16
        try:
            report = i1_w9.evaluate(
                "val", worlds=1, seeds=(0,), variants=("overwrite",),
                lengths=(2,), budget=8, steps=(0, 8), jobs=1,
                commit=BASE_COMMIT, dirty="yes", image=IMAGE)
        finally:
            i1_w9.NEW_TASKS, i1_w9.PROBE_PAIRS, i1_w9.NEW_LEARN = saved
        self.assertEqual(report["split"], "val")
        row = report["rows"][0]
        self.assertFalse(row["privileged"])
        self.assertEqual((row["world"], row["seed"]), (0, 0))
        self.assertEqual(row["probe"]["new_stream_hash"], row["fresh"]["stream_hash"])
        self.assertEqual(row["probe"]["budget"], 8)
        self.assertTrue(report["ceiling"][0]["privileged"])
        self.assertEqual(report["ceiling"][0]["new_tasks"], 1.0)
        entry = report["summary"][0]
        for key in ("gap_at_budget", "speed_ratio", "retention_loss_life",
                    "evictions_probe", "evictions_life", "model_bytes",
                    "state_bytes", "cpu_us_mean", "flags",
                    "fresh_below_0_8_all"):
            self.assertIn(key, entry)
        rendered = i1_w9.render_report(report)
        manifest = i1_w9.render_manifest(report, "python -m lab.i1_w9", "sha")
        self.assertIn("budget=8", rendered)
        self.assertIn("overwrite 2 w0", manifest)


if __name__ == "__main__":
    unittest.main()
