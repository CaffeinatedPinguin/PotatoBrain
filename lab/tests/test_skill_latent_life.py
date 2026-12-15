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
