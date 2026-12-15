"""I0-R screen: confounds, cross, paired copies, cleanup and refusals on real val data."""
import tempfile
import unittest
from pathlib import Path
from lab import skill_i0, skill_i0r
from lab.skill import items, world, detour_world
from lab.skill_agents import ModelAgent
from lab.skill_context import ContextAgent
from lab.skill_tasks import practice

class I0RTest(unittest.TestCase):
    def test_confound_intersections(self):
        c = skill_i0r.confounds("val", 0)
        self.assertEqual(c["stream_pairs_intersection"], [32, 32])
        self.assertFalse(c["streams_same_order"])
        self.assertEqual((c["later_pairs_intersection"], c["later_inputs_intersection"]), (32, 32))
        self.assertEqual((c["disjoint_pairs_intersection"], c["disjoint_inputs_intersection"]), (0, 0))
        self.assertEqual(c["sizes"], [32, 96, 96])
    def test_evaluate_life_control_curves_and_cleanup(self):
        report = skill_i0r.evaluate("val", 1, seeds=(0,), variants=skill_i0r.VARIANTS)
        self.assertEqual([r["variant"] for r in report["rows"]], list(skill_i0r.VARIANTS))
        i0 = skill_i0.evaluate("val", 1, seeds=(0,), variants=("i0_context",))
        context = report["rows"][0]
        self.assertEqual(context["life"]["checkpoints"], i0["rows"][0]["checkpoints"])
        self.assertEqual(context["life"]["phases"], i0["rows"][0]["phases"])
        self.assertEqual(context["life"]["needs"], i0["rows"][0]["needs"])
        self.assertEqual(set(report["cells"]),
                         {"same_overlap", "same_disjoint", "detour_overlap", "detour_disjoint"})
        self.assertEqual((report["life_changed"], report["cross_tasks"], report["cross_dynamics"]),
                         (skill_i0.CHANGED, skill_i0r.CROSS_TASKS, "detour"))
        self.assertIn("recovery_intervention", report["privileged"])
        for row in report["rows"]:
            self.assertEqual((row["world"], row["seed"]), (0, 0))
            life_b, control_b = row["life"]["B"], row["control"]["B"]
            for key in ("still_true_pred_before", "still_true_pred_after"):
                self.assertTrue(0.0 <= life_b[key] <= 1.0)
                self.assertTrue(0.0 <= control_b[key] <= 1.0)
            for key in ("access_no_hint", "recovery_one_event"):
                self.assertIn(life_b[key], (0.0, 0.25, 0.5, 0.75, 1.0))
                self.assertIn(control_b[key], (0.0, 0.25, 0.5, 0.75, 1.0))
            self.assertTrue(life_b["discriminating_event"])
            self.assertTrue(life_b["recovery_privileged"])
            self.assertFalse(control_b["discriminating_event"])
            self.assertEqual(row["control"]["B"]["memory_after"]["contexts"], 1)
            if row["variant"] == "i0_context":
                self.assertIsNotNone(life_b["old_context_privileged"])
            else:
                self.assertIsNone(life_b["old_context_privileged"])
            for cell in report["cells"]:
                for side in ("fresh", "after"):
                    self.assertEqual(set(row["curves"][cell][side]), {
                        "0", "8", "32", "48", "64", "80", "96"})
                    for value in row["curves"][cell][side].values():
                        self.assertIn(value, (0.0, 0.25, 0.5, 0.75, 1.0))
            for cell in ("detour_overlap", "detour_disjoint"):
                cleaned = row["curves"][cell]
                self.assertIn("cleaned", cleaned)
                self.assertTrue(cleaned["cleanup_privileged"])
                self.assertGreaterEqual(cleaned["removed_stale"], 0)
        strict = report["summary"][0]["curves"]["detour_overlap"]["cleaned"]
        self.assertLessEqual(strict["cleaned_ge_fresh"], 1)
        self.assertTrue(strict["privileged"])
    def test_clean_stale_removes_stale_entries_in_all_contexts(self):
        env_a, env_b = world("val", 0), detour_world("val", 0, 4)
        later = practice("val", 0, skill_i0r.NEW_LEARN)
        item = next(i for i in items() if i not in {i for i, _ in later})
        agent = skill_i0.I0Agent(ModelAgent(0), seed=0)
        for pair_item, op in practice("val", 0, skill_i0r.LEARN):
            agent.observe(pair_item, op, env_a.apply(pair_item, op))
        agent.observe(item, 0, env_a.apply(item, 0))
        cleaned, removed = skill_i0r._clean_stale(agent, env_b)
        self.assertGreaterEqual(removed, 1)
        diff = next((i, o) for i, o in practice("val", 0, skill_i0r.LEARN)
                    if env_a.apply(i, o) != env_b.apply(i, o))
        ctx = skill_i0.I0Agent(ContextAgent(0), seed=0)
        ctx.observe(diff[0], diff[1], env_a.apply(*diff))
        ctx.observe(diff[0], diff[1], env_b.apply(*diff))
        self.assertEqual(len(ctx.model.models), 2)
        cleaned_ctx, removed_ctx = skill_i0r._clean_stale(ctx, env_b)
        self.assertGreaterEqual(removed_ctx, 1)
        for model in [cleaned.model, *cleaned_ctx.model.models]:
            for op, table in model._results.items():
                for pair_item, result in table.items():
                    self.assertEqual(result, env_b.apply(pair_item, op))
    def test_refusals_write_no_output(self):
        for split in ("test", "train"):
            with self.assertRaises(ValueError):
                skill_i0r.evaluate(split, 1, seeds=(0,))
        with self.assertRaises(ValueError):
            skill_i0r.evaluate("val", 1, seeds=(0,), variants=("unknown",))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "refused.json"
            code = skill_i0r.main(["--split", "test", "--worlds", "1", "--seeds", "0",
                                   "--out", str(out)])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())
if __name__ == "__main__":
    unittest.main()
