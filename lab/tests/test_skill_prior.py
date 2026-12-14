"""U3 meta-learning mechanics screen: hidden regularity, generic prior, controls and tasks."""
from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
from lab import skill_prior
from lab.skill import BITS, OPS, items

class WorldTest(unittest.TestCase):
    def test_families_and_held_out_keep(self):
        for split, keep in (("train", skill_prior.KEEP_TRAIN),
                            ("val", skill_prior.KEEP_LIFE)):
            for index in range(3):
                for family in ("regular", "shifted"):
                    rules = skill_prior.family_world(split, index, family).rules
                    self.assertEqual(sorted(rule.target for rule in rules), list(range(BITS)))
                    self.assertTrue(all(rule.condition != rule.target for rule in rules))
                    delta = 1 if family == "regular" else -1
                    matching = sum((rule.condition - rule.target) % BITS == delta % BITS
                                   for rule in rules)
                    self.assertEqual(matching, keep)
                self.assertEqual(len(skill_prior.family_world(split, index, "uniform").rules), OPS)
        self.assertNotEqual(skill_prior.KEEP_TRAIN, skill_prior.KEEP_LIFE)
        for call in (lambda: skill_prior.family_world("val", -1, "regular"),
                     lambda: skill_prior.family_world("val", 0, "nope"),
                     lambda: skill_prior.family_world("val", 0, "regular", keep=0)):
            with self.assertRaises(ValueError):
                call()
    def test_generic_pair_prior_updates_and_history_control(self):
        regular = skill_prior.learn_prior("train", 8, "regular")
        uniform = skill_prior.learn_prior("train", 8, "uniform")
        self.assertEqual(regular.__dataclass_fields__.keys(), {"pairs", "values", "worlds"})
        self.assertEqual(len(regular.pairs), BITS * BITS)
        self.assertEqual(sum(regular.pairs), 8 * OPS)
        self.assertLess(skill_prior.prior_bytes(regular), 600)
        self.assertGreater(max(regular.pairs), max(uniform.pairs))
        self.assertEqual(sum(regular.pairs[((t + 1) % BITS) * BITS + t]
                             for t in range(BITS)), 8 * skill_prior.KEEP_TRAIN)
        for call in (lambda: skill_prior.learn_prior("val", 2, "regular"),
                     lambda: skill_prior.learn_prior("test", 2, "regular"),
                     lambda: skill_prior.learn_prior("train", 0, "regular")):
            with self.assertRaises(ValueError):
                call()
        env = skill_prior.family_world("val", 0, "regular")
        agent = skill_prior.PriorAgent(regular, 0)
        self.assertEqual(agent.updates, 0)
        seen = skill_prior.practice("val", 0, 32)
        for item, op in seen:
            agent.observe(item, op, env.apply(item, op))
        self.assertTrue(0 < agent.updates <= len(seen) and agent.removed > 0)
        self.assertLess(agent.candidates_end, len(skill_prior.ALL_RULES) * OPS)
        self.assertIsNotNone(agent.predict(items()[0], 0))
        self.assertGreater(skill_prior.CountingHistoryAgent(0).candidates_end, 0)
        self.assertTrue({"history", "random"} <= set(skill_prior.AGENTS))

class EvaluateTest(unittest.TestCase):
    def test_small_evaluate_contracts_and_refusals(self):
        report = skill_prior.evaluate("val", 1, seeds=(0,), checkpoints=(0, 8),
                                      max_experiences=8, train_worlds=8)
        self.assertEqual(report["threshold"], 0.9)
        self.assertEqual(report["life_keep"], skill_prior.KEEP_LIFE)
        self.assertEqual({row["agent"] for row in report["results"]}, set(skill_prior.AGENTS))
        self.assertTrue({"experience_effect", "break_even", "paired"} <= set(report))
        oracle = [row for row in report["results"] if row["agent"] == "oracle"]
        self.assertTrue(oracle and all(row["ceiling"] and row["accuracy_end"] == 1.0
                                       and row["experiences_to_threshold"] == 0
                                       for row in oracle))
        self.assertTrue(all("replays" not in row for row in report["results"]))
        for call in (lambda: skill_prior.evaluate("test", 1, seeds=(0,)),
                     lambda: skill_prior.evaluate("val", 1, seeds=(0,), families=("nope",))):
            with self.assertRaises(ValueError):
                call()
        multi = skill_prior.evaluate("val", 2, seeds=(0, 1), families=("regular",),
                                     checkpoints=(0, 8), max_experiences=8, train_worlds=8)
        self.assertEqual(len(multi["results"]), 2 * 2 * len(skill_prior.AGENTS))
        for entry in multi["paired"]:
            self.assertEqual(entry["experience_relative_reduction"]["n"], 2)
            self.assertEqual(entry["task_rate_difference"]["n"], 2)
    def test_manifest_run_controls_spread_tasks_and_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            out, refused = Path(directory) / "u3.json", Path(directory) / "no.json"
            code = skill_prior.main([
                "--split", "val", "--worlds", "16", "--seeds", "0",
                "--families", "regular,uniform,shifted", "--train-worlds", "64",
                "--max-experiences", "256", "--commit", "local", "--dirty", "yes",
                "--image", "python:3.13.18-slim", "--out", str(out)])
            self.assertEqual(code, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(skill_prior.main(["--split", "test", "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())
        self.assertEqual(len(report["results"]), 16 * 3 * len(skill_prior.AGENTS))
        self.assertEqual({row["world"] for row in report["results"]}, set(range(16)))
        self.assertEqual((report["train_keep"], report["life_keep"]), (6, 4))
        summary = {(row["family"], row["agent"]): row for row in report["summary"]}
        regular_prior = summary["regular", "prior"]
        self.assertEqual(summary["regular", "no_prior"]["experiences_to_threshold_median"], 37.0)
        self.assertEqual((regular_prior["experiences_to_threshold_median"],
                          regular_prior["updates_to_threshold_median"],
                          regular_prior["removed_median"],
                          regular_prior["candidates_end_median"]), (34.0, 28.5, 888.0, 8.0))
        self.assertLess(regular_prior["updates_to_threshold_median"],
                        regular_prior["experiences_to_threshold_median"])
        self.assertTrue(all(not report["experience_effect"][f]["material"]
                            for f in skill_prior.FAMILIES))
        self.assertLess(report["experience_effect"]["uniform"]["share_worlds_shorter"], 0.5)
        self.assertEqual([summary[f, a]["experiences_to_threshold_median"]
                          for f, a in (("shifted", "prior"), ("shifted", "no_prior"),
                                       ("shifted", "wrong_prior"), ("regular", "wrong_prior"))],
                         [35.5, 42.0, 42.5, 38.0])
        self.assertLess(summary["regular", "wrong_prior"]["curve_median"]["16"],
                        summary["regular", "no_prior"]["curve_median"]["16"])
        for family in skill_prior.FAMILIES:
            oracle, random = summary[family, "oracle"], summary[family, "random"]
            self.assertTrue(oracle["ceiling"])
            self.assertEqual((oracle["task_rate_median"], oracle["task_normalized_median"]),
                             (1.0, 1.0))
            self.assertEqual((random["task_rate_median"], random["task_normalized_median"]),
                             (0.0, 0.0))
            for name in ("prior", "no_prior", "wrong_prior", "history"):
                self.assertEqual([summary[family, name][key] for key in
                                  ("task_rate_2_median", "task_rate_4_median",
                                   "task_rate_8_median")], [1.0, 1.0, 1.0])
            self.assertGreater(summary[family, "prior"]["test_observations_median"], 0)
            self.assertIn("task_rate_8", report["results"][0])
            for agent in ("prior", "wrong_prior"):
                paired = next(e for e in report["paired"]
                              if e["family"] == family and e["agent"] == agent)
                spread = paired["experience_relative_reduction"]
                self.assertTrue(spread["n"] == 16 and spread["min"] <= spread["median"]
                                <= spread["max"])
                self.assertEqual(paired["task_rate_difference"]["n"], 16)
            break_even = report["break_even"][family]
            self.assertLess(break_even["pre_life_fraction_of_innate_budget"], 1e-5)
            self.assertGreater(break_even["pre_life_cpu_us"], 0)
            self.assertTrue({"break_even_lives", "saved_cpu_to_threshold_us_median"}
                            <= set(break_even))
        prior_rows = {row["family"]: row for row in report["prior"]}
        self.assertEqual(set(prior_rows), set(skill_prior.FAMILIES))
        self.assertTrue(all(row["bytes"] == 528 for row in prior_rows.values()))
        self.assertEqual(prior_rows["regular"]["train_rules"], 512)

if __name__ == "__main__":
    unittest.main()
