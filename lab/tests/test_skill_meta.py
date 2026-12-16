"""M1.5 meta-strategy pilot: qualitatively new families, mechanism, controls and refusals."""
from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
from lab import skill_meta
from lab.env import derive_seed

class ProblemTest(unittest.TestCase):
    def test_families_have_distinct_structure_and_are_deterministic(self):
        fixed = skill_meta.make_problem("val", "fixed", 0, 0, ticks=12)
        self.assertEqual({fixed.observation(t) for t in range(12)}, {(0, 0)})
        self.assertEqual(len({fixed.correct_action(t) for t in range(12)}), 1)
        switch = skill_meta.make_problem("val", "switch", 0, 0, ticks=12)
        self.assertEqual({switch.observation(t) for t in range(12)}, {(0, 0)})
        self.assertIsNotNone(switch.switch_tick)
        before = switch.correct_action(0)
        after = switch.correct_action(11)
        self.assertNotEqual(before, after)
        noisy = skill_meta.make_problem("val", "noisy", 0, 0, ticks=12)
        good = noisy.correct_action(0)
        rewards = [noisy.reward(t, good) for t in range(12)]
        self.assertTrue(all(r in (0, 1) for r in rewards))
        self.assertLess(sum(rewards), 12)
        context = skill_meta.make_problem("val", "context", 0, 0, ticks=24)
        self.assertEqual({context.observation(t) for t in range(24)}, {(0, 0), (1, 0)})
        self.assertEqual(len({context.correct_action(t)
                              for t in range(24) if context.observation(t) == (0, 0)}), 1)
        self.assertNotEqual(context.correct_action(0), context.correct_action(
            next(t for t in range(24) if context.observation(t) != context.observation(0))))
        change = skill_meta.make_problem("val", "context_change", 0, 0, ticks=24)
        self.assertIsNotNone(change.changed_context)
        target = change.context_targets[change.changed_context]
        self.assertNotEqual(change.changed_action, target)
        self.assertEqual(skill_meta.make_problem("val", "context", 0, 0, ticks=24), context)
        for call in (lambda: skill_meta.make_problem("nope", "fixed", 0, 0),
                     lambda: skill_meta.make_problem("val", "nope", 0, 0),
                     lambda: skill_meta.make_problem("val", "fixed", -1, 0)):
            with self.assertRaises(ValueError):
                call()

    def test_strategy_mechanisms_learn_and_adapt(self):
        problem = skill_meta.make_problem("val", "context", 1, 0, ticks=24)
        seed = derive_seed("test-strategy", 1)
        greedy = skill_meta.make_strategy("count_greedy", 4, seed)
        value, first, spent = skill_meta._run_episode(problem, greedy, 24, measure=True)
        self.assertGreater(value, 0.5)
        self.assertGreater(greedy.updates, 0)
        self.assertGreater(spent, 0)
        self.assertIsNotNone(first)
        cyclic = skill_meta.make_strategy("cyclic", 4, seed)
        cyclic_value, _, _ = skill_meta._run_episode(problem, cyclic, 24)
        self.assertLess(cyclic_value, value)
        changed = skill_meta.make_problem("val", "context_change", 2, 0, ticks=24)
        recent = skill_meta.make_strategy("recent_greedy", 4, seed)
        recent_value, _, _ = skill_meta._run_episode(changed, recent, 24)
        self.assertGreater(recent_value, 0.4)
        self.assertGreater(recent.updates, 0)
        temporary = skill_meta.make_strategy("random", 4, seed)
        self.assertIn(temporary.act((0, 0)), range(4))
        winstay = skill_meta.make_strategy("win_stay", 4, seed)
        action = winstay.act((0, 0))
        winstay.observe((0, 0), action, 0)
        self.assertNotEqual(winstay.act((0, 0)), action)

class LearningTest(unittest.TestCase):
    def test_prior_and_knowledge_use_train_only_and_store_payload(self):
        for call in (lambda: skill_meta.learn_prior("val", 0, episodes=2),
                     lambda: skill_meta.learn_prior("test", 0, episodes=2),
                     lambda: skill_meta.learn_knowledge("val", 0, episodes=2),
                     lambda: skill_meta.learn_knowledge("test", 0, episodes=2),
                     lambda: skill_meta.learn_prior("train", 0, train_families=("nope",))):
            with self.assertRaises(ValueError):
                call()
        prior = skill_meta.learn_prior("train", 0, episodes=2, ticks=6)
        self.assertEqual(sum(prior.counts), 2 * len(skill_meta.TRAIN_FAMILIES))
        self.assertEqual(prior.experiences, sum(prior.counts) * 6)
        self.assertEqual(prior.updates, sum(prior.counts))
        self.assertEqual(prior.bytes, 2 * len(skill_meta.STRATEGIES) * 8)
        self.assertEqual(prior.split, "train")
        self.assertTrue(all(count >= 0 for count in prior.counts))
        facts = skill_meta.learn_knowledge("train", 0, episodes=2, ticks=6)
        self.assertEqual(facts["split"], "train")
        self.assertGreater(facts["facts"], 0)
        self.assertGreater(facts["bytes"], 0)
        self.assertGreater(facts["updates"], 0)
        self.assertIn((0, 0), facts["store"])

class EvaluateTest(unittest.TestCase):
    def test_small_evaluate_arms_separation_and_criteria(self):
        report = skill_meta.evaluate("val", 2, seeds=(0,), train_episodes=4,
                                     val_episodes=4, ticks=8)
        self.assertEqual(report["split"], "val")
        self.assertEqual(report["manifest"]["python"], __import__("platform").python_version())
        self.assertEqual(len(report["results"]), 2 * 2 * len(skill_meta.ARMS))
        self.assertEqual({row["arm"] for row in report["results"]}, set(skill_meta.ARMS))
        self.assertEqual({row["family"] for row in report["results"]},
                         set(skill_meta.VAL_FAMILIES))
        self.assertEqual(len(report["training"]), 1)
        training = report["training"][0]
        self.assertEqual(training["replays"], 0)
        self.assertGreater(training["knowledge_facts"], 0)
        self.assertEqual(sum(training["strategy_counts"].values()), 12)
        for row in report["results"]:
            self.assertEqual(row["experiences"], 4 * 8)
            self.assertEqual(row["replays"], 0)
            self.assertIn("first_success_experiences", row)
            self.assertIn("return_last4", row)
            if row["arm"] == "oracle":
                self.assertTrue(row["ceiling"])
                self.assertEqual(row["return_all"], 1.0)
                self.assertEqual(row["first_success_experiences"], 1)
                self.assertEqual(row["episodes_to_threshold"], 1)
                self.assertEqual(row["meta_updates"], 0)
            if row["arm"] == "fresh":
                self.assertEqual([row[k] for k in (
                    "pre_life_experiences", "pre_life_updates", "pre_life_cpu_us",
                    "pre_life_bytes", "prior_bytes", "state_bytes")], [0, 0, 0, 0, 0, 0])
                self.assertFalse(row["prior_reset"])
            if row["arm"] == "experienced":
                self.assertGreater(row["prior_bytes"], 0)
                self.assertGreater(row["meta_updates"], 0)
                self.assertEqual(row["pre_life_experiences"], training["experiences"])
                self.assertEqual(row["pre_life_updates"], training["updates"])
                self.assertGreater(row["pre_life_cpu_us"], 0)
                self.assertEqual(row["pre_life_bytes"], row["prior_bytes"])
                self.assertEqual(row["state_bytes"], row["prior_bytes"])
                self.assertFalse(row["prior_reset"])
            if row["arm"] == "reset":
                self.assertEqual(row["prior_bytes"], 0)
                self.assertEqual(row["state_bytes"], 0)
                self.assertGreater(row["meta_updates"], 0)
                self.assertTrue(row["prior_reset"])
                self.assertEqual(row["pre_life_experiences"], training["experiences"])
                self.assertEqual(row["pre_life_updates"], training["updates"])
                self.assertGreater(row["pre_life_cpu_us"], 0)
                self.assertGreater(row["pre_life_bytes"], 0)
            if row["arm"] in ("fresh", "experienced", "reset"):
                self.assertEqual(sum(row["strategy_plays"].values()), 4)
                self.assertEqual(row["meta_updates"], 4)
            if row["arm"] in ("memory", "knowledge"):
                self.assertEqual(row["meta_updates"], 0)
                self.assertGreater(row["value_updates"], 0)
            if row["arm"] == "knowledge":
                self.assertGreater(row["knowledge_hits"], 0)
                self.assertGreater(row["knowledge_facts"], 0)
                self.assertGreater(row["knowledge_bytes"], 0)
                self.assertEqual(row["pre_life_experiences"],
                                 training["knowledge_experiences"])
                self.assertEqual(row["pre_life_updates"], training["knowledge_updates"])
                self.assertGreater(row["pre_life_cpu_us"], 0)
                self.assertEqual(row["pre_life_bytes"], row["knowledge_bytes"])
        fresh = {(r["family"], r["world"], r["seed"]): r for r in report["results"]
                 if r["arm"] == "fresh"}
        for row in report["results"]:
            if row["arm"] == "reset":
                reference = fresh[(row["family"], row["world"], row["seed"])]
                self.assertEqual([row[k] for k in (
                    "first_success_experiences", "episodes_to_threshold",
                    "experiences_to_threshold", "return_all", "strategy_plays")],
                    [reference[k] for k in (
                        "first_success_experiences", "episodes_to_threshold",
                        "experiences_to_threshold", "return_all", "strategy_plays")])
        for family in skill_meta.VAL_FAMILIES:
            self.assertEqual(report["effects"][family]["strategy_transfer"]["criterion"],
                             {"min_relative_reduction": 0.25, "min_share_worlds": 0.75,
                              "return_diff_material": 0.2})
            self.assertIn("material", report["effects"][family]["knowledge_transfer"])
        pairs = {(p["family"], p["current"], p["reference"]) for p in report["paired"]}
        for family in skill_meta.VAL_FAMILIES:
            self.assertIn((family, "experienced", "fresh"), pairs)
            self.assertIn((family, "experienced", "reset"), pairs)
            self.assertIn((family, "knowledge", "memory"), pairs)
        for entry in report["paired"]:
            self.assertEqual(entry["experience_relative_reduction"]["n"], 2)
            self.assertEqual(entry["return_all_difference"]["n"], 2)
        for call in (lambda: skill_meta.evaluate("test", 1, seeds=(0,)),
                     lambda: skill_meta.evaluate("val", 0, seeds=(0,)),
                     lambda: skill_meta.evaluate("val", 1, seeds=(0,), val_episodes=0)):
            with self.assertRaises(ValueError):
                call()

    def test_unreached_threshold_and_first_success_sentinels(self):
        episodes, ticks = 3, 2
        unreached = no_success = None
        for world in range(80):
            row = skill_meta._arm_run("val", "random", world, "context_change", world,
                                      None, None, episodes, ticks, 4)
            if not row["threshold_reached"] and unreached is None:
                unreached = row
                self.assertEqual(row["episodes_to_threshold"], episodes + 1)
                self.assertEqual(row["experiences_to_threshold"],
                                 (episodes + 1) * ticks + 1)
                self.assertEqual(row["experiences"], episodes * ticks)
            if (row["first_success_experiences"] == episodes * ticks + 1
                    and no_success is None):
                no_success = row
            if unreached is not None and no_success is not None:
                break
        self.assertIsNotNone(unreached)
        self.assertIsNotNone(no_success)

    def test_cli_refuses_test_and_writes_json(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "meta.json"
            refused = Path(directory) / "no.json"
            code = skill_meta.main([
                "--split", "val", "--worlds", "1", "--seeds", "0",
                "--train-episodes", "2", "--val-episodes", "2", "--ticks", "6",
                "--commit", "local", "--dirty", "yes", "--image", "python:3.13.18-slim",
                "--out", str(out)])
            self.assertEqual(code, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["ticks"], 6)
            self.assertEqual(report["manifest"]["commit"], "local")
            self.assertEqual(skill_meta.main(["--split", "test", "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())
            self.assertEqual(skill_meta.main(["--split", "val", "--seeds", ",", "--out",
                                              str(refused)]), 2)
            self.assertFalse(refused.exists())

class MethodTest(unittest.TestCase):
    def test_param_strategy_updates_weights_and_recent_evidence(self):
        strategy = skill_meta.ParamStrategy(2, 0)
        initial = list(strategy.weights)
        action = strategy.act((7, 0))
        self.assertIn(action, range(2))
        strategy.observe((7, 0), action, 1)
        row = strategy.stats[(7, 0)][action]
        self.assertEqual(row[1], 1)
        self.assertEqual(row[2], 1.0)
        self.assertEqual(strategy.updates, 1)
        self.assertNotEqual(strategy.weights, initial)

    def test_learn_method_train_only_and_returns_weights(self):
        for call in (lambda: skill_meta.learn_method("val", 0, episodes=1),
                     lambda: skill_meta.learn_method("test", 0, episodes=1),
                     lambda: skill_meta.learn_method("train", 0, train_families=("nope",))):
            with self.assertRaises(ValueError):
                call()
        prior = skill_meta.learn_method("train", 0, episodes=2, ticks=6)
        self.assertEqual(prior.split, "train")
        self.assertEqual(prior.episodes, 2 * len(skill_meta.TRAIN_FAMILIES))
        self.assertEqual(prior.experiences, prior.episodes * 6)
        self.assertEqual(prior.updates, prior.experiences)
        self.assertEqual(prior.bytes, 4 * 8)
        self.assertEqual(len(prior.weights), 4)
        self.assertNotEqual(prior.weights, skill_meta.METHOD_INIT_WEIGHTS)

    def test_evaluate_method_arms_separation_and_refusals(self):
        report = skill_meta.evaluate_method("val", 2, seeds=(0,), train_episodes=2,
                                            val_episodes=2, ticks=6)
        self.assertEqual(report["protocol"], "method")
        self.assertEqual(report["split"], "val")
        self.assertEqual(len(report["results"]), 2 * 2 * len(skill_meta.METHOD_ARMS))
        self.assertEqual({row["arm"] for row in report["results"]},
                         set(skill_meta.METHOD_ARMS))
        training = report["training"][0]
        self.assertEqual(len(training["weights"]), 4)
        self.assertEqual(training["replays"], 0)
        fresh = {(r["family"], r["world"]): r for r in report["results"]
                 if r["arm"] == "fresh"}
        for row in report["results"]:
            self.assertEqual(row["experiences"], 12)
            self.assertNotIn("strategy_plays", row)
            if row["arm"] == "oracle":
                self.assertTrue(row["ceiling"])
                self.assertEqual(row["return_all"], 1.0)
                self.assertEqual(row["value_updates"], 0)
                self.assertEqual(row["method_updates"], 0)
            elif row["arm"] == "fresh":
                self.assertEqual([row[k] for k in (
                    "pre_life_experiences", "pre_life_updates", "pre_life_cpu_us",
                    "pre_life_bytes", "prior_bytes", "state_bytes")], [0, 0, 0, 0, 0, 0])
            elif row["arm"] == "method":
                self.assertEqual(row["pre_life_experiences"], training["experiences"])
                self.assertEqual(row["pre_life_updates"], training["updates"])
                self.assertEqual(row["pre_life_bytes"], row["prior_bytes"])
                self.assertGreater(row["prior_bytes"], 0)
                self.assertEqual(row["state_bytes"], row["prior_bytes"])
                self.assertEqual(row["method_updates"], row["experiences"])
                self.assertEqual(row["value_updates"], row["method_updates"])
            elif row["arm"] == "reset":
                self.assertTrue(row["prior_reset"])
                self.assertEqual(row["prior_bytes"], 0)
                self.assertEqual(row["state_bytes"], 0)
                self.assertGreater(row["pre_life_bytes"], 0)
                reference = fresh[(row["family"], row["world"])]
                self.assertEqual([row[k] for k in (
                    "first_success_experiences", "episodes_to_threshold",
                    "experiences_to_threshold", "return_all", "return_last4")],
                    [reference[k] for k in (
                        "first_success_experiences", "episodes_to_threshold",
                        "experiences_to_threshold", "return_all", "return_last4")])
            elif row["arm"] == "knowledge":
                self.assertEqual(row["prior_bytes"], 0)
                self.assertGreater(row["knowledge_bytes"], 0)
                self.assertEqual(row["pre_life_experiences"],
                                 training["knowledge_experiences"])
                self.assertEqual(row["pre_life_updates"], training["knowledge_updates"])
                self.assertGreater(row["knowledge_hits"], 0)
            elif row["arm"] in ("memory", "recent"):
                self.assertEqual(row["method_updates"], 0)
                self.assertGreater(row["value_updates"], 0)
            elif row["arm"] == "random":
                self.assertEqual(row["value_updates"], 0)
        set_pairs = {(p["family"], p["current"], p["reference"]) for p in report["paired"]}
        for family in skill_meta.VAL_FAMILIES:
            for pair in (("method", "fresh"), ("method", "memory"), ("method", "recent"),
                         ("knowledge", "fresh"), ("knowledge", "memory")):
                self.assertIn((family,) + pair, set_pairs)
            for key in ("method_vs_fresh", "method_vs_memory", "method_vs_recent",
                        "knowledge_vs_fresh", "knowledge_vs_memory"):
                self.assertIn("material", report["effects"][family][key])
        with self.assertRaises(ValueError):
            skill_meta.evaluate_method("test", 1, seeds=(0,))
        with self.assertRaises(ValueError):
            skill_meta.evaluate_method("val", 0, seeds=(0,))

    def test_cli_method_refuses_test_and_writes_json(self):
        with tempfile.TemporaryDirectory() as directory:
            out, refused = Path(directory) / "method.json", Path(directory) / "no.json"
            code = skill_meta.main([
                "--protocol", "method", "--split", "val", "--worlds", "1", "--seeds", "0",
                "--train-episodes", "2", "--val-episodes", "2", "--ticks", "6",
                "--commit", "local", "--dirty", "yes", "--image", "python:3.13.18-slim",
                "--out", str(out)])
            self.assertEqual(code, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["protocol"], "method")
            self.assertEqual(skill_meta.main([
                "--protocol", "method", "--split", "test", "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())



if __name__ == "__main__":
    unittest.main()
