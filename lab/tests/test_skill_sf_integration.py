"""Unit tests for the SF integration screen: mechanisms, costs and refusal."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from lab import skill_sf, skill_sf_integration as integration
from lab.skill import OPS, World, world
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import needs_task
from lab.skill_tasks import practice


def _fitted(index=0, pairs=24, max_level=1):
    env, task = world("val", index), needs_task("val", index)
    model = FeatureModelAgent(0)
    for item, op in practice("val", index, pairs):
        model.observe(item, op, env.apply(item, op))
    model.prepare()
    return env, task, model


class MechanismTest(unittest.TestCase):
    def test_resolve_source_chooses_requested_truth_only_on_disagreement(self):
        model, sf = bytearray([0, 0, 1]), bytearray([1, 0, 0])
        resolved_model, disagreements = integration.resolve_source(model, sf, "model")
        resolved_sf, disagreements_sf = integration.resolve_source(model, sf, "sf")
        self.assertEqual((disagreements, disagreements_sf), (2, 2))
        self.assertEqual(bytes(resolved_model), bytes([0, 0, 1]))
        self.assertEqual(bytes(resolved_sf), bytes([1, 0, 0]))
        with self.assertRaises(ValueError):
            integration.resolve_source(model, sf, "other")
        with self.assertRaises(ValueError):
            integration.resolve_source(model, bytearray([0]), "model")

    def test_arbitrate_exact_prefers_model_only_with_exact_observation(self):
        item0 = skill_sf._item(0)
        model = SimpleNamespace(_results={0: {item0: (1,) + (0,) * 7}})
        cache = SimpleNamespace(path=lambda item, need: [0])
        model_action, sf_action = bytearray(8), bytearray([1] * 8)
        out, disagreements, exact = integration.arbitrate_exact(
            model_action, sf_action, model, cache, max_level=1)
        self.assertEqual(disagreements, 8)
        self.assertEqual(exact, 4)
        self.assertEqual(bytes(out[:4]), bytes(4))
        self.assertEqual(bytes(out[4:]), bytes([1] * 4))
        with self.assertRaises(ValueError):
            integration.arbitrate_exact(model_action, bytearray(2), model, cache, 1)

    def test_belief_tracker_confidence_and_age_gate(self):
        beliefs = integration.BeliefTracker()
        self.assertEqual(beliefs.confidence(0), 0.0)
        self.assertEqual(beliefs.age(0), 0)
        beliefs.observe(0, None, ("x",))
        self.assertEqual(beliefs.confidence(0), 0.5)
        for _ in range(integration.AGE_MAX + 1):
            beliefs.observe(1, None, ("y",))
        self.assertGreater(beliefs.age(0), integration.AGE_MAX)
        self.assertFalse(beliefs.trusted(0))
        self.assertTrue(beliefs.trusted(1))
        beliefs.observe(1, ("old",), ("new",))
        self.assertEqual(beliefs.confidence(1), 0.0)
        self.assertFalse(beliefs.trusted(1))
        beliefs.observe(1, ("new",), ("new",))
        beliefs.observe(1, ("new",), ("new",))
        self.assertGreaterEqual(beliefs.confidence(1), integration.CONF_MIN)
        self.assertTrue(beliefs.trusted(1))
        with self.assertRaises(ValueError):
            beliefs.observe(OPS, None, None)

    def test_hybrid_policy_refreshes_actual_sf_and_counts_changed_states(self):
        nexts = [(1, 0), (0, 1), (0, 0), (1, 1)]
        old_values = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        new_values = [(0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 0, 0)]
        cache = SimpleNamespace(path=lambda item, need: [0])
        old = {"nexts": nexts, "cache": cache,
               "table": {base: list(old_values) for base in integration.BASES}}
        new = {"nexts": nexts, "cache": cache,
               "table": {base: list(new_values) for base in integration.BASES}}
        old_sf, _ = integration._sf_policy(old)
        new_sf, _ = integration._sf_policy(new)
        source_disagreements = sum(int(a != b) for a, b in zip(old_sf, new_sf))
        self.assertEqual(source_disagreements, 2)
        fresh = integration.BeliefTracker()
        kept, disagreements, refreshed = integration.hybrid_policy(
            old, new, fresh, max_level=1)
        self.assertEqual((disagreements, refreshed), (2, 0))
        self.assertEqual(bytes(kept), bytes(old_sf))
        trusted = integration.BeliefTracker()
        for op in range(OPS):
            trusted.observe(op, None, None)
        mixed, disagreements, refreshed = integration.hybrid_policy(
            old, new, trusted, max_level=1)
        self.assertEqual(bytes(mixed), bytes(new_sf))
        self.assertEqual((disagreements, refreshed), (2, 2))

    def test_bounded_path_respects_limit_and_finds_refill(self):
        item = (1,) + (0,) * 7

        def flip_zero_predict(node, op):
            if op != 0:
                return None
            return (1 - node[0],) + node[1:]

        path, spent = integration.bounded_path(flip_zero_predict, item, 0, 1)
        self.assertIsNone(path)
        self.assertEqual(spent, 1)
        path, spent = integration.bounded_path(flip_zero_predict, item, 0, 8)
        self.assertEqual(path, (0, 0))
        self.assertLessEqual(spent, 8)

    def test_budgeted_needs_never_exceeds_shared_budget(self):
        env, task, model = _fitted(pairs=32)
        weights = integration.WEIGHTS
        plan = integration.budgeted_needs(model.predict, env, task, weights, 0, ticks=6,
                                          max_level=1, budget=4, action_map=None)
        self.assertLessEqual(plan["nodes_max_per_tick"], 4)
        self.assertLessEqual(plan["nodes_per_tick"], 4)
        self.assertEqual(plan["plan_nodes"], plan["nodes_per_tick"] * 6)
        sf = integration.budgeted_needs(model.predict, env, task, weights, 0, ticks=6,
                                        max_level=1, budget=4,
                                        action_map=bytearray(256 * 4))
        self.assertLessEqual(sf["nodes_max_per_tick"], 4)
        self.assertGreaterEqual(sf["alive"], 0.0)
        greedy = integration.budgeted_needs(model.predict, env, task, weights, 0, ticks=6,
                                            max_level=1, budget=4, strategy="greedy")
        self.assertLessEqual(greedy["nodes_max_per_tick"], 4)
        self.assertEqual(greedy["plan_nodes"], greedy["nodes_per_tick"] * 6)


class EvaluateTest(unittest.TestCase):
    def test_evaluate_covers_all_ablations_costs_and_refusal(self):
        report = integration.evaluate("val", 1, seeds=(0,), practice_pairs=8, ticks=4,
                                      max_level=1)
        rows = report["results"]
        self.assertEqual(report["split"], "val")
        self.assertEqual(report["seeds"], [0])
        self.assertEqual(report["replays"], 0)
        self.assertEqual({row["arm"] for row in rows}, set(integration.ARMS))
        self.assertTrue(all(row["seed"] == 0 and row["world"] == 0 for row in rows))
        for row in rows:
            self.assertEqual(row["replays"], 0)
            self.assertEqual(row["privileged"], row["arm"] == "oracle")
            for key in ("score", "alive", "experiences", "updates", "shared_updates",
                        "memory_cells", "solve_cpu_us", "act_cpu_us", "peak_rss_kib"):
                self.assertGreaterEqual(row[key], 0.0, (row["arm"], key))
            if row["arm"].startswith("d_"):
                self.assertLessEqual(row["nodes_max_per_tick"], integration.BUDGET)
        by_arm = {row["arm"]: row for row in rows}
        self.assertIsNotNone(by_arm["b_context"]["retention"])
        self.assertIsNotNone(by_arm["b_overwrite"]["retention"])
        self.assertIsNone(by_arm["b_no_adapt"]["retention"])
        self.assertGreaterEqual(by_arm["c_belief"]["refreshed_states"], 0)
        self.assertGreaterEqual(by_arm["c_belief"]["disagreements"], 0)
        self.assertIn("a_sf_truth_minus_a_model_truth_score", report["calibration"])
        self.assertIn("a_exact_model_minus_a_model_truth_score", report["calibration"])
        self.assertIn("d_sf_budget_minus_d_greedy_budget_score", report["calibration"])
        nodes = report["calibration"]["d_sf_budget_minus_d_plan_budget_nodes_per_tick"]
        self.assertIsNone(nodes["inconclusive"])
        for name, entry in report["calibration"].items():
            if name.endswith("_score") or name.endswith("_retention"):
                self.assertIsInstance(entry["inconclusive"], bool)
        for entry in report["summary"]:
            self.assertIn("0", entry["per_seed"])
            self.assertIsNotNone(entry["score"])
        with self.assertRaises(ValueError):
            integration.evaluate("test", 1, seeds=(0,), practice_pairs=8, ticks=4)
        with self.assertRaises(ValueError):
            integration.evaluate("val", 1, seeds=(0,), arms=("nope",))

    def test_cli_writes_report_and_refuses_test(self):
        with tempfile.TemporaryDirectory() as directory:
            output, refused = Path(directory) / "run.json", Path(directory) / "no.json"
            self.assertEqual(integration.main(
                ["--worlds", "1", "--seeds", "0", "--practice", "8", "--ticks", "4",
                 "--max-level", "1", "--arms", "a_model_truth,a_sf_truth",
                 "--out", str(output)]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["arms"], ["a_model_truth", "a_sf_truth"])
            self.assertEqual(len(report["results"]), 2)
            self.assertEqual(integration.main(["--split", "test", "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())


if __name__ == "__main__":
    unittest.main()
