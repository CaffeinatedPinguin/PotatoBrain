"""Unit tests for SF transfer: goal family, policy/SF mechanism, controls and refusal."""
import json
import tempfile
import unittest
from pathlib import Path

from lab import skill_sf, skill_sf_transfer as transfer


class GoalFamilyTest(unittest.TestCase):
    def test_convex_hull_and_disjoint_held_out_goals(self):
        self.assertTrue(transfer.in_convex_hull(
            (1 / 3, 1 / 3, 1 / 3), [(1, 0, 0), (0, 1, 0), (0, 0, 1)]))
        self.assertFalse(transfer.in_convex_hull(
            (1, 1, 1), [(1, 0, 0), (0, 1, 0)]))
        goals = transfer.goal_family()
        train = {weights for _, weights, kind, _ in goals if kind == "train"}
        held = [(weights, kind, inside) for _, weights, kind, inside in goals
                if kind.startswith("held_out")]
        self.assertFalse(train & {weights for weights, _, _ in held})
        self.assertTrue(any(kind == "held_out_outside" for _, kind, _ in held))
        self.assertTrue(any(kind == "held_out_inside" for _, kind, _ in held))
        for weights, kind, inside in held:
            self.assertEqual(inside, transfer.in_convex_hull(weights, list(train)))
            self.assertEqual(inside, kind == "held_out_inside")

    def test_training_policy_depends_on_weights_and_feeds_sf(self):
        nexts = [(1, 2), (1, 1), (2, 2)]
        features = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        need0, _ = transfer.training_policy(nexts, features, (0.0, 1.0, 0.0), max_iter=200)
        need1, _ = transfer.training_policy(nexts, features, (0.0, 0.0, 1.0), max_iter=200)
        self.assertEqual(need0[0], 0)
        self.assertEqual(need1[0], 1)
        table, _ = skill_sf.successors(nexts, {"a": need0, "b": need1}, features,
                                       bases=("a", "b"))
        self.assertNotEqual(table["a"][0], table["b"][0])
        gpi0 = skill_sf.gpi_policy(nexts, table, ("a", "b"), (0.0, 1.0, 0.0))
        gpi1 = skill_sf.gpi_policy(nexts, table, ("a", "b"), (0.0, 0.0, 1.0))
        self.assertEqual(gpi0[0], 0)
        self.assertEqual(gpi1[0], 1)

    def test_nearest_base_is_a_training_goal(self):
        goals = transfer.goal_family()
        train_names = {name for name, _, kind, _ in goals if kind == "train"}
        for name, weights, kind, _ in goals:
            self.assertIn(transfer.nearest_base(weights, goals), train_names)


class EvaluateTest(unittest.TestCase):
    def test_controls_costs_determinism_ceiling_and_held_out_hull(self):
        first = transfer.evaluate("val", 1, rollout_seeds=(0,), practice_pairs=8,
                                  ticks=4, max_level=2)
        second = transfer.evaluate("val", 1, rollout_seeds=(0,), practice_pairs=8,
                                   ticks=4, max_level=2)
        signature = lambda report: [(r["goal"], r["strategy"], r["score"], r["alive"])
                                    for r in report["results"]]
        self.assertEqual(signature(first), signature(second))
        self.assertEqual(first["features"], ["both_alive", "need0_alive", "need1_alive"])
        self.assertEqual(first["train_goals"].keys(),
                         {name for name, _, kind, _ in transfer.goal_family()
                          if kind == "train"})
        held = [g for g in first["goals"] if g["kind"].startswith("held_out")]
        self.assertTrue(any(g["kind"] == "held_out_outside" and not g["in_training_hull"]
                            for g in held))
        self.assertTrue(any(g["kind"] == "held_out_inside" and g["in_training_hull"]
                            for g in held))
        outcomes = {(r["goal"], r["strategy"]): r for r in first["results"]}
        for goal in first["goals"]:
            name = goal["name"]
            oracle = outcomes[(name, "oracle")]["score"]
            for strategy in transfer.STRATEGIES:
                row = outcomes[(name, strategy)]
                self.assertEqual(row["goal_kind"], goal["kind"])
                self.assertEqual(row["in_training_hull"], goal["in_training_hull"])
                self.assertEqual(row["seed"], 0)
                self.assertEqual(row["replays"], 0)
                self.assertLessEqual(row["score"], oracle + 1e-9)
                self.assertEqual(row["privileged"], strategy == "oracle")
                for key in ("experiences", "consequence_experiences", "adapt_experiences",
                            "total_interactions", "updates", "model_updates",
                            "shared_updates", "adapt_updates", "memory_cells",
                            "learn_cpu_us", "shared_cpu_us", "adapt_cpu_us", "act_cpu_us",
                            "peak_rss_kib"):
                    self.assertGreaterEqual(row[key], 0)
        for name, weights, kind, _ in transfer.goal_family():
            if kind == "train":
                continue
            sf_gpi = outcomes[(name, "sf_gpi")]
            states = (1 << 8) * (2 + 1) ** 2
            self.assertEqual(sf_gpi["adapt_experiences"], 0)
            self.assertEqual(sf_gpi["consequence_experiences"], 8)
            self.assertEqual(sf_gpi["updates"], states)
            self.assertGreater(sf_gpi["shared_updates"], 0)
            self.assertEqual(sf_gpi["memory_cells"],
                             len(first["train_goals"]) * states * 3 + states)
            single = outcomes[(name, "sf_single")]
            self.assertIn(single["single_base"], first["train_goals"])
            direct = outcomes[(name, "one_policy")]
            self.assertEqual(direct["single_base"], single["single_base"])
            self.assertEqual((direct["adapt_experiences"], direct["updates"],
                              direct["memory_cells"]), (0, 0, states))
            self.assertGreater(direct["shared_updates"], 0)
            self.assertGreater(direct["shared_cpu_us"], 0)
            self.assertLess(direct["shared_updates"], sf_gpi["shared_updates"])
            qrow = outcomes[(name, "value_scratch")]
            self.assertEqual(qrow["adapt_experiences"], skill_sf.TD_EPISODES * 4)
            self.assertEqual(qrow["updates"], skill_sf.TD_EPISODES * 4)
            needs = outcomes[(name, "plan")]
            self.assertEqual((needs["experiences"], needs["updates"]),
                             (8, 0))
            self.assertEqual(outcomes[(name, "oracle")]["experiences"], 0)
        self.assertIn("summary", first)
        self.assertEqual(first["rss_mode"], "per-arm-process")
        self.assertEqual(set(first["arm_peak_rss_kib"]), set(transfer.STRATEGIES))
        self.assertGreater(first["peak_rss_kib"], 0)
        for row in first["results"]:
            self.assertEqual(row["peak_rss_kib"],
                             first["arm_peak_rss_kib"][row["strategy"]])
            self.assertGreater(row["peak_rss_kib"], 0)
        with self.assertRaises(ValueError):
            transfer.evaluate("test", 1, rollout_seeds=(0,), ticks=4)
        with self.assertRaises(ValueError):
            transfer.evaluate("val", 1, rollout_seeds=(0,), ticks=4, max_level=0)

    def test_cli_writes_report_and_refuses_test(self):
        with tempfile.TemporaryDirectory() as directory:
            output, refused = Path(directory) / "run.json", Path(directory) / "no.json"
            self.assertEqual(transfer.main(["--worlds", "1", "--rollout-seeds", "0",
                                            "--practice", "4", "--ticks", "3",
                                            "--max-level", "2", "--out", str(output)]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["ticks"], 3)
            self.assertEqual(report["rollout_seeds"], [0])
            self.assertEqual(report["held_out_goals"]["need1_extrap"]["kind"],
                             "outside")
            self.assertEqual(transfer.main(["--split", "test", "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())
            self.assertEqual(transfer.main(["--split", "test", "--worker", "fixed"]), 2)


if __name__ == "__main__":
    unittest.main()
