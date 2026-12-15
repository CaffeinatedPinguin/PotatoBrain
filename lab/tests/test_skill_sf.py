"""Tiny unit tests for the SF pilot: mechanism, controls, determinism and refusal."""
import json
import tempfile
import unittest
from pathlib import Path

from lab import skill_needs, skill_needs_optimum, skill_sf
from lab.skill import World, world
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import PlanCache, needs_task
from lab.skill_tasks import practice


def _fitted(index=0, pairs=96):
    env, task = world("val", index), needs_task("val", index)
    model = FeatureModelAgent(0)
    for item, op in practice("val", index, pairs):
        model.observe(item, op, env.apply(item, op))
    model.prepare()
    return env, task, model


class MechanismTest(unittest.TestCase):
    def test_successor_solve_on_small_cycle_and_weight_transfer(self):
        nxt, features = [1, 0, 1], [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        psi = skill_sf._successor_table(nxt, features, gamma=0.5)
        self.assertAlmostEqual(psi[0][0], 4 / 3)
        self.assertAlmostEqual(psi[0][1], 2 / 3)
        self.assertAlmostEqual(psi[1][0], 2 / 3)
        self.assertAlmostEqual(psi[1][1], 4 / 3)
        self.assertAlmostEqual(psi[2][2], 1.0)
        self.assertAlmostEqual(psi[2][0], 1 / 3)
        nexts = [(1, 0), (0, 1)]
        table = {"a": [[0.0, 1.0, 0.0], [4.0, 0.0, 0.0]],
                 "b": [[0.0, 4.0, 0.0], [0.0, 0.0, 0.0]]}
        alive = skill_sf.gpi_policy(nexts, table, ("a", "b"), (1.0, 0.0, 0.0))
        need0 = skill_sf.gpi_policy(nexts, table, ("a", "b"), (0.0, 1.0, 0.0))
        self.assertEqual(alive[0], 0)
        self.assertEqual(need0[0], 1)

    def test_fixed_point_is_policy_dependent_and_revalues_weights(self):
        env, task, model = _fitted()
        item_next, cache = skill_sf.model_transitions(model.predict, task)
        nexts, features = skill_sf.state_tables(item_next, task)
        actions = skill_sf.base_actions(nexts, cache)
        table, _ = skill_sf.successors(nexts, actions, features)
        for name in skill_sf.BASES:
            nxt = [nexts[s][actions[name][s]] for s in range(len(nexts))]
            for state in (0, 777, len(nexts) - 1):
                for d in range(skill_sf.FEATURES):
                    expected = (features[state][d]
                                + skill_sf.GAMMA * table[name][nxt[state]][d])
                    self.assertAlmostEqual(table[name][state][d], expected)
        self.assertTrue(any(table["need0"][s] != table["need1"][s]
                            for s in range(len(nexts))))
        need0 = skill_sf.gpi_policy(nexts, table, skill_sf.BASES, (0.0, 1.0, 0.0))
        need1 = skill_sf.gpi_policy(nexts, table, skill_sf.BASES, (0.0, 0.0, 1.0))
        self.assertNotEqual(bytes(need0), bytes(need1))

    def test_oracle_ceiling_matches_n1_optimum(self):
        env, task, _ = _fitted()
        true_next, true_cache = skill_sf.model_transitions(env.apply, task)
        true_nexts, features = skill_sf.state_tables(true_next, task)
        layers = skill_sf.value_layers(true_nexts, features, (1.0, 0.0, 0.0), ticks=10)
        got = skill_sf.rollout(env, task, true_cache, (1.0, 0.0, 0.0), layers=layers,
                               ticks=10)["score"]
        expected = skill_needs_optimum.run_optimal(env, task, env.apply, ticks=10,
                                                   max_level=4, constrained=True)["alive"]
        self.assertAlmostEqual(got, expected, places=12)

    def test_rollout_matches_current_skill_needs_strategies(self):
        env, task, model = _fitted()
        for strategy in ("fixed", "greedy", "plan"):
            expected = skill_needs.run(env, task, PlanCache(model.predict, task.bits),
                                       strategy, 0, ticks=12)["alive"]
            got = skill_sf.rollout(env, task, PlanCache(model.predict, task.bits),
                                   (1.0, 0.0, 0.0), strategy=strategy, seed=0,
                                   ticks=12)["alive"]
            self.assertAlmostEqual(got, expected)

    def test_shifted_dynamics_changes_the_rules(self):
        env = world("val", 0)
        shifted = World(tuple(reversed(env.rules)))
        self.assertNotEqual(env.rules, shifted.rules)
        self.assertEqual(shifted.rules, tuple(reversed(env.rules)))


class EvaluateTest(unittest.TestCase):
    def test_report_controls_costs_determinism_and_ceiling(self):
        first = skill_sf.evaluate("val", 1, rollout_seeds=(0,), practice_pairs=16, ticks=6)
        second = skill_sf.evaluate("val", 1, rollout_seeds=(0,), practice_pairs=16, ticks=6)
        signature = lambda report: [(r["dynamics"], r["weight"], r["strategy"], r["score"],
                                     r["alive"]) for r in report["results"]]
        self.assertEqual(signature(first), signature(second))
        self.assertEqual(first["max_level"], skill_sf.PILOT_MAX_LEVEL)
        self.assertEqual(first["rollout_seeds"], [0])
        self.assertEqual(first["transfer_weights"], list(skill_sf.TRANSFER_WEIGHTS))
        self.assertTrue(set(skill_sf.TRANSFER_WEIGHTS) <=
                        {name for name, _ in skill_sf.WEIGHTS})
        self.assertFalse(set(skill_sf.TRANSFER_WEIGHTS) & set(skill_sf.BASES))
        rows = first["results"]
        self.assertEqual({r["dynamics"] for r in rows}, {"standard", "shifted"})
        self.assertEqual({r["weight"] for r in rows},
                         {name for name, _ in skill_sf.WEIGHTS})
        self.assertTrue(set(skill_sf.STRATEGIES) <= {r["strategy"] for r in rows})
        names = {r["strategy"] for r in rows}
        self.assertTrue({"sf_stale", "sf_tables_stale"} <= names)
        groups = {}
        for row in rows:
            groups.setdefault((row["dynamics"], row["weight"]), []).append(row)
            self.assertEqual(row["rollout_seed"], 0)
            self.assertNotIn("seed", row)
            self.assertEqual(row["replays"], 0)
            for field in ("experiences", "total_interactions", "updates", "memory_cells",
                          "solve_cpu_us", "act_cpu_us", "shared_cpu_us"):
                self.assertGreaterEqual(row[field], 0.0)
            self.assertEqual(row["privileged"], row["strategy"] == "oracle")
            if row["strategy"].startswith("sf_"):
                self.assertGreater(row["shared_updates"], 0)
                self.assertGreater(row["memory_cells"], 0)
        plan_std = next(r for r in rows if r["strategy"] == "plan"
                        and r["dynamics"] == "standard" and r["weight"] == "even")
        plan_shift = next(r for r in rows if r["strategy"] == "plan"
                          and r["dynamics"] == "shifted" and r["weight"] == "even")
        stale = next(r for r in rows if r["strategy"] == "sf_stale"
                     and r["dynamics"] == "shifted" and r["weight"] == "even")
        tables = next(r for r in rows if r["strategy"] == "sf_tables_stale"
                      and r["dynamics"] == "shifted" and r["weight"] == "even")
        qrow = next(r for r in rows if r["strategy"] == "value_scratch"
                    and r["dynamics"] == "standard" and r["weight"] == "even")
        self.assertEqual((plan_std["experiences"], plan_std["total_interactions"]), (16, 16))
        self.assertEqual((plan_shift["experiences"], plan_shift["total_interactions"]), (16, 32))
        self.assertEqual((stale["experiences"], stale["total_interactions"]), (16, 16))
        self.assertEqual((tables["experiences"], tables["total_interactions"]), (32, 32))
        self.assertEqual(qrow["updates"], skill_sf.TD_EPISODES * 6)
        self.assertEqual(qrow["experiences"], 16 + skill_sf.TD_EPISODES * 6)
        for group in groups.values():
            ceiling = max(r["score"] for r in group if r["strategy"] == "oracle")
            for row in group:
                self.assertGreaterEqual(ceiling + 1e-9, row["score"])
        self.assertIn("standard/alive", first["calibration"])
        self.assertIsInstance(first["calibration"]["standard/alive"]["oracle_below_one"],
                              bool)
        with self.assertRaises(ValueError):
            skill_sf.evaluate("test", 1, rollout_seeds=(0,), ticks=4)

    def test_cli_writes_report_and_refuses_test(self):
        with tempfile.TemporaryDirectory() as directory:
            output, refused = Path(directory) / "run.json", Path(directory) / "no.json"
            self.assertEqual(skill_sf.main(["--worlds", "1", "--rollout-seeds", "0",
                                            "--practice", "8", "--ticks", "4",
                                            "--out", str(output)]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["ticks"], 4)
            self.assertEqual(report["rollout_seeds"], [0])
            self.assertEqual(skill_sf.main(["--split", "test", "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())


if __name__ == "__main__":
    unittest.main()
