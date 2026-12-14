"""N1 optimum: exact and constrained DP, learned-model policy, table and decomposition."""

import unittest

from lab import skill_needs_optimum as opt
from lab.skill import OPS, world
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import (MAX_LEVEL, PlanCache, needs_task, run)
from lab.skill_tasks import practice


def _brute(env, task, ticks):
    def step(item, l0, l1, left):
        if left == 0:
            return 0
        l0, l1 = max(l0 - 1, 0), max(l1 - 1, 0)
        here = int(l0 > 0 and l1 > 0)
        best = 0
        for op in range(OPS):
            nxt = env.apply(item, op)
            n0 = MAX_LEVEL if item[task.bits[0]] == 0 and nxt[task.bits[0]] == 1 else l0
            n1 = MAX_LEVEL if item[task.bits[1]] == 0 and nxt[task.bits[1]] == 1 else l1
            best = max(best, here + step(nxt, n0, n1, left - 1))
        return best
    return step(task.start, MAX_LEVEL, MAX_LEVEL, ticks) / ticks


class ExactTest(unittest.TestCase):
    def test_exact_dp_matches_brute_force_and_prediction(self):
        env, task = world("val", 0), needs_task("val", 0)
        ticks = 3
        predicted, _, _, _ = opt.solve(env.apply, task, ticks)
        self.assertAlmostEqual(predicted, _brute(env, task, ticks))
        result = opt.run_optimal(env, task, env.apply, ticks)
        self.assertAlmostEqual(result["alive"], result["predicted"])

    def test_full_and_constrained_optima_bound_existing_policies(self):
        for index in range(3):
            env, task = world("val", index), needs_task("val", index)
            full = opt.run_optimal(env, task, env.apply, 10)["alive"]
            limited = opt.run_optimal(env, task, env.apply, 10, constrained=True)["alive"]
            self.assertGreaterEqual(full, limited)
            cache = PlanCache(env.apply, task.bits)
            for strategy in opt.EXISTING:
                alive = run(env, task, cache, strategy, 0, 10)["alive"]
                self.assertGreaterEqual(limited, alive)

    def test_learned_model_optimum_calls_model_predict_and_stays_below_true(self):
        env, task = world("val", 0), needs_task("val", 0)
        model = FeatureModelAgent(0)
        for item, op in practice("val", 0, 96):
            model.observe(item, op, env.apply(item, op))
        model.prepare()
        calls = []

        def counted(item, op):
            calls.append((item, op))
            return model.predict(item, op)

        true = opt.run_optimal(env, task, env.apply, 12)["alive"]
        learned = opt.run_optimal(env, task, counted, 12)["alive"]
        self.assertGreater(len(calls), 0)
        self.assertGreaterEqual(true, learned)


class EvaluateTest(unittest.TestCase):
    def test_table_decomposition_and_model_mismatches(self):
        report = opt.evaluate_optimum("val", 1, seeds=(0,), practice_pairs=16, ticks=6)
        cells = {(row["order"], row["model"]): row["alive"] for row in report["table"]}
        self.assertEqual(set(cells), {(order, model) for order in opt.ORDERS
                                      for model in opt.MODELS})
        top = cells[("full", "true")]
        self.assertEqual(report["calibration"]["optimum_true"], top)
        self.assertGreaterEqual(top, cells[("constrained", "true")])
        for strategy in opt.EXISTING:
            self.assertGreaterEqual(cells[("constrained", "true")] + 1e-12,
                                    cells[(strategy, "true")])
        for row in report["decomposition"]:
            self.assertAlmostEqual(row["total"], row["order_loss"] + row["execution_loss"]
                                   + row["model_loss"] + row["rest"])
            self.assertAlmostEqual(row["order_loss"],
                                   cells[("constrained", "true")] - cells[(row["order"], "true")])
        self.assertIsInstance(report["model_mismatches"], int)
        self.assertLessEqual(report["model_mismatches"], report["prediction_pairs"])
        for row in report["table"]:
            self.assertLessEqual(row["alive"], top + 1e-12)
        with self.assertRaises(ValueError):
            opt.evaluate_optimum("test", 1, seeds=(0,), ticks=4)


if __name__ == "__main__":
    unittest.main()
