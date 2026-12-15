"""pg1 prospective needs: subgoals, background preparation, prospective memory, val-only CLI."""

import json
import tempfile
import unittest
from pathlib import Path

from lab import skill_prospective as sp
from lab.skill import OPS, world
from lab.skill_needs import needs_task


def _trace_plan(env, start, bit, plan):
    item, seen = start, []
    for op in plan:
        item = env.apply(item, op)
        seen.append(item[bit])
    return item, seen


class PlannerTest(unittest.TestCase):
    def test_two_subgoal_plan_leaves_and_returns_the_bit_under_a_node_budget(self):
        for index in range(3):
            env, task = world("val", index), needs_task("val", index)
            for bit in task.bits:
                planner = sp.RefillPlanner(env.apply, task.start, bit)
                spent = 0
                while planner.plan is None and spent < 300:
                    used = planner.step(3)
                    self.assertLessEqual(used, 3)
                    spent += used
                self.assertIsNotNone(planner.plan)
                self.assertEqual(planner.step(3), 0)
                end, bits = _trace_plan(env, task.start, bit, planner.plan)
                self.assertEqual(end[bit], 1)
                if task.start[bit] == 1:
                    self.assertIn(0, bits)
                    self.assertEqual(planner.subgoals, 2)
                else:
                    self.assertEqual(planner.subgoals, 1)

    def test_subgoals_need_predicted_consequences(self):
        env, task = world("val", 0), needs_task("val", 0)
        start = task.start
        for predict in (lambda item, op: None, lambda item, op: item):
            planner = sp.RefillPlanner(predict, start, task.bits[0])
            used = planner.step(8)
            self.assertIsNone(planner.plan)
            self.assertEqual(planner.subgoals, 0)
            self.assertLessEqual(used, 8)
        planner = sp.RefillPlanner(env.apply, start, task.bits[0])
        used = planner.step(1)
        self.assertEqual(used, 1)
        self.assertEqual(planner.expanded, 1)
        while planner.plan is None:
            planner.step(2)
        self.assertGreater(planner.subgoals, 0)

    def test_intermediate_subgoal_state_is_selected_by_predicted_effects(self):
        def flip(item, op):
            return (1 - item[0],) + item[1:] if op == 0 else item
        start = (1, 0, 0, 0, 0, 0, 0, 0)
        planner = sp.RefillPlanner(flip, start, 0)
        self.assertLessEqual(planner.step(4), 4)
        while planner.plan is None:
            planner.step(1)
        self.assertEqual(planner.plan, (0, 0))
        self.assertEqual(planner.subgoals, 2)


class ResidentTest(unittest.TestCase):
    def _pending_resident(self, variant, budget=1):
        for index in range(12):
            env, task = world("val", index), needs_task("val", index)
            if task.start[task.bits[0]] != 1:
                continue
            resident = sp.ProspectiveResident(env.apply, task.bits, variant, 0, budget=budget)
            levels = [2, 4] if variant == "reactive" else [4, 4]
            resident.decide(task.start, levels, 0, False)
            if resident.pending():
                return resident, task
        self.fail("no task with a pending intention")

    def test_prospective_memory_keeps_and_no_pm_forgets_unfinished_intention(self):
        prospective, task = self._pending_resident("prospective")
        prospective.on_break_start()
        self.assertTrue(prospective.pending())
        self.assertIsNone(prospective.decide(task.start, [4, 4], 1, True))
        self.assertTrue(prospective.pending())
        self.assertEqual(prospective.forgotten, 0)
        for variant in ("no_pm", "reactive"):
            other, task2 = self._pending_resident(variant)
            other.on_break_start()
            self.assertFalse(other.pending())
            self.assertGreaterEqual(other.forgotten, 1)
            before = other.nodes
            self.assertIsNone(other.decide(task2.start, [4, 4], 1, True))
            if variant == "no_pm":
                self.assertGreater(other.nodes, before)
            else:
                self.assertEqual(other.nodes, before)

    def test_target_choice_is_level_only_without_partial_length_branch(self):
        env, task = world("val", 0), needs_task("val", 0)
        resident = sp.ProspectiveResident(env.apply, task.bits, "prospective", 0)
        need = 0
        resident.prepared = sp.Intention(env.apply, task.start, need, task.bits[need])
        resident.prepared.plan = (0,)
        calls, original = [], sp.select_need

        def wrapper(strategy, levels, lengths, rng, turn=0):
            calls.append((strategy, lengths))
            return original(strategy, levels, lengths, rng, turn)

        sp.select_need = wrapper
        try:
            chosen = resident._choice([4, 3])
        finally:
            sp.select_need = original
        self.assertEqual(chosen, 1)
        self.assertEqual(calls, [("greedy", None)])

    def test_cached_control_measures_mismatches_and_memory_units(self):
        env, task = world("val", 0), needs_task("val", 0)
        row = sp._run_cached(env, task, lambda item, op: None, "current", 0, 20, 4,
                             frozenset(), 0)
        self.assertGreater(row["mismatches"], 0)
        self.assertEqual(row["memory_unit"], "plan_cache_entries")
        report = sp.evaluate("val", 1, seeds=(0,), practice_pairs=8, ticks=6, budget=4,
                             variants=("prospective", "current", "ceiling"))
        units = {r["variant"]: r["memory_unit"] for r in report["results"]}
        self.assertEqual(units, {"prospective": "intention_cells",
                                 "current": "plan_cache_entries",
                                 "ceiling": "not_applicable"})
        self.assertIsInstance(report["model_mismatches"], int)
        self.assertLessEqual(report["model_mismatches"], report["prediction_pairs"])

    def test_exact_ceiling_dp_matches_brute_force_with_breaks(self):
        env, task = world("val", 0), needs_task("val", 0)
        ticks, max_level, breaks = 4, 2, frozenset({1})

        def brute(item, l0, l1, left):
            if left == 0:
                return 0
            tick = ticks - left
            d0, d1 = max(l0 - 1, 0), max(l1 - 1, 0)
            here = int(d0 > 0 and d1 > 0)
            if tick in breaks:
                return here + brute(item, d0, d1, left - 1)
            best = 0
            for op in range(OPS):
                nxt = env.apply(item, op)
                n0 = max_level if item[task.bits[0]] == 0 and nxt[task.bits[0]] == 1 else d0
                n1 = max_level if item[task.bits[1]] == 0 and nxt[task.bits[1]] == 1 else d1
                best = max(best, here + brute(nxt, n0, n1, left - 1))
            return best

        expected = brute(task.start, max_level, max_level, ticks) / ticks
        row = sp.optimal_ceiling(env, task, ticks, max_level, breaks)
        self.assertAlmostEqual(row["exact_dp_alive"], expected)
        self.assertAlmostEqual(row["alive"], expected)
        self.assertEqual(row["memory_unit"], "not_applicable")

    def test_reactive_plans_only_at_urgency_and_prospective_prepares_background(self):
        env, task = world("val", 0), needs_task("val", 0)
        reactive = sp.ProspectiveResident(env.apply, task.bits, "reactive", 0, budget=8,
                                          urgent=2)
        self.assertIsNone(reactive.decide(task.start, [4, 4]))
        self.assertEqual(reactive.nodes, 0)
        reactive.decide(task.start, [2, 4])
        self.assertGreater(reactive.nodes, 0)
        row = sp._run_resident(env, task, env.apply, "prospective", 0, 60, 4, 16, 2,
                               frozenset(), 0)
        self.assertGreater(row["prep_nodes"], 0)
        self.assertGreater(row["adopted_intentions"], 0)
        self.assertGreater(row["subgoals"], 0)
        self.assertEqual(row["practice_experiences"], 0)
        self.assertEqual(row["replays"], 0)
        self.assertEqual(row["updates"], 0)

    def test_breaks_are_shared_deterministic_and_do_not_run_past_ticks(self):
        first = sp.breaks_for("val", 2, 0, 50)
        self.assertEqual(first, sp.breaks_for("val", 2, 0, 50))
        self.assertTrue(first)
        self.assertTrue(all(0 <= tick < 50 for tick in first))
        self.assertTrue(any(sp.breaks_for("val", 2, seed, 50) != first for seed in (1, 2, 3)))


class EvaluateTest(unittest.TestCase):
    def test_report_has_per_seed_rows_separate_costs_and_marked_ceiling(self):
        report = sp.evaluate("val", 1, seeds=(0,), practice_pairs=16, ticks=16, budget=8)
        self.assertEqual(report["split"], "val")
        variants = {row["variant"] for row in report["summary"]}
        self.assertEqual(variants, set(sp.VARIANTS))
        self.assertEqual(len(report["per_seed"]), len(sp.VARIANTS))
        for row in report["per_seed"]:
            self.assertEqual(row["seed"], 0)
            for key in ("experiences", "life_experiences", "replays", "updates",
                        "cpu_us_per_tick", "memory_cells_max", "failures",
                        "prep_nodes", "recovery_ticks"):
                self.assertIn("practice_experiences" if key == "experiences" else key, row)
        ceiling = [row for row in report["results"] if row["variant"] == "ceiling"]
        learned = [row for row in report["results"] if row["variant"] != "ceiling"]
        self.assertTrue(all(row["practice_experiences"] == 0 for row in ceiling))
        self.assertTrue(all(row["practice_experiences"] == 16 for row in learned))
        self.assertTrue(all(row["updates"] == 0 and row["replays"] == 0 for row in learned))
        self.assertTrue(all(row["resumed_intentions"] == 0 for row in learned
                            if row["variant"] == "no_pm"))
        self.assertTrue(report["calibration"]["ceiling_below_one"])
        rates = report["calibration"]["rates"]
        self.assertGreaterEqual(rates["ceiling"] + 1e-12,
                                max(rate for name, rate in rates.items() if name != "ceiling"))
        with self.assertRaises(ValueError):
            sp.evaluate("test", 1, seeds=(0,), ticks=4)
        with self.assertRaises(ValueError):
            sp.evaluate("train", 1, seeds=(0,), ticks=4)

    def test_cli_writes_report_and_refuses_test_without_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output, refused = Path(directory) / "run.json", Path(directory) / "no.json"
            code = sp.main(["--worlds", "1", "--seeds", "0", "--practice", "8",
                            "--ticks", "6", "--budget", "4", "--out", str(output)])
            self.assertEqual(code, 0)
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(data["ticks"], 6)
            self.assertEqual(sp.main(["--split", "test", "--out", str(refused)]), 2)
            self.assertFalse(refused.exists())


if __name__ == "__main__":
    unittest.main()
