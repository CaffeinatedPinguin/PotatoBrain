"""Selective consolidation pilot tests: replay selection, counters, scratch guard and CLI refusal."""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lab import skill_consolidation as consolidation
from lab.protocols import Tally
from lab.skill import BITS
from lab.skill_agents import ModelAgent


class ConsolidationTest(unittest.TestCase):
    def test_select_strategies_budget_capacity_and_observed_only(self):
        archive = consolidation.Archive(3)
        for index in range(4):
            archive.add((0,) * 8, 0, (index % 2,) + (0,) * 7, "source" if index == 0 else "later")
        self.assertEqual((len(archive.entries), archive.dropped), (3, 1))
        self.assertTrue(all(entry.origin in ("source", "later") for entry in archive.entries))
        fresh = ModelAgent(0)
        recorded = consolidation.Archive(4)
        encode_timing = {"encode_ns": 0}
        consolidation._lived(fresh, recorded, (0,) * 8, 0, (1,) + (0,) * 7, "source",
                             Tally(), encode_timing)
        self.assertEqual(recorded.entries[0].surprise, BITS + 1)
        self.assertGreater(encode_timing["encode_ns"], 0)

        agent = ModelAgent(0)
        item, old, new = (0,) * 8, (1,) + (0,) * 7, (0,) * 8
        agent.observe(item, 0, old)
        agent.observe(item, 0, new)
        pair = consolidation.Archive(8)
        pair.add(item, 0, old, "source", 5)
        pair.add(item, 0, new, "later", 0)
        self.assertEqual(consolidation.select("none", pair, agent, 2, random.Random(0)), [])
        self.assertEqual(consolidation.select("newest", pair, agent, 1, random.Random(0))[0].result, new)
        self.assertEqual(consolidation.select("error", pair, agent, 1, random.Random(0))[0].result, old)
        self.assertEqual(consolidation.select("utility", pair, agent, 1, random.Random(0))[0].result, old)
        self.assertEqual(consolidation.select("ceiling", pair, agent, 1, random.Random(0)),
                         [pair.entries[0]])

        distinct = consolidation.Archive(8)
        zero = (0,) * 8
        distinct.add(zero, 0, zero, "source", 0)
        distinct.add((1,) + (0,) * 7, 0, (1,) + (0,) * 7, "source", 3)
        distinct.add((0, 1) + (0,) * 6, 0, (0, 1) + (0,) * 6, "source", 1)
        picked_error = consolidation.select("error", distinct, agent, 1, random.Random(0))
        picked_newest = consolidation.select("newest", distinct, agent, 1, random.Random(0))
        self.assertEqual(picked_error[0].surprise, 3)
        self.assertEqual(picked_newest[0].surprise, 1)
        self.assertNotEqual(picked_error, picked_newest)

        graded = consolidation.Archive(8)
        r1_old, r2, r1_new = (1,) + (0,) * 7, (1, 1) + (0,) * 6, (0, 1) + (0,) * 6
        graded.add(zero, 0, zero, "source")
        graded.add(zero, 0, r1_old, "source")
        graded.add(zero, 0, r2, "source")
        graded.add(zero, 0, r1_new, "source")
        picked_utility = consolidation.select("utility", graded, agent, 2, random.Random(0))
        self.assertEqual([entry.result for entry in picked_utility], [r2, r1_new])

        mixed = consolidation.Archive(8)
        mixed.add(zero, 0, r1_old, "source")
        mixed.add(zero, 0, r1_new, "source")
        for _ in range(3):
            mixed.add(zero, 0, zero, "later")
        first = consolidation.select("uniform", mixed, agent, 5, random.Random(7))
        second = consolidation.select("uniform", mixed, agent, 5, random.Random(7))
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)
        self.assertTrue(all(entry.origin == "source" for entry in first))
        with self.assertRaises(ValueError):
            consolidation.select("bogus", pair, agent, 1, random.Random(0))

    def test_evaluate_counts_replays_separately_marks_controls_and_determinism(self):
        args = ("val", 1, (0,), 4, 1, 2, 2, 35)
        report = consolidation.evaluate(*args)
        rows = {(r["situation"], r["strategy"]): r for r in report["rows"]
                if r["situation"] == "interference"}
        for strategy in consolidation.STRATEGIES:
            row = rows[("interference", strategy)]
            self.assertEqual(row["hypothetical_samples"], 0)
            self.assertEqual(row["replay_policy"], "observed_archive_only")
            self.assertEqual(row["archive_capacity"], 35)
            self.assertEqual(row["archive_stored"], 35)
            self.assertEqual(row["archive_dropped"], 1)
            self.assertEqual(row["updates"], row["lived"] + row["replays"])
            self.assertEqual(row["replays"],
                             {"none": 0, "uniform": 2, "newest": 2, "error": 2,
                              "utility": 2, "ceiling": 3}[strategy])
            self.assertIsNotNone(row["old_post_situation"])
            if row["old_after"] is not None:
                self.assertAlmostEqual(row["loss"],
                                       row["old_before"] - row["old_post_situation"])
                self.assertAlmostEqual(row["recovery"],
                                       row["old_after"] - row["old_post_situation"])
                self.assertAlmostEqual(row["net_loss"],
                                       row["old_before"] - row["old_after"])
            self.assertEqual(row["equal_budget"], strategy not in ("none", "ceiling"))
            self.assertTrue(row["control"] == (strategy == "none"))
            self.assertTrue(row["ceiling"] == (strategy == "ceiling"))
            self.assertGreater(row["state_bytes"], 0)
            self.assertGreater(row["archive_bytes"], 0)
            self.assertGreater(row["encode_cpu_us"], 0)
            self.assertGreaterEqual(row["select_cpu_us"], 0)
            if row["failure_to_learn"]:
                self.assertGreaterEqual(row["scratch_new_rate"], 0.8)
            if row["new_task_inconclusive"]:
                self.assertLess(row["scratch_new_rate"], 0.8)
        self.assertTrue(all(line["per_seed"].keys() == {"0"} for line in report["summary"]))
        self.assertTrue(all(line["encode_cpu_us_median"] > 0 for line in report["summary"]))
        self.assertTrue(all(line["per_seed"]["0"]["encode_cpu_us_median"] > 0
                            for line in report["summary"]))
        self.assertEqual(report["replay_policy"], "observed_archive_only")
        self.assertEqual(report["hypothetical_samples"], 0)
        again = consolidation.evaluate(*args)
        def core(data):
            return [(r["world"], r["seed"], r["situation"], r["strategy"], r["lived"],
                     r["replays"], r["updates"], r["old_before"], r["old_post_situation"],
                     r["old_after"], r["loss"], r["recovery"], r["net_loss"])
                    for r in data["rows"]]
        self.assertEqual(core(report), core(again))

    def test_test_split_refused_by_evaluate_and_cli(self):
        for split in ("test", "train"):
            with self.assertRaises(ValueError):
                consolidation.evaluate(split, 1, (0,), 4, 1, 2, 2, 40)
        with tempfile.TemporaryDirectory() as folder:
            bad, good = Path(folder) / "bad.json", Path(folder) / "val.json"
            self.assertEqual(consolidation.main([
                "--split", "test", "--worlds", "1", "--seeds", "0", "--source", "4",
                "--tasks", "1", "--depth", "2", "--budget", "2", "--capacity", "40",
                "--out", str(bad)]), 2)
            self.assertFalse(bad.exists())
            self.assertEqual(consolidation.main([
                "--split", "val", "--worlds", "1", "--seeds", "0", "--source", "4",
                "--tasks", "1", "--depth", "2", "--budget", "2", "--capacity", "40",
                "--out", str(good)]), 0)
            self.assertEqual(json.loads(good.read_text(encoding="utf-8"))["split"], "val")

    def test_replay_order_and_needed_facts_mechanism(self):
        archive = consolidation.Archive(8)
        zero = (0,) * 8
        for value in (1, 2, 3):
            archive.add(zero, value, (value,) + (0,) * 7, "source")
        chosen = list(archive.entries)
        self.assertEqual(consolidation.order_replays(chosen, "fixed"), chosen)
        self.assertEqual(consolidation.order_replays(chosen, "reversed"),
                         list(reversed(chosen)))
        first = consolidation.order_replays(chosen, "shuffled", random.Random(7))
        second = consolidation.order_replays(chosen, "shuffled", random.Random(7))
        self.assertEqual(first, second)
        self.assertEqual(sorted(entry.op for entry in first), [1, 2, 3])
        self.assertNotEqual(first, chosen)
        with self.assertRaises(ValueError):
            consolidation.order_replays(chosen, "bogus", random.Random(0))

        source = [(zero, 0, zero), (zero, 1, zero), (zero, 2, zero)]
        later = [(zero, 0, (1,) + (0,) * 7), (zero, 1, zero),
                 ((1,) + (0,) * 7, 0, (1,) + (0,) * 7)]
        self.assertEqual(consolidation.needed_keys(source, later), {(zero, 0)})

    def test_shared_pool_capacities_needed_facts_and_orders(self):
        with mock.patch.object(consolidation, "_pool",
                               wraps=consolidation._pool) as spy:
            report = consolidation.evaluate(
                "val", 1, (0, 1), 4, 1, 2, 2, 36,
                strategies=("none", "uniform", "error", "ceiling"),
                situations=(("interference", 8),),
                capacities=(35, 36, 160, 256),
                orders=("fixed", "reversed", "shuffled"))
        self.assertEqual(spy.call_count, 2)  # once per world/seed/situation
        self.assertEqual(report["capacities"], [35, 36, 160, 256])
        self.assertEqual(report["orders"], ["fixed", "reversed", "shuffled"])
        rows = report["rows"]
        self.assertEqual(len(rows), 2 * 4 * (1 + 1 + 3 + 3))
        for row in rows:
            self.assertEqual(row["pool_lived"], 36)
            self.assertEqual(row["lived"], row["pool_lived"])
            self.assertEqual(row["needed_facts_removed"],
                             row["needed_facts"] - row["needed_facts_available"])
            self.assertEqual(row["needed_facts_intact"],
                             row["needed_facts_removed"] == 0)
            if row["archive_capacity"] >= 36:
                self.assertEqual(row["source_facts_removed"], 0)
                self.assertEqual(row["needed_facts_removed"], 0)
                self.assertTrue(row["needed_facts_intact"])
            else:
                self.assertEqual(row["source_facts"], 4)
                self.assertEqual(row["source_facts_surviving"], 3)
                self.assertEqual(row["source_facts_removed"], 1)
        for strategy in ("none", "uniform", "error", "ceiling"):
            orders = {row["replay_order"] for row in rows if row["strategy"] == strategy}
            expected = ({"fixed"} if strategy in ("none", "ceiling")
                        else {"fixed", "reversed", "shuffled"})
            self.assertEqual(orders, expected)
        self.assertTrue(all(line["comparison_valid_runs"] == line["runs"]
                            for line in report["summary"] if line["archive_capacity"] >= 36))
        dropped = [line for line in report["summary"] if line["archive_capacity"] == 35]
        self.assertTrue(all(line["needed_facts_removed_total"] >= 0 for line in dropped))

    def test_old_before_is_checked_before_later_observations(self):
        from lab.protocols import frozen_check
        from lab.skill import world
        from lab.skill_tasks import practice
        from lab.skill_transfer import target_tasks

        split, index, source, tasks, depth = "val", 0, 4, 1, 2
        env_a = world(split, index)
        a_obs = [(item, op, env_a.apply(item, op))
                 for item, op in practice(split, index, source)]
        agent = ModelAgent(0)
        for item, op, result in a_obs:
            agent.observe(item, op, result)
        expected = frozen_check(agent, env_a, target_tasks(split, index, 0, depth, tasks),
                                depth)
        report = consolidation.evaluate(
            split, 1, (0,), source, tasks, depth, 2, 36,
            strategies=("none",), situations=(("interference", 8),),
            capacities=(36,))
        row = report["rows"][0]
        self.assertEqual(row["old_before"], expected)
        self.assertIsNotNone(row["old_post_situation"])
        if row["old_post_situation"] != row["old_before"]:
            self.assertEqual(row["loss"], row["old_before"] - row["old_post_situation"])

    def test_cli_capacities_orders_and_refusal(self):
        with tempfile.TemporaryDirectory() as folder:
            bad, good = Path(folder) / "bad.json", Path(folder) / "val.json"
            self.assertEqual(consolidation.main([
                "--split", "test", "--worlds", "1", "--seeds", "0", "--source", "4",
                "--tasks", "1", "--depth", "2", "--budget", "2", "--capacities", "36,160",
                "--orders", "fixed,reversed", "--out", str(bad)]), 2)
            self.assertFalse(bad.exists())
            self.assertEqual(consolidation.main([
                "--split", "val", "--worlds", "1", "--seeds", "0", "--source", "4",
                "--tasks", "1", "--depth", "2", "--budget", "2", "--capacities", "36",
                "--orders", "fixed,reversed", "--out", str(good)]), 0)
            data = json.loads(good.read_text(encoding="utf-8"))
            self.assertEqual(data["capacities"], [36])
            self.assertEqual(data["orders"], ["fixed", "reversed"])
            orders = {(row["strategy"], row["replay_order"]) for row in data["rows"]}
            self.assertIn(("uniform", "reversed"), orders)
            self.assertNotIn(("none", "reversed"), orders)
            with self.assertRaises(ValueError):
                consolidation.evaluate("val", 1, (0,), 4, 1, 2, 2, 36,
                                       orders=("bogus",))


if __name__ == "__main__":
    unittest.main()
