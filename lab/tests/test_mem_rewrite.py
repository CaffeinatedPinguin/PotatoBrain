"""Regression tests for review r1: the query key is uniform over all shown keys.

The earlier rule asked only about overwritten keys, so a single overwrite made the freshest pair
the answer and the one-pair latch scored 1.0. ``rewritten`` and ``evaluate_by_rewrite`` expose the
kept and rewritten groups separately.
"""

from __future__ import annotations

import tempfile
import unittest

from lab.mem import MemoryTask
from lab.mem_agents import FullStore, LatchAutomaton
from lab.mem_eval import evaluate_by_rewrite

OVERWRITE_TASK = MemoryTask(4, 5, 1)


class RewriteQueryTest(unittest.TestCase):
    def test_query_key_is_uniform_over_all_shown_keys(self) -> None:
        episodes = 800
        rewritten = sum(OVERWRITE_TASK.episode("val", index).rewritten for index in range(episodes))
        self.assertAlmostEqual(rewritten / episodes, 0.25, delta=0.07)

    def test_latch_loses_the_freshness_shortcut(self) -> None:
        scores = evaluate_by_rewrite(OVERWRITE_TASK, LatchAutomaton(), "val", 400)
        self.assertLess(scores["all"], 0.6)
        self.assertEqual(scores["rewritten"], 1.0)
        self.assertTrue(0.15 < scores["kept"] < 0.4)

    def test_full_store_is_perfect_in_both_groups(self) -> None:
        scores = evaluate_by_rewrite(OVERWRITE_TASK, FullStore(), "val", 100)
        self.assertEqual(scores, {"all": 1.0, "rewritten": 1.0, "kept": 1.0})

    def test_empty_group_is_none(self) -> None:
        scores = evaluate_by_rewrite(MemoryTask(4, 5), FullStore(), "val", 50)
        self.assertIsNone(scores["rewritten"])
        self.assertEqual(scores["kept"], 1.0)

    def test_test_split_needs_a_registered_experiment(self) -> None:
        self.assertRaises(ValueError, evaluate_by_rewrite, OVERWRITE_TASK, FullStore(), "test", 2)
        self.assertRaises(ValueError, evaluate_by_rewrite, OVERWRITE_TASK, FullStore(), "nope", 2)
        with tempfile.TemporaryDirectory() as directory:
            open(directory + "/EXP-000-rewrite.md", "w", encoding="utf-8").close()
            self.assertEqual(evaluate_by_rewrite(
                OVERWRITE_TASK, FullStore(), "test", 2, "EXP-000", experiments_dir=directory
            )["all"], 1.0)


if __name__ == "__main__":
    unittest.main()
