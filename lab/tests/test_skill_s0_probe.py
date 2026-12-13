"""S0 guard: the evaluator and its task generator still produce tasks at depths 2, 4 and 8."""

import unittest

from lab import skill_eval, skill_tasks


class DepthAvailabilityTest(unittest.TestCase):
    def test_generator_depths(self):
        for split in ("train", "val"):
            for index in range(3):
                for depth in (2, 4, 8):
                    self.assertTrue(skill_tasks.tasks(split, index, depth, 1))

    def test_report_task_counts(self):
        totals = [sum(len(skill_tasks.tasks("val", w, d, 10)) for w in range(30)) for d in (2, 4, 8)]
        self.assertEqual(totals, [300, 300, 300])

    def test_evaluator_task_checks_depths(self):
        checks = skill_eval._task_checks("val", 10, 5, (2, 4))
        self.assertEqual(set(checks), {"2", "4"})
        for depth in (2, 4):
            cell = checks[str(depth)]
            self.assertEqual((cell["tasks"], cell["worlds_without_tasks"]), (50, 0))
            self.assertEqual(set(cell["solved_by"]),
                             {"random_walk_control", "greedy_true", "fixed_ops"})
            self.assertEqual(set(cell["chain_lengths"]), {"min", "max"})
            self.assertTrue({"hamming_equals_depth", "min_chain_equals_depth"} <= set(cell))
            self.assertEqual(sum(cell["chain_lengths"]["min"].values()), cell["tasks"])
            expected = cell["chain_lengths"]["min"].get(str(depth), 0) / cell["tasks"]
            self.assertEqual(cell["min_chain_equals_depth"], expected)
        self.assertEqual(checks["2"]["hamming_equals_depth"], 1.0)

    def test_evaluator_depth_eight(self):
        cell = skill_eval._task_checks("val", 3, 2, (8,))["8"]
        self.assertEqual((cell["tasks"], cell["worlds_without_tasks"]), (6, 0))
        self.assertEqual(sum(cell["chain_lengths"]["min"].values()), cell["tasks"])
        self.assertEqual(cell["min_chain_equals_depth"], cell["chain_lengths"]["min"].get("8", 0) / cell["tasks"])


if __name__ == "__main__":
    unittest.main()
