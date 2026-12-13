"""S0 guard: the fixed 2, 4 and 8 depths of the evaluator still produce tasks."""

import unittest

from lab import skill_tasks


class DepthAvailabilityTest(unittest.TestCase):
    def test_depths(self):
        for split in ("train", "val"):
            for index in range(3):
                for depth in (2, 4, 8):
                    self.assertTrue(skill_tasks.tasks(split, index, depth, 1))


if __name__ == "__main__":
    unittest.main()
