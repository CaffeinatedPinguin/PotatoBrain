"""p1b report contract: selected variants/budgets and restarts reach the summary."""

import unittest

from lab.skill_tasks import detour_tasks
from lab.skill_thinking import evaluate


class P1bReportTest(unittest.TestCase):
    def test_summary_reports_selection_and_restarts(self):
        worlds = next(w for w in range(30) if detour_tasks("val", w, 8, 1)) + 1
        report = evaluate("val", worlds, 1, (0,), 8, (0.0,),
                          variants=("oneshot_wait", "resume_wait"), budgets=(4,))
        self.assertEqual((report["variants"], report["budgets"]),
                         (["oneshot_wait", "resume_wait"], [4]))
        self.assertEqual(report["tasks_per_world"], 1)
        self.assertEqual(len(report["results"]), 4)
        self.assertEqual({row["restarts_per_task"] for row in report["summary"]}, {0.0})

    def test_restarts_are_summed_into_the_summary(self):
        worlds = next(w for w in range(30) if detour_tasks("val", w, 8, 1)) + 1
        report = evaluate("val", worlds, 1, (0,), 24, (0.25,),
                          variants=("resume_explore",), budgets=(4,))
        for row in report["summary"]:
            total = sum(r["restarts"] for r in report["results"]
                        if r["knowledge"] == row["knowledge"])
            self.assertGreater(total, 0)
            self.assertEqual(row["restarts_per_task"], total / row["tasks"])

    def test_bad_selection_is_refused(self):
        for kwargs in ({"variants": ("nope",)}, {"budgets": ()}):
            with self.assertRaises(ValueError):
                evaluate("val", 1, 1, (0,), 4, (0.0,), **kwargs)


if __name__ == "__main__":
    unittest.main()
