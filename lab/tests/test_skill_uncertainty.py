"""P5 uncertainty: one ambiguous operation, two known hypotheses and two error costs."""

import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from lab import skill_uncertainty as su
from lab.skill_tasks import shortest_path


def _run(player, model, task):
    item, actions = task.start, []
    while len(actions) < task.limit and item != task.goal:
        op = player.act(item, task.goal)
        actions.append(op)
        result = model.apply(item, op)
        player.observe(item, op, result)
        item = result
    return actions, item == task.goal


class WorldTest(unittest.TestCase):
    def test_one_ambiguous_operation_two_step_tasks_shared_by_cost(self):
        for index in range(10):
            op, hypotheses, (first, second) = su.pair("val", index)
            differing = [o for o in range(su.OPS) if first.rules[o] != second.rules[o]]
            self.assertEqual(differing, [op])
            self.assertEqual(first.rules[op].condition, second.rules[op].condition)
            self.assertEqual(first.rules[op].target, second.rules[op].target)
            self.assertEqual({hypotheses[0].value, hypotheses[1].value}, {0, 1})
            cheap = su.tasks("val", index, "cheap", 3)
            expensive = su.tasks("val", index, "expensive", 3)
            self.assertEqual([(t.start, t.goal) for t in cheap],
                             [(t.start, t.goal) for t in expensive])
            self.assertEqual((len(cheap), len(expensive)), (3, 3))
            self.assertEqual({t.limit for t in cheap}, {2 + su.SLACK["cheap"]})
            self.assertEqual({t.limit for t in expensive}, {2 + su.SLACK["expensive"]})
            for task in cheap + expensive:
                paths = [shortest_path(model, task.start, task.goal)
                         for model in (first, second)]
                self.assertTrue(all(path is not None and len(path) == 2 for path in paths))
                self.assertNotEqual(paths[0][0], paths[1][0])

    def test_the_test_split_is_refused(self):
        with self.assertRaises(ValueError):
            su.evaluate("test", "cheap", 1, 1, (0,))


class SecrecyTest(unittest.TestCase):
    def test_play_gives_the_learners_both_models_for_either_variant(self):
        _, _, models = su.pair("val", 0)
        task = su.tasks("val", 0, "expensive", 1)[0]
        for name, cls in (("most_likely", "MostLikelyAgent"), ("informative", "InformativeAgent")):
            for true in (0, 1):
                with mock.patch.object(su, cls, wraps=getattr(su, cls)) as built:
                    su.play(name, models, true, task)
                self.assertIs(built.call_args.args[0], models)

    def test_without_uncertainty_the_agents_are_identical(self):
        for index in range(5):
            _, _, models = su.pair("val", index)
            task = su.tasks("val", index, "cheap", 1)[0]
            runs = [_run(cls((models[0], models[0]), 0), models[0], task)
                    for cls in (su.MostLikelyAgent, su.InformativeAgent)]
            self.assertEqual(runs[0], runs[1])
            self.assertTrue(runs[0][1])


class ScreeningTest(unittest.TestCase):
    def test_the_two_costs_separate_the_strategies(self):
        reports = {}
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        for cost in su.COSTS:
            output = Path(scratch.name) / f"p5-uncertainty-{cost}.json"
            self.assertEqual(su.main(["--split", "val", "--cost", cost, "--worlds", "30",
                                      "--tasks", "4", "--seeds", "0,1", "--commit", "local",
                                      "--dirty", "yes", "--image", "python:3.13.18-slim",
                                      "--out", str(output)]), 0)
            reports[cost] = json.loads(output.read_text(encoding="utf-8"))
        rows = {(row["cost"], row["agent"]): row for report in reports.values()
                for row in report["results"]}
        for key in (("cheap", "most_likely"), ("cheap", "informative"), ("cheap", "knows"),
                    ("expensive", "informative"), ("expensive", "knows")):
            self.assertEqual(rows[key]["solved"], 1.0, key)
        self.assertLess(rows[("expensive", "most_likely")]["solved"], 1.0)
        self.assertLess(rows[("cheap", "most_likely")]["steps"],
                        rows[("cheap", "informative")]["steps"])
        self.assertEqual((rows[("cheap", "most_likely")]["info"],
                          rows[("cheap", "informative")]["info"]), (0.0, 1.0))
        self.assertEqual(reports["cheap"]["worlds"], 30)
