"""P4 failure memory: counted suppression, its lifting, the shared protocol and the control."""

import unittest

from lab import skill_failure
from lab.skill import OPS, items, world
from lab.skill_agents import ModelAgent
from lab.skill_tasks import practice


def _trained(seed=0, count=16):
    env, base, general = world("val", 0), ModelAgent(seed), skill_failure.GeneralFailureAgent(seed)
    for item, op in practice("val", 0, count):
        result = env.apply(item, op)
        base.observe(item, op, result); general.observe(item, op, result)
    base.prepare(); general.prepare()
    return env, base, general


class GeneralFailureTest(unittest.TestCase):
    def test_suppression_is_lifted_by_confirmations(self):
        _, base, general = _trained()
        unseen = [(item, op) for item in items() for op in range(OPS)
                  if item not in base._results.get(op, {}) and base.predict(item, op) is not None]
        item, op = unseen[0]
        predicted = base.predict(item, op)
        general.record(item, op, predicted, tuple(1 - bit for bit in predicted))
        pattern = skill_failure._flips(item, predicted)
        other = next((candidate for candidate in items()
                      if candidate != item and candidate not in base._results.get(op, {})
                      and base.predict(candidate, op) is not None
                      and skill_failure._flips(candidate, base.predict(candidate, op)) == pattern),
                     item)
        self.assertIsNotNone(base.predict(other, op))
        self.assertIsNone(general.predict(other, op))
        general.record(other, op, base.predict(other, op), base.predict(other, op))
        self.assertEqual(general.predict(other, op), base.predict(other, op))


class EvaluationTest(unittest.TestCase):
    def test_variants_get_the_same_tasks_and_practice(self):
        report = skill_failure.evaluate("val", 2, 2, [4], [8], [0, 1])
        by_seed = {}
        for row in report["results"]:
            by_seed.setdefault(row["seed"], {})[row["agent"]] = row
        for rows in by_seed.values():
            replan, general = rows["replan"], rows["general"]
            self.assertEqual(replan["tasks"], general["tasks"])
            self.assertEqual(replan["experiences"] - replan["decisions"],
                             general["experiences"] - general["decisions"])

    def test_the_current_agent_repeats_an_error_and_the_control_solves_all(self):
        report = skill_failure.evaluate("val", 8, 4, [4], [8], [0])
        rows = {row["agent"]: row for row in report["results"]}
        self.assertGreater(rows["replan"]["errors"], 0)
        self.assertGreater(rows["replan"]["repeated"], 0)
        self.assertGreater(rows["general"]["memory"], 0)
        self.assertGreater(rows["general"]["suppressed"], 0)
        self.assertEqual(rows["ideal"]["solved"], 1.0)


if __name__ == "__main__":
    unittest.main()
