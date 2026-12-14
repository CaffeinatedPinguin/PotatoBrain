"""S8 analogy: renamed worlds, unique renaming recovery and the damage control."""

import unittest

from lab import skill_analogy
from lab.skill import OPS, Rule, items, world
from lab.skill_agents import ModelAgent
from lab.skill_tasks import practice


def learn(index):
    hidden = world("val", index)
    found = skill_analogy.candidates([(item, op, hidden.apply(item, op))
                                      for item, op in practice("val", index, 128)])
    return {op: next(iter(rules)) for op, rules in found.items()}


def seen(env, index, count):
    return [(item, op, env.apply(item, op)) for item, op in practice("val", index, count)]


class RenamingTest(unittest.TestCase):
    def test_permuted_world_is_a_renaming_and_the_search_recovers_it(self):
        recovered = 0
        for index in range(3):
            (env, (bits, ops)), rules = skill_analogy.permuted_world("val", index), learn(index)
            self.assertEqual([env.rules[ops[a]] for a in range(OPS)],
                             [Rule(bits[r.condition], r.value, bits[r.target])
                              for r in world("val", index).rules])
            found = skill_analogy.find_renaming(rules, seen(env, index, 48))
            if found is not None:
                recovered += 1
                self.assertEqual(found, (bits, ops))
                agent = skill_analogy.TransferAgent(rules, found)
                for item in items()[::37]:
                    for op in range(OPS):
                        self.assertEqual(agent.predict(item, op), env.apply(item, op))
        self.assertGreater(recovered, 0)

    def test_ambiguity_and_the_unrelated_world_are_refused(self):
        rules, (env, _) = learn(0), skill_analogy.permuted_world("val", 0)
        self.assertIsNone(skill_analogy.find_renaming(rules, seen(env, 0, 8)))
        self.assertIsNone(skill_analogy.find_renaming(rules, seen(world("val", 100), 0, 48)))

    def test_without_a_renaming_only_the_local_model_is_used(self):
        rules, (env, _) = learn(0), skill_analogy.permuted_world("val", 0)
        local, transfer = ModelAgent(0), skill_analogy.TransferAgent(rules, None)
        for item, op, result in seen(env, 0, 16):
            local.observe(item, op, result)
            transfer.observe(item, op, result)
        local.prepare()
        transfer.prepare()
        self.assertEqual([transfer.predict(item, op) for item in items()[:64] for op in range(OPS)],
                         [local.predict(item, op) for item in items()[:64] for op in range(OPS)])

    def test_b_only_rules_come_from_b_observations(self):
        env, _ = skill_analogy.permuted_world("val", 0)
        rules = skill_analogy.learn(seen(env, 0, 48))
        self.assertIsNotNone(rules)
        agent = skill_analogy.TransferAgent(rules, skill_analogy.IDENTITY)
        for item in items()[::53]:
            for op in range(OPS):
                self.assertEqual(agent.predict(item, op), env.apply(item, op))

    def test_evaluate_freezes_both_worlds_and_refuses_test(self):
        report = skill_analogy.evaluate("val", 2, [8], [0], count=1)
        self.assertEqual({row["kind"] for row in report["results"]}, {"permuted", "unrelated"})
        self.assertTrue(all(row["test_observations"] == 0 for row in report["results"]))
        self.assertTrue(all(row["decisions"] <= 2 * 4 * 1 for row in report["results"]))
        self.assertEqual({entry["agent"] for entry in report["summary"]},
                         set(skill_analogy.AGENTS))
        with self.assertRaises(ValueError):
            skill_analogy.evaluate("test", 1, [8], [0])
