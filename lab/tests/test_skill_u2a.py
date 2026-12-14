"""U2a: the A practice size and a partially renamed B (some rules replaced)."""

import unittest

from lab import skill_analogy
from lab.skill import OPS, Rule, items, world
from lab.skill_eval import _run_tasks
from lab.skill_tasks import practice, tasks


def observed(index, env, size):
    return [(item, op, env.apply(item, op)) for item, op in practice("val", index, size)]


def source(index, size=128):
    return skill_analogy.learn(observed(index, world("val", index), size))


def changed_ops(env, base):
    return {op for op in range(OPS) if env.rules[op] != base.rules[op]}


class S8IdentityTest(unittest.TestCase):
    def test_k0_and_source_128_matches_the_s8_path(self):
        index, size, seed = 0, 128, 0
        rules, env, truth = source(index), *skill_analogy.permuted_world("val", index)
        observations = observed(index, env, size)
        mapping = skill_analogy.find_renaming(rules, observations)
        self.assertIsNotNone(mapping)
        b_rules, checks = skill_analogy.learn(observations), tasks("val", index, 4, 2, env=env)
        report = skill_analogy.evaluate("val", 1, [size], [seed], count=2,
                                        source_sizes=(128,), replaced=(0,))
        rows = {row["agent"]: row for row in report["results"]
                if row["kind"] == "permuted" and row["experiences_b"] == size}
        for name in ("scratch", "b_only", "analogy", "raw", "oracle", "history", "random"):
            agent = skill_analogy._agent(name, seed, rules, mapping, truth, b_rules)
            for item, op, result in observations:
                agent.observe(item, op, result)
            if hasattr(agent, "prepare"):
                agent.prepare()
            solved = _run_tasks(env, agent, checks, 8, learn=False)[0] / len(checks)
            self.assertEqual(rows[name]["solved"], solved)
        self.assertTrue(rows["analogy"]["mapping"])
        self.assertEqual(set(rows), set(skill_analogy.AGENTS))
        partial = skill_analogy.find_partial_renaming(rules, observations)
        self.assertEqual(partial[0], mapping[0])
        self.assertEqual(partial[1], dict(enumerate(mapping[1])))


class PartialRenamingTest(unittest.TestCase):
    def test_partial_transfer_reads_source_and_observations_only(self):
        recovered = 0
        with self.assertRaises(ValueError):
            skill_analogy.partial_world("val", 0, OPS + 1)
        for index in range(6):
            rules, base = source(index), skill_analogy.permuted_world("val", index)[0]
            env, truth = skill_analogy.partial_world("val", index, 2)
            self.assertEqual({rule.target for rule in env.rules}, set(range(OPS)))
            self.assertTrue(all(rule.condition != rule.target for rule in env.rules))
            self.assertEqual(len(changed_ops(env, base)), 2)
            large = skill_analogy.partial_world("val", index, 4)[0]
            for op in changed_ops(env, base):
                self.assertEqual(env.rules[op], large.rules[op])
            observations = observed(index, env, 48)
            mapping = skill_analogy.find_partial_renaming(rules, observations)
            self.assertIsNotNone(mapping)
            bits, matched = mapping
            for a, b in matched.items():
                self.assertEqual(env.rules[b], Rule(bits[rules[a].condition], rules[a].value,
                                                    bits[rules[a].target]))
            item, fresh = items()[37], skill_analogy.PartialTransferAgent(rules, mapping)
            for b in matched.values():
                self.assertEqual(fresh.predict(item, b), env.apply(item, b))
            for b in set(range(OPS)) - set(matched.values()):
                self.assertIsNone(fresh.predict(item, b))
            if not skill_analogy.correct_transfer(rules, mapping, truth):
                continue
            self.assertIsNone(skill_analogy.correct_transfer(rules, mapping, None))
            self.assertFalse(skill_analogy.correct_transfer(rules, (bits, {}), truth))
            recovered += 1
            self.assertFalse(changed_ops(env, base) & set(matched.values()))
            local = skill_analogy.ModelAgent(0)
            for other, op, result in observations:
                fresh.observe(other, op, result)
                local.observe(other, op, result)
            for b in set(range(OPS)) - set(matched.values()):
                self.assertEqual(fresh.predict(item, b), local.predict(item, b))
        self.assertGreater(recovered, 0)


class EvaluateU2aTest(unittest.TestCase):
    def test_source_and_replaced_axes(self):
        report = skill_analogy.evaluate("val", 1, [32], [0], count=1,
                                        source_sizes=(32, 128), replaced=(0, 2))
        self.assertEqual({row["experiences_a"] for row in report["results"]}, {32, 128})
        self.assertEqual({row["replaced"] for row in report["results"]}, {0, 2})
        self.assertTrue(any(row["agent"] == "partial" for row in report["results"]))
        self.assertEqual(skill_analogy.main(["--out", "/dev/null", "--worlds", "0"]), 2)


if __name__ == "__main__":
    unittest.main()
