"""S5 dependency world: two partial goals share a resource, so one order costs extra steps."""

import unittest

from lab import skill_agents, skill_eval
from lab.skill import BITS, OPS, items
from lab.skill_dependency import (DEPENDENCY_DEPTH, consumer_first_depth, dependency_ops,
                                  dependency_practice, dependency_read_bits, dependency_roles,
                                  dependency_tasks, dependency_world)
from lab.skill_tasks import shortest_paths


def _order(env, index, task):
    roles, ops = dependency_roles("val", index), dependency_ops("val", index)
    return consumer_first_depth(env, task.start, task.goal, ops[roles.consumer],
                                ops[2], ops[1 - roles.consumer])


class OrderTest(unittest.TestCase):
    def test_dependent_tasks_block_the_bad_order_and_cost_two_steps(self):
        checked = 0
        for index in range(10):
            env, ops = dependency_world("val", index), dependency_ops("val", index)
            roles = dependency_roles("val", index)
            for task in dependency_tasks("val", index, DEPENDENCY_DEPTH, 4):
                checked += 1
                self.assertTrue(all(len(path) == DEPENDENCY_DEPTH and path[-1] == ops[2]
                                    for path in shortest_paths(env, task.start, task.goal)))
                bad = env.apply(env.apply(task.start, ops[roles.consumer]), ops[2])
                self.assertNotEqual(env.apply(bad, ops[1 - roles.consumer]), task.goal)
                self.assertEqual(_order(env, index, task), DEPENDENCY_DEPTH + 2)
        self.assertGreater(checked, 0)

    def test_control_reaches_the_goal_in_either_order_and_seeds_both_directions(self):
        checked, directions = 0, set()
        for index in range(20):
            roles, ops = dependency_roles("val", index), dependency_ops("val", index)
            directions.add(roles.consumer)
            self.assertEqual({roles.resource, *roles.goals, roles.sensor, roles.inert,
                              *roles.spare}, set(range(BITS)))
            self.assertEqual(sorted(ops), list(range(OPS)))
            env = dependency_world("val", index, True)
            self.assertEqual(env.rules[ops[0]].condition, roles.sensor)
            for task in dependency_tasks("val", index, DEPENDENCY_DEPTH, 4, True):
                checked += 1
                self.assertEqual(_order(env, index, task), DEPENDENCY_DEPTH)
                bad = env.apply(env.apply(task.start, ops[roles.consumer]), ops[2])
                self.assertEqual(env.apply(bad, ops[1 - roles.consumer]), task.goal)
        self.assertEqual(directions, {0, 1})
        self.assertGreater(checked, 0)

    def test_starts_differ_from_practice_in_read_bits_and_practice_is_a_prefix(self):
        for control in (False, True):
            for index in range(10):
                read = dependency_read_bits("val", index, control)
                pairs = dependency_practice("val", index, 96, control)
                self.assertEqual(dependency_practice("val", index, 16, control), pairs[:16])
                for task in dependency_tasks("val", index, DEPENDENCY_DEPTH, 4, control):
                    self.assertNotIn(task.start, {item for item, _ in pairs})
                    self.assertTrue(all(any(item[bit] != task.start[bit] for bit in read)
                                        for item, _ in pairs))


class AgentsTest(unittest.TestCase):
    def test_learned_agents_start_empty_and_ideal_agents_are_explicit_oracles(self):
        env, item = dependency_world("val", 0), items()[1]
        for cls in (skill_agents.ModelAgent, skill_agents.OneStepAgent):
            self.assertIsNone(cls(0).predict(item, 0))
        self.assertEqual(skill_agents.IdealAgent(env, 0).predict(item, 0), env.apply(item, 0))
        self.assertFalse(hasattr(skill_agents.IdealOneStepAgent(env, 0), "nodes"))

    def test_evaluator_wires_the_dependency_variants_and_learning(self):
        report = skill_eval.evaluate("val", 2, 4, [DEPENDENCY_DEPTH], [16], ["model", "ideal"],
                                     seeds=(0,), variant="dependency", frozen=True)
        self.assertEqual(report["task_checks"][str(DEPENDENCY_DEPTH)]["consumer_first_longer"], 1.0)
        row = next(row for row in report["results"] if row["agent"] == "model")
        self.assertIsNotNone(row["solved_learning"])
        practice = row["real_experiences"]["practice"]
        self.assertEqual(practice, 16 * 2)
        self.assertGreater(row["learning_actions"], 0)
        self.assertEqual(row["learning_experiences"], practice + row["learning_actions"])
        free = skill_eval.evaluate("val", 2, 4, [DEPENDENCY_DEPTH], [16], ["model"],
                                   seeds=(0,), variant="dependency_free", frozen=True)
        self.assertEqual(free["task_checks"][str(DEPENDENCY_DEPTH)]["consumer_first_longer"], 0.0)


if __name__ == "__main__":
    unittest.main()
