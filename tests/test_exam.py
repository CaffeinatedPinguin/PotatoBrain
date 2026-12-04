"""The intelligence exam, tested with a stub brain so it never depends on the owner's code."""

import math
import random
import unittest
from unittest import mock

from sim import exam
from sim.world import Citizen


def softmax(scores):
    top = max(scores)
    values = [math.exp(score - top) for score in scores]
    total = sum(values)
    return [value / total for value in values]


def forward(weights, biases, inputs):
    return [sum(w * x for w, x in zip(row, inputs)) + b for row, b in zip(weights, biases)]


class FakeBrain:
    forward = staticmethod(forward)
    softmax = staticmethod(softmax)


def citizen(weights, biases, cid=0):
    return Citizen(cid, "Ania", True, weights, biases, 0.2, 0.2, 0.0)


ZERO_WEIGHTS = [[0.0] * 4 for _ in range(3)]
ZERO_BIASES = [0.0] * 3


class ExamTasks(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(exam, "brain", FakeBrain)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_tasks_are_the_five_polish_tasks_in_fixed_order(self):
        tasks = exam.tasks()
        self.assertEqual([t["key"] for t in tasks], [
            "glodny_jedz", "zmeczony_odpoczywa", "przestraszony_odpoczywa",
            "burza_nie_pracuje", "spokojny_pracuje"])
        self.assertEqual([t["action"] for t in tasks], [2, 1, 1, 0, 0])
        self.assertEqual([t["avoid"] for t in tasks], [False, False, False, True, False])
        self.assertEqual(tasks[2]["inputs"], [0.2, 0.2, 0.8, 1.0])
        self.assertEqual(tasks[2]["label"], "przestraszony w burzy → odpoczywa")

    def test_equal_chances_give_the_computed_baseline_of_40(self):
        result = exam.citizen(citizen(ZERO_WEIGHTS, ZERO_BIASES))
        self.assertAlmostEqual(result["score"], 40.0)
        self.assertAlmostEqual(result["tasks"][0], 100.0 / 3.0)
        self.assertAlmostEqual(result["tasks"][3], 200.0 / 3.0)
        self.assertAlmostEqual(exam.baseline(), 40.0)

    def test_hunger_favours_eating_and_a_storm_favours_not_working(self):
        weights = [[0.0] * 4 for _ in range(3)]
        weights[2][0] = 4.0  # JEDZ follows hunger
        weights[0][3] = 4.0  # PRACUJ follows storm
        result = exam.citizen(citizen(weights, ZERO_BIASES))

        self.assertGreater(result["tasks"][0], result["tasks"][4])
        storm_inputs = [0.2, 0.2, 0.0, 1.0]
        p_work = softmax(forward(weights, ZERO_BIASES, storm_inputs))[0]
        self.assertAlmostEqual(result["tasks"][3], (1.0 - p_work) * 100.0)

    def test_exam_changes_no_brain_state_and_draws_no_random_numbers(self):
        weights = [[0.1, -0.2, 0.3, -0.4], [0.5, 0.0, -0.1, 0.2], [-0.3, 0.4, 0.1, 0.0]]
        biases = [0.5, -0.1, 0.0]
        person = citizen(weights, biases)
        before = person.to_dict()
        random_state = random.getstate()

        exam.citizen(person)
        exam.sample(7, [person])

        self.assertEqual(person.to_dict(), before)
        self.assertEqual(random.getstate(), random_state)

    def test_village_sample_averages_citizens_and_tasks(self):
        people = [citizen(ZERO_WEIGHTS, ZERO_BIASES, 0), citizen(ZERO_WEIGHTS, ZERO_BIASES, 1)]
        result = exam.sample(9, people)

        self.assertEqual(result["tick"], 9)
        self.assertAlmostEqual(result["score"], 40.0)
        self.assertEqual(len(result["tasks"]), 5)
        self.assertAlmostEqual(result["tasks"][3], 200.0 / 3.0)
        self.assertEqual([p["id"] for p in result["citizens"]], [0, 1])


if __name__ == "__main__":
    unittest.main()
