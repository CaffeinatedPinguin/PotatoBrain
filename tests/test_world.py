"""World rules, tested with a stub brain so they do not depend on the owner's code."""

import random
import unittest
from unittest import mock

from sim import brain, config
from sim.world import JEDZ, PRACUJ, Citizen, World


class ScriptedRng:
    """Returns the given numbers in order from random()."""

    def __init__(self, values):
        self.values = list(values)

    def random(self):
        return self.values.pop(0)


def stub_brain(probs, learn=None):
    """Patch the owner's brain: fixed probabilities, and learn recorded (or ignored)."""
    return mock.patch.multiple(
        brain,
        forward=lambda w, b, x: [0.0, 0.0, 0.0],
        softmax=lambda scores: list(probs),
        learn=learn or (lambda *args: None),
    )


def one_citizen_world(granary=10.0, storm_hours_left=0, glod=0.5, zmeczenie=0.2, strach=0.0):
    c = Citizen(0, "Bartek", False, [[0.0] * 4 for _ in range(3)], [0.0] * 3, glod, zmeczenie, strach)
    return World(0, granary, storm_hours_left, [c])


class WorldRules(unittest.TestCase):
    def test_lightning_scares_a_worker_and_is_punished_and_chronicled(self):
        learn = mock.Mock()
        world = one_citizen_world(storm_hours_left=3)
        with stub_brain([1.0, 0.0, 0.0], learn):
            result = world.step(ScriptedRng([0.5, 0.1]))  # action draw, then lightning hit

        self.assertGreater(world.citizens[0].strach, 0.5)
        _, _, inputs, _, action, reward, _ = learn.call_args.args
        self.assertEqual(inputs[3], 1.0)
        self.assertEqual(action, PRACUJ)
        self.assertLess(reward, 0)
        self.assertEqual([e["kind"] for e in result["events"]], ["piorun"])
        self.assertIn("piorun", result["events"][0]["text"])

    def test_eating_from_an_empty_granary_changes_nothing_but_hunger_drift(self):
        world = one_citizen_world(granary=0.0, glod=0.5)
        with stub_brain([0.0, 0.0, 1.0]):
            result = world.step(ScriptedRng([0.9, 0.5]))  # no storm, then action draw

        self.assertAlmostEqual(world.citizens[0].glod, 0.5 + config.HUNGER_PER_HOUR)
        self.assertEqual(world.last_decisions[0]["action"], JEDZ)
        self.assertEqual(world.last_decisions[0]["outcome"], "pusty_spichlerz")
        self.assertEqual([e["kind"] for e in result["events"]], ["spichlerz_pusty"])

    def test_work_fills_the_granary_and_pays_a_wage(self):
        world = one_citizen_world(granary=5.0)
        with stub_brain([1.0, 0.0, 0.0]):
            world.step(ScriptedRng([0.9, 0.5]))

        self.assertGreater(world.granary, 5.0)
        self.assertGreater(world.last_decisions[0]["parts"]["zaplata"], 0)

    def test_saved_world_continues_exactly_like_the_original(self):
        with stub_brain([0.3, 0.3, 0.4]):
            original = World.new(random.Random(7))
            original.step(random.Random(1))
            restored = World.from_dict(original.to_dict())
            original.step(random.Random(2))
            restored.step(random.Random(2))

        self.assertEqual(original.to_dict(), restored.to_dict())


if __name__ == "__main__":
    unittest.main()
