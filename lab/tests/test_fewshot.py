"""Acceptance tests for the fs1 few-shot pilot: generator, agents and evaluation."""

from __future__ import annotations

import unittest

from lab import fewshot as f
from lab.env import SPLITS, derive_seed
from lab.fewshot_agents import FullStore
from lab.fewshot_eval import evaluate

def _decode(bits):
    return int("".join(str(bit) for bit in bits), 2)

class GeneratorTest(unittest.TestCase):
    def test_determinism_layout_and_codes(self):
        task = f.FewShotTask("shown", 4)
        self.assertEqual(task.stream("val", 3), task.stream("val", 3))
        self.assertNotEqual(task.stream("val", 3), task.stream("val", 4))
        stream = task.stream("val", 0)
        self.assertEqual(len(set(stream.codes)), 4)
        self.assertEqual(f.OBSERVATION, 30)
        self.assertEqual([len(f.object_obs(stream.codes[0])),
                          len(f.consequence_obs(stream.codes[0], 1, 1)),
                          len(f.recall_obs(stream.codes[0]))], [30, 30, 30])
        first, second, decision = f.choice_obs(stream.codes[0], stream.codes[1], 2)
        self.assertEqual((first[28], second[28], decision[29]), (1, 1, 1))
        self.assertEqual(decision[21:25], (0, 0, 1, 0))
        found = {split: set() for split in SPLITS}
        for split in SPLITS:
            for index in range(10):
                found[split] |= set(f.FewShotTask("shown", 8).stream(split, index).codes)
        self.assertFalse(found["train"] & found["val"] or found["val"] & found["test"]
                         or found["train"] & found["test"])
        for split in SPLITS:
            for bits in list(found[split])[:5]:
                self.assertEqual(derive_seed("fewshot-code", _decode(bits)) % 3, SPLITS.index(split))

    def test_test_split_needs_an_experiment(self):
        task = f.FewShotTask("shown", 4)
        self.assertRaises(ValueError, evaluate, task, lambda index: FullStore(index), "test", 1)
        for arguments in (("nope", 4), ("shown", 0), ("reward", 4, 1, True)):
            self.assertRaises(ValueError, f.FewShotTask, *arguments)
        self.assertRaises(ValueError, task.stream, "nope", 0)

class ChoiceTest(unittest.TestCase):
    def test_choice_has_one_correct_answer_and_a_balanced_position(self):
        positions = {0: 0, 1: 0}
        task = f.FewShotTask("shown", 8)
        for index in range(200):
            stream = task.stream("val", index)
            actions = dict(zip(stream.codes, stream.good_actions))
            for event in stream.events:
                if event.kind == "choice":
                    matches = [int(actions[event.code] == event.action),
                               int(actions[event.second] == event.action)]
                    self.assertEqual(sum(matches), 1)
                    self.assertEqual(event.expected, matches[1])
                    positions[event.expected] += 1
        seen = sum(positions.values())
        self.assertGreater(seen, 150)
        self.assertGreater(min(positions.values()), seen * 0.35)

class _Logging(FullStore):
    def __init__(self, seed=0):
        self.log = []
        super().__init__(seed)

    def reset(self):
        super().reset()
        self.log = []

    def act(self, observation):
        self.log.append(observation)
        return super().act(observation)

class ProbeTest(unittest.TestCase):
    def test_questions_do_not_change_the_original_agent(self):
        task = f.FewShotTask("shown", 4, repetitions=2)
        runs = []
        for probe in (True, False):
            agents = []

            def factory(index):
                agent = _Logging(index)
                agents.append(agent)
                return agent

            evaluate(task, factory, "val", 4, probes=probe)
            runs.append(agents)
        self.assertEqual([agent.log for agent in runs[0]], [agent.log for agent in runs[1]])
        self.assertTrue(all(observation[27:30] == (0, 0, 0)
                            for agent in runs[0] for observation in agent.log))

class AgentTest(unittest.TestCase):
    def test_full_store_shown_and_unseen(self):
        result = evaluate(f.FewShotTask("shown", 4), lambda index: FullStore(index), "val", 200)
        self.assertEqual((result["acquisition"], result["retention"], result["choice"]),
                         (1.0, 1.0, 1.0))
        self.assertTrue(0.15 < result["unseen"] < 0.35)

    def test_shuffled_is_at_chance(self):
        result = evaluate(f.FewShotTask("shown", 4, shuffled=True),
                          lambda index: FullStore(index), "val", 600)
        self.assertTrue(0.2 < result["retention"] < 0.3)
        self.assertTrue(0.4 < result["choice"] < 0.6)

if __name__ == "__main__":
    unittest.main()
