"""Acceptance tests for S1: a general feature model for the skill world."""

from __future__ import annotations

import random
import time
import unittest

from lab.skill import OPS, Item, World, items, practice_items, world
from lab.skill_model import FeatureModelAgent


def _flip(item: Item, bit: int) -> Item:
    return item[:bit] + (1 - item[bit],) + item[bit + 1:]


def _train(index: int, count: int) -> FeatureModelAgent:
    hidden = world("val", index)
    pairs = [(item, op) for item in sorted(practice_items("val", index)) for op in range(OPS)]
    random.Random(7000 + index).shuffle(pairs)
    agent = FeatureModelAgent(index)
    for item, op in pairs[:count]:
        agent.observe(item, op, hidden.apply(item, op))
    return agent


def _score(index: int, agent: FeatureModelAgent, hidden: World) -> tuple[int, int]:
    practice = practice_items("val", index)
    correct = total = 0
    for item in items():
        if item in practice:
            continue
        for op in range(OPS):
            total += 1
            correct += int(agent.predict(item, op) == hidden.apply(item, op))
    return correct, total


class GeneralizationTest(unittest.TestCase):
    def test_held_out_accuracy_beats_no_change_and_grows_with_n(self) -> None:
        scores = []
        for count in (16, 64, 256, 1024):
            correct = total = 0
            for index in (0, 1, 2):
                hidden = world("val", index)
                held = _score(index, _train(index, count), hidden)
                correct, total = correct + held[0], total + held[1]
            scores.append(correct / total)
        baseline = sum(
            (world("val", index).apply(item, op) == item) / 1024
            for index in (0, 1, 2)
            for item in items() if item not in practice_items("val", index)
            for op in range(OPS)) / 3
        self.assertGreater(scores[-1], baseline + 0.3)
        self.assertGreater(scores[-1], scores[0] + 0.05)
        self.assertGreaterEqual(scores[-1], scores[-2])


class ContractTest(unittest.TestCase):
    def test_unknown_seen_pairs_and_confidence(self) -> None:
        hidden = world("val", 0)
        agent = FeatureModelAgent(0)
        self.assertIsNone(agent.predict(items()[0], 0))
        observed = [(items()[op], op, hidden.apply(items()[op], op)) for op in range(OPS)]
        for item, op, result in observed:
            agent.observe(item, op, result)
        for item, op, result in observed:
            self.assertEqual(agent.predict(item, op), result)
        cautious = FeatureModelAgent(0, confidence=3)
        cautious.observe(items()[0], 0, hidden.apply(items()[0], 0))
        self.assertEqual(cautious.predict(items()[0], 0), hidden.apply(items()[0], 0))
        self.assertIsNone(cautious.predict(items()[-1], 0))
        for other in items()[1:3]:
            cautious.observe(other, 0, hidden.apply(other, 0))
        self.assertIsNotNone(cautious.predict(items()[-1], 0))


class CorrectionTest(unittest.TestCase):
    def test_refuted_prediction_is_corrected_and_not_repeated(self) -> None:
        agent = FeatureModelAgent(0)
        for item in items():
            if item[0] == 0:
                agent.observe(item, 0, _flip(item, 0))
        probe = next(item for item in items() if item[0] == 1)
        self.assertEqual(agent.predict(probe, 0), _flip(probe, 0))
        agent.observe(probe, 0, probe)
        self.assertEqual(agent.predict(probe, 0), probe)
        self.assertTrue(all(agent.act(probe, _flip(probe, 1)) != 0 for _ in range(8)))


class DeterminismTest(unittest.TestCase):
    def test_same_seed_and_observations_give_same_behaviour(self) -> None:
        index, hidden = 1, world("val", 1)
        first, second = _train(index, 128), _train(index, 128)
        state = next(item for item in items() if item not in practice_items("val", index))
        goal = _flip(state, 2)
        for _ in range(8):
            op = first.act(state, goal)
            self.assertEqual(op, second.act(state, goal))
            result = hidden.apply(state, op)
            first.observe(state, op, result)
            second.observe(state, op, result)
            state = result


_TWO_BIT = (
    (0, 1, 5, "and"), (2, 3, 4, "and"), (4, 5, 7, "xor"), (6, 7, 0, "xor"),
    (1, 3, 2, "and"), (0, 7, 6, "xor"), (2, 5, 3, "and"), (1, 6, 4, "xor"),
)


def _two_bit(item: Item, op: int) -> Item:
    a, b, target, kind = _TWO_BIT[op]
    if kind == "and":
        change = item[a] == 1 and item[b] == 0
    else:
        change = (item[a] == 1) != (item[b] == 1)
    return _flip(item, target) if change else item


class OutsideFamilyTest(unittest.TestCase):
    def test_rules_depending_on_two_bits_are_learned(self) -> None:
        practice = frozenset(random.Random(4242).sample(items(), 128))
        agent = FeatureModelAgent(0)
        for item in sorted(practice):
            for op in range(OPS):
                agent.observe(item, op, _two_bit(item, op))
        correct = total = 0
        for item in items():
            if item in practice:
                continue
            for op in range(OPS):
                total += 1
                correct += int(agent.predict(item, op) == _two_bit(item, op))
        self.assertGreaterEqual(correct / total, 0.99)


class CostTest(unittest.TestCase):
    def test_full_planning_budget_is_fast(self) -> None:
        agent = _train(0, 256)
        start, goal = items()[3], tuple(2 for _ in items()[3])
        began = time.perf_counter()
        self.assertIsNone(agent.plan(start, goal))
        self.assertLess(time.perf_counter() - began, 0.1)
