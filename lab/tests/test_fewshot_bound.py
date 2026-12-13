"""Per-question bounds and normalization of the lab few-shot evaluator."""

import unittest

from lab.fewshot import Event, FewShotTask, Stream
from lab.fewshot_agents import FullStore
from lab.fewshot_eval import _normalized, best_bound, evaluate

CODE = (1,) + (0,) * 15
STREAM = Stream(codes=(CODE,), good_actions=(2,), repetitions=1, events=(
    Event("experience", code=CODE, action=1, shown=1),
    Event("recall", code=CODE, metric="acquisition", expected=1),
    Event("experience", code=CODE, action=2, shown=2),
    Event("recall", code=CODE, metric="retention", expected=2)))


class _Task:
    """One reward stream where the early question has less history than the end."""

    mode, repetitions = "reward", 1

    def stream(self, split, index):
        return STREAM


class _Scripted(FullStore):
    """Track actions are scripted; every probe answers action 3."""

    planned = (0, 2)

    def reset(self):
        super().reset()
        self._actions = list(self.planned)

    def act(self, observation):
        if observation[27]:
            return 3
        return self._actions.pop(0) if observation[25] else super().act(observation)


class BoundTest(unittest.TestCase):
    def test_malformed_exhausted_history_is_zero(self):
        """Defensive only: the stream generator never produces this history."""
        history = {CODE: [(0, 0), (1, 0), (2, 0), (3, 0)]}
        self.assertEqual(best_bound(history, CODE), 0.0)

    def test_zero_bound_stays_unormalized(self):
        self.assertIsNone(_normalized("retention", 0.0, 0.0))

    def test_unseen_partial_and_rewarded_histories(self):
        self.assertEqual(best_bound({}, CODE), 0.25)
        self.assertAlmostEqual(best_bound({CODE: [(0, 0)]}, CODE), 1.0 / 3.0)
        self.assertEqual(best_bound({CODE: [(0, 0), (1, 1)]}, CODE), 1.0)

    def test_bound_is_taken_at_each_question(self):
        result = evaluate(_Task(), lambda index: _Scripted(0), "val", 1)
        self.assertAlmostEqual(result["bound"]["acquisition"], 1.0 / 3.0)
        self.assertAlmostEqual(result["bound"]["retention"], 1.0)
        self.assertAlmostEqual(result["bound_history"], 1.0)
        self.assertIsNone(result["normalized"]["acquisition"])

    def test_ideal_memory_agent_normalizes_to_one(self):
        result = evaluate(FewShotTask("reward", 4), lambda index: FullStore(index), "val", 200)
        for metric in ("acquisition", "retention"):
            self.assertAlmostEqual(result["normalized"][metric], 1.0, delta=0.15)
            self.assertAlmostEqual(result["bound"][metric], result["bound_history"])

    def test_real_stream_bound_matches_the_end(self):
        for repetitions in (1, 2, 4):
            result = evaluate(FewShotTask("reward", 4, repetitions),
                              lambda index: FullStore(index), "val", 5)
            for metric in ("acquisition", "retention"):
                self.assertAlmostEqual(result["bound"][metric], result["bound_history"])

    def test_shown_bound_and_choice_are_certain(self):
        result = evaluate(FewShotTask("shown", 4), lambda index: FullStore(index), "val", 20)
        self.assertEqual(result["bound"]["unseen"], 0.25)
        self.assertIsNone(result["normalized"]["unseen"])
        self.assertEqual(result["bound"]["retention"], 1.0)
        self.assertIsNotNone(result["choice"])
        self.assertEqual(result["choice"], 1.0)
        self.assertEqual(result["bound"]["choice"], 1.0)
