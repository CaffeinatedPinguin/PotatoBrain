"""Reward-mode regression: question terms use the seeded action and expected reward."""

import random
import unittest

from lab.env import derive_seed
from lab.fewshot import ACTIONS, FewShotTask

try:
    import torch
    from training import fs_data, fs_model
except ImportError:  # the runtime image has NumPy only
    torch = None


@unittest.skipIf(torch is None, "the offline trainer needs torch")
class RewardTermsTest(unittest.TestCase):
    def test_question_term_uses_seeded_action_and_expected_reward(self):
        stream = FewShotTask("reward", 4, 1).stream("train", 0)
        actions = [fs_data.experience_actions(stream, "train", 0)]
        data = fs_data.batch([fs_data.linearize(stream, "reward")], "reward", actions)
        torch.manual_seed(0)
        logits, answers, _ = fs_model.run(fs_model.FsNet(False), data)
        terms = fs_model.reward_terms(data, logits, answers, "train")
        self.assertEqual(len(terms), len(data.experiences)
                         + sum(metric != "unseen" for _, metric, *_ in answers))
        for (_, _, expected, logit, index, number), (term_logit, term_reward) in zip(
                [item for item in answers if item[1] != "unseen"],
                terms[len(data.experiences):]):
            action = random.Random(derive_seed("fs-question", "train", index, number)).randrange(
                ACTIONS)
            torch.testing.assert_close(term_logit, logit[action])
            self.assertEqual(float(term_reward), float(action == expected))
