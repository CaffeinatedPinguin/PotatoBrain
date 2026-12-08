"""Tests for the few-shot data linearization, memory rule and networks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab.fewshot import FewShotTask
from training import fs_data, fs_run

try:
    import torch

    from training import fs_model

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False


def _code(bit):
    code = np.zeros(fs_data.CODE, np.float32)
    code[bit] = 1.0
    return code


def _manual(net, data):
    """The same steps one at a time, on a cloned state, without the batched helper."""
    ticks, size, _ = data.observations.shape
    memory = fs_data.Memory(size, net.slots) if net.memory else None
    state = torch.zeros(size, fs_model.HIDDEN)
    answers = []

    def ask(position):
        for kind in ("action", "choice"):
            group = [item for item in data.questions if item[1] == position and item[5] == kind]
            if not group:
                continue
            index = torch.as_tensor([item[0] for item in group])
            hidden = state.index_select(0, index).clone()
            for number in range(len(group[0][2])):
                view = None
                if net.memory:
                    codes, values, mask = memory.view(position)
                    view = (codes[index.numpy()], values[index.numpy()], mask[index.numpy()])
                (action, choice), hidden = net.step(
                    np.stack([item[2][number] for item in group]), hidden, view)
            logits = choice if kind == "choice" else action
            for row, item in enumerate(group):
                answers.append((kind, item[4], item[3], logits[row]))

    for tick in range(ticks + 1):
        ask(tick)
        if tick < ticks:
            view = memory.view(tick) if net.memory else None
            (_, _), state = net.step(data.observations[tick], state, view)
            if net.memory and data.write[tick].any():
                memory.write(data.write[tick], data.codes[tick], data.actions[tick],
                             data.rewards[tick], tick)
    return answers, state


class DataTest(unittest.TestCase):
    def test_memory_write_refresh_eviction_and_read_before_write(self):
        memory = fs_data.Memory(1, slots=2)
        a, b, c = _code(0), _code(1), _code(2)
        selected = np.array([True])
        memory.write(selected, a[None], np.array([1]), np.array([1.0]), 0)
        self.assertFalse(memory.view(0)[2].any())
        _, values, mask = memory.view(1)
        self.assertEqual(mask.tolist(), [[True, False]])
        self.assertEqual(values[0, 0].tolist(), [0, 1, 0, 0, 0, 0, 0, 0])
        memory.write(selected, b[None], np.array([2]), np.array([0.0]), 2)
        self.assertEqual(memory.view(3)[1][0, 1].tolist(), [0, 0, 0, 0, 0, 0, 1, 0])
        memory.write(selected, a[None], np.array([3]), np.array([1.0]), 3)
        self.assertEqual(memory.tick[0, 0], 3)
        self.assertEqual(memory.values[0, 0].tolist(), [0, 0, 0, 1, 0, 0, 0, 0])
        self.assertEqual(memory.view(3)[2].tolist(), [[False, True]])
        memory.write(selected, c[None], np.array([1]), np.array([1.0]), 4)
        self.assertEqual(memory.tick.tolist(), [[3, 4]])
        self.assertEqual(memory.codes[0, 1].tolist(), c.tolist())

    def test_test_split_is_refused(self):
        task = FewShotTask("reward", 4, 1)
        with self.assertRaises(ValueError):
            fs_data.stream(task, "test", 0)
        with tempfile.TemporaryDirectory() as directory:
            code = fs_run.main(["--mode", "shown", "--arm", "z", "--seed", "0", "--updates", "1",
                                "--split", "test", "--out", directory])
            self.assertNotEqual(code, 0)
            self.assertFalse((Path(directory) / "manifest.json").exists())


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class NetTest(unittest.TestCase):
    def test_questions_match_manual_steps_and_do_not_change_the_track(self):
        data = fs_data.batch([fs_data.linearize(FewShotTask("shown", 4, 1).stream("val", 0))],
                             "shown")
        torch.manual_seed(0)
        for memory in (False, True):
            net = fs_model.FsNet(memory)
            _, answers, state = fs_model.run(net, data)
            manual, manual_state = _manual(net, data)
            self.assertTrue(torch.equal(state, manual_state))
            self.assertEqual([item[:3] for item in answers], [item[:3] for item in manual])
            for answer, expected in zip(answers, manual):
                torch.testing.assert_close(answer[3], expected[3])
            self.assertTrue(torch.equal(state, fs_model.run(
                net, data._replace(questions=()))[2]))

    def test_reward_loss_uses_only_chosen_actions_and_rewards(self):
        task = FewShotTask("reward", 4, 1)
        stream = task.stream("train", 0)
        actions = [fs_data.experience_actions(stream, "train", 0)]
        data = fs_data.batch([fs_data.linearize(stream, "reward")], "reward", actions)
        torch.manual_seed(0)
        net = fs_model.FsNet(False)
        logits, answers, _ = fs_model.run(net, data)
        terms = fs_model.reward_terms(data, logits, answers, "train")
        manual = torch.stack([
            torch.nn.functional.binary_cross_entropy_with_logits(logit, torch.tensor(reward))
            for logit, reward in terms]).mean()
        torch.testing.assert_close(fs_model.reward_loss(data, logits, answers, "train"), manual)
        self.assertEqual(len(terms),
                         len(data.experiences) + sum(item[1] != "unseen" for item in answers))
        for (index, tick, action, reward), (logit, term_reward) in zip(data.experiences, terms):
            self.assertEqual(float(term_reward), reward)
            torch.testing.assert_close(logit, logits[tick, index, action])




class MemoryViewTest(unittest.TestCase):
    def test_a_view_does_not_change_with_later_writes(self) -> None:
        memory = fs_data.Memory(1, 2)
        selected, code = np.array([True]), np.ones((1, 16), np.float32)
        memory.write(selected, code, np.array([0]), np.array([1.0]), 0)
        codes, values, _ = memory.view(1)
        before = (codes.copy(), values.copy())
        memory.write(selected, code, np.array([2]), np.array([1.0]), 1)
        np.testing.assert_array_equal(codes, before[0])
        np.testing.assert_array_equal(values, before[1])


if __name__ == "__main__":
    unittest.main()
