"""Per-question reward bounds and split CPU costs of the few-shot pilot evaluator."""

import json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from lab.fewshot import Event, FewShotTask
from training import fs_data

try:
    import torch

    from training import fs_eval, fs_model, fs_online

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False

CODE = (1,) + (0,) * 15
OTHER = (0, 1) + (0,) * 14
THIRD = (0, 0, 1) + (0,) * 13
EVENTS = (Event("experience", code=CODE, action=1, shown=1),
          Event("recall", code=CODE, metric="acquisition", expected=1),
          Event("experience", code=CODE, action=2, shown=2),
          Event("recall", code=CODE, metric="retention", expected=2))


def _layout():
    return fs_data.linearize(SimpleNamespace(events=EVENTS), "reward")


def _three_experiences():
    events = (Event("experience", code=CODE, action=1, shown=1),
              Event("experience", code=OTHER, action=2, shown=2),
              Event("experience", code=THIRD, action=3, shown=3))
    return fs_data.linearize(SimpleNamespace(events=events), "reward")


class _Agent:
    """A resident with scripted track actions and one probe answer."""

    def __init__(self):
        self._actions, self._order = [0, 2], []

    def act(self, observation):
        if observation[27]:
            return 3
        return self._actions.pop(0) if observation[25] else 0


class _Clock:
    """Counts calls, so a measured segment has a length independent of real time."""

    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return float(self.calls)


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class TrainingTest(unittest.TestCase):
    def test_store_takes_the_bound_at_each_question(self):
        store = fs_online.play_store(_Agent(), _layout(), "reward")
        self.assertAlmostEqual(store["bound_sums"]["acquisition"], 1.0 / 3.0)
        self.assertAlmostEqual(store["bound_sums"]["retention"], 1.0)
        self.assertEqual(store["bound_counts"]["retention"], 1)
        unseen = SimpleNamespace(events=(Event("recall", code=CODE, metric="unseen",
                                               expected=0),))
        store = fs_online.play_store(_Agent(), fs_data.linearize(unseen, "shown"), "shown")
        self.assertEqual(store["bound_sums"]["unseen"], 0.25)

    def test_online_update_reads_memory_written_before_the_experience(self):
        class Spy(fs_model.FsNet):
            def __init__(self):
                super().__init__(True)
                self.masks = []

            def step(self, observation, state=None, memory=None):
                obs = np.asarray(observation)
                if obs.reshape(-1, obs.shape[-1])[0, 27] == 1:  # a recall query
                    mask = None if memory is None else np.asarray(memory[2]).copy()
                    self.masks.append(mask)
                return super().step(observation, state, memory)

        net = Spy()
        fs_online.play(net, _three_experiences(), "reward", lr=0.1)
        self.assertEqual(len(net.masks), 3)
        self.assertFalse(net.masks[0].any())
        self.assertTrue(net.masks[1].any())
        self.assertTrue(net.masks[2].any())

    def test_replay_uses_the_stored_state_and_memory(self):
        calls, original = [], fs_online._update

        def spy(*args):
            memory, tick = args[2], args[7]
            calls.append((tuple(args[4]), args[3].clone(), memory.view(tick)[2].copy()))
            return original(*args)

        class Slots:
            def __init__(self):
                self.picks = iter((0, 0, 1))  # A after A, A after B, B after C

            def choice(self, values):
                return values[next(self.picks)]

        with mock.patch.object(fs_online, "_update", spy):
            fs_online.play(fs_model.FsNet(True), _three_experiences(), "reward", lr=0.1,
                           replays=1, replay_rng=Slots())
        self.assertEqual(len(calls), 6)
        self.assertTrue(torch.equal(calls[3][1], calls[0][1]))
        self.assertFalse(torch.equal(calls[3][1], calls[2][1]))
        self.assertTrue(torch.equal(calls[5][1], calls[2][1]))
        self.assertFalse(torch.equal(calls[5][1], calls[4][1]))
        self.assertTrue(calls[5][2][0, 0])   # A is visible to B's replay
        self.assertFalse(calls[5][2][0, 1])  # B's own write is excluded
        self.assertFalse(calls[5][2][0, 2])  # C was written later

    def test_life_cost_does_not_grow_when_questions_are_added(self):
        players = (lambda plan, clock: fs_online.play(
                       fs_model.FsNet(False), plan, "reward", clock=clock),
                   lambda plan, clock: fs_online.play_store(
                       _Agent(), plan, "reward", clock=clock))
        for play in players:
            silent = play(_layout()._replace(questions=()), _Clock())
            asked = play(_layout(), _Clock())
            self.assertEqual(asked["cpu_life"], silent["cpu_life"])
            self.assertGreater(asked["cpu_eval"], silent["cpu_eval"])

    def test_report_separates_life_from_evaluation_with_a_fake_clock(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "m.json"
            with mock.patch("time.process_time", _Clock()):
                self.assertEqual(fs_eval.main([
                    "--mode", "reward", "--variant", "m", "--block", "measure",
                    "--streams", "1", "--configs", "o4r1", "--out", str(out)]), 0)
            entry = json.loads(out.read_text(encoding="utf-8"))["results"]["o4r1"]
        layout = fs_data.linearize(fs_data.stream(FewShotTask("reward", 4, 1), "val", 0),
                                   "reward")
        self.assertEqual(entry["costs"]["life_cpu_s"], len(layout.observations))
        self.assertEqual(entry["costs"]["evaluation_cpu_s"],
                         len({question.position for question in layout.questions}))

    def test_report_has_per_metric_bounds_and_a_separate_evaluation_cost(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "m.json"
            self.assertEqual(fs_eval.main([
                "--mode", "reward", "--variant", "m", "--block", "measure", "--streams", "2",
                "--configs", "o4r4", "--out", str(out)]), 0)
            entry = json.loads(out.read_text(encoding="utf-8"))["results"]["o4r4"]
        self.assertEqual(set(entry["bound"]), set(fs_online.METRICS))
        self.assertGreater(entry["costs"]["life_cpu_s"], 0)
        self.assertGreater(entry["costs"]["evaluation_cpu_s"], 0)
        for metric in ("acquisition", "retention"):
            self.assertAlmostEqual(entry["bound"][metric], entry["bound_history"])
        for metric, value in entry.items():
            bound = entry["bound"].get(metric)
            if bound is not None and value is not None and metric not in ("choice", "unseen"):
                expected = None if bound - 0.25 < 0.2 else (value - 0.25) / (bound - 0.25)
                self.assertEqual(entry["normalized"][metric], expected)
