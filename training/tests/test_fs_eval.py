"""Tests for the few-shot pilot evaluation: copies, online steps, replays and the CLI."""

from __future__ import annotations

import copy, io, json, random, tempfile, unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

from lab.fewshot import FewShotTask
from training import fs_data

try:
    import torch

    from training import fs_eval, fs_model, fs_online

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False


def _checkpoint(directory, mode, arm):
    path = Path(directory) / f"{arm}-{mode}.pt"
    torch.save({"state_dict": fs_model.FsNet(arm == "zm").state_dict(), "mode": mode,
                "arm": arm}, path)
    return str(path)


def _report(directory, name, argv):
    path = Path(directory) / f"{name}.json"
    code = fs_eval.main(argv + ["--out", str(path)])
    return code, (json.loads(path.read_text())["results"] if path.exists() else None)


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class FsEvalTest(unittest.TestCase):
    def test_questions_leave_weights_state_and_memory_untouched(self):
        for mode, task in (("shown", dict(objects=4, repetitions=4, update=True)),
                           ("reward", dict(objects=4, repetitions=3))):
            for memory in (False, True):
                torch.manual_seed(0)
                layout = fs_data.linearize(FewShotTask(mode, **task).stream("val", 0), mode)
                base = fs_model.FsNet(memory)
                first, second = copy.deepcopy(base), copy.deepcopy(base)
                asked = fs_online.play(first, copy.deepcopy(layout), mode, lr=0.5, replays=2,
                                       replay_rng=random.Random(7))
                silent = fs_online.play(second, layout._replace(questions=()), mode, lr=0.5,
                                        replays=2, replay_rng=random.Random(7))
                for left, right in zip(first.parameters(), second.parameters()):
                    self.assertTrue(torch.equal(left, right), "weights changed with questions")
                self.assertTrue(torch.equal(asked["state"], silent["state"]),
                                "state changed with questions")
                self.assertEqual(asked["updates"], silent["updates"])
                if memory:
                    for field in ("codes", "values", "tick"):
                        np.testing.assert_array_equal(getattr(asked["memory"], field),
                                                      getattr(silent["memory"], field))

    def test_online_updates_counters_and_replay_targets(self):
        layout = fs_data.linearize(FewShotTask("shown", 4, 2).stream("val", 1), "shown")
        for memory in (False, True):
            torch.manual_seed(4)
            base = fs_model.FsNet(memory)
            frozen = copy.deepcopy(base)
            fs_online.play(frozen, copy.deepcopy(layout), "shown")
            self.assertTrue(all(torch.equal(a, b) for a, b in
                                zip(base.parameters(), frozen.parameters())),
                            f"frozen weights changed for memory={memory}")
        online = copy.deepcopy(base)
        fs_online.play(online, copy.deepcopy(layout), "shown", lr=1.0)
        self.assertTrue(any(not torch.equal(a, b) for a, b in
                            zip(base.parameters(), online.parameters())),
                        "online weights did not change")
        replay = fs_online.play(copy.deepcopy(base), copy.deepcopy(layout), "shown", lr=0.1,
                                replays=3, replay_rng=random.Random(0))
        self.assertEqual((replay["experiences"], replay["replays"], replay["updates"]),
                         (8, 24, 32))
        values = np.zeros(2 * 4, np.float32)
        values[2], values[5] = 1.0, 1.0
        self.assertEqual(fs_online.replay_target(values, "shown"), [(2, 1.0)])
        self.assertEqual(fs_online.replay_target(values, "reward"), [(1, 0.0), (2, 1.0)])

    def test_cli_variants_and_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            code, results = _report(directory, "m", [
                "--mode", "shown", "--variant", "m", "--block", "measure", "--streams", "2",
                "--configs", "o4r1"])
            self.assertEqual(code, 0)
            entry = results["o4r1"]
            self.assertEqual((entry["retention"], entry["retention_in_memory"],
                              entry["retention_evicted"]), (1.0, 1.0, None))
            z = _checkpoint(directory, "shown", "z")
            code, results = _report(directory, "z", [
                "--mode", "shown", "--variant", "z", "--checkpoint", z, "--block", "measure",
                "--streams", "2", "--configs", "o4r1"])
            self.assertEqual(code, 0)
            self.assertEqual((results["o4r1"]["costs"]["real_experiences"],
                              results["o4r1"]["costs"]["weight_updates"]), (4.0, 0.0))
            with redirect_stderr(io.StringIO()) as stderr:
                for name, argv in (("bad", ["--variant", "zm", "--checkpoint", z]),
                                   ("bad", ["--variant", "o", "--checkpoint", z])):
                    code, results = _report(directory, name, [
                        "--mode", "shown", "--block", "measure", "--streams", "1"] + argv)
                    self.assertNotEqual(code, 0)
                    self.assertIsNone(results)
                self.assertNotIn("Traceback", stderr.getvalue())




@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class RewardBoundTest(unittest.TestCase):
    def test_bounds_are_per_object_with_several_objects(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "m.json"
            self.assertEqual(fs_eval.main([
                "--mode", "reward", "--variant", "m", "--block", "measure", "--streams", "20",
                "--configs", "o4r4", "--out", str(out)]), 0)
            entry = json.loads(out.read_text(encoding="utf-8"))["results"]["o4r4"]
        self.assertEqual((entry["bound_history"], entry["bound_optimal"]), (1.0, 1.0))
        self.assertAlmostEqual(entry["normalized"]["retention"], 1.0)


if __name__ == "__main__":
    unittest.main()
