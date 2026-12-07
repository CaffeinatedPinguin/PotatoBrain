"""LAB-005e: ``first`` in batches, the runner CLI, and the all-tick accuracy value."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np

from lab.e2b import E2b
from training import rl_env, rl_run

try:
    import torch  # noqa: F401 - only the training image runs the value test

    HAVE_TORCH = True
except ImportError:  # the runtime image has no torch
    HAVE_TORCH = False


class FirstBatchTest(unittest.TestCase):
    def test_batch_credits_the_shifted_tick(self) -> None:
        x, score = rl_env.batch("e2b", "val", 0, 32, 19, decisions=1, first=9)
        symbols = rl_env.visible_symbols(x)
        for index in range(32):
            np.testing.assert_array_equal(
                symbols[:, index], E2b(19).episode("val", index).symbols
            )
        actions = (symbols + 1) % 4
        self.assertFalse(score(actions).any())
        actions[9] = symbols[9]
        np.testing.assert_array_equal(score(actions), np.ones(32, np.float32))

    def test_first_is_refused_outside_e2b(self) -> None:
        for task in ("e1", "e2"):
            with self.assertRaises(ValueError):
                rl_env.batch(task, "val", 0, 2, 5, first=1)
        with self.assertRaises(ValueError):
            rl_env.batch("e2b", "val", 0, 2, 5, first=-1)

    def test_problem_requires_an_e2b_window(self) -> None:
        def problem(*argv: str):
            parsed = rl_run._parser().parse_args(["--delay", "4", "--out", "out", *argv])
            return rl_run._problem(parsed)

        self.assertIsNone(problem("--task", "e2b", "--first", "2", "--decisions", "1"))
        for argv in (("--task", "e2", "--first", "1"),
                     ("--task", "e2b", "--first", "-1"),
                     ("--task", "e2b", "--first", "5"),
                     ("--task", "e2b", "--first", "3", "--decisions", "3")):
            self.assertIsNotNone(problem(*argv), argv)
        self.assertIn("ticks that can be rewarded", rl_run._parser().format_help())


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class AllTickAccuracyValueTest(unittest.TestCase):
    def test_manifest_value_recomputed_from_the_checkpoint(self) -> None:
        from runtime import policy

        with tempfile.TemporaryDirectory() as name:
            out = pathlib.Path(name) / "run"
            code = rl_run.main(["--task", "e2b", "--delay", "9", "--first", "4",
                                "--decisions", "2", "--updates", "2", "--batch", "8",
                                "--eval-every", "1", "--val-episodes", "8", "--out", str(out)])
            self.assertEqual(code, 0)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["config"]["first"], 4)
            x, _ = rl_env.batch("e2b", "val", 0, 8, 9, decisions=2, first=4)
            live = policy.load_policy(out / "checkpoint.npz")
            hidden, actions = live.start(x.shape[1]), []
            for tick in range(x.shape[0]):
                logits, hidden = live.step(x[tick], hidden)
                actions.append(logits.argmax(1))
            want = float((np.array(actions) == rl_env.visible_symbols(x)).mean())
            self.assertAlmostEqual(manifest["final_val_all_tick_accuracy"], want, delta=0.01)


if __name__ == "__main__":
    unittest.main()
