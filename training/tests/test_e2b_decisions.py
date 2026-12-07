"""LAB-005d: E2b ``decisions`` in batches and the observational all-tick accuracy."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np

from training import rl_env, rl_run

try:
    import torch  # noqa: F401 - only the training image runs the runner test

    HAVE_TORCH = True
except ImportError:  # the runtime image has no torch
    HAVE_TORCH = False


class DecisionsBatchTest(unittest.TestCase):
    def test_batch_narrows_tau_and_keeps_observations(self) -> None:
        default, _ = rl_env.batch("e2b", "val", 5, 8, 9)
        narrowed, score = rl_env.batch("e2b", "val", 5, 8, 9, decisions=1)
        np.testing.assert_array_equal(narrowed, default)
        symbols = rl_env.visible_symbols(default)
        actions = (symbols + 1) % 4
        actions[0] = symbols[0]
        np.testing.assert_array_equal(score(actions), np.ones(8, np.float32))

    def test_decisions_are_refused_outside_e2b(self) -> None:
        for task in ("e1", "e2"):
            with self.assertRaises(ValueError):
                rl_env.batch(task, "val", 0, 2, 1, decisions=1)

    def test_problem_refuses_bad_decisions(self) -> None:
        base = ["--delay", "4", "--out", "out"]
        for task, decisions in (("e2", "1"), ("e2b", "0"), ("e2b", "6")):
            argv = ["--task", task, *base, "--decisions", decisions]
            self.assertIsNotNone(rl_run._problem(rl_run._parser().parse_args(argv)))
        args = rl_run._parser().parse_args(["--task", "e2b", *base, "--decisions", "5"])
        self.assertIsNone(rl_run._problem(args))


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class AllTickAccuracyTest(unittest.TestCase):
    def test_e2b_reports_it_and_e2_does_not(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name)

            def run(task: str, label: str, *extra: str) -> tuple[pathlib.Path, dict]:
                out = root / label
                code = rl_run.main(["--task", task, "--delay", "4", "--updates", "1",
                                    "--batch", "8", "--eval-every", "1", "--val-episodes", "8",
                                    *extra, "--out", str(out)])
                self.assertEqual(code, 0)
                return out, json.loads((out / "manifest.json").read_text())

            _, manifest = run("e2b", "e2b")
            self.assertIsNone(manifest["config"]["decisions"])
            self.assertTrue(all("val_all_tick_accuracy" in p for p in manifest["curve"]))
            self.assertEqual(manifest["final_val_all_tick_accuracy"],
                             manifest["curve"][-1]["val_all_tick_accuracy"])
            _, narrowed = run("e2b", "d1", "--decisions", "1")
            self.assertEqual(narrowed["config"]["decisions"], 1)
            out, e2 = run("e2", "e2")
            self.assertNotIn("val_all_tick_accuracy", (out / "manifest.json").read_text())
            self.assertIsNone(e2["config"]["decisions"])


if __name__ == "__main__":
    unittest.main()
