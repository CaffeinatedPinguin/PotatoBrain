"""LAB-005: the RL runner exports a checkpoint and refuses a bad configuration."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

try:
    import torch  # noqa: F401 - only the training image runs this file

    from training import rl_run

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class RlRunTest(unittest.TestCase):
    def test_export_and_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            base = ["--task", "e2", "--delay", "0", "--updates", "2", "--batch", "8",
                    "--eval-every", "1", "--val-episodes", "8"]
            out, bad = pathlib.Path(name) / "run", pathlib.Path(name) / "bad"
            self.assertEqual(rl_run.main([*base, "--out", str(out)]), 0)
            self.assertTrue((out / "checkpoint.npz").exists())
            self.assertNotEqual(rl_run.main([*base, "--updates", "0", "--out", str(bad)]), 0)
            self.assertFalse(bad.exists())

if __name__ == "__main__":
    unittest.main()
