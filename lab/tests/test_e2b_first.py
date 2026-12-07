"""LAB-005e: ``first`` shifts E2b's credited window; the CLI records it for e2b only."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from lab import run
from lab.e2b import E2b


class FirstWindowTest(unittest.TestCase):
    def test_first_shifts_tau_and_keeps_symbols_and_observations(self) -> None:
        base = E2b(19)
        for index in range(50):
            reference = base.episode("val", index)
            shifted = E2b(19, first=15).episode("val", index)
            self.assertGreaterEqual(shifted.tau, 15)
            self.assertEqual((shifted.symbols, shifted.seed), (reference.symbols, reference.seed))
            self.assertEqual(
                [shifted.observation(t) for t in range(20)],
                [reference.observation(t) for t in range(20)],
            )
        for decisions, first, low, high in ((1, 9, 9, 9), (3, 5, 5, 7), (None, 15, 15, 19)):
            window = E2b(19, decisions=decisions, first=first)
            taus = [window.episode("val", index).tau for index in range(50)]
            self.assertEqual((min(taus), max(taus)), (low, high), (decisions, first))

    def test_first_zero_is_today_behaviour(self) -> None:
        for decisions in (None, 1, 4, 10):
            self.assertEqual(
                E2b(9, decisions=decisions, first=0).episode("val", 3),
                E2b(9, decisions=decisions).episode("val", 3),
            )

    def test_bad_windows_and_tau_overrides_are_refused(self) -> None:
        calls = (
            lambda: E2b(9, first=-1),
            lambda: E2b(9, first=10),
            lambda: E2b(9, decisions=2, first=9),
            lambda: E2b(9, decisions=2, first=-1),
            lambda: E2b(9, decisions=1).episode("val", 0, tau=5),
            lambda: E2b(9, decisions=1, first=3).episode("val", 0, tau=2),
        )
        for call in calls:
            with self.assertRaises(ValueError):
                call()
        self.assertEqual(E2b(9, decisions=2, first=4).episode("val", 0, tau=5).tau, 5)

    def test_help_says_which_ticks_can_be_rewarded(self) -> None:
        help_text = run._parser().format_help()
        self.assertIn("--first", help_text)
        self.assertIn("ticks that can be rewarded", help_text)


class RunnerFirstTest(unittest.TestCase):
    def test_cli_records_first_for_e2b_only(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "exp").mkdir()
            out = root / "e2b.json"
            code = run.main(
                ["--env", "e2b", "--agent", "reactive", "--delay", "9", "--decisions", "1",
                 "--first", "4", "--split", "val", "--episodes", "20", "--out", str(out)],
                experiments_dir=root / "exp",
            )
            self.assertEqual(code, 0)
            manifest = json.loads(out.read_text())
            self.assertEqual((manifest["config"]["first"], manifest["config"]["decisions"]), (4, 1))
            self.assertEqual(manifest["accuracy"], 1.0)
            for env in ("e1", "e2"):
                bad, stderr = root / f"{env}.json", io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    code = run.main(
                        ["--env", env, "--agent", "random", "--delay", "5", "--first", "2",
                         "--split", "val", "--episodes", "3", "--out", str(bad)],
                        experiments_dir=root / "exp",
                    )
                self.assertNotEqual(code, 0)
                self.assertFalse(bad.exists())
                self.assertNotIn("Traceback", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
