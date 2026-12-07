"""LAB-005d: ``decisions`` narrows E2b's credited tick; the CLI records it for e2b only."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from lab import run
from lab.e2b import E2b


class DecisionsTest(unittest.TestCase):
    def test_decisions_narrow_tau_only(self) -> None:
        default = E2b(9)
        for decisions in (1, 4, 10):
            for index in range(20):
                base = default.episode("val", index)
                hidden = E2b(9, decisions=decisions).episode("val", index)
                self.assertEqual((hidden.symbols, hidden.length), (base.symbols, 10))
                self.assertLess(hidden.tau, decisions)
                self.assertEqual(
                    [hidden.observation(t) for t in range(10)],
                    [base.observation(t) for t in range(10)],
                )
        self.assertEqual(
            E2b(9, decisions=10).episode("val", 3).tau, default.episode("val", 3).tau
        )

    def test_bad_decisions_are_refused(self) -> None:
        for decisions in (-1, 0, 11):
            with self.assertRaises(ValueError):
                E2b(9, decisions=decisions)

    def test_cli_records_decisions_for_e2b_and_refuses_elsewhere(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "exp").mkdir()
            out = root / "e2b.json"
            code = run.main(
                ["--env", "e2b", "--agent", "reactive", "--delay", "9", "--decisions", "2",
                 "--split", "val", "--episodes", "5", "--out", str(out)],
                experiments_dir=root / "exp",
            )
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.read_text())["config"]["decisions"], 2)
            for env in ("e1", "e2"):
                bad, stderr = root / f"{env}.json", io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    code = run.main(
                        ["--env", env, "--agent", "random", "--delay", "5", "--decisions", "2",
                         "--split", "val", "--episodes", "3", "--out", str(bad)],
                        experiments_dir=root / "exp",
                    )
                self.assertNotEqual(code, 0)
                self.assertFalse(bad.exists())
                self.assertNotIn("Traceback", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
