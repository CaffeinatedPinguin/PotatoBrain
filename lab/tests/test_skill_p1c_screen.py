import tempfile
import unittest
from pathlib import Path

from lab.skill_thinking import main


class P1cCliTest(unittest.TestCase):
    def test_routine_cli(self):
        with tempfile.TemporaryDirectory() as scratch:
            args = ["--split", "val", "--family", "composition", "--worlds", "1", "--seeds", "0",
                    "--ticks", "4", "--knowledge", "ideal", "--event", "routine",
                    "--variants", "reuse", "--budgets", "4",
                    "--out", str(Path(scratch) / "p1c-cli-test.json")]
            self.assertEqual(main(args), 0)
