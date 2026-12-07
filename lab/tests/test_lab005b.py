"""LAB-005b: E2 has no first-tick flag and ``lab.run`` can evaluate E2."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lab import run
from lab.e2 import E2


class FirstOnly:
    """Correct at tick 0, wrong afterwards; proves E2 credits the first action."""

    def __init__(self) -> None:
        self.tick = 0

    def reset(self) -> None:
        self.tick = 0

    def act(self, observation: tuple[int, ...]) -> int:
        symbols = observation[:-2]
        symbol = max(range(len(symbols)), key=symbols.__getitem__)
        self.tick += 1
        return symbol if self.tick == 1 else (symbol + 1) % len(symbols)

    def observe(self, reward: int, done: bool) -> None:
        pass


class E2FlagTest(unittest.TestCase):
    def test_every_tick_carries_the_same_flagless_observation(self) -> None:
        for delay in (0, 1, 5):
            episode = E2(delay).episode("val", 7)
            one_hot = tuple(1 if value == episode.symbol else 0 for value in range(4))
            observations = {episode.observation(tick) for tick in range(episode.length)}
            self.assertEqual(observations, {one_hot + (0, 0)})


class RunnerE2Test(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.tmp = Path(self._temporary.name)
        self.experiments = self.tmp / "experiments"
        self.experiments.mkdir()

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def manifest(self, name: str, *argv: str) -> dict[str, object]:
        out = self.tmp / name
        code = run.main([*argv, "--out", str(out)], experiments_dir=self.experiments)
        self.assertEqual(code, 0)
        return json.loads(out.read_text(encoding="utf-8"))

    def test_tick_zero_action_is_credited(self) -> None:
        with mock.patch("lab.run.make_agent", side_effect=lambda *a, **k: FirstOnly()):
            result = run.evaluate("reactive", 4, "val", 50, env_name="e2")
        self.assertEqual(result.accuracy, 1.0)

    def test_e2_manifest_and_scripted_memory_refusal(self) -> None:
        manifest = self.manifest(
            "e2.json", "--env", "e2", "--agent", "reactive",
            "--delay", "5", "--split", "val", "--episodes", "100",
        )
        self.assertEqual(manifest["config"], {"env": "e2", "agent": "reactive", "delay": 5, "k": 4})
        self.assertEqual(manifest["accuracy"], 1.0)

        refused = [
            ["--env", "e2", "--agent", "scripted_memory", "--delay", "5", "--split", "val"],
            ["--env", "e2", "--agent", "reactive", "--delay", "5", "--split", "test"],
        ]
        for number, argv in enumerate(refused):
            out = self.tmp / f"refused-{number}.json"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = run.main(
                    [*argv, "--episodes", "3", "--out", str(out)],
                    experiments_dir=self.experiments,
                )
            self.assertNotEqual(code, 0, argv)
            self.assertFalse(out.exists(), argv)
            self.assertNotIn("Traceback", stderr.getvalue(), argv)

    def test_default_env_is_e1_with_the_old_manifest_name(self) -> None:
        argv = ["--agent", "random", "--delay", "5", "--split", "val", "--episodes", "100"]
        default = self.manifest("default.json", *argv)
        explicit = self.manifest("explicit.json", *argv, "--env", "e1")
        self.assertEqual(default["config"]["env"], "cue_recall")
        self.assertEqual(default["trace_sha256"], explicit["trace_sha256"])
        self.assertEqual(default["accuracy"], explicit["accuracy"])


if __name__ == "__main__":
    unittest.main()
