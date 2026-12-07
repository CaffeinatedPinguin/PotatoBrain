"""LAB-007 review: full occlusion geometry, episode start and the median summary.

The required cells are written by hand from the rule (closed unit squares meeting the
centre-to-centre segment), so this test does not reuse the implementation's geometry.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from lab import grid, grid_agents, grid_eval, grid_run, grid_summary
from lab.e3a import E3a, view

POS, SIZE, HEADING = (10, 10), 21, 0
# Cells whose closed square meets the segment, excluding the agent and the target.
DIRECT = {
    (1, 1): {(1, 0), (0, 1)},
    (1, -1): {(1, 0), (0, -1)},
    (2, 1): {(1, 0), (1, 1)},
    (2, -1): {(1, 0), (1, -1)},
    (3, 1): {(1, 0), (2, 0), (1, 1), (2, 1)},
    (3, -1): {(1, 0), (2, 0), (1, -1), (2, -1)},
}
# Direct cells that are in the cone themselves require their own direct cells: (1, 1) needs
# (0, 1) before (2, 1) can be seen, and (1, -1) needs (0, -1) before (2, -1) can be seen.
VISIBLE_DEPENDENCY = {
    (1, 1): {(1, 0), (0, 1)},
    (1, -1): {(1, 0), (0, -1)},
    (2, 1): {(1, 0), (1, 1), (0, 1)},
    (2, -1): {(1, 0), (1, -1), (0, -1)},
    (3, 1): {(1, 0), (2, 0), (1, 1), (2, 1), (0, 1)},
    (3, -1): {(1, 0), (2, 0), (1, -1), (2, -1), (0, -1)},
}


def offset_cell(d: int, l: int, heading: int = HEADING):
    forward, right = grid.DIRECTIONS[heading], grid.DIRECTIONS[(heading + 1) % 4]
    return (POS[0] + d * forward[0] + l * right[0], POS[1] + d * forward[1] + l * right[1])


def target_code(walls, d: int, l: int) -> int:
    codes = view(walls, SIZE, offset_cell(d, l), POS, HEADING)
    return codes[grid.VIEW_INDEX[(d, l)]]


class CornerGeometryTest(unittest.TestCase):
    def test_direct_required_cells_are_the_hand_written_ones(self):
        for (d, l), required in DIRECT.items():
            self.assertEqual(target_code(frozenset(), d, l), grid.TARGET, (d, l))
            for x, y in required:
                wall = offset_cell(x, y)
                self.assertEqual(target_code(frozenset({wall}), d, l), grid.UNKNOWN, (d, l, x, y))

    def test_only_the_visible_dependency_chain_can_hide_the_target(self):
        for (d, l), required in VISIBLE_DEPENDENCY.items():
            for x, y in required:
                self.assertEqual(target_code(frozenset({offset_cell(x, y)}), d, l), grid.UNKNOWN,
                                 (d, l, x, y))
            for x in range(0, d + 2):
                for y in range(-4, 5):
                    if (x, y) in required or (x, y) in ((0, 0), (d, l)):
                        continue
                    wall = offset_cell(x, y)
                    self.assertEqual(target_code(frozenset({wall}), d, l), grid.TARGET, (d, l, x, y))


class StartRangeTest(unittest.TestCase):
    def test_evaluate_start_selects_the_episode_range(self):
        environment = E3a(5)
        first = grid_eval.evaluate(environment, grid_agents.MemorylessViewAgent(), "val", 3)
        again = grid_eval.evaluate(environment, grid_agents.MemorylessViewAgent(), "val", 3, start=0)
        later = grid_eval.evaluate(environment, grid_agents.MemorylessViewAgent(), "val", 3, start=1000)
        self.assertEqual(first.trace_sha256, again.trace_sha256)
        self.assertNotEqual(first.trace_sha256, later.trace_sha256)
        with self.assertRaises(ValueError):
            grid_eval.evaluate(environment, grid_agents.MemorylessViewAgent(), "val", 1, start=-1)

    def test_grid_run_start_is_in_the_manifest_and_refuses_negatives(self):
        with tempfile.TemporaryDirectory() as temporary:
            tmp = Path(temporary)
            experiments = tmp / "experiments"
            experiments.mkdir()
            base = ["--env", "e3b", "--agent", "greedy", "--size", "5", "--split", "val"]
            out = tmp / "start.json"
            code = grid_run.main([*base, "--start", "1000", "--episodes", "2", "--out", str(out)],
                                 experiments_dir=experiments)
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["episodes"], [1000, 1002])
            refused = tmp / "refused.json"
            code = grid_run.main([*base, "--start", "-1", "--episodes", "2", "--out", str(refused)],
                                 experiments_dir=experiments)
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())


def manifest(env: str, agent: str, seed: int, spl: float, **overrides) -> dict[str, object]:
    entry = {
        "config": {"env": env, "agent": agent, "size": 5},
        "agent_seed": seed,
        "success": spl,
        "spl": spl,
        "cpu_us_per_act": 1.0,
        "split": "val",
        "episodes": [0, 10],
        "commit": "c",
        "image": "i",
        "experiment": None,
    }
    entry.update(overrides)
    return entry


class MedianSummaryTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def write(self, entry: dict[str, object]) -> None:
        path = self.directory / f"{len(list(self.directory.iterdir()))}.json"
        path.write_text(json.dumps(entry), encoding="utf-8")

    def summary(self) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = grid_summary.main([str(self.directory)])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_median_over_seeds_and_the_normalized_reference(self):
        for seed, spl in enumerate((0.0, 0.0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.4, 0.9)):
            self.write(manifest("e3a", "random", seed, spl))
        self.write(manifest("e3a", "memory", 0, 1.0))
        self.write(manifest("e3a", "memoryless", 0, 0.6))
        code, stdout, _ = self.summary()
        self.assertEqual(code, 0)
        self.assertIn("| e3a | 5 | random | 10 | 0.200 | 0.200 | 0.000 |", stdout)
        self.assertIn("| e3a | 5 | memory | 1 | 1.000 | 1.000 | 1.000 |", stdout)
        self.assertIn("| e3a | 5 | memoryless | 1 | 0.600 | 0.600 | 0.500 |", stdout)

    def test_repeated_seed_is_refused_without_stdout(self):
        self.write(manifest("e3a", "random", 0, 0.1))
        self.write(manifest("e3a", "random", 0, 0.2))
        code, stdout, stderr = self.summary()
        self.assertNotEqual(code, 0)
        self.assertEqual(stdout, "")
        self.assertNotIn("Traceback", stderr)

    def test_mixed_runs_are_refused_without_stdout(self):
        for field, right in (
            ("split", "test"),
            ("episodes", [10, 20]),
            ("commit", "d"),
            ("image", "j"),
            ("experiment", "EXP-001"),
        ):
            for path in self.directory.iterdir():
                path.unlink()
            self.write(manifest("e3a", "random", 0, 0.1))
            self.write(manifest("e3a", "memory", 0, 1.0, **{field: right}))
            code, stdout, stderr = self.summary()
            self.assertNotEqual(code, 0, field)
            self.assertEqual(stdout, "", field)
            self.assertNotIn("Traceback", stderr, field)


if __name__ == "__main__":
    unittest.main()
