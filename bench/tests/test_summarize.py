"""Tests of the standard-library manifest summarizer and its parity check."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from bench import summarize

SHA = "a" * 64


def _vector(value: float = 0.25) -> list[float]:
    return [value] * 70


def _manifest(
    runtime: str,
    *,
    agents: int = 3,
    weights: str = "shared",
    threads: int = 2,
    hz: float = 0.0,
    iterations: int = 5,
    warmup: int = 2,
    seed: int = 5,
    weights_sha256: str = SHA,
    inputs_sha256: str = SHA,
    h0_sha256: str = SHA,
    parity: list[float] | None = None,
    wall_p50: float = 10.0,
    wall_p95: float = 20.0,
    paced: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "config": {
            "runtime": runtime,
            "agents": agents,
            "weights": weights,
            "inputs": 101,
            "hidden": 64,
            "outputs": 6,
            "precision": "float32",
            "threads": threads,
            "iterations": iterations,
            "warmup": warmup,
            "hz": hz,
            "seconds": 1.0,
            "seed": seed,
        },
        "weights_sha256": weights_sha256,
        "inputs_sha256": inputs_sha256,
        "h0_sha256": h0_sha256,
        "parity_vector": _vector() if parity is None else parity,
        "wall_us_p50": wall_p50,
        "wall_us_p95": wall_p95,
        "cpu_us_per_tick": 5.0,
        "ticks_per_second": 100_000.0,
        "rss_before_work_kib": 1000,
        "peak_rss_kib": 2000,
        "blas": {"name": "openblas", "version": "0.3"},
        "paced": paced,
    }


def _paced(ticks: int = 20, expected: int = 20) -> dict[str, object]:
    return {
        "hz": 20.0,
        "ticks": ticks,
        "expected_ticks": expected,
        "missed_deadlines": max(0, expected - ticks),
        "lateness_us_p95": 100.0,
        "cpu_fraction": 0.5,
    }


class SummarizeTest(unittest.TestCase):
    def _run(self, manifests: list[dict[str, object]]) -> tuple[int, str, str]:
        with tempfile.TemporaryDirectory() as directory:
            for index, manifest in enumerate(manifests):
                path = Path(directory) / f"{index:03d}.json"
                path.write_text(json.dumps(manifest), encoding="utf-8")
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = summarize.main([directory])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_matching_runtimes_pass_and_print_tables(self) -> None:
        manifests = [
            _manifest("numpy"),
            _manifest("torch"),
            _manifest("numpy", hz=20.0, paced=_paced()),
            _manifest("torch", hz=20.0, paced=_paced()),
        ]
        code, stdout, stderr = self._run(manifests)
        self.assertEqual(code, 0, stderr)
        self.assertEqual(stderr, "")
        self.assertIn("## Unpaced", stdout)
        self.assertIn("## Paced", stdout)
        self.assertIn("| runtime | agents | weights | threads |", stdout)
        self.assertIn("| 20/20 |", stdout)
        self.assertIn("| numpy | 3 | shared | 20.00 |", stdout)

    def test_parity_vector_mismatch_exits_nonzero(self) -> None:
        drifted = _vector()
        drifted[0] += 0.01
        code, stdout, stderr = self._run(
            [_manifest("numpy"), _manifest("torch", parity=drifted)]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("parity_vector differs", stderr)
        self.assertIn("## Unpaced", stdout)

    def test_hash_mismatch_exits_nonzero(self) -> None:
        code, _, stderr = self._run(
            [
                _manifest("numpy"),
                _manifest("torch", inputs_sha256="b" * 64),
            ]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("inputs_sha256 differs", stderr)

    def test_median_over_repetitions(self) -> None:
        manifests = [
            _manifest("numpy", wall_p50=10.0),
            _manifest("numpy", wall_p50=30.0),
            _manifest("torch", wall_p50=10.0),
            _manifest("torch", wall_p50=30.0),
        ]
        code, stdout, _ = self._run(manifests)
        self.assertEqual(code, 0)
        self.assertIn("| numpy | 3 | shared | 2 | 20.00 |", stdout)
        self.assertIn("| torch | 3 | shared | 2 | 20.00 |", stdout)

    def test_missing_directory_fails(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            code = summarize.main(["does-not-exist"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
