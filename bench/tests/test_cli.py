"""Tests of the ``python -m bench.run`` CLI and its JSON manifest."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bench import run as bench_run

TOP_LEVEL_FIELDS = {
    "commit",
    "dirty",
    "image",
    "python",
    "platform",
    "cpu_model",
    "cpu_flags",
    "mem_total_kib",
    "cpu_affinity",
    "cpu_max",
    "versions",
    "config",
    "effective_threads",
    "weights_sha256",
    "inputs_sha256",
    "h0_sha256",
    "wall_us_p50",
    "wall_us_p95",
    "cpu_us_per_tick",
    "ticks_per_second",
    "rss_before_work_kib",
    "peak_rss_kib",
    "parity_shape",
    "parity_f32_b64",
    "blas",
    "paced",
}
CONFIG_FIELDS = {
    "runtime",
    "agents",
    "weights",
    "inputs",
    "hidden",
    "outputs",
    "precision",
    "threads",
    "iterations",
    "warmup",
    "hz",
    "seconds",
    "seed",
}


def _argv(out: Path, **overrides: object) -> list[str]:
    values: dict[str, object] = {
        "runtime": "numpy",
        "agents": 3,
        "weights": "shared",
        "threads": 1,
        "iterations": 5,
        "warmup": 2,
        "hz": 0,
        "seconds": 1,
        "seed": 5,
        "commit": "abc123",
        "dirty": "no",
        "image": "ala-bench:runtime",
    }
    values.update(overrides)
    argv: list[str] = []
    for name, value in values.items():
        argv.extend([f"--{name}", str(value)])
    argv.extend(["--out", str(out)])
    return argv


class ManifestTest(unittest.TestCase):
    def test_manifest_has_every_field(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "nested" / "run.json"
            self.assertEqual(bench_run.main(_argv(out)), 0)
            manifest = json.loads(out.read_text(encoding="utf-8"))

        self.assertEqual(set(manifest), TOP_LEVEL_FIELDS)
        self.assertEqual(set(manifest["config"]), CONFIG_FIELDS)
        self.assertEqual(manifest["commit"], "abc123")
        self.assertEqual(manifest["dirty"], "no")
        self.assertEqual(manifest["image"], "ala-bench:runtime")
        self.assertEqual(manifest["config"]["runtime"], "numpy")
        self.assertEqual(manifest["config"]["agents"], 3)
        self.assertEqual(manifest["config"]["inputs"], 101)
        self.assertEqual(manifest["config"]["hidden"], 64)
        self.assertEqual(manifest["config"]["outputs"], 6)
        self.assertEqual(manifest["config"]["precision"], "float32")
        self.assertEqual(manifest["config"]["threads"], 1)
        self.assertEqual(set(manifest["versions"]), {"numpy", "torch"})
        self.assertIsNone(manifest["versions"]["torch"])
        for field in ("weights_sha256", "inputs_sha256", "h0_sha256"):
            self.assertEqual(len(manifest[field]), 64)
            int(manifest[field], 16)
        self.assertGreater(manifest["wall_us_p50"], 0)
        self.assertLessEqual(manifest["wall_us_p50"], manifest["wall_us_p95"])
        self.assertGreater(manifest["cpu_us_per_tick"], 0)
        self.assertGreater(manifest["ticks_per_second"], 0)
        self.assertGreater(manifest["rss_before_work_kib"], 0)
        self.assertGreaterEqual(
            manifest["peak_rss_kib"], manifest["rss_before_work_kib"]
        )
        self.assertEqual(manifest["parity_shape"], [3, 70])
        payload = base64.b64decode(manifest["parity_f32_b64"], validate=True)
        self.assertEqual(len(payload), 3 * 70 * 4)
        parity = struct.unpack("<210f", payload)
        self.assertTrue(all(math.isfinite(value) for value in parity))
        blas = manifest["blas"]
        if blas is not None:
            self.assertTrue(blas["name"])
        self.assertGreaterEqual(manifest["effective_threads"], 1)
        self.assertGreaterEqual(manifest["cpu_affinity"], 1)
        self.assertIsNone(manifest["paced"])

    def test_paced_run_reports_ticks_and_fraction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "paced.json"
            argv = _argv(out, hz=20, seconds=0.3)
            self.assertEqual(bench_run.main(argv), 0)
            manifest = json.loads(out.read_text(encoding="utf-8"))

        paced = manifest["paced"]
        self.assertIsNotNone(paced)
        self.assertEqual(paced["hz"], 20)
        self.assertEqual(paced["expected_ticks"], 6)
        self.assertTrue(0 < paced["ticks"] <= paced["expected_ticks"], paced)
        self.assertGreaterEqual(paced["missed_deadlines"], 0)
        self.assertGreaterEqual(paced["lateness_us_p95"], 0)
        self.assertGreater(paced["cpu_fraction"], 0)
        self.assertIsNone(manifest["ticks_per_second"])


class ParityPayloadTest(unittest.TestCase):
    def test_parity_covers_every_agent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run.json"
            self.assertEqual(bench_run.main(_argv(out, agents=3)), 0)
            manifest = json.loads(out.read_text(encoding="utf-8"))
        columns = manifest["parity_shape"][1]
        self.assertEqual(manifest["parity_shape"], [3, columns])
        payload = base64.b64decode(manifest["parity_f32_b64"], validate=True)
        values = struct.unpack(f"<{3 * columns}f", payload)
        rows = {
            values[index * columns : (index + 1) * columns] for index in range(3)
        }
        self.assertEqual(len(rows), 3)


class NonFiniteManifestTest(unittest.TestCase):
    def test_non_finite_measurement_fails_without_file(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with tempfile.TemporaryDirectory() as directory:
                    out = Path(directory) / "bad.json"
                    stderr = io.StringIO()
                    with mock.patch("bench.run._measure", return_value={"metric": value}):
                        with contextlib.redirect_stderr(stderr):
                            code = bench_run.main(_argv(out))
                    self.assertNotEqual(code, 0)
                    self.assertFalse(out.exists())
                    self.assertIn("NaN or Infinity", stderr.getvalue())


class PacedScheduleTest(unittest.TestCase):
    """The schedule is fixed at start + i * period; late slots are skipped, not re-anchored."""

    @staticmethod
    def _loop(hz: float, seconds: float, tick_us: float):
        now = [0.0]

        def clock() -> float:
            return now[0]

        def sleep(seconds_to_wait: float) -> None:
            now[0] += seconds_to_wait

        def cpu_clock() -> int:
            return int(now[0] * 1e9)

        calls: list[int] = []

        def tick(index: int) -> None:
            calls.append(index)
            now[0] += tick_us / 1e6

        paced, wall_ns, cpu_ns = bench_run._paced_loop(
            10.0,
            seconds,
            tick,
            clock=clock,
            sleep=sleep,
            cpu_clock=cpu_clock,
        )
        return paced, wall_ns, cpu_ns, calls

    def test_on_time_schedule_runs_every_slot(self) -> None:
        paced, wall_ns, cpu_ns, calls = self._loop(10.0, 0.5, tick_us=1000.0)
        self.assertEqual(paced["expected_ticks"], 5)
        self.assertEqual(paced["ticks"], 5)
        self.assertEqual(len(calls), 5)
        self.assertEqual(paced["missed_deadlines"], 0)
        self.assertEqual(len(wall_ns), 5)
        self.assertGreater(paced["lateness_us_p95"], 0)

    def test_slots_started_more_than_a_period_late_are_skipped(self) -> None:
        paced, wall_ns, cpu_ns, calls = self._loop(10.0, 0.3, tick_us=250_000.0)
        self.assertEqual(paced["expected_ticks"], 3)
        self.assertLess(paced["ticks"], paced["expected_ticks"])
        self.assertEqual(paced["ticks"], len(calls))
        self.assertGreaterEqual(paced["missed_deadlines"], 1)
        self.assertGreater(paced["lateness_us_p95"], 0)


class BadArgumentsTest(unittest.TestCase):
    CASES = (
        {"agents": 0},
        {"threads": 0},
        {"iterations": 0},
        {"warmup": -1},
        {"hz": 10, "seconds": 0},
        {"runtime": "tensorflow"},
    )

    def test_bad_arguments_fail_and_write_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for index, overrides in enumerate(self.CASES):
                with self.subTest(overrides=overrides):
                    out = Path(directory) / f"bad-{index}.json"
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        code = bench_run.main(_argv(out, **overrides))
                    self.assertNotEqual(code, 0)
                    self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
