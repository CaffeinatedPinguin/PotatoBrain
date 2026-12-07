"""Tests of the standard-library manifest summarizer and its parity check.

The manifest schema changed with lab-002fix: ``parity_vector`` is replaced by
``parity_shape`` plus ``parity_f32_b64``. The test intents are unchanged; the helpers now build
the new fields and the new regression cases cover every refusal the spec requires.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from bench import summarize
from bench.tests.manifest_fixtures import (
    COLUMNS,
    manifest,
    paced_run,
    parity_values,
)


class SummarizeTest(unittest.TestCase):
    def _run(self, manifests: list[dict[str, object]]) -> tuple[int, str, str]:
        with tempfile.TemporaryDirectory() as directory:
            for index, value in enumerate(manifests):
                path = Path(directory) / f"{index:03d}.json"
                path.write_text(json.dumps(value), encoding="utf-8")
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = summarize.main([directory])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_matching_runtimes_pass_and_print_tables(self) -> None:
        manifests = [
            manifest("numpy"),
            manifest("torch"),
            manifest("numpy", hz=20.0, paced=paced_run()),
            manifest("torch", hz=20.0, paced=paced_run()),
        ]
        code, stdout, stderr = self._run(manifests)
        self.assertEqual(code, 0, stderr)
        self.assertEqual(stderr, "")
        self.assertIn("## Unpaced", stdout)
        self.assertIn("## Paced", stdout)
        self.assertIn("| runtime | agents | weights | threads |", stdout)
        self.assertIn("| 20/20 |", stdout)
        self.assertIn("| numpy | 3 | shared | 20.00 |", stdout)
        self.assertIn("| runs |", stdout)

    def test_parity_mismatch_exits_nonzero(self) -> None:
        drifted = parity_values(3)
        drifted[0] += 0.01
        code, stdout, stderr = self._run(
            [manifest("numpy"), manifest("torch", parity=drifted)]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("parity_f32_b64 differs", stderr)
        self.assertIn("## Unpaced", stdout)

    def test_hash_mismatch_exits_nonzero(self) -> None:
        code, _, stderr = self._run(
            [
                manifest("numpy"),
                manifest("torch", inputs_sha256="b" * 64),
            ]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("inputs_sha256 differs", stderr)

    def test_median_over_repetitions(self) -> None:
        manifests = [
            manifest("numpy", wall_p50=10.0),
            manifest("numpy", wall_p50=30.0),
            manifest("torch", wall_p50=10.0),
            manifest("torch", wall_p50=30.0),
        ]
        code, stdout, _ = self._run(manifests)
        self.assertEqual(code, 0)
        self.assertIn("| numpy | 3 | shared | 2 | 20.00 |", stdout)
        self.assertIn("| torch | 3 | shared | 2 | 20.00 |", stdout)

    def test_missing_directory_fails(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            code = summarize.main(["does-not-exist"])
        self.assertEqual(code, 2)

    def test_parity_within_tolerance_passes(self) -> None:
        close = parity_values(3)
        close[0] += 5e-5
        code, _, stderr = self._run(
            [manifest("numpy"), manifest("torch", parity=close)]
        )
        self.assertEqual(code, 0, stderr)


class NonFiniteTest(unittest.TestCase):
    """NaN and Infinity must be refused even though ``json`` accepts them by default."""

    def _run(self, manifests: list[dict[str, object]]) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as directory:
            for index, value in enumerate(manifests):
                path = Path(directory) / f"{index:03d}.json"
                path.write_text(json.dumps(value), encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                code = summarize.main([directory])
        return code, stderr.getvalue()

    def test_nan_in_metric_is_rejected(self) -> None:
        code, stderr = self._run(
            [manifest("numpy", wall_p50=float("nan")), manifest("torch")]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("non-finite", stderr)
        self.assertNotIn("Traceback", stderr)

    def test_infinity_in_metric_is_rejected(self) -> None:
        code, stderr = self._run(
            [manifest("numpy"), manifest("torch", wall_p95=float("-inf"))]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("non-finite", stderr)

    def test_nan_in_parity_is_rejected(self) -> None:
        values = parity_values(3)
        values[5] = float("nan")
        code, stderr = self._run(
            [manifest("numpy", parity=values), manifest("torch")]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("parity_f32_b64 contains a non-finite value", stderr)

    def test_infinity_in_parity_is_rejected(self) -> None:
        values = parity_values(3)
        values[0] = float("inf")
        code, stderr = self._run(
            [manifest("numpy"), manifest("torch", parity=values)]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("non-finite", stderr)


class RuntimePairTest(unittest.TestCase):
    def _run(self, manifests: list[dict[str, object]]) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as directory:
            for index, value in enumerate(manifests):
                path = Path(directory) / f"{index:03d}.json"
                path.write_text(json.dumps(value), encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                code = summarize.main([directory])
        return code, stderr.getvalue()

    def test_missing_torch_is_rejected(self) -> None:
        code, stderr = self._run([manifest("numpy")])
        self.assertNotEqual(code, 0)
        self.assertIn("missing torch", stderr)

    def test_missing_numpy_is_rejected(self) -> None:
        code, stderr = self._run([manifest("torch")])
        self.assertNotEqual(code, 0)
        self.assertIn("missing numpy", stderr)

    def test_unequal_repetitions_are_rejected(self) -> None:
        code, stderr = self._run(
            [manifest("numpy"), manifest("numpy"), manifest("torch")]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("2 numpy runs vs 1 torch runs", stderr)

    def test_paced_workload_needs_both_runtimes_too(self) -> None:
        code, stderr = self._run(
            [manifest("numpy", hz=10.0, paced=paced_run(hz=10.0))]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("missing torch", stderr)


class RepetitionComparisonTest(unittest.TestCase):
    def _run(self, manifests: list[dict[str, object]]) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as directory:
            for index, value in enumerate(manifests):
                path = Path(directory) / f"{index:03d}.json"
                path.write_text(json.dumps(value), encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                code = summarize.main([directory])
        return code, stderr.getvalue()

    def test_divergence_only_in_second_repetition_is_rejected(self) -> None:
        drifted = parity_values(3)
        drifted[0] += 0.01
        code, stderr = self._run(
            [
                manifest("numpy"),
                manifest("numpy"),
                manifest("torch"),
                manifest("torch", parity=drifted),
            ]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("parity_f32_b64 differs", stderr)
        self.assertIn("run 3", stderr)

    def test_divergence_only_in_second_numpy_repetition_is_rejected(self) -> None:
        drifted = parity_values(3)
        drifted[0] += 0.01
        code, stderr = self._run(
            [
                manifest("numpy"),
                manifest("numpy", parity=drifted),
                manifest("torch"),
                manifest("torch"),
            ]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("parity_f32_b64 differs", stderr)
        self.assertIn("run 1", stderr)

    def test_hash_divergence_only_in_second_repetition_is_rejected(self) -> None:
        code, stderr = self._run(
            [
                manifest("numpy"),
                manifest("numpy"),
                manifest("torch"),
                manifest("torch", weights_sha256="b" * 64),
            ]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("weights_sha256 differs", stderr)

    def test_divergence_only_above_agent_zero_is_rejected(self) -> None:
        drifted = parity_values(3)
        drifted[COLUMNS + 5] += 0.01  # second agent's hidden row
        code, stderr = self._run(
            [manifest("numpy"), manifest("torch", parity=drifted)]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("parity_f32_b64 differs", stderr)


class ParityFieldTest(unittest.TestCase):
    def _run(self, manifests: list[dict[str, object]]) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as directory:
            for index, value in enumerate(manifests):
                path = Path(directory) / f"{index:03d}.json"
                path.write_text(json.dumps(value), encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                code = summarize.main([directory])
        return code, stderr.getvalue()

    def test_zero_agents_is_rejected(self) -> None:
        code, stderr = self._run(
            [manifest("numpy", agents=0), manifest("torch", agents=0)]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("config.agents must be at least 1", stderr)

    def test_bad_shape_is_rejected(self) -> None:
        code, stderr = self._run(
            [manifest("numpy"), manifest("torch", parity_shape=[2, COLUMNS])]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("does not match config.agents", stderr)

    def test_payload_length_is_checked_against_shape(self) -> None:
        code, stderr = self._run(
            [manifest("numpy"), manifest("torch", parity=parity_values(2))]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("expected", stderr)

    def test_bad_base64_is_rejected(self) -> None:
        code, stderr = self._run(
            [manifest("numpy"), manifest("torch", parity_f32_b64="not base64!!")]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("not valid base64", stderr)

    def test_missing_parity_field_is_rejected(self) -> None:
        broken = manifest("torch")
        del broken["parity_f32_b64"]
        code, stderr = self._run([manifest("numpy"), broken])
        self.assertNotEqual(code, 0)
        self.assertIn("parity_f32_b64 is missing", stderr)

    def test_missing_shape_is_rejected(self) -> None:
        broken = manifest("torch")
        del broken["parity_shape"]
        code, stderr = self._run([manifest("numpy"), broken])
        self.assertNotEqual(code, 0)
        self.assertIn("parity_shape is missing", stderr)

    def test_wrong_parity_type_is_rejected(self) -> None:
        broken = manifest("torch")
        broken["parity_f32_b64"] = 123
        code, stderr = self._run([manifest("numpy"), broken])
        self.assertNotEqual(code, 0)
        self.assertIn("not a string", stderr)


class MetricTypeTest(unittest.TestCase):
    """Metrics must be finite JSON numbers: strings, booleans and null are refused."""

    def _run(self, manifests: list[dict[str, object]]) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as directory:
            for index, value in enumerate(manifests):
                path = Path(directory) / f"{index:03d}.json"
                path.write_text(json.dumps(value), encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                code = summarize.main([directory])
        return code, stderr.getvalue()

    def test_non_number_unpaced_metrics_are_rejected(self) -> None:
        cases = (
            ("wall_us_p50", "NaN"),
            ("wall_us_p95", True),
            ("cpu_us_per_tick", None),
            ("peak_rss_kib", "2000"),
            ("rss_before_work_kib", False),
        )
        for field, value in cases:
            with self.subTest(field=field, value=value):
                broken = manifest("numpy")
                broken[field] = value
                code, stderr = self._run([broken, manifest("torch")])
                self.assertNotEqual(code, 0)
                self.assertIn(f"{field} must be a finite number", stderr)
                self.assertNotIn("Traceback", stderr)

    def test_null_ticks_per_second_on_unpaced_run_is_rejected(self) -> None:
        broken = manifest("numpy")
        broken["ticks_per_second"] = None
        code, stderr = self._run([broken, manifest("torch")])
        self.assertNotEqual(code, 0)
        self.assertIn("ticks_per_second must be a finite number", stderr)

    def test_non_number_paced_metrics_are_rejected(self) -> None:
        cases = (
            ("hz", "20"),
            ("ticks", None),
            ("expected_ticks", True),
            ("missed_deadlines", "0"),
            ("lateness_us_p95", None),
            ("cpu_fraction", False),
        )
        for field, value in cases:
            with self.subTest(field=field):
                broken = paced_run()
                broken[field] = value
                code, stderr = self._run(
                    [
                        manifest("numpy", hz=20.0, paced=broken),
                        manifest("torch", hz=20.0, paced=paced_run()),
                    ]
                )
                self.assertNotEqual(code, 0)
                self.assertIn(f"paced.{field} must be a finite number", stderr)

    def test_paced_run_may_have_null_ticks_per_second(self) -> None:
        numpy_run = manifest("numpy", hz=20.0, paced=paced_run())
        torch_run = manifest("torch", hz=20.0, paced=paced_run())
        numpy_run["ticks_per_second"] = None
        torch_run["ticks_per_second"] = None
        code, stderr = self._run([numpy_run, torch_run])
        self.assertEqual(code, 0, stderr)


if __name__ == "__main__":
    unittest.main()
