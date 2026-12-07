"""Tests of the NumPy GRU forward pass and its parity with ``torch.nn.GRU``."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from bench import gru

try:  # torch is installed only in the train image (ADR 0006)
    import torch
except ImportError:  # pragma: no cover - runtime image
    torch = None

HAS_TORCH = torch is not None
SEED = 7
AGENTS = 2
STEPS = 60  # the spec asks for at least 50 parity steps
# Float32 accumulation order differs between BLAS kernels; this tolerance is explicit on purpose.
ATOL = 1e-4
RTOL = 1e-4

# A fixed NumPy-only reference (seed 11, one agent, three ticks, shared weights).
REFERENCE_SEED = 11
REFERENCE_OUTPUT = [
    0.03726302832365036,
    -0.12260609120130539,
    -0.06542259454727173,
    0.08478540182113647,
    0.08024167269468307,
    0.09873896837234497,
]
REFERENCE_HIDDEN = [
    -0.4315667152404785,
    -0.03118978440761566,
    -0.12648186087608337,
    -0.36235758662223816,
    0.3040353059768677,
    0.18174320459365845,
]

ROOT = Path(__file__).resolve().parents[2]


def _small_problem(layout: str) -> tuple[object, np.ndarray, np.ndarray]:
    return (
        gru.make_weights(SEED, AGENTS, layout),
        gru.make_inputs(SEED, AGENTS),
        gru.make_h0(SEED, AGENTS),
    )


def _as_numpy(value: object) -> np.ndarray:
    detach = getattr(value, "detach", None)
    if detach is not None:
        value = detach()
    cpu = getattr(value, "cpu", None)
    if cpu is not None:
        value = cpu()
    return np.asarray(value)


def _run(
    step: object, inputs: np.ndarray, h0: np.ndarray, ticks: int
) -> tuple[np.ndarray, np.ndarray]:
    hidden = step.start(h0)  # type: ignore[attr-defined]
    outputs = []
    hidden_states = []
    for tick in range(ticks):
        row, hidden = step.step(inputs[tick], hidden)  # type: ignore[attr-defined]
        outputs.append(_as_numpy(row))
        hidden_states.append(_as_numpy(hidden))
    return np.stack(outputs), np.stack(hidden_states)


class ReferenceVectorTest(unittest.TestCase):
    def test_fixed_reference_without_torch(self) -> None:
        weights = gru.make_weights(REFERENCE_SEED, 1, "shared")
        inputs = gru.make_inputs(REFERENCE_SEED, 1, 3)
        h0 = gru.make_h0(REFERENCE_SEED, 1)
        step = gru.prepare(weights, "shared")
        hidden = step.start(h0)
        outputs = []
        for tick in range(3):
            row, hidden = step.step(inputs[tick], hidden)
            outputs.append(row)
        outputs = np.stack(outputs)
        detail = f"outputs={outputs[0, 0].tolist()} hidden={hidden[0, :6].tolist()}"
        self.assertTrue(
            np.allclose(outputs[0, 0], REFERENCE_OUTPUT, rtol=0.0, atol=1e-6),
            f"first-tick output drift: {detail}",
        )
        self.assertTrue(
            np.allclose(hidden[0, :6], REFERENCE_HIDDEN, rtol=0.0, atol=1e-6),
            f"hidden-state drift: {detail}",
        )


class InputPoolTest(unittest.TestCase):
    def test_input_pool_is_fixed_256_ticks(self) -> None:
        inputs = gru.make_inputs(SEED, AGENTS)
        self.assertEqual(inputs.shape, (gru.POOL_TICKS, AGENTS, gru.INPUTS))
        self.assertEqual(inputs.dtype, np.float32)


class NumpyForwardTest(unittest.TestCase):
    def test_shapes_for_both_layouts(self) -> None:
        for layout in gru.LAYOUTS:
            with self.subTest(layout=layout):
                weights, inputs, h0 = _small_problem(layout)
                outputs, hidden = gru.forward(weights, inputs, h0, layout)
                self.assertEqual(outputs.shape, (gru.POOL_TICKS, AGENTS, gru.OUTPUTS))
                self.assertEqual(hidden.shape, (AGENTS, gru.HIDDEN))
                self.assertEqual(outputs.dtype, np.float32)
                self.assertEqual(hidden.dtype, np.float32)

    def test_start_copies_h0(self) -> None:
        _, _, h0 = _small_problem("shared")
        step = gru.prepare(_small_problem("shared")[0], "shared")
        hidden = step.start(h0)
        hidden[0, 0] = 123.0
        self.assertNotEqual(h0[0, 0], 123.0)

    def test_same_seed_reproduces_weights_inputs_and_hidden(self) -> None:
        for layout in gru.LAYOUTS:
            with self.subTest(layout=layout):
                first = _small_problem(layout)
                second = _small_problem(layout)
                self.assertEqual(
                    gru.weights_sha256(first[0], layout),
                    gru.weights_sha256(second[0], layout),
                )
                np.testing.assert_array_equal(first[1], second[1])
                np.testing.assert_array_equal(first[2], second[2])
                self.assertEqual(gru.array_sha256(first[1]), gru.array_sha256(second[1]))

    def test_different_seed_changes_weights(self) -> None:
        shared = gru.make_weights(SEED, AGENTS, "shared")
        other = gru.make_weights(SEED + 1, AGENTS, "shared")
        self.assertNotEqual(
            gru.weights_sha256(shared, "shared"),
            gru.weights_sha256(other, "shared"),
        )


@unittest.skipUnless(HAS_TORCH, "torch is available only in the train image")
class TorchParityTest(unittest.TestCase):
    def _assert_parity(self, layout: str) -> None:
        from bench import torch_impl

        weights, inputs, h0 = _small_problem(layout)
        expected, expected_hidden = _run(gru.prepare(weights, layout), inputs, h0, STEPS)
        actual, actual_hidden = _run(torch_impl.prepare(weights, layout), inputs, h0, STEPS)
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(actual_hidden, expected_hidden, rtol=RTOL, atol=ATOL)

    def test_parity_shared_weights(self) -> None:
        self._assert_parity("shared")

    def test_parity_individual_weights(self) -> None:
        self._assert_parity("individual")


@unittest.skipUnless(HAS_TORCH, "torch is available only in the train image")
class TorchPrepareTest(unittest.TestCase):
    def test_step_never_builds_a_gru_module(self) -> None:
        from bench import torch_impl

        for layout in gru.LAYOUTS:
            with self.subTest(layout=layout):
                weights, inputs, h0 = _small_problem(layout)
                step = torch_impl.prepare(weights, layout)
                hidden = step.start(h0)
                with mock.patch(
                    "torch.nn.GRU",
                    side_effect=AssertionError("step must not build torch.nn.GRU"),
                ):
                    outputs, hidden = step.step(inputs[0], hidden)
                self.assertEqual(_as_numpy(outputs).shape, (AGENTS, gru.OUTPUTS))
                self.assertEqual(_as_numpy(hidden).shape, (AGENTS, gru.HIDDEN))


class NoTorchImportTest(unittest.TestCase):
    def test_numpy_runtime_path_never_imports_torch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run.json"
            code = (
                "import sys\n"
                "import bench.run\n"
                "rc = bench.run.main(sys.argv[1:])\n"
                "print('IMPORTED' if 'torch' in sys.modules else 'CLEAN')\n"
                "sys.exit(rc)\n"
            )
            args = [
                "--runtime",
                "numpy",
                "--agents",
                "1",
                "--weights",
                "shared",
                "--threads",
                "1",
                "--iterations",
                "2",
                "--warmup",
                "0",
                "--hz",
                "0",
                "--seconds",
                "1",
                "--seed",
                "1",
                "--out",
                str(out),
            ]
            process = subprocess.run(
                [sys.executable, "-c", code, *args],
                capture_output=True,
                text=True,
                cwd=ROOT,
                timeout=120,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(process.stdout.strip().splitlines()[-1], "CLEAN")
            manifest = json.loads(out.read_text(encoding="utf-8"))
            self.assertIsNone(manifest["versions"]["torch"])


if __name__ == "__main__":
    unittest.main()
