"""Policy behaviour: zeros, resets, no mutation of ``h``, validation and loading."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from bench import gru
from runtime import checkpoint, policy


def weights(inputs: int = 6, outputs: int = 4, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    shapes = {
        "weight_ih": (192, inputs),
        "weight_hh": (192, 64),
        "bias_ih": (192,),
        "bias_hh": (192,),
        "weight_out": (outputs, 64),
        "bias_out": (outputs,),
    }
    return {key: rng.uniform(-0.3, 0.3, shape).astype(np.float32) for key, shape in shapes.items()}


class PolicyTest(unittest.TestCase):
    def test_start_is_zero_float32(self) -> None:
        hidden = policy.Policy(weights()).start(3)
        self.assertEqual(hidden.shape, (3, 64))
        self.assertEqual(hidden.dtype, np.float32)
        self.assertFalse(hidden.any())

    def test_step_matches_bench_with_resets(self) -> None:
        data = weights()
        agents, ticks = 5, 60
        rng = np.random.default_rng(4)
        step = gru.prepare(data, "shared")
        reference = np.zeros((agents, 64), np.float32)
        live = policy.Policy(data)
        hidden = live.start(agents)
        for tick in range(ticks):
            x = rng.uniform(-1.0, 1.0, (agents, 6)).astype(np.float32)
            resets = rng.random(agents) < 0.25
            zeroed = np.where(resets[:, None], np.float32(0.0), reference)
            reference_out, reference = step.step(x, zeroed)
            previous = hidden
            before = previous.copy()
            output, hidden = live.step(x, previous, resets)
            np.testing.assert_array_equal(hidden, reference, err_msg=f"tick {tick}")
            np.testing.assert_array_equal(output, reference_out, err_msg=f"tick {tick}")
            np.testing.assert_array_equal(previous, before, err_msg=f"h mutated at tick {tick}")

    def test_reset_zeroes_state_before_step(self) -> None:
        data = weights()
        live = policy.Policy(data)
        hidden = np.linspace(-0.1, 0.1, 4 * 64, dtype=np.float32).reshape(4, 64)
        original = hidden.copy()
        resets = np.array([True, False, True, False])
        zeroed = hidden.copy()
        zeroed[resets] = 0.0
        x = np.zeros((4, 6), np.float32)
        with_resets, _ = live.step(x, hidden, resets)
        from_zero, _ = live.step(x, zeroed)
        np.testing.assert_array_equal(with_resets, from_zero)
        np.testing.assert_array_equal(hidden, original)

    def test_step_rejects_bad_shapes(self) -> None:
        live = policy.Policy(weights())
        hidden = live.start(3)
        good_x = np.zeros((3, 6), np.float32)
        calls = [
            lambda: live.step(np.zeros((3, 5), np.float32), hidden),
            lambda: live.step(good_x, np.zeros((2, 64), np.float32)),
            lambda: live.step(good_x, hidden, np.zeros((2,), bool)),
            lambda: live.step(np.zeros((3,), np.float32), hidden),
            lambda: live.start(0),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()

    def test_load_policy(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            path = pathlib.Path(name) / "model.ckpt"
            data = weights()
            checkpoint.save(path, data)
            loaded = policy.load_policy(path)
            x = np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(2, 6)
            reference = policy.Policy(data)
            expected, expected_h = reference.step(x, reference.start(2))
            actual, actual_h = loaded.step(x, loaded.start(2))
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(actual_h, expected_h)

    def test_runtime_imports_do_not_load_torch(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[2]
        code = "import sys, runtime.checkpoint, runtime.policy; raise SystemExit('torch' in sys.modules)"
        result = subprocess.run([sys.executable, "-c", code], cwd=root)
        self.assertEqual(result.returncode, 0, "runtime modules imported torch")


if __name__ == "__main__":
    unittest.main()
