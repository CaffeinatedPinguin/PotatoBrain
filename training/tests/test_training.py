"""Initialisation, the torch mirror and the parity CLI (torch tests skip in runtime)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from training import init

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False

KEYS = ("weight_ih", "weight_hh", "bias_ih", "bias_hh", "weight_out", "bias_out")


def random_weights(inputs: int = 6, outputs: int = 4, seed: int = 0) -> dict:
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


class InitTest(unittest.TestCase):
    def test_shapes_dtype_and_bounds(self) -> None:
        data = init.init_weights(5, 6, 4)
        self.assertEqual(set(data), set(KEYS))
        self.assertEqual(data["weight_ih"].shape, (192, 6))
        self.assertEqual(data["weight_out"].shape, (4, 64))
        for value in data.values():
            self.assertEqual(value.dtype, np.float32)
            self.assertLessEqual(float(np.abs(value).max()), 0.125)

    def test_deterministic_per_seed(self) -> None:
        first = init.init_weights(5, 6, 4)
        second = init.init_weights(5, 6, 4)
        for key in KEYS:
            np.testing.assert_array_equal(first[key], second[key])
        self.assertFalse(
            np.array_equal(first["weight_ih"], init.init_weights(6, 6, 4)["weight_ih"])
        )

    def test_rejects_bad_sizes(self) -> None:
        for inputs, outputs in ((0, 4), (6, 0)):
            with self.assertRaises(ValueError):
                init.init_weights(1, inputs, outputs)

    def test_package_import_does_not_load_torch(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[2]
        code = "import sys, training; raise SystemExit('torch' in sys.modules)"
        result = subprocess.run([sys.executable, "-c", code], cwd=root)
        self.assertEqual(result.returncode, 0, "training/__init__.py imported torch")


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class ModelTest(unittest.TestCase):
    def test_roundtrip_copies_every_array(self) -> None:
        from training import model

        data = random_weights()
        net = model.from_weights(data)
        self.assertIsInstance(net, torch.nn.Module)
        back = model.to_weights(net)
        self.assertEqual(set(back), set(KEYS))
        for key in KEYS:
            np.testing.assert_array_equal(back[key], data[key])
            self.assertEqual(back[key].dtype, np.float32)
            self.assertIsNot(back[key], data[key])


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class ParityTest(unittest.TestCase):
    def test_compare_matches_every_tick_and_agent(self) -> None:
        from runtime import policy
        from training import model, parity

        data = random_weights()
        rng = np.random.default_rng(9)
        inputs = rng.uniform(-1.0, 1.0, (60, 5, 6)).astype(np.float32)
        resets = rng.random((60, 5)) < 0.2
        result = parity.compare(data, inputs, resets)
        self.assertGreaterEqual(result["output_max_abs"], 0.0)
        self.assertLessEqual(result["output_max_abs"], 1e-4)
        self.assertLessEqual(result["hidden_max_abs"], 1e-4)

        # Same comparison again, written independently of compare().
        live = policy.Policy(data)
        hidden = live.start(5)
        net = model.from_weights(data)
        torch_hidden = torch.zeros(1, 5, 64)
        with torch.no_grad():
            for tick in range(60):
                torch_hidden[0, torch.from_numpy(resets[tick])] = 0
                output, hidden = live.step(inputs[tick], hidden, resets[tick])
                gru_out, torch_hidden = net.gru(torch.from_numpy(inputs[tick][None]), torch_hidden)
                reference = net.linear(gru_out[0]).numpy()
                self.assertLessEqual(float(np.max(np.abs(output - reference))), 1e-4)
                self.assertLessEqual(
                    float(np.max(np.abs(hidden - torch_hidden[0].numpy()))), 1e-4
                )

    def test_cli_report_and_bad_checkpoint(self) -> None:
        from runtime import checkpoint
        from training import parity

        with tempfile.TemporaryDirectory() as name:
            tmp = pathlib.Path(name)
            path = tmp / "model.ckpt"
            checkpoint.save(path, random_weights())
            out = tmp / "report.json"
            code = parity.main(
                [str(path), "--agents", "5", "--ticks", "40", "--seed", "1", "--out", str(out)]
            )
            self.assertEqual(code, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertIs(report["passed"], True)
            self.assertEqual(report["agents"], 5)
            self.assertEqual(report["ticks"], 40)
            self.assertEqual(report["seed"], 1)
            self.assertEqual(report["tolerance"], 1e-4)
            self.assertEqual(
                report["checkpoint_sha256"], hashlib.sha256(path.read_bytes()).hexdigest()
            )

            junk = tmp / "junk.npz"
            junk.write_bytes(b"junk")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = parity.main([str(junk), "--out", str(tmp / "bad.json")])
            self.assertNotEqual(code, 0)
            self.assertNotIn("Traceback", stderr.getvalue())
            self.assertIn("checkpoint", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
