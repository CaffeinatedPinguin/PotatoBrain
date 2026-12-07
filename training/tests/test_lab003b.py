"""E1 data, the NumPy reference trainer and parity's non-finite regression (lab003b)."""

from __future__ import annotations

import contextlib
import io
import pathlib
import tempfile
import unittest

import numpy as np

from lab.env import CueRecall
from training import data, init, numpy_trainer

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False

KEYS = ("weight_ih", "weight_hh", "bias_ih", "bias_hh", "weight_out", "bias_out")


def random_weights(inputs: int = 6, outputs: int = 4, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    shapes = {
        "weight_ih": (192, inputs), "weight_hh": (192, 64),
        "bias_ih": (192,), "bias_hh": (192,),
        "weight_out": (outputs, 64), "bias_out": (outputs,),
    }
    return {key: rng.uniform(-0.3, 0.3, shape).astype(np.float32) for key, shape in shapes.items()}


class DataTest(unittest.TestCase):
    def test_matches_env_and_pads_inputs(self) -> None:
        x, targets = data.batch("train", 10, 8, 5)
        self.assertEqual((x.shape, x.dtype), ((7, 8, 6), np.float32))
        self.assertEqual(targets.shape, (8,))
        self.assertEqual(targets.dtype, np.int64)
        for index in range(8):
            episode = CueRecall(5, 4).episode("train", 10 + index)
            np.testing.assert_array_equal(
                x[:, index], np.asarray(episode.observations(), dtype=np.float32)
            )
            self.assertEqual(int(targets[index]), episode.cue)
        wide, _ = data.batch("val", 0, 3, 2, inputs=101)
        self.assertEqual(wide.shape, (4, 3, 101))
        self.assertFalse(wide[:, :, 6:].any())

    def test_rejects_test_split_and_small_inputs(self) -> None:
        for split in ("test", "other"):
            with self.assertRaises(ValueError):
                data.batch(split, 0, 2, 2)
        with self.assertRaises(ValueError):
            data.batch("train", 0, 2, 2, inputs=5)


class NumpyTrainerTest(unittest.TestCase):
    def test_loss_decreases_on_fixed_batch(self) -> None:
        trainer = numpy_trainer.Trainer(init.init_weights(0, 6, 4), 0.02)
        x, targets = data.batch("train", 0, 32, 3)
        losses = [trainer.update(x, targets) for _ in range(100)]
        self.assertLess(losses[-1], 0.5 * losses[0])

    def test_gradients_shapes_and_private_weights(self) -> None:
        weights = random_weights(seed=1)
        keep = {key: value.copy() for key, value in weights.items()}
        x, targets = data.batch("train", 0, 16, 4)
        loss, grads = numpy_trainer.loss_and_grads(weights, x, targets)
        self.assertGreater(loss, 0.0)
        self.assertEqual(set(grads), set(keep))
        for key in KEYS:
            self.assertEqual((grads[key].shape, grads[key].dtype), (keep[key].shape, np.float32))
            np.testing.assert_array_equal(weights[key], keep[key])
        trainer = numpy_trainer.Trainer(weights, 0.01)
        trainer.update(x, targets)
        for key in KEYS:
            np.testing.assert_array_equal(weights[key], keep[key])
        self.assertEqual(trainer.logits(x).shape, (16, 4))
        copies = trainer.weights()
        copies["weight_ih"][0, 0] += 1.0
        self.assertFalse(np.array_equal(copies["weight_ih"], trainer.weights()["weight_ih"]))


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class TorchTrainerTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)

    def test_gradient_matches_autograd(self) -> None:
        from training import model

        weights = random_weights(seed=2)
        x, targets = data.batch("train", 0, 16, 4)
        loss, grads = numpy_trainer.loss_and_grads(weights, x, targets)
        net = model.from_weights(weights)
        hidden, _ = net.gru(torch.from_numpy(x))
        reference = torch.nn.functional.cross_entropy(net.linear(hidden[-1]), torch.from_numpy(targets))
        reference.backward()
        self.assertAlmostEqual(loss, float(reference.item()), places=5)
        parameters = {
            "weight_ih": net.gru.weight_ih_l0, "weight_hh": net.gru.weight_hh_l0,
            "bias_ih": net.gru.bias_ih_l0, "bias_hh": net.gru.bias_hh_l0,
            "weight_out": net.linear.weight, "bias_out": net.linear.bias,
        }
        for key, parameter in parameters.items():
            np.testing.assert_allclose(
                grads[key], parameter.grad.numpy(), rtol=1e-3, atol=1e-6
            )

    def test_twenty_updates_track_numpy(self) -> None:
        from training import torch_trainer

        weights = init.init_weights(3, 6, 4)
        reference = numpy_trainer.Trainer(weights, 0.01)
        candidate = torch_trainer.Trainer(weights, 0.01)
        for step in range(20):
            x, targets = data.batch("train", step * 16, 16, 3)
            self.assertLess(abs(reference.update(x, targets) - candidate.update(x, targets)), 1e-3)
        left, right = reference.weights(), candidate.weights()
        for key in KEYS:
            self.assertLess(float(np.abs(left[key] - right[key]).max()), 5e-3)
        x, _ = data.batch("train", 0, 8, 3)
        self.assertLess(float(np.abs(reference.logits(x) - candidate.logits(x)).max()), 2e-2)


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class ParityNonFiniteTest(unittest.TestCase):
    def test_compare_returns_inf_for_non_finite_values(self) -> None:
        from training import parity

        for value in (np.inf, np.nan):
            weights = init.init_weights(0, 6, 4)
            weights["bias_out"][0] = np.float32(value)
            result = parity.compare(weights, np.ones((3, 2, 6), np.float32), np.zeros((3, 2), bool))
            self.assertEqual(result["output_max_abs"], float("inf"), repr(value))

    def test_cli_fails_without_report_on_non_finite(self) -> None:
        from unittest import mock

        from runtime import checkpoint
        from training import parity

        with tempfile.TemporaryDirectory() as name:
            directory = pathlib.Path(name)
            checkpoint.save(directory / "model.ckpt", random_weights())
            out = directory / "report.json"
            stderr = io.StringIO()
            result = {"output_max_abs": float("inf"), "hidden_max_abs": 0.0}
            with mock.patch.object(parity, "compare", return_value=result):
                with contextlib.redirect_stderr(stderr):
                    code = parity.main(
                        [str(directory / "model.ckpt"), "--agents", "2", "--ticks", "3",
                         "--seed", "0", "--out", str(out)]
                    )
            self.assertNotEqual(code, 0)
            self.assertFalse(out.exists())
            self.assertNotIn("Traceback", stderr.getvalue())
