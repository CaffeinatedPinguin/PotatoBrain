"""G-2: GRU hidden size 32/64/128/256 in training, export and evaluation."""

from __future__ import annotations

import contextlib, io, json, pathlib, tempfile, unittest

import numpy as np

from runtime import checkpoint, policy
from training import init, numpy_trainer, probe, run
from training.tests.test_lab004c import BASE, matrix, summarize

try:
    import torch

    from training import data, decisions, model, parity, rl_run

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False

SIZES = (32, 64, 128, 256)
# SHA-256 of ``init.init_weights(0, 6, 4)`` recorded before the 1/sqrt(hidden) change.
INIT_SHA_64 = "b1724e78c23c14918d7854055e27c9c65a77ddf80b038665c4a2db4fac26e92a"


def parameters(hidden: int, inputs: int = 6, outputs: int = 4) -> int:
    """Learned numbers in the six exported policy arrays."""
    return 3 * hidden * inputs + 3 * hidden * hidden + 6 * hidden + outputs * hidden + outputs


class InitHiddenTest(unittest.TestCase):
    def test_bounds_follow_one_over_sqrt_hidden(self) -> None:
        for hidden in SIZES:
            bound = 1.0 / np.sqrt(hidden)
            data = init.init_weights(3, 6, 4, hidden)
            largest = max(float(np.abs(value).max()) for value in data.values())
            for key, value in data.items():
                self.assertLessEqual(float(np.abs(value).max()), bound, key)
            self.assertGreater(largest, 0.9 * bound)
            if hidden < 64:
                self.assertGreater(largest, 0.125)

    def test_hidden64_matches_the_recorded_hash(self) -> None:
        self.assertEqual(run._weights_sha256(init.init_weights(0, 6, 4)), INIT_SHA_64)

    def test_sizes_default_and_refusals(self) -> None:
        for hidden in SIZES:
            data = init.init_weights(0, 6, 4, hidden)
            self.assertEqual(data["weight_hh"].shape, (3 * hidden, hidden))
            self.assertEqual(data["weight_out"].shape, (4, hidden))
        for key, value in init.init_weights(5, 6, 4).items():
            np.testing.assert_array_equal(value, init.init_weights(5, 6, 4, 64)[key])
        for hidden in (0, 48, 65, True, "64"):
            with self.subTest(hidden=hidden), self.assertRaises(ValueError):
                init.init_weights(1, 6, 4, hidden)

    def test_numpy_trainer_and_cli_refuse_other_sizes(self) -> None:
        data = init.init_weights(0, 6, 4, 128)
        with self.assertRaises(ValueError):
            numpy_trainer.Trainer(data, 0.01)
        with self.assertRaises(ValueError):
            numpy_trainer.loss_and_grads(data, np.zeros((2, 3, 6), np.float32),
                                         np.zeros(3, np.int64))
        with tempfile.TemporaryDirectory() as name:
            for hidden, backend in (("128", "numpy"), ("48", "torch")):
                out = pathlib.Path(name) / hidden
                with contextlib.redirect_stderr(io.StringIO()):
                    code = run.main(["--backend", backend, "--delay", "3", "--hidden", hidden,
                                     "--updates", "1", "--out", str(out)])
                self.assertNotEqual(code, 0)
                self.assertFalse(out.exists())


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class TrainingExportTest(unittest.TestCase):
    def test_each_size_trains_exports_and_agrees_with_torch(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            for hidden in SIZES:
                out = folder / f"h{hidden}"
                self.assertEqual(run.main([
                    "--backend", "torch", "--delay", "2", "--hidden", str(hidden),
                    "--seed", "1", "--updates", "2", "--batch", "4", "--eval-every", "2",
                    "--val-episodes", "4", "--threads", "1", "--out", str(out)]), 0)
                manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual((manifest["config"]["hidden"], manifest["state_bytes"],
                                  manifest["parameters"], manifest["trained_parameters"]),
                                 (hidden, 4 * hidden, parameters(hidden), parameters(hidden)))
                weights = checkpoint.load(out / "checkpoint.npz")
                self.assertEqual(policy.Policy(weights).start(2).shape, (2, hidden))
                self.assertEqual(model.from_weights(weights).gru.hidden_size, hidden)
                x, _ = data.batch("val", 0, 8, 2)
                self.assertEqual(probe.states(weights, x).shape, (8, hidden))
                result = decisions.compare(weights, x)
                self.assertEqual(result["disagreements"], 0)
                self.assertLessEqual(max(result["output_max_abs"],
                                         result["hidden_max_abs"]), 1e-4)
                rng = np.random.default_rng(7)
                result = parity.compare(
                    weights, rng.uniform(-1.0, 1.0, (5, 3, 6)).astype(np.float32),
                    rng.random((5, 3)) < 0.2)
                self.assertLessEqual(max(result["output_max_abs"],
                                         result["hidden_max_abs"]), 1e-4)

    def test_rl_manifest_and_checkpoint_carry_the_size(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            out = pathlib.Path(name) / "rl"
            self.assertEqual(rl_run.main([
                "--task", "e2", "--delay", "0", "--hidden", "32", "--updates", "1",
                "--batch", "2", "--eval-every", "1", "--val-episodes", "2", "--threads", "1",
                "--out", str(out)]), 0)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual((manifest["config"]["hidden"], manifest["state_bytes"],
                              manifest["parameters"]), (32, 128, parameters(32)))
            self.assertEqual(policy.load_policy(out / "checkpoint.npz").hidden, 32)

    def test_rl_trained_parameters_include_the_value_head(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            for hidden in (64, 128):
                out = pathlib.Path(name) / f"h{hidden}"
                self.assertEqual(rl_run.main([
                    "--task", "e2", "--delay", "0", "--hidden", str(hidden), "--updates", "1",
                    "--batch", "2", "--eval-every", "1", "--val-episodes", "2", "--threads", "1",
                    "--out", str(out)]), 0)
                manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["parameters"], parameters(hidden))
                self.assertEqual(manifest["trained_parameters"],
                                 manifest["parameters"] + hidden + 1)


class SummaryHiddenTest(unittest.TestCase):
    def test_test_split_refuses_another_hidden_size(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root, BASE)
            path = root / "supervised-d20-s100" / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["config"]["hidden"] = 32
            path.write_text(json.dumps(manifest), encoding="utf-8")
            code, _, out, document, stderr = summarize([root])
            self.assertNotEqual(code, 0)
            self.assertIn("config.hidden 32 is not 64", stderr)
            self.assertFalse(out.exists() or document.exists())

    def test_every_split_refuses_mixed_hidden_sizes(self) -> None:
        for split in ("val", "test"):
            with self.subTest(split=split), tempfile.TemporaryDirectory() as name:
                root = pathlib.Path(name) / "runs"
                root.mkdir()
                matrix(root, BASE, split=split)
                path = root / "supervised-d20-s100" / "manifest.json"
                manifest = json.loads(path.read_text(encoding="utf-8"))
                manifest["config"]["hidden"] = 128
                path.write_text(json.dumps(manifest), encoding="utf-8")
                code, _, out, document, stderr = summarize([root], split)
                self.assertNotEqual(code, 0)
                self.assertIn("config.hidden differs", stderr)
                self.assertFalse(out.exists() or document.exists())

    def test_missing_hidden_counts_as_64(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root, BASE, split="val")
            path = root / "supervised-d20-s100" / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            del manifest["config"]["hidden"]
            path.write_text(json.dumps(manifest), encoding="utf-8")
            code, _, _, document, stderr = summarize([root], "val")
            self.assertEqual(code, 0, stderr)
            self.assertTrue(document.exists())


if __name__ == "__main__":
    unittest.main()
