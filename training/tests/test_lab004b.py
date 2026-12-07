"""LAB-004b: the hidden-state probe and the per-seed training data stream."""

from __future__ import annotations

import contextlib, hashlib, io, json, pathlib, tempfile, unittest

import numpy as np

from runtime import checkpoint
from training import data, init, probe, run

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False

FIELDS = {"probe_accuracy", "action_accuracy", "control_probe_accuracy", "fit_start",
          "fit_episodes", "episodes", "delay", "split", "checkpoint_sha256", "commit",
          "image", "dirty", "experiment"}


class ProbeStatesTest(unittest.TestCase):
    def test_states_use_the_last_distractor_and_ignore_the_query(self) -> None:
        weights, x = init.init_weights(1, 6, 4), data.batch("val", 0, 32, 5)[0]
        states = probe.states(weights, x)
        self.assertEqual((states.shape, states.dtype), ((32, 64), np.float32))
        query, distractor = x.copy(), x.copy()
        query[-1], distractor[-2] = 7.0, x[-2] + 1.0
        np.testing.assert_array_equal(states, probe.states(weights, query))
        self.assertFalse(np.array_equal(states, probe.states(weights, distractor)))
        with self.assertRaises(ValueError):
            probe.states(weights, np.zeros((1, 2, 6), np.float32))


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class ProbeFitTest(unittest.TestCase):
    def test_fit_learns_a_cue_is_deterministic_and_at_chance_without_information(self) -> None:
        rng = np.random.default_rng(0)
        targets = rng.integers(0, 4, 512)
        states = rng.normal(0.0, 0.01, (512, 64)).astype(np.float32)
        states[np.arange(512), targets] += 2.0
        weight, bias = probe.fit(states, targets)
        self.assertEqual((weight.shape, bias.shape), ((4, 64), (4,)))
        learned = float(np.mean(np.argmax(states @ weight.T + bias, 1) == targets))
        self.assertGreaterEqual(learned, 0.95)
        again = probe.fit(states, targets)
        np.testing.assert_array_equal(weight, again[0])
        np.testing.assert_array_equal(bias, again[1])
        noise = rng.normal(0.0, 1.0, (8192, 64)).astype(np.float32)
        random = rng.integers(0, 4, 8192)
        noise_weight, noise_bias = probe.fit(noise, random)
        chance = float(np.mean(np.argmax(noise @ noise_weight.T + noise_bias, 1) == random))
        self.assertTrue(0.1 < chance < 0.4, chance)


class ProbeCliRefusalTest(unittest.TestCase):
    """Refusals happen before fitting, so they also run in the torch-free runtime image."""

    def test_test_split_and_bad_checkpoint_leave_no_file(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = pathlib.Path(name)
            model = directory / "model.npz"
            checkpoint.save(model, init.init_weights(0, 6, 4))
            bad = directory / "bad.npz"
            bad.write_bytes(b"junk")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                refused = probe.main([str(model), "--delay", "2", "--split", "test",
                                      "--episodes", "4", "--out", str(directory / "t.json")])
                broken = probe.main([str(bad), "--delay", "2", "--split", "val",
                                     "--episodes", "4", "--out", str(directory / "b.json")])
            self.assertNotEqual(refused, 0)
            self.assertNotEqual(broken, 0)
            self.assertFalse((directory / "t.json").exists())
            self.assertFalse((directory / "b.json").exists())
            self.assertNotIn("Traceback", stderr.getvalue())


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class ProbeCliTest(unittest.TestCase):
    def test_probe_reads_the_cue_high_above_chance_and_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = pathlib.Path(name)
            out = directory / "run"
            self.assertEqual(run.main([
                "--backend", "torch", "--delay", "3", "--seed", "0", "--updates", "300",
                "--batch", "64", "--threads", "1", "--commit", "abc", "--dirty", "no",
                "--image", "img", "--out", str(out)]), 0)
            reports = []
            for key in ("p", "q"):
                path = directory / f"{key}.json"
                self.assertEqual(probe.main([
                    str(out / "checkpoint.npz"), "--delay", "3", "--split", "val",
                    "--episodes", "512", "--commit", "abc", "--image", "img",
                    "--dirty", "no", "--out", str(path)]), 0)
                reports.append(json.loads(path.read_text(encoding="utf-8")))
            first, second = reports
            self.assertEqual(first, second)
            self.assertEqual(set(first), FIELDS)
            self.assertGreaterEqual(first["probe_accuracy"], 0.95)
            self.assertGreaterEqual(first["action_accuracy"], 0.95)
            self.assertEqual(first["fit_start"], probe.PROBE_FIT_START)
            self.assertEqual(first["fit_episodes"], 2048)
            self.assertEqual((first["episodes"], first["delay"], first["split"]),
                             (512, 3, "val"))
            self.assertEqual(first["checkpoint_sha256"],
                             hashlib.sha256((out / "checkpoint.npz").read_bytes()).hexdigest())
            self.assertEqual((first["commit"], first["image"], first["dirty"]),
                             ("abc", "img", "no"))


class DataStartTest(unittest.TestCase):
    def _run(self, out: pathlib.Path, *extra: str):
        return run.main([
            "--backend", "numpy", "--delay", "3", "--inputs", "6", "--seed", "0",
            "--updates", "2", "--batch", "8", "--lr", "0.02", "--threads", "1",
            "--eval-every", "1", "--val-episodes", "8", "--commit", "abc", "--dirty", "no",
            "--image", "img", "--out", str(out), *extra])

    def test_data_start_changes_the_data_defaults_to_zero_and_rejects_negative(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = pathlib.Path(name)
            manifests = {}
            for key, extra in (("a", ()), ("b", ("--data-start", "0")),
                               ("c", ("--data-start", "5000000"))):
                self.assertEqual(self._run(directory / key, *extra), 0)
                manifests[key] = json.loads(
                    (directory / key / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifests["a"]["config"]["data_start"], 0)
            self.assertEqual(manifests["c"]["config"]["data_start"], 5_000_000)
            self.assertEqual(manifests["a"]["train_data_sha256"],
                             manifests["b"]["train_data_sha256"])
            self.assertNotEqual(manifests["a"]["train_data_sha256"],
                                manifests["c"]["train_data_sha256"])
            bad, stderr = directory / "bad", io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = self._run(bad, "--data-start", "-1")
            self.assertNotEqual(code, 0)
            self.assertNotIn("Traceback", stderr.getvalue())
            self.assertFalse((bad / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
