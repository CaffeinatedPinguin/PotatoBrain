"""LAB-006 training: the 5a/5b pipeline, the report artefacts and torch/NumPy parity."""

from __future__ import annotations

import hashlib
import io
import contextlib
import json
import pathlib
import tempfile
import unittest

import numpy as np

from runtime import checkpoint, memory
from training import mem_run

try:
    import torch

    from training import mem_e1_eval, mem_model

    HAVE_TORCH = True
except ImportError:  # the runtime image has no torch
    HAVE_TORCH = False


def weights(variant: str = "5a", seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    shapes = {"weight_ih": (192, 10), "weight_hh": (192, 64), "bias_ih": (192,),
              "bias_hh": (192,), "weight_out": (4, 64), "bias_out": (4,)}
    data = {key: rng.uniform(-0.3, 0.3, shape).astype(np.float32)
            for key, shape in shapes.items()}
    if variant == "5b":
        data["gate_weight_x"] = rng.uniform(-0.3, 0.3, 6).astype(np.float32)
        data["gate_weight_h"] = rng.uniform(-0.3, 0.3, 64).astype(np.float32)
        data["gate_bias"] = np.array(0.0, np.float32)
    return data


class ConfigurationTest(unittest.TestCase):
    def test_bad_configurations_are_refused(self) -> None:
        base = ["--variant", "5a", "--delay", "3", "--updates", "1", "--out", "out"]
        good = mem_run._parser().parse_args(base)
        self.assertIsNone(mem_run._problem(good))
        cases = [
            ["--variant", "5a", "--delay", "-1", "--updates", "1", "--out", "out"],
            ["--variant", "5a", "--delay", "3", "--updates", "0", "--out", "out"],
            ["--variant", "5a", "--delay", "3", "--updates", "1", "--batch", "0", "--out", "out"],
            ["--variant", "5a", "--delay", "3", "--updates", "1", "--lr", "0", "--out", "out"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                self.assertIsNotNone(
                    mem_run._problem(mem_run._parser().parse_args(argv)))


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class PipelineTest(unittest.TestCase):
    def test_both_variants_learn_delay_3_and_report_interventions(self) -> None:
        for variant in ("5a", "5b"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as name:
                root = pathlib.Path(name)
                out = root / "run"
                code = mem_run.main([
                    "--variant", variant, "--delay", "3", "--seed", "1", "--updates", "600",
                    "--batch", "64", "--val-episodes", "256", "--commit", "test",
                    "--dirty", "no", "--image", "test", "--out", str(out)])
                self.assertEqual(code, 0)
                manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["config"]["variant"], variant)
                self.assertEqual(manifest["config"]["inputs"], 10)
                self.assertEqual(manifest["config"]["memory"], 4)
                self.assertEqual(manifest["memory_bytes"], 16)
                self.assertGreater(manifest["parameters"], 0)
                self.assertEqual(
                    manifest["curve"][0]["update"], 0)
                self.assertEqual(
                    [entry["update"] for entry in manifest["curve"]], list(range(0, 601, 50)))
                self.assertTrue(all("val_accuracy" in entry for entry in manifest["curve"]))
                self.assertGreaterEqual(manifest["final_val_accuracy"], 0.9,
                                        f"{variant}: {manifest['final_val_accuracy']}")
                saved = out / "checkpoint.npz"
                self.assertEqual(manifest["checkpoint_sha256"],
                                 hashlib.sha256(saved.read_bytes()).hexdigest())
                loaded = memory.load(saved)
                self.assertEqual(memory.weights_variant(loaded), variant)

                report_path = root / "eval.json"
                code = mem_e1_eval.main([
                    str(saved), "--delay", "3", "--split", "val", "--episodes", "128",
                    "--commit", "test", "--dirty", "no", "--image", "test",
                    "--out", str(report_path)])
                self.assertEqual(code, 0)
                report = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertEqual(report["variant"], variant)
                self.assertEqual(set(report["agents"]),
                                 {"memory", "random", "reactive", "scripted_memory"})
                self.assertIn("normalized", report["agents"]["memory"])
                for name in ("memory_reset", "hidden_reset"):
                    intervention = report["interventions"][name]
                    self.assertGreaterEqual(intervention["accuracy"], 0.0)
                    self.assertLessEqual(intervention["accuracy"], 1.0)
                    self.assertIn("normalized", intervention)
                if variant == "5b":
                    for key in ("gate_cue", "gate_distractor"):
                        value = report[key]
                        self.assertGreaterEqual(value, 0.0)
                        self.assertLessEqual(value, 1.0)
                else:
                    self.assertIsNone(report["gate_cue"])
                    self.assertIsNone(report["gate_distractor"])
                self.assertEqual(report["parity"]["decisions"], 128)
                self.assertEqual(report["parity"]["disagreements"], 0)
                self.assertEqual(report["parity"]["tolerance"], 1e-4)
                self.assertIs(report["passed"], True)

    def test_pre_export_flag_saves_torch_weights_before_export(self) -> None:
        names = {"weight_ih": "gru.weight_ih_l0", "weight_hh": "gru.weight_hh_l0",
                 "bias_ih": "gru.bias_ih_l0", "bias_hh": "gru.bias_hh_l0",
                 "weight_out": "linear.weight", "bias_out": "linear.bias"}
        for variant in ("5a", "5b"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as name:
                root = pathlib.Path(name)
                raw = root / "raw" / "pre-export.pt"
                code = mem_run.main([
                    "--variant", variant, "--delay", "3", "--seed", "1", "--updates", "1",
                    "--batch", "8", "--val-episodes", "16", "--pre-export", str(raw),
                    "--out", str(root / "run")])
                self.assertEqual(code, 0)
                state = torch.load(raw, map_location="cpu", weights_only=True)
                loaded = memory.load(root / "run" / "checkpoint.npz")
                mapping = dict(names)
                if variant == "5b":
                    mapping.update({key: key for key in ("gate_weight_x", "gate_weight_h",
                                                         "gate_bias")})
                self.assertEqual(set(state), set(mapping.values()))
                self.assertEqual(set(loaded), set(mapping))
                for key, attribute in mapping.items():
                    tensor = state[attribute]
                    self.assertEqual(tensor.dtype, torch.float32)
                    self.assertEqual(tuple(tensor.shape), loaded[key].shape)
                    np.testing.assert_array_equal(loaded[key], tensor.numpy())
        default = mem_run._parser().parse_args(["--variant", "5a", "--delay", "3",
                                                 "--out", "out"])
        self.assertIsNone(default.pre_export)

    def test_parity_matches_and_the_5b_gate_gets_gradient(self) -> None:
        for variant in ("5a", "5b"):
            with self.subTest(variant=variant):
                result = mem_e1_eval._parity(weights(variant, seed=4), 3, "val", 16)
                self.assertEqual(result["variant"], variant)
                self.assertEqual(result["decisions"], 16)
                self.assertEqual(result["disagreements"], 0)
                for field in ("output_max_abs", "hidden_max_abs", "memory_max_abs"):
                    self.assertTrue(np.isfinite(result[field]))
                self.assertLessEqual(result["output_max_abs"], 1e-4)
        net = mem_model.from_weights(weights("5b"), "5b")
        observations = torch.from_numpy(np.random.default_rng(0).uniform(
            0.0, 1.0, (5, 4, 6)).astype(np.float32))
        loss = torch.nn.functional.cross_entropy(
            net(observations)[0][-1], torch.zeros(4, dtype=torch.long))
        loss.backward()
        for name in mem_model.GATE:
            gradient = getattr(net, name).grad
            self.assertIsNotNone(gradient)
            self.assertGreater(float(gradient.abs().sum()), 0.0)
        self.assertEqual(set(mem_model.from_weights(weights("5a"), "5a").state_dict()),
                         {"gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0",
                          "gru.bias_hh_l0", "linear.weight", "linear.bias"})


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class RefusalTest(unittest.TestCase):
    def test_test_split_and_bad_checkpoints_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name)
            saved = root / "model.npz"
            memory.save(saved, weights("5a"))
            out = root / "report.json"
            experiments = root / "experiments"
            experiments.mkdir()
            cases = {
                "no experiment": ([str(saved), "--delay", "3", "--split", "test",
                                   "--episodes", "5", "--out", str(out)], 2),
                "no entry file": ([str(saved), "--delay", "3", "--split", "test",
                                   "--episodes", "5", "--experiment", "EXP-003",
                                   "--commit", "abc", "--dirty", "no", "--image", "img",
                                   "--out", str(out)], 2),
            }
            for label, (argv, expected) in cases.items():
                with self.subTest(label=label):
                    self.assertEqual(mem_e1_eval.main(argv, experiments_dir=experiments),
                                     expected)
                    self.assertFalse(out.exists())
            junk = root / "junk.npz"
            junk.write_bytes(b"junk")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = mem_e1_eval.main(
                    [str(junk), "--delay", "3", "--split", "val", "--episodes", "5",
                     "--out", str(out)], experiments_dir=experiments)
            self.assertEqual(code, 2)
            self.assertIn("invalid checkpoint", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())
            self.assertFalse(out.exists())
            gru = root / "gru.npz"
            checkpoint.save(gru, {key: weights()[key] for key in checkpoint.KEYS})
            self.assertEqual(mem_e1_eval.main(
                [str(gru), "--delay", "3", "--split", "val", "--episodes", "5",
                 "--out", str(out)], experiments_dir=experiments), 2)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
