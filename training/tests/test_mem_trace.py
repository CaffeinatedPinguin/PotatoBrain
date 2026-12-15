"""LAB-006 trace: one-ulp sensitivity, threshold crossings and the CLI report shape."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from runtime import memory
from runtime.tests.test_memory import weights as runtime_weights

try:
    import torch
except ModuleNotFoundError:  # the runtime image has no torch
    HAVE_TORCH = False
else:
    from training import mem_trace

    HAVE_TORCH = True

SKIP = unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")


@SKIP
class TraceTest(unittest.TestCase):
    def test_one_ulp_is_exactly_one_spacing_step(self) -> None:
        values = np.array([1.0, -1.0, 0.0, 1e-3], np.float32)
        for direction, sign in ((1.0, 1), (-1.0, -1)):
            with self.subTest(direction=direction):
                moved = mem_trace._one_ulp(values, direction)
                difference = moved - values
                self.assertEqual(moved.dtype, np.float32)
                self.assertTrue(np.all(np.sign(difference) == sign))
                self.assertTrue(np.all((np.abs(difference) > 0.0)
                                       & (np.abs(difference) <= np.spacing(np.abs(values)))))
                np.testing.assert_array_equal(mem_trace._one_ulp(moved, -direction), values)

    def test_detail_reports_crossings_with_the_input_of_that_tick(self) -> None:
        x = np.zeros((5, 1, memory.OBSERVATIONS), np.float32)
        x[2, 0] = [0.1, 0.2, 0.3, 0.4, 1.0, 0.0]
        numpy_trace = {"output": np.zeros((5, 1, memory.OUTPUTS), np.float32)}
        torch_trace = {"output": np.zeros((5, 1, memory.OUTPUTS), np.float32)}
        torch_trace["output"][1:4, 0, 0] = [1e-8, 1e-5, 1e-2]
        torch_trace["output"][4, 0], numpy_trace["output"][4, 0] = (
            [0.0, 0.0, 0.0, 0.05], [0.06, 0.0, 0.0, 0.0])
        detail = mem_trace._detail(numpy_trace, torch_trace, ("output",), ("numpy", "torch"),
                                   0, np.array([2]), x)
        self.assertEqual((detail["target"], detail["decisions"]), (2, {"numpy": 0, "torch": 3}))
        self.assertEqual(detail["first_drift_tick"], 2)
        crossings = detail["first_tick_above"]["output"]
        self.assertEqual(crossings["1e-7"], {"tick": 2, "input": x[2, 0].tolist()})
        self.assertEqual(crossings["1e-4"]["tick"], 3)
        self.assertIsNone(crossings["1e-1"])
        self.assertEqual(len(detail["per_tick"]["output"]), 5)

    def test_cli_traces_a_random_checkpoint_and_keeps_gate_out_of_5a(self) -> None:
        for variant in ("5a", "5b"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as name:
                root = pathlib.Path(name)
                saved = root / "checkpoint.npz"
                memory.save(saved, runtime_weights(variant, seed=2))
                out = root / "trace.json"
                self.assertEqual(mem_trace.main(["--checkpoint", str(saved), "--delay", "2",
                                                 "--episodes", "4", "--out", str(out)]), 0)
                report = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual((report["variant"], report["split"], report["delay"],
                                  report["episodes"]), (variant, "val", 2, 4))
                expected = ["memory", "hidden", "output"]
                self.assertEqual(report["channels"],
                                 ["gate"] + expected if variant == "5b" else expected)
                different = report["decisions"]["different_episodes"]
                self.assertEqual(set(report["episodes_detail"]), {str(i) for i in different})
                self.assertEqual(set(report["sensitivity"]), set(report["episodes_detail"]))
                self.assertEqual(set(report["float32_max_abs"]), set(report["channels"]))
                self.assertEqual(set(report["float64"]["max_abs"]), set(report["channels"]))
                pairs = report["decision_pairs"]
                self.assertEqual(set(pairs), {
                    "numpy_batch__torch_batch", "numpy_single__torch_batch",
                    "numpy_single__numpy_batch", "torch_single__torch_batch",
                    "numpy_single__torch_single"})
                self.assertEqual(pairs["numpy_batch__torch_batch"]["episodes"], different)
                for pair in pairs.values():
                    self.assertEqual(pair["count"], len(pair["episodes"]))

    def test_sensitivity_uses_one_ulp_off_the_trace(self) -> None:
        policy = memory.Policy(runtime_weights("5b", seed=3))
        x = np.zeros((3, 1, memory.OBSERVATIONS), np.float32)
        trace = {"output": np.zeros((3, 1, memory.OUTPUTS), np.float32),
                 "hidden": np.zeros((3, 1, memory.HIDDEN), np.float32),
                 "memory": np.zeros((3, 1, memory.MEMORY), np.float32)}
        result = mem_trace._sensitivity(policy, x, trace, 0, 1)
        self.assertEqual(set(result), {"plus_one_ulp", "minus_one_ulp"})
        for entry in result.values():
            self.assertEqual(entry["tick"], 1)
            self.assertIsInstance(entry["decision_changed"], bool)

    def test_zero_perturbation_keeps_the_single_episode_decision(self) -> None:
        policy = memory.Policy(runtime_weights("5b", seed=3))
        x = np.zeros((3, 1, memory.OBSERVATIONS), np.float32)
        trace = {"output": np.zeros((3, 1, memory.OUTPUTS), np.float32),
                 "hidden": np.zeros((3, 1, memory.HIDDEN), np.float32),
                 "memory": np.zeros((3, 1, memory.MEMORY), np.float32)}
        base = mem_trace._probe(policy, x, trace, 0, 1)
        trace["output"][-1, 0, (int(base.argmax(1)[0]) + 1) % memory.OUTPUTS] = 1.0
        with mock.patch.object(mem_trace, "_one_ulp", lambda values, direction: values.copy()):
            result = mem_trace._sensitivity(policy, x, trace, 0, 1)
        for entry in result.values():
            self.assertFalse(entry["decision_changed"])
            self.assertEqual(entry["final_output_max_abs"], 0.0)


if __name__ == "__main__":
    unittest.main()
