"""LAB-006 diagnostics: control identity, transplants, masking, references and the test guard."""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import tempfile
import unittest

import numpy as np

from runtime import memory
from runtime.tests.test_memory import weights as runtime_weights
from training import data

try:
    import torch
except ModuleNotFoundError:  # the runtime image has no torch
    HAVE_TORCH = False
else:
    from training import mem_diag, mem_model, mem_run

    HAVE_TORCH = True

SKIP = unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")


class _MemoryStep:
    def step(self, inputs, hidden):
        return np.array(inputs[:, 6:10], np.float32), hidden


class _HiddenStep:
    def step(self, inputs, hidden):
        return hidden[:, :4].copy(), hidden


class MemoryReader:
    """Answers with the memory it reads; writes with the 5a rule and ignores the GRU state."""

    variant = "5a"
    _step = _MemoryStep()

    def start(self, agents: int):
        return np.zeros((agents, 64), np.float32), np.zeros((agents, 4), np.float32)

    def step(self, observations, hidden, state, replace_memory=None):
        state = np.where(observations[:, 4:5] > 0.5, observations[:, :4], state)
        if replace_memory is not None:
            state = np.asarray(replace_memory, np.float32)
        return state.copy(), hidden, state


class HiddenEcho:
    """Answers with the first four hidden components and keeps the hidden state unchanged."""

    variant = "5a"
    _step = _HiddenStep()

    def start(self, agents: int):
        return np.zeros((agents, 64), np.float32), np.zeros((agents, 4), np.float32)

    def step(self, observations, hidden, state, replace_memory=None):
        return hidden[:, :4].copy(), hidden, state


class Spy:
    def __init__(self, inner):
        self.inner, self.inputs, self.hidden = inner, [], []

    def step(self, inputs, hidden):
        self.inputs.append(np.array(inputs))
        self.hidden.append(np.array(hidden))
        return self.inner.step(inputs, hidden)


@SKIP
class DiagnosticTest(unittest.TestCase):
    def test_advance_is_identical_to_policy_step(self) -> None:
        for variant in ("5a", "5b"):
            with self.subTest(variant=variant):
                policy = memory.Policy(runtime_weights(variant, seed=3))
                x, _ = data.batch("val", 0, 6, 3)
                hidden, state = policy.start(6)
                other_hidden, other_state = policy.start(6)
                for tick in range(x.shape[0]):
                    expected, hidden, state = policy.step(x[tick], hidden, state)
                    actual, other_hidden, other_state = mem_diag._advance(
                        policy, x[tick], other_hidden, other_state)
                    np.testing.assert_array_equal(expected, actual)
                    np.testing.assert_array_equal(hidden, other_hidden)
                    np.testing.assert_array_equal(state, other_state)

    def test_control_matches_ordinary_evaluation_and_decisions(self) -> None:
        policy = memory.Policy(runtime_weights("5b", seed=2))
        x, targets = data.batch("val", 0, 16, 4)
        result = mem_diag.memory_use(policy, x, targets, mem_diag._run(policy, x), 4, "val")
        self.assertTrue(result["control"]["matches_ordinary"])
        self.assertEqual(result["control"]["accuracy"],
                         result["control"]["ordinary_accuracy"])
        self.assertEqual(len(result["gate_mean_per_tick"]), x.shape[0])
        self.assertIsInstance(result["gate_open_ticks"], int)
        self.assertIn("gap", result)
        self.assertIn("random", result["references"])
        self.assertIn("scripted_memory", result["references"])

    def test_metrics_use_donor_decisions(self) -> None:
        targets = np.array([0, 1, 2, 3])
        donors = np.array([1, 2, 3, 0])
        base_actions = np.array([0, 1, 1, 3])
        actions = np.array([1, 1, 3, 0])
        result = mem_diag._metrics(np.eye(4)[actions], targets, donors, base_actions)
        self.assertAlmostEqual(result["follow_donor"], 0.75)
        self.assertAlmostEqual(result["follow_donor_action"], 1.0)
        self.assertAlmostEqual(result["keep_own"], 0.25)
        self.assertAlmostEqual(result["keep_own_action"], 0.25)
        self.assertAlmostEqual(result["donor_accuracy"], 0.75)

    def test_memory_swap_respects_from_k_and_donor_is_unchanged(self) -> None:
        policy = MemoryReader()
        x, targets = data.batch("val", 0, 32, 3)
        base = mem_diag._run(policy, x)
        donors = np.asarray(mem_diag._donors(targets))
        valid = donors >= 0
        donor_memory = np.zeros_like(base[2])
        donor_memory[:, valid] = base[2][:, donors[valid]]
        snapshot = donor_memory.copy()
        trace = mem_diag._run(policy, x, replace=donor_memory, replace_from=1,
                              replace_mask=valid)
        np.testing.assert_array_equal(trace[2][0], base[2][0])
        np.testing.assert_array_equal(trace[2][1:, valid], donor_memory[1:, valid])
        np.testing.assert_array_equal(donor_memory, snapshot)
        result = mem_diag.memory_use(policy, x, targets, base, 3, "val")
        for k in ("0", "1"):
            swap = result["per_tick"][k]["swap_from_k"]
            self.assertEqual((swap["follow_donor"], swap["keep_own"]), (1.0, 0.0))
        x_one, targets_one = data.batch("val", 0, 1, 3)
        single = MemoryReader()
        one = mem_diag.memory_use(
            single, x_one, targets_one, mem_diag._run(single, x_one), 3, "val")
        self.assertEqual(one["per_tick"]["0"]["swap_from_k"]["accuracy"],
                         one["control"]["accuracy"])

    def test_hidden_transplant_follows_the_donor_hidden(self) -> None:
        policy = HiddenEcho()
        x, targets = data.batch("val", 0, 4, 3)
        ticks, episodes, _ = x.shape
        donor_targets = (targets + 1) % 4
        donor_hidden = np.zeros((ticks, episodes, 64), np.float32)
        for index, target in enumerate(donor_targets):
            donor_hidden[:, index, :4] = np.eye(4, dtype=np.float32)[target]
        spy = Spy(policy._step)
        policy._step = spy
        trace = mem_diag._run(policy, x, hidden_replace=donor_hidden, hidden_from=1)
        np.testing.assert_array_equal(spy.hidden[0], np.zeros((episodes, 64), np.float32))
        for tick in range(1, ticks):
            np.testing.assert_array_equal(spy.hidden[tick], donor_hidden[tick])
        np.testing.assert_array_equal(trace[0][-1], donor_hidden[-1][:, :4])
        np.testing.assert_array_equal(trace[0][-1].argmax(1), donor_targets)

    def test_mask_symbols_keeps_write_and_hides_gru(self) -> None:
        policy = memory.Policy(runtime_weights("5a", seed=1))
        x, _ = data.batch("val", 0, 6, 4)
        base = mem_diag._run(policy, x)
        spy = Spy(policy._step)
        policy._step = spy
        masked = mem_diag._run(policy, x, mask_from=0)
        np.testing.assert_array_equal(masked[2], base[2])
        for inputs in spy.inputs:
            np.testing.assert_array_equal(inputs[:, :4], np.zeros((6, 4), np.float32))
        self.assertGreater(float(np.abs(spy.inputs[0][:, 6:]).max()), 0.0)
        spy.inputs.clear()
        mem_diag._run(policy, x, mask_before=3)
        for tick in range(6):
            expected = (np.zeros((6, 4), np.float32) if tick < 3 else x[tick][:, :4])
            np.testing.assert_array_equal(spy.inputs[tick][:, :4], expected)
        policy5b = memory.Policy(runtime_weights("5b", seed=1))
        base5b = mem_diag._run(policy5b, x)
        spy5b = Spy(policy5b._step)
        policy5b._step = spy5b
        masked5b = mem_diag._run(policy5b, x, mask_from=0)
        self.assertFalse(np.array_equal(masked5b[2], base5b[2]))
        np.testing.assert_array_equal(masked5b[2][0], base5b[2][0])
        for inputs in spy5b.inputs:
            np.testing.assert_array_equal(inputs[:, :4], np.zeros((6, 4), np.float32))

    def test_zero_read_feeds_zeros_to_the_gru(self) -> None:
        policy = memory.Policy(runtime_weights("5a", seed=5))
        x, _ = data.batch("val", 0, 4, 4)
        spy = Spy(policy._step)
        policy._step = spy
        mem_diag._run(policy, x, zero_from=2)
        for tick, inputs in enumerate(spy.inputs):
            if tick < 2:
                self.assertGreater(float(np.abs(inputs[:, 6:]).max()), 0.0)
            else:
                np.testing.assert_array_equal(inputs[:, 6:],
                                              np.zeros((4, 4), np.float32))
        spy.inputs.clear()
        mem_diag._run(policy, x, zero_before=2)
        for tick, inputs in enumerate(spy.inputs):
            if tick < 2:
                np.testing.assert_array_equal(inputs[:, 6:],
                                              np.zeros((4, 4), np.float32))
            else:
                self.assertGreater(float(np.abs(inputs[:, 6:]).max()), 0.0)

    def test_zero_read_5b_changes_write(self) -> None:
        policy = memory.Policy(runtime_weights("5b", seed=5))
        x, _ = data.batch("val", 0, 6, 4)
        base = mem_diag._run(policy, x)
        zero = mem_diag._run(policy, x, zero_from=1)
        self.assertFalse(np.array_equal(zero[2], base[2]))
        frozen = mem_diag._run(policy, x, freeze_from=2)
        np.testing.assert_array_equal(frozen[2][2], frozen[2][1])
        np.testing.assert_array_equal(frozen[2][3], frozen[2][1])

    def test_identical_paths_have_no_divergence(self) -> None:
        values = runtime_weights("5a", seed=4)
        policy = memory.Policy(values)
        x, targets = data.batch("val", 0, 8, 3)
        trace = mem_diag._run(policy, x)
        direct = mem_diag._numpy_trace(values, "5a", x, np.float32)
        np.testing.assert_allclose(direct["output"], trace[0], atol=1e-6)
        np.testing.assert_allclose(direct["hidden"], trace[1], atol=1e-6)
        np.testing.assert_allclose(direct["memory"], trace[2], atol=1e-6)
        self.assertEqual(mem_diag._different_episodes(trace[0], trace[0]), [])
        result = mem_diag.divergence(values, "5a", x, targets, trace)
        self.assertEqual(result["different_episodes"], [])
        self.assertNotIn("gate", result["max_abs_per_tick"])
        self.assertNotIn("gate_same_hidden", result)
        self.assertEqual(set(result["reference"]), {"pytorch_float64", "numpy_float64"})
        self.assertEqual(set(result["reference_spread"]),
                         {"memory", "hidden", "output"})
        self.assertEqual(len(result["decision_changes_per_tick"]), x.shape[0])

    def test_5b_numpy_reference_matches_runtime_and_torch_float64(self) -> None:
        values = runtime_weights("5b", seed=4)
        policy = memory.Policy(values)
        x, _ = data.batch("val", 0, 4, 1)
        base = mem_diag._run(policy, x)
        direct = mem_diag._numpy_trace(values, "5b", x, np.float32)
        for name, trace in (("output", base[0]), ("hidden", base[1]), ("memory", base[2]),
                            ("gate", base[3])):
            np.testing.assert_allclose(direct[name], trace, rtol=0, atol=1e-6)
        reference = mem_diag._numpy_trace(values, "5b", x, np.float64)
        torch64 = mem_diag._torch_trace(values, "5b", x, torch.float64)
        for name in ("gate", "memory", "hidden", "output"):
            np.testing.assert_allclose(reference[name], torch64[name], rtol=0, atol=1e-12)

    def test_export_maps_every_array_and_float64_outputs(self) -> None:
        rng = np.random.default_rng(11)
        for variant in ("5a", "5b"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as name:
                net = mem_model.Net(variant)
                with torch.no_grad():
                    for parameter in net.parameters():
                        values = rng.uniform(-0.3, 0.3, tuple(parameter.shape))
                        parameter.copy_(torch.from_numpy(np.asarray(values, np.float32)))
                root = pathlib.Path(name)
                mem_run._write({}, mem_model.to_weights(net), root)
                loaded = memory.load(root / "checkpoint.npz")
                names = {"weight_ih": "gru.weight_ih_l0", "weight_hh": "gru.weight_hh_l0",
                         "bias_ih": "gru.bias_ih_l0", "bias_hh": "gru.bias_hh_l0",
                         "weight_out": "linear.weight", "bias_out": "linear.bias"}
                if variant == "5b":
                    names.update({"gate_weight_x": "gate_weight_x",
                                  "gate_weight_h": "gate_weight_h",
                                  "gate_bias": "gate_bias"})
                self.assertEqual(set(loaded), set(names))
                parameters = dict(net.named_parameters())
                for key, attribute in names.items():
                    expected = parameters[attribute].detach().numpy()
                    self.assertEqual(loaded[key].shape, expected.shape)
                    np.testing.assert_array_equal(loaded[key], expected)
                x = rng.uniform(0.0, 1.0, (6, 5, memory.OBSERVATIONS))
                with torch.no_grad():
                    expected_output = net.double()(torch.from_numpy(x))[0].numpy()
                actual = mem_diag._numpy_trace(loaded, variant, x, np.float64)
                np.testing.assert_allclose(actual["output"], expected_output,
                                           rtol=0, atol=1e-12)

    def test_reference_closer_uses_the_error_gap(self) -> None:
        targets = np.array([0, 0])
        reference = {"output": np.zeros((1, 2, 4), np.float32)}
        cases = [
            (0.40, 0.50, 0.45, "inconclusive"),
            (1e-3, 1e-2, 5e-3, "numpy"),
        ]
        for numpy_error, torch_error, spread, expected in cases:
            with self.subTest(expected=expected):
                numpy_trace = {"output": np.full((1, 2, 4), numpy_error, np.float32)}
                torch_trace = {"output": np.full((1, 2, 4), torch_error, np.float32)}
                report = mem_diag._reference_report(
                    reference, numpy_trace, torch_trace, ("output",), targets,
                    {"output": spread})
                self.assertEqual(report["closer"]["output"], expected)

    def test_divergence_reports_targets_references_and_gate(self) -> None:
        values = runtime_weights("5b", seed=4)
        policy = memory.Policy(values)
        x, targets = data.batch("val", 0, 6, 3)
        base = mem_diag._run(policy, x)
        result = mem_diag.divergence(values, "5b", x, targets, base)
        self.assertIn("gate", result["max_abs_per_tick"])
        self.assertIn("gate_same_hidden", result)
        self.assertEqual(set(result["reference"]), {"pytorch_float64", "numpy_float64"})
        self.assertEqual(set(result["errors"]),
                         {"numpy", "torch_float32", "pytorch_float64", "numpy_float64"})
        self.assertEqual(len(result["decision_changes_per_tick"]), x.shape[0])
        self.assertIn("pytorch64_only_episodes", result)
        self.assertEqual(set(result["reference_spread"]),
                         {"gate", "memory", "hidden", "output"})
        reference64 = mem_diag._numpy_trace(values, "5b", x, np.float64)
        self.assertEqual(reference64["hidden"].dtype, np.float64)
        self.assertEqual(reference64["gate"].dtype, np.float64)
        torch32 = mem_diag._torch_trace(values, "5b", x, torch.float32)
        trace = list(base)
        trace[0] = trace[0].copy()
        trace[0][-1, 0, :] = -1.0
        trace[0][-1, 0, (int(torch32["output"][-1, 0].argmax()) + 1) % 4] = 1.0
        forced = mem_diag.divergence(values, "5b", x, targets, tuple(trace))
        self.assertEqual(forced["different_episodes"], [0])
        detail = forced["episode_details"]["0"]
        self.assertEqual(detail["target"], int(targets[0]))
        self.assertEqual(set(detail["decisions"]),
                         {"numpy", "torch_float32", "pytorch_float64", "numpy_float64"})
        self.assertEqual(set(detail["correct"]), set(detail["decisions"]))
        self.assertEqual(set(detail["margin"]), set(detail["decisions"]))
        self.assertIn("first_tick_above", detail["output"])

    def test_sensitivity_channels_and_fixed_direction(self) -> None:
        policy = memory.Policy(runtime_weights("5a", seed=6))
        x, _ = data.batch("val", 0, 8, 6)
        result = mem_diag.sensitivity(policy, x, mem_diag._run(policy, x))
        self.assertEqual(result["direction"], "alternating-sign")
        self.assertIn("memory read", result["memory_perturbation"])
        self.assertEqual(result["ticks"], [0, 1, 5])
        for entry in result["per_tick"].values():
            channels = entry
            self.assertEqual(set(channels), {"hidden", "memory", "both"})
            self.assertAlmostEqual(channels["hidden"]["initial_hidden_diff"], 1e-6,
                                   delta=1e-9)
            self.assertEqual(channels["hidden"]["initial_memory_diff"], 0.0)
            self.assertEqual(channels["hidden"]["final_memory_diff"], 0.0)
            self.assertGreater(channels["memory"]["initial_memory_diff"], 0.0)
            self.assertGreater(channels["memory"]["final_hidden_diff"], 0.0)
            self.assertEqual(channels["memory"]["final_memory_diff"], 0.0)
            self.assertGreater(channels["memory"]["amplification"], 0.0)
            self.assertEqual(channels["memory"]["amplification_basis"],
                             "hidden_response_per_memory_read")
            self.assertGreater(channels["both"]["initial_hidden_diff"], 0.0)
            self.assertGreaterEqual(channels["both"]["amplification"], 0.0)
        policy5b = memory.Policy(runtime_weights("5b", seed=6))
        result5b = mem_diag.sensitivity(policy5b, x, mem_diag._run(policy5b, x))
        for entry in result5b["per_tick"].values():
            self.assertGreater(entry["memory"]["final_hidden_diff"], 0.0)

    def test_delay_60_ladders_cover_the_registered_ticks(self) -> None:
        policy = memory.Policy(runtime_weights("5a", seed=8))
        x, targets = data.batch("val", 0, 4, 60)
        base = mem_diag._run(policy, x)
        self.assertEqual(mem_diag.sensitivity(policy, x, base)["ticks"],
                         [0, 1, 5, 20, 40])
        self.assertEqual(
            mem_diag.memory_use(policy, x, targets, base, 60, "val")["ticks"],
            [0, 1, 2, 3, 5, 10, 20, 40, 60, 61])


@SKIP
class RefusalTest(unittest.TestCase):
    def test_bad_configurations_and_unguarded_test_are_refused(self) -> None:
        base = ["model", "--delay", "3", "--split", "val", "--episodes", "4", "--out", "out"]
        self.assertIsNone(mem_diag._problem(
            mem_diag._parser().parse_args(base), pathlib.Path(".")))
        cases = [
            ["model", "--delay", "-1", "--split", "val", "--episodes", "4", "--out", "out"],
            ["model", "--delay", "3", "--split", "val", "--episodes", "0", "--out", "out"],
            ["model", "--delay", "3", "--split", "test", "--episodes", "4", "--out", "out"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                self.assertIsNotNone(mem_diag._problem(
                    mem_diag._parser().parse_args(argv), pathlib.Path(".")))

    def test_unguarded_test_run_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name)
            saved = root / "model.npz"
            memory.save(saved, runtime_weights("5a"))
            out = root / "report.json"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = mem_diag.main(
                    [str(saved), "--delay", "3", "--split", "test", "--episodes", "4",
                     "--out", str(out)], experiments_dir=root / "experiments")
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())
            self.assertNotIn("Traceback", stderr.getvalue())

    def test_guarded_test_run_writes_the_full_report(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name)
            (root / "EXP-003-x.md").write_text("", encoding="utf-8")
            saved = root / "model.npz"
            memory.save(saved, runtime_weights("5b", seed=2))
            out = root / "report.json"
            code = mem_diag.main(
                [str(saved), "--delay", "2", "--split", "test", "--episodes", "4",
                 "--experiment", "EXP-003", "--commit", "abc", "--dirty", "no",
                 "--image", "img", "--out", str(out)], experiments_dir=root)
            self.assertEqual(code, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual((report["split"], report["variant"]), ("test", "5b"))
            self.assertEqual(report["scope"], mem_diag.SCOPE)
            self.assertIn("limits", report)
            self.assertIn("gate", report["divergence"]["max_abs_per_tick"])
            self.assertIn("gate_same_hidden", report["divergence"])
            self.assertEqual(set(report["divergence"]["reference"]),
                             {"pytorch_float64", "numpy_float64"})
            self.assertIn("reference_note", report["divergence"])
            self.assertEqual(set(report["divergence"]["reference_spread"]),
                             {"gate", "memory", "hidden", "output"})
            self.assertIn("pytorch64_only_episodes", report["divergence"])
            self.assertIn("hidden", report["sensitivity"]["per_tick"]["0"])
            self.assertIn("memory_perturbation", report["sensitivity"])
            self.assertIn("mask_symbols", report["memory_use"]["notes"])
            self.assertIn("gap", report["memory_use"])
            for name in ("swap_from_k", "hidden_swap_from_k", "zero_read_from_k",
                         "zero_read_before_k", "mask_symbols_from_k",
                         "mask_symbols_zero_read_from_k", "write_off_from_k"):
                self.assertIn(name, report["memory_use"]["per_tick"]["0"])
            self.assertIn("gate_mean_per_tick",
                          report["memory_use"]["per_tick"]["0"]["zero_read_from_k"])
            self.assertIn("gate_open_ticks",
                          report["memory_use"]["per_tick"]["0"]["zero_read_from_k"])


if __name__ == "__main__":
    unittest.main()
