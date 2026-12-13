"""LAB-004e: decision-based parity, the export report and the learning-speed report."""

from __future__ import annotations

import contextlib, io, json, pathlib, tempfile, unittest
from unittest import mock

import numpy as np

from runtime import checkpoint
from runtime.tests.test_policy import weights
from training.tests.test_lab004c import BASE, matrix, summarize, write_run

try:
    import torch  # noqa: F401

    from training import decisions

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False


class ExportTest(unittest.TestCase):
    def test_cells_hold_maxima_and_exceeded_lists_float64_references(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root, BASE, n=2, split="val", exceeded=True)
            code, payload, out, _, stderr = summarize([root], "val")
            self.assertEqual(code, 0, stderr)
            cell = payload["export"]["cells"]["supervised-d20"]
            self.assertEqual((cell["n"], cell["output_max_abs"], cell["hidden_max_abs"]),
                             (2, 0.2, 0.1))
            exceeded = payload["export"]["exceeded"]
            self.assertEqual(len(exceeded), 6)
            self.assertEqual(set(exceeded[0]), {
                "run", "output_max_abs", "hidden_max_abs", "numpy_float64_hidden_max_abs",
                "torch_float64_hidden_max_abs"})
            self.assertEqual((exceeded[0]["output_max_abs"], exceeded[0]["hidden_max_abs"],
                              exceeded[0]["numpy_float64_hidden_max_abs"],
                              exceeded[0]["torch_float64_hidden_max_abs"]),
                             (0.2, 0.1, 0.05, 0.02))
            self.assertIn("Export parity", out.read_text(encoding="utf-8"))


class AcquisitionTest(unittest.TestCase):
    def test_first_reaching_update_median_and_median_curve(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            curves = {
                (5, 0): [(0, 0.1), (50, 0.95)],
                (5, 1): [(0, 0.3), (50, 0.2), (100, 0.99)],
                (20, 0): [(0, 0.1), (50, 0.4)],
            }
            for (delay, seed), points in curves.items():
                write_run(root, "supervised", delay, seed, 0.5, split="val",
                          curve=[{"update": update, "val_accuracy": value}
                                 for update, value in points])
            code, payload, out, _, stderr = summarize([root], "val")
            self.assertEqual(code, 0, stderr)
            reached = payload["acquisition"]["supervised-d5"]
            self.assertEqual(reached["threshold"], 0.95)
            self.assertEqual(reached["updates_to_threshold"], {"0": 50, "1": 100})
            self.assertEqual((reached["median"], reached["not_reached"]), (75, 0))
            self.assertEqual(reached["median_curve"][0], [0, 0.2])
            self.assertAlmostEqual(reached["median_curve"][1][1], 0.575)
            self.assertEqual(reached["median_curve"][-1], [100, 0.99])
            never = payload["acquisition"]["supervised-d20"]
            self.assertEqual((never["median"], never["not_reached"]), (None, 1))
            self.assertEqual(never["updates_to_threshold"], {"0": None})
            self.assertIn("Learning speed", out.read_text(encoding="utf-8"))


class TestSplitRefusalTest(unittest.TestCase):
    def test_decisions_for_rl_and_a_curve_are_required(self) -> None:
        cases = {
            "rl decisions": (lambda root: matrix(root, {("rl", 20): 0.2}, decisions=False),
                             "decisions.json is missing"),
            "empty curve": (lambda root: matrix(root, BASE, curve=[]),
                            "manifest.curve is missing or empty"),
        }
        for label, (build, expected) in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as name:
                root = pathlib.Path(name) / "runs"
                root.mkdir()
                build(root)
                code, payload, out, document, stderr = summarize([root])
                self.assertNotEqual(code, 0)
                self.assertIn(expected, stderr)
                self.assertFalse(out.exists() or document.exists())


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class DecisionsContractTest(unittest.TestCase):
    RESULT = {"episodes": 2, "disagreements": 0, "single_disagreements": 0,
              "output_max_abs": 0.5, "hidden_max_abs": 0.3, "min_margin": 1.0,
              "numpy_float64_hidden_max_abs": 1e-7, "torch_float64_hidden_max_abs": 1e-7,
              "float64_disagreements_numpy": 0, "float64_disagreements_torch": 0}

    def _run(self, out: pathlib.Path, result: dict):
        stderr = io.StringIO()
        with mock.patch.object(decisions, "compare", return_value=result), \
                contextlib.redirect_stderr(stderr):
            code = decisions.main([str(self.model), "--delay", "2", "--split", "val",
                                   "--episodes", "2", "--out", str(out)])
        return code, stderr.getvalue()

    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.model = pathlib.Path(self.folder.name) / "c.npz"
        checkpoint.save(self.model, weights(seed=5))

    def tearDown(self) -> None:
        self.folder.cleanup()

    def test_float64_reference_is_reported_and_tolerance_only_warns(self) -> None:
        result = decisions.compare(weights(seed=3), np.zeros((3, 4, 6), np.float32))
        self.assertEqual(result["disagreements"], 0)
        self.assertLess(result["numpy_float64_hidden_max_abs"], 1e-4)
        self.assertLess(result["torch_float64_hidden_max_abs"], 1e-4)
        self.assertEqual((result["float64_disagreements_numpy"],
                          result["float64_disagreements_torch"]), (0, 0))
        out = pathlib.Path(self.folder.name) / "over.json"
        code, stderr = self._run(out, self.RESULT)
        self.assertEqual(code, 0, stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertIs(report["passed"], True)
        self.assertIs(report["tolerance_exceeded"], True)
        self.assertIn("WARNING tolerance", stderr)

    def test_disagreement_fails_with_a_report_but_non_finite_writes_none(self) -> None:
        out = pathlib.Path(self.folder.name) / "dis.json"
        code, _ = self._run(out, {**self.RESULT, "disagreements": 2})
        self.assertEqual(code, 1)
        self.assertIs(json.loads(out.read_text(encoding="utf-8"))["passed"], False)
        infinite = pathlib.Path(self.folder.name) / "inf.json"
        code, stderr = self._run(infinite, {**self.RESULT, "output_max_abs": float("inf")})
        self.assertEqual(code, 1)
        self.assertFalse(infinite.exists())
        self.assertNotIn("Traceback", stderr)


if __name__ == "__main__":
    unittest.main()
