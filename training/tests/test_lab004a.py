"""LAB-004: guarded test split, frozen-checkpoint E1 evaluation and decision parity."""

from __future__ import annotations

import contextlib, io, json, pathlib, subprocess, sys, tempfile, unittest
from unittest import mock

import numpy as np

from runtime import checkpoint
from runtime.tests.test_policy import weights
from training import data, e1_eval, guard

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False


class DataGuardTest(unittest.TestCase):
    def test_test_split_and_guard_rules(self) -> None:
        with self.assertRaises(ValueError):
            data.batch("test", 0, 2, 2)
        self.assertEqual(data.batch("test", 0, 2, 2, allow_test=True)[0].shape, (4, 2, 6))
        with tempfile.TemporaryDirectory() as name:
            directory = pathlib.Path(name)
            self.assertIsNone(guard.check_split("val", None, "u", "u", "u", directory))
            bad = (("test", None, "c", "i", "no"), ("test", "EXP-1", "c", "i", "no"),
                   ("test", "EXP-001", "c", "i", "no"), ("test", "EXP-001", "unknown", "i", "no"),
                   ("test", "EXP-001", "c", "unknown", "no"), ("test", "EXP-001", "c", "i", "yes"))
            for args in bad:
                self.assertTrue(guard.check_split(*args, directory), args)
            (directory / "EXP-001-entry.md").write_text("x", encoding="utf-8")
            self.assertIsNone(guard.check_split("test", "EXP-001", "c", "i", "no", directory))


class E1EvalTest(unittest.TestCase):
    def test_cli_reports_agents_refuses_test_and_imports_no_torch(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[2]
        code = "import sys, training.e1_eval, runtime.agent; raise SystemExit('torch' in sys.modules)"
        self.assertEqual(subprocess.run([sys.executable, "-c", code], cwd=root).returncode, 0)
        with tempfile.TemporaryDirectory() as name:
            tmp = pathlib.Path(name)
            model = tmp / "c.npz"
            checkpoint.save(model, weights(seed=1))
            out, stderr = tmp / "e.json", io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = e1_eval.main([str(model), "--delay", "3", "--split", "val",
                                     "--episodes", "24", "--commit", "abc", "--image", "img",
                                     "--dirty", "no", "--out", str(out)])
            self.assertEqual(code, 0, stderr.getvalue())
            report = json.loads(out.read_text(encoding="utf-8"))
            fields = {"accuracy", "trace_sha256", "cpu_us_per_act", "peak_rss_kib"}
            for agent in ("gru", "random", "reactive", "scripted_memory"):
                self.assertTrue(fields <= set(report["agents"][agent]), agent)
            refused = tmp / "t.json"
            self.assertNotEqual(e1_eval.main([str(model), "--delay", "3", "--split", "test",
                                              "--episodes", "4", "--out", str(refused)]), 0)
            self.assertFalse(refused.exists())
            self.assertNotIn("Traceback", stderr.getvalue())

    def test_gap_below_point_two_is_refused_without_a_file(self) -> None:
        results = {"gru": {}, "random": {"accuracy": 0.8}, "reactive": {},
                   "scripted_memory": {"accuracy": 0.9}}
        with tempfile.TemporaryDirectory() as name:
            tmp = pathlib.Path(name)
            out, stderr = tmp / "e.json", io.StringIO()
            with mock.patch.object(e1_eval, "_evaluate_all", return_value=results), \
                    contextlib.redirect_stderr(stderr):
                code = e1_eval.main([str(tmp / "c.npz"), "--delay", "3", "--split", "val",
                                     "--episodes", "4", "--out", str(out)])
            self.assertNotEqual(code, 0)
            self.assertIn("scripted_memory - random", stderr.getvalue())
            self.assertFalse(out.exists())


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class DecisionsTest(unittest.TestCase):
    def test_agreement_and_a_swapped_torch_side(self) -> None:
        from training import decisions, model

        base, x = weights(seed=3), np.zeros((3, 6, 6), np.float32)
        result = decisions.compare(base, x)
        self.assertEqual((result["episodes"], result["disagreements"]), (6, 0))
        self.assertLessEqual(result["output_max_abs"], 1e-4)
        runtime = dict(base)
        runtime["weight_out"] = np.zeros_like(base["weight_out"])
        runtime["bias_out"] = np.array([0, 1, 0, 0], np.float32)
        swapped = {key: value.copy() for key, value in runtime.items()}
        swapped["bias_out"] = np.array([1, 0, 0, 0], np.float32)
        original = model.from_weights
        with mock.patch.object(decisions.model, "from_weights", lambda _: original(swapped)):
            result = decisions.compare(runtime, x)
        self.assertEqual(result["disagreements"], 6)
        self.assertGreater(result["output_max_abs"], 1e-4)

    def test_non_finite_report_and_refusal(self) -> None:
        from training import decisions

        bad = weights()
        bad["bias_out"] = bad["bias_out"].copy()
        bad["bias_out"][0] = np.float32(np.inf)
        self.assertEqual(decisions.compare(bad, np.zeros((3, 2, 6), np.float32))["output_max_abs"],
                         float("inf"))
        with tempfile.TemporaryDirectory() as name:
            tmp = pathlib.Path(name)
            model, out = tmp / "c.npz", tmp / "d.json"
            checkpoint.save(model, weights(seed=5))
            self.assertEqual(decisions.main([str(model), "--delay", "2", "--split", "val",
                                             "--episodes", "8", "--commit", "abc",
                                             "--dirty", "no", "--image", "img",
                                             "--experiment", "EXP-001",
                                             "--out", str(out)]), 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertIs(report["passed"], True)
            for field in ("commit", "image", "dirty", "experiment", "delay",
                          "checkpoint_sha256"):
                self.assertIn(field, report)
            self.assertEqual((report["commit"], report["image"], report["dirty"],
                              report["experiment"]), ("abc", "img", "no", "EXP-001"))
            refused, stderr = tmp / "t.json", io.StringIO()
            infinite = {"episodes": 2, "disagreements": 0, "output_max_abs": float("inf"),
                        "hidden_max_abs": 0.0, "min_margin": float("inf")}
            with mock.patch.object(decisions, "compare", return_value=infinite):
                with contextlib.redirect_stderr(stderr):
                    self.assertNotEqual(decisions.main([str(model), "--delay", "2", "--split",
                                                        "val", "--episodes", "2",
                                                        "--out", str(refused)]), 0)
            self.assertFalse(refused.exists())
            self.assertNotEqual(decisions.main([str(model), "--delay", "2", "--split", "test",
                                                "--episodes", "4", "--out", str(refused)]), 0)
            self.assertNotIn("Traceback", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
