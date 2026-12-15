"""LAB-004f: the registered EXP-001/EXP-002 protocol is machine-checked."""

from __future__ import annotations

import contextlib, io, json, os, pathlib, shutil, subprocess, tempfile, unittest

from training import exp_summary
from training.tests.test_lab004c import BASE, RL, matrix, write_run

try:
    import torch  # noqa: F401

    from training import rl_run

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "exp_run.sh"
SEEDS = " ".join(str(seed) for seed in range(100, 110))
PROTOCOL = {"SEEDS": SEEDS, "DELAYS": "5 20 60", "UNSEEN": "10 40 90",
            "UPDATES": "4000", "EPISODES": "2000"}


def summary(roots: list[pathlib.Path], split: str = "test", *extra: str):
    """``summarize`` with additional CLI flags such as ``--require-rl``."""
    folder = pathlib.Path(tempfile.mkdtemp())
    out, document = folder / "summary.md", folder / "summary.json"
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        code = exp_summary.main([*map(str, roots), "--split", split, "--out", str(out),
                                 "--json", str(document), *extra])
    payload = json.loads(document.read_text(encoding="utf-8")) if document.exists() else None
    return code, payload, out, document, stderr.getvalue()


def edit_reports(root: pathlib.Path, pattern: str, **changes) -> None:
    for path in root.glob(pattern):
        report = json.loads(path.read_text(encoding="utf-8"))
        report.update(changes)
        path.write_text(json.dumps(report), encoding="utf-8")


class ProtocolRefusalTest(unittest.TestCase):
    def _refuse(self, build, expected: str) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            build(root)
            code, _, out, document, stderr = summary([root])
            self.assertNotEqual(code, 0)
            self.assertIn(expected, stderr)
            self.assertNotIn("Traceback", stderr)
            self.assertFalse(out.exists())
            self.assertFalse(document.exists())

    def test_every_protocol_field_is_pinned(self) -> None:
        cases = {
            "updates": (lambda root: matrix(root, BASE, updates=3999),
                        "config.updates 3999 is not 4000"),
            "eval every": (lambda root: matrix(root, BASE, eval_every=100),
                           "config.eval_every 100 is not 50"),
            "val episodes": (lambda root: matrix(root, BASE, val_episodes=100),
                             "config.val_episodes 100 is not 512"),
            "supervised data start": (lambda root: matrix(root, BASE, data_start=0),
                                      "config.data_start 0 is not"),
            "rl data start": (lambda root: matrix(root, {**BASE, **RL, ("rl", 20): 0.2},
                                                  data_start=0),
                              "config.data_start 0 is not"),
            "missing data start": (lambda root: matrix(root, BASE, omit=("data_start",)),
                                   "config.data_start is missing"),
            "missing eval every": (lambda root: matrix(root, BASE, omit=("eval_every",)),
                                   "config.eval_every is missing"),
            "missing val episodes": (lambda root: matrix(root, BASE, omit=("val_episodes",)),
                                     "config.val_episodes is missing"),
        }
        for label, (build, expected) in cases.items():
            with self.subTest(label):
                self._refuse(build, expected)

    def test_manifests_without_protocol_fields_are_refused(self) -> None:
        """Absence of a protocol field is a refusal, not a reason to skip the check."""
        def build(root: pathlib.Path) -> None:
            matrix(root, BASE, omit=("data_start", "eval_every", "val_episodes"))

        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            build(root)
            code, _, out, document, stderr = summary([root])
            self.assertNotEqual(code, 0)
            for field in ("data_start", "eval_every", "val_episodes"):
                self.assertIn(f"config.{field} is missing", stderr)
            self.assertNotIn("Traceback", stderr)
            self.assertFalse(out.exists() or document.exists())

    def test_require_rl_reports_each_missing_rl_cell_once(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root, BASE)
            matrix(root, {("rl", 5): 1.0, ("rl", 60): 0.5})
            code, _, _, _, stderr = summary([root], "test", "--require-rl")
            self.assertNotEqual(code, 0)
            self.assertEqual(stderr.count("rl-d20: cell is missing"), 1, stderr)

    def test_seeds_are_exactly_100_to_109_per_cell(self) -> None:
        def outside(root: pathlib.Path) -> None:
            matrix(root, BASE)
            write_run(root, "supervised", 5, 99, 1.0)

        def missing(root: pathlib.Path) -> None:
            matrix(root, BASE)
            shutil.rmtree(root / "supervised-d20-s105")

        self._refuse(outside, "seed 99 is not in 100..109")
        self._refuse(missing, "supervised-d20: missing seeds [105]")

    def test_every_report_needs_2000_episodes(self) -> None:
        for pattern in ("*/eval-d20.json", "*/probe.json", "*/decisions.json"):
            with self.subTest(pattern=pattern):
                def build(root: pathlib.Path, pattern: str = pattern) -> None:
                    matrix(root, BASE)
                    edit_reports(root, pattern, episodes=1000)

                self._refuse(build, "episodes 1000 is not 2000")

    def test_require_rl_needs_the_complete_rl_cells(self) -> None:
        def supervised_only(root: pathlib.Path) -> None:
            matrix(root, BASE)

        def missing_d20(root: pathlib.Path) -> None:
            matrix(root, BASE)
            matrix(root, {("rl", 5): 1.0, ("rl", 60): 0.5})

        for label, build in (("none", supervised_only), ("partial", missing_d20)):
            with self.subTest(label), tempfile.TemporaryDirectory() as name:
                root = pathlib.Path(name) / "runs"
                root.mkdir()
                build(root)
                code, _, out, document, stderr = summary([root], "test", "--require-rl")
                self.assertNotEqual(code, 0)
                self.assertIn("rl-d20: cell is missing", stderr)
                self.assertFalse(out.exists() or document.exists())

    def test_require_rl_accepts_the_complete_set(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root, {**BASE, **RL, ("rl", 20): 0.2})
            code, _, _, _, stderr = summary([root], "test", "--require-rl")
            self.assertEqual(code, 0, stderr)


@unittest.skipUnless(shutil.which("bash"), "bash is required to exercise exp_run.sh")
class ExpRunProtocolTest(unittest.TestCase):
    def _refuse(self, **overrides: str) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            (folder / "training").mkdir()
            shutil.copy(SCRIPT, folder / "training" / "exp_run.sh")
            (folder / "scripts").mkdir()
            shutil.copy(SCRIPT.parents[1] / "scripts" / "test_ledger.sh",
                        folder / "scripts" / "test_ledger.sh")
            environment = {**os.environ, "PATH": "/usr/bin:/bin", "METHOD": "supervised",
                           "SPLIT": "test", "EXPERIMENT": "EXP-001", "JOBS": "1",
                           "NAME": "refused", **PROTOCOL, **overrides}
            result = subprocess.run(["bash", str(folder / "training" / "exp_run.sh")],
                                    cwd=folder, env=environment, capture_output=True,
                                    text=True, timeout=120)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("SPLIT=test", result.stderr)
            self.assertFalse((folder / "training" / "runs" / "refused").exists())

    def test_budget_and_seeds_must_match_the_registered_protocol(self) -> None:
        for overrides in ({"UPDATES": "2000"}, {"EPISODES": "1"},
                          {"SEEDS": "0 1 2"}, {"SEEDS": " ".join(["100"] * 10 + ["101"])},
                          {"DELAYS": "5 20"}, {"UNSEEN": "10 40"}):
            with self.subTest(overrides=overrides):
                self._refuse(**overrides)


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class RlManifestProtocolTest(unittest.TestCase):
    def test_the_manifest_records_the_training_start(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            out = pathlib.Path(name) / "run"
            self.assertEqual(rl_run.main([
                "--task", "e2", "--delay", "0", "--seed", "7", "--updates", "1",
                "--batch", "2", "--eval-every", "1", "--val-episodes", "2",
                "--out", str(out)]), 0)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["config"]["data_start"], 70_000_000)


if __name__ == "__main__":
    unittest.main()
