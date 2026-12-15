"""Infra 45: the test ledger, unseen-delay decision reports and single-agent parity."""

from __future__ import annotations

import contextlib, io, json, os, pathlib, shutil, subprocess, tempfile, unittest
from unittest import mock

import numpy as np

from runtime import checkpoint
from runtime.agent import GruAgent
from runtime.tests.test_policy import weights

from training import e1_eval, probe

try:
    import torch  # noqa: F401

    from training import decisions

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "exp_run.sh"
HEADER = "utc\texperiment\tdelays\tunseen\tepisodes\tseeds\tcommit\n"
PROTOCOL = {"METHOD": "supervised", "SPLIT": "test", "JOBS": "1", "EXPERIMENT": "EXP-001",
            "SEEDS": " ".join(str(seed) for seed in range(100, 110)),
            "DELAYS": "5 20 60", "UNSEEN": "10 40 90", "UPDATES": "4000",
            "EPISODES": "2000"}
GIT = """#!/bin/sh
case "$*" in
  *"rev-parse --git-dir"*) exit 0 ;;
  *"rev-parse HEAD"*) echo 0000000 ;;
  *status*) tab=$(printf '\\t'); if [ -f "$LEDGER" ] && grep -q "$tab$EXPERIMENT$tab" "$LEDGER"; then echo "M ledger"; fi ;;
esac
exit 0
"""
DOCKER = """#!/bin/sh
echo "$*" >> "$DOCKER_LOG"
[ "$1" = image ] && echo fake-image && exit 0
out=""; delay=0; prev=""
for arg in "$@"; do
  [ "$prev" = "--out" ] && out=$arg
  [ "$prev" = "--delay" ] && delay=$arg
  prev=$arg
done
case "$out" in *.json) mkdir -p "$(dirname "$out")"; printf '{"delay": %s}\\n' "$delay" > "$out" ;; esac
echo "rows=$(grep -c . "$LEDGER")" >> "$DOCKER_LOG"; exit "${FAKE_DOCKER_RC:-0}"
"""


def sandbox(folder: pathlib.Path) -> dict:
    """A copied script inside a fake repo with fake ``git`` and ``docker`` binaries."""
    (folder / "training").mkdir()
    shutil.copy(SCRIPT, folder / "training" / "exp_run.sh")
    (folder / "scripts").mkdir()
    shutil.copy(SCRIPT.parents[1] / "scripts" / "test_ledger.sh",
                folder / "scripts" / "test_ledger.sh")
    (folder / "docs" / "experiments").mkdir(parents=True)
    for name in ("EXP-001-x.md", "EXP-002-x.md"):
        (folder / "docs" / "experiments" / name).write_text("# entry\n", encoding="utf-8")
    binaries = folder / "bin"
    binaries.mkdir()
    for name, body in (("git", GIT), ("docker", DOCKER)):
        (binaries / name).write_text(body, encoding="utf-8")
        (binaries / name).chmod(0o755)
    return {**os.environ, **PROTOCOL, "PATH": f"{binaries}:/usr/bin:/bin", "DOCKER_LOG":
            str(folder / "docker.log"),
            "LEDGER": str(folder / "docs" / "experiments" / "ledger-for-test.tsv")}


def run(folder: pathlib.Path, env: dict, **overrides: str):
    return subprocess.run(["bash", str(folder / "training" / "exp_run.sh")], cwd=folder,
                          env={**env, **overrides}, capture_output=True, text=True, timeout=300)


def ledger(folder: pathlib.Path, env: dict) -> list[str]:
    return pathlib.Path(env["LEDGER"]).read_text(encoding="utf-8").splitlines()


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class SingleAgentTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.model = pathlib.Path(folder.name) / "c.npz"
        checkpoint.save(self.model, weights(seed=5))
        self.x = np.random.default_rng(7).standard_normal((3, 4, 6), dtype=np.float32)

    def test_single_path_agrees_and_a_substituted_agent_fails_the_run(self) -> None:
        self.assertEqual(decisions.compare(weights(seed=5), self.x)["single_disagreements"], 0)

        class Flipped(GruAgent):
            def act(self, observation) -> int:
                return (super().act(observation) + 1) % self._policy.outputs

        real, stderr = decisions.compare, io.StringIO()
        out = pathlib.Path(self.model.parent) / "s.json"
        with mock.patch.object(decisions, "compare",
                               lambda w, x: real(w, x, agent_factory=Flipped)), \
                contextlib.redirect_stderr(stderr):
            code = decisions.main([str(self.model), "--delay", "2", "--split", "val",
                                   "--episodes", "4", "--out", str(out)])
        self.assertEqual(code, 1)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertIs(report["passed"], False)
        self.assertEqual(report["single_disagreements"], 4)
        self.assertIn("FAILED", stderr.getvalue())

    def test_a_test_split_call_needs_the_exp_run_block_token(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        directory = pathlib.Path(folder.name) / "experiments"
        directory.mkdir()
        (directory / "EXP-001-x.md").write_text("# entry\n", encoding="utf-8")
        token = pathlib.Path(folder.name) / "test-block.json"
        ledger = pathlib.Path(folder.name) / "ledger.tsv"
        ledger.write_text(HEADER + "2026-12-14T00:00:00Z\tEXP-001\t2\t\t2\t100\tcommit\n",
                          "utf-8")
        token.write_text(json.dumps({"experiment": "EXP-001", "commit": "abc",
                                     "utc": "2026-12-14T00:00:00Z", "delays": "2",
                                     "episodes": 2, "start": 0, "kind": "test"}), "utf-8")
        base = ["cp.npz", "--delay", "2", "--split", "test", "--episodes", "2",
                "--experiment", "EXP-001", "--commit", "abc", "--image", "img",
                "--dirty", "no", "--out", "out.json"]
        registered = [*base, "--test-block", str(token)]
        with mock.patch.dict(os.environ, {"LEDGER": str(ledger)}):
            self.assertIn("training/exp_run.sh",
                          decisions._problem(decisions._parser().parse_args(base), directory))
            self.assertIsNone(decisions._problem(
                decisions._parser().parse_args(registered), directory))
            token.write_text(json.dumps({"experiment": "EXP-001", "commit": "def",
                                         "utc": "2026-12-14T00:00:00Z", "delays": "2",
                                         "episodes": 2, "start": 0, "kind": "test"}), "utf-8")
            self.assertIn("does not match", decisions._problem(
                decisions._parser().parse_args(registered), directory))
            token.write_text(json.dumps({"experiment": "EXP-001", "commit": "abc",
                                         "utc": "2026-12-14T00:00:00Z", "delays": "60",
                                         "episodes": 2, "start": 0, "kind": "test"}), "utf-8")
            self.assertIn("does not match delay", decisions._problem(
                decisions._parser().parse_args(registered), directory))

    def test_eval_and_probe_require_the_test_block_token(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = pathlib.Path(name) / "experiments"
            directory.mkdir()
            (directory / "EXP-001-x.md").write_text("# entry\n", encoding="utf-8")
            token = pathlib.Path(name) / "test-block.json"
            ledger = pathlib.Path(name) / "ledger.tsv"
            ledger.write_text(HEADER + "2026-12-14T00:00:00Z\tEXP-001\t2\t\t2\t100\tcommit\n",
                              "utf-8")
            token.write_text(json.dumps({"experiment": "EXP-001", "commit": "abc",
                                         "utc": "2026-12-14T00:00:00Z", "delays": "2",
                                         "episodes": 2, "start": 0, "kind": "test"}))
            base = ["c.npz", "--delay", "2", "--split", "test", "--episodes", "2",
                    "--experiment", "EXP-001", "--commit", "abc", "--image", "img",
                    "--dirty", "no", "--out", "out.json"]
            with mock.patch.dict(os.environ, {"LEDGER": str(ledger)}):
                for module in (e1_eval, probe):
                    args = module._parser().parse_args(base)
                    self.assertIn("training/exp_run.sh", module._problem(args, directory))
                    args = module._parser().parse_args([*base, "--test-block", str(token)])
                    self.assertIsNone(module._problem(args, directory))

    def test_memory_checkpoint_parity_reports_a_disagreement(self) -> None:
        from runtime import memory
        from training.tests.test_mem import weights as memory_weights
        weights = memory_weights("5b", seed=3)
        x = np.random.default_rng(1).random((4, 2, 6), dtype=np.float32)
        result = decisions.compare(weights, x)
        self.assertEqual((result["variant"], result["disagreements"],
                          result["single_disagreements"]), ("5b", 0, 0))
        self.assertNotIn("numpy_float64_hidden_max_abs", result)
        self.assertNotIn("float64_disagreements_torch", result)
        with tempfile.TemporaryDirectory() as name:
            model = pathlib.Path(name) / "m.npz"
            memory.save(model, weights)
            out, stderr = pathlib.Path(name) / "d.json", io.StringIO()
            bad = {**result, "episodes": 2000, "disagreements": 2}
            with mock.patch.object(decisions, "compare", return_value=bad), \
                    contextlib.redirect_stderr(stderr):
                code = decisions.main([str(model), "--delay", "2", "--split", "val",
                                       "--episodes", "2000", "--out", str(out)])
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual((code, report["episodes"], report["disagreements"],
                              report["passed"]), (1, 2000, 2, False))
            self.assertIn("disagreements': 2", stderr.getvalue())


@unittest.skipUnless(shutil.which("bash"), "bash is required to exercise exp_run.sh")
class LedgerTest(unittest.TestCase):
    def test_a_row_is_written_before_the_first_container_and_a_reuse_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            env = sandbox(folder)
            pathlib.Path(env["LEDGER"]).write_text(HEADER, encoding="utf-8")
            first = run(folder, env, NAME="first", FAKE_DOCKER_RC="1")
            self.assertIn("at least one job failed", first.stderr)
            log = (folder / "docker.log").read_text(encoding="utf-8")
            self.assertIn("rows=2", log)  # the row exists before the first container
            self.assertIn("--dirty no", log)  # the row does not make this run dirty
            row = ledger(folder, env)[-1].split("\t")
            self.assertEqual(len(row), 7)
            self.assertRegex(row[0], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
            token = json.loads((folder / "training" / "runs" / "first" / "test-block.json")
                               .read_text(encoding="utf-8"))
            self.assertEqual((token["experiment"], token["commit"]), ("EXP-001", "0000000"))
            second = run(folder, env, NAME="second")
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("EXP-001 is already recorded", second.stderr)
            self.assertEqual(len(ledger(folder, env)), 2)
            self.assertFalse((folder / "training" / "runs" / "second").exists())

    def test_a_block_shared_with_another_experiment_only_warns(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            env = sandbox(folder)
            row = "unknown\tEXP-001\t5 20 60\t10 40 90\t2000\t100 101\tbb55de7\n"
            pathlib.Path(env["LEDGER"]).write_text(HEADER + row, encoding="utf-8")
            result = run(folder, env, EXPERIMENT="EXP-002", NAME="shared", FAKE_DOCKER_RC="1")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("WARNING EXP-001 already used the test block", result.stderr)
            self.assertIn("\tEXP-002\t", ledger(folder, env)[-1])
            marker = folder / "training" / "runs" / "shared" / "test-block-shared-with.txt"
            self.assertEqual(marker.read_text(encoding="utf-8").strip(), "EXP-001")

    def test_each_unseen_delay_gets_its_own_decision_report(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            env = sandbox(folder)
            self.assertEqual(run(folder, env, NAME="decisions").returncode, 0)
            root = folder / "training" / "runs" / "decisions"
            self.assertEqual(len(list(root.glob("*-d20-s*/decisions-d90.json"))), 10)
            for delay in (10, 40, 90):
                path = root / "supervised-d20-s100" / f"decisions-d{delay}.json"
                self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["delay"], delay)
            plain = root / "supervised-d20-s100" / "decisions.json"
            self.assertEqual(json.loads(plain.read_text(encoding="utf-8"))["delay"], 20)


if __name__ == "__main__":
    unittest.main()
