"""Issue 45: shared test ledger, mem runner decisions and test-block tokens."""

from __future__ import annotations

import json, os, pathlib, shutil, subprocess, tempfile, unittest
from unittest import mock

from training import guard
ROOT = pathlib.Path(__file__).resolve().parents[2]
HEADER = "utc\texperiment\tdelays\tunseen\tepisodes\tseeds\tcommit\n"
SEEDS = " ".join(str(seed) for seed in range(100, 110))
GIT = "#!/bin/sh\ncase \"$*\" in *\"rev-parse HEAD\"*) echo 0000000 ;; esac\nexit 0\n"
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
exit "${FAKE_DOCKER_RC:-0}"
"""
def sandbox(folder: pathlib.Path, script: str, experiment: str) -> dict:
    (folder / "training").mkdir()
    (folder / "scripts").mkdir()
    shutil.copy(ROOT / "training" / script, folder / "training" / script)
    shutil.copy(ROOT / "scripts" / "test_ledger.sh", folder / "scripts" / "test_ledger.sh")
    (folder / "docs" / "experiments").mkdir(parents=True)
    (folder / f"docs/experiments/{experiment}-x.md").write_text("# entry\n", "utf-8")
    binaries = folder / "bin"
    binaries.mkdir()
    for name, body in (("git", GIT), ("docker", DOCKER)):
        path = binaries / name
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)
    return {**os.environ, "PATH": f"{binaries}:/usr/bin:/bin",
            "DOCKER_LOG": str(folder / "docker.log"),
            "LEDGER": str(folder / "docs" / "experiments" / "ledger-for-test.tsv")}

def run(folder: pathlib.Path, script: str, env: dict, **overrides: str):  # noqa: D103
    return subprocess.run(["bash", str(folder / "training" / script)], cwd=folder,
                          env={**env, **overrides}, capture_output=True, text=True, timeout=120)

class TestBlockTokenTest(unittest.TestCase):
    def test_token_is_required_matches_row_and_ignores_forged_ledger_path(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            token = pathlib.Path(name) / "test-block.json"
            self.assertIn("training/exp_run.sh",
                          guard.check_test_block("test", None, "EXP-001", "abc"))
            ledger = pathlib.Path(name) / "ledger.tsv"
            row_line = "2026-12-14T00:00:00Z\tEXP-001\t5 20 60\t10 40 90\t2000\t100\tcommit\n"
            ledger.write_text(HEADER + row_line, encoding="utf-8")
            forged = pathlib.Path(name) / "forged.tsv"
            forged.write_text(HEADER + row_line, encoding="utf-8")
            row = {"experiment": "EXP-001", "commit": "abc",
                   "utc": "2026-12-14T00:00:00Z", "delays": "5 20 60",
                   "unseen": "10 40 90", "episodes": 2000, "start": 0, "kind": "test"}
            token.write_text(json.dumps({**row, "ledger": str(forged)}))
            with mock.patch.dict(os.environ, {"LEDGER": str(ledger)}):
                self.assertIsNone(guard.check_test_block("test", str(token), "EXP-001", "abc",
                                                         20, 2000, 0))
                self.assertIsNone(guard.check_test_block("test", str(token), "EXP-001", "abc",
                                                         40, 2000, 0))
                self.assertIn("does not match delay", guard.check_test_block(
                    "test", str(token), "EXP-001", "abc", 99, 2000, 0))
                self.assertIn("does not match episodes", guard.check_test_block(
                    "test", str(token), "EXP-001", "abc", 20, 1999, 0))
                self.assertIn("does not match start", guard.check_test_block(
                    "test", str(token), "EXP-001", "abc", 20, 2000, 1))
                token.write_text(json.dumps({**row, "utc": "2026-12-14T00:00:01Z"}))
                self.assertIn("no matching row", guard.check_test_block(
                    "test", str(token), "EXP-001", "abc", 20, 2000, 0))
                token.write_text(json.dumps({**row, "commit": "def"}))
                self.assertIn("does not match", guard.check_test_block(
                    "test", str(token), "EXP-001", "abc", 20, 2000, 0))
                ledger.write_text(HEADER, encoding="utf-8")
                token.write_text(json.dumps({**row, "ledger": str(forged)}))
                self.assertIn("no matching row", guard.check_test_block(
                    "test", str(token), "EXP-001", "abc", 20, 2000, 0))
                self.assertIsNone(guard.check_test_block("val", None, None, "u"))

class MemRunnerLedgerTest(unittest.TestCase):
    def test_block_row_token_decisions_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            env = sandbox(folder, "mem_exp_run.sh", "EXP-003")
            env.update({"VARIANT": "5a", "SPLIT": "test", "JOBS": "1",
                        "EXPERIMENT": "EXP-003", "SEEDS": SEEDS, "UPDATES": "4000",
                        "EPISODES": "2000"})
            pathlib.Path(env["LEDGER"]).write_text(HEADER, encoding="utf-8")
            result = run(folder, "mem_exp_run.sh", env, NAME="mem")
            self.assertEqual(result.returncode, 0, result.stderr)
            row = pathlib.Path(env["LEDGER"]).read_text().splitlines()[-1].split("\t")
            self.assertEqual(len(row), 7)
            self.assertEqual((row[1], row[2], row[4]), ("EXP-003", "60", "2000"))
            token = json.loads((folder / "training/runs/mem/test-block.json").read_text())
            self.assertEqual((token["experiment"], token["commit"], token["kind"],
                              token["delays"], token["unseen"], token["episodes"],
                              token["start"]),
                             ("EXP-003", "0000000", "test", "60", "", 2000, 0))
            self.assertTrue(token["utc"].endswith("Z"))
            with mock.patch.dict(os.environ, {"LEDGER": env["LEDGER"]}):
                self.assertIsNone(guard.check_test_block(
                    "test", str(folder / "training/runs/mem/test-block.json"),
                    "EXP-003", "0000000", 60, 2000, 0))
            log = (folder / "docker.log").read_text()
            self.assertIn("training.mem_e1_eval", log)
            self.assertIn("training.decisions", log)
            self.assertEqual(log.count("--test-block"), 20)  # eval + decisions per seed
            again = run(folder, "mem_exp_run.sh", env, NAME="again")
            self.assertNotEqual(again.returncode, 0,
                                (again.stderr, pathlib.Path(env["LEDGER"]).read_text()))
            self.assertIn("EXP-003 is already recorded", again.stderr)
            self.assertFalse((folder / "training/runs/again").exists())
            parity = run(folder, "mem_exp_run.sh", env, NAME="parity", TEST_BLOCK_KIND="parity")
            self.assertEqual(parity.returncode, 0, parity.stderr)
            self.assertTrue(pathlib.Path(env["LEDGER"]).read_text().splitlines()[-1]
                            .endswith("\tparity"))
            unused = pathlib.Path(name + "-unused")
            unused.mkdir()
            unused_env = sandbox(unused, "mem_exp_run.sh", "EXP-009")
            unused_env.update({"VARIANT": "5a", "SPLIT": "test", "JOBS": "1",
                               "EXPERIMENT": "EXP-009", "SEEDS": SEEDS, "UPDATES": "4000",
                               "EPISODES": "2000", "TEST_BLOCK_KIND": "parity"})
            refused = run(unused, "mem_exp_run.sh", unused_env, NAME="p")
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("prior test row", refused.stderr)
            pathlib.Path(env["LEDGER"]).write_text(
                HEADER + "unknown\tEXP-001\t5 20 60\t10 40 90\t1000\t100\tbb55de7\n")
            overlap = run(folder, "mem_exp_run.sh", env, NAME="overlap")
            self.assertNotEqual(overlap.returncode, 0)
            self.assertIn("overlaps", overlap.stderr)
            self.assertFalse((folder / "training/runs/overlap").exists())
            committed = (ROOT / "docs/experiments/test-ledger.tsv").read_text("utf-8")
            pathlib.Path(env["LEDGER"]).write_text(committed, "utf-8")
            shared = run(folder, "mem_exp_run.sh", env, NAME="shared", EXPERIMENT="EXP-003")
            self.assertEqual(shared.returncode, 0, shared.stderr)
            self.assertIn("WARNING", shared.stderr)
            self.assertIn("shared-with:", pathlib.Path(env["LEDGER"]).read_text("utf-8")
                          .splitlines()[-1])

    def test_exp_run_whole_test_sequence_accepts_all_delays(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            env = sandbox(folder, "exp_run.sh", "EXP-001")
            env.update({"METHOD": "supervised", "SPLIT": "test", "JOBS": "1",
                        "EXPERIMENT": "EXP-001", "SEEDS": SEEDS, "DELAYS": "5 20 60",
                        "UNSEEN": "10 40 90", "UPDATES": "4000", "EPISODES": "2000"})
            pathlib.Path(env["LEDGER"]).write_text(HEADER, encoding="utf-8")
            result = run(folder, "exp_run.sh", env, NAME="exp")
            self.assertEqual(result.returncode, 0, result.stderr)
            token_path = folder / "training/runs/exp/test-block.json"
            token = json.loads(token_path.read_text())
            self.assertEqual((token["delays"], token["unseen"]), ("5 20 60", "10 40 90"))
            with mock.patch.dict(os.environ, {"LEDGER": env["LEDGER"]}):
                for delay in (5, 20, 60, 10, 40, 90):
                    self.assertIsNone(guard.check_test_block(
                        "test", str(token_path), "EXP-001", "0000000", delay, 2000, 0))
                self.assertIn("does not match delay", guard.check_test_block(
                    "test", str(token_path), "EXP-001", "0000000", 99, 2000, 0))
            log = (folder / "docker.log").read_text()
            for delay in (10, 40, 90):
                self.assertIn(f"training.e1_eval", log)
                self.assertIn(f"--delay {delay} --split test", log)

    def test_val_runs_decisions_at_every_unseen_delay(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            env = sandbox(folder, "mem_exp_run.sh", "EXP-003")
            env.update({"VARIANT": "5a", "SPLIT": "val", "JOBS": "1", "SEEDS": "0",
                        "DELAYS": "20", "UNSEEN": "10 40 90", "UPDATES": "1", "EPISODES": "2"})
            result = run(folder, "mem_exp_run.sh", env, NAME="val")
            self.assertEqual(result.returncode, 0, result.stderr)
            root = folder / "training/runs/val/5a-d20-s0"
            for delay in (10, 40, 90):
                self.assertEqual(json.loads(
                    (root / f"decisions-d{delay}.json").read_text())["delay"], delay)
            self.assertEqual(json.loads((root / "decisions.json").read_text())["delay"], 20)
