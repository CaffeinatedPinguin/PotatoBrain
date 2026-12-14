"""LAB-004d: the run script refuses a result directory that already holds files."""

from __future__ import annotations

import os, pathlib, shutil, subprocess, tempfile, unittest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "exp_run.sh"


@unittest.skipUnless(shutil.which("bash"), "bash is required to exercise exp_run.sh")
class ExpRunTest(unittest.TestCase):
    def test_a_non_empty_result_directory_is_refused_before_docker(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            (folder / "training").mkdir()
            script = folder / "training" / "exp_run.sh"
            shutil.copy(SCRIPT, script)
            (folder / "scripts").mkdir()
            shutil.copy(SCRIPT.parents[1] / "scripts" / "test_ledger.sh",
                        folder / "scripts" / "test_ledger.sh")
            used = folder / "training" / "runs" / "used"
            used.mkdir(parents=True)
            (used / "old.json").write_text("{}", encoding="utf-8")
            environment = {**os.environ, "PATH": "/usr/bin:/bin", "METHOD": "supervised",
                           "SPLIT": "val", "SEEDS": "0", "DELAYS": "5", "UNSEEN": "",
                           "UPDATES": "1", "EPISODES": "1", "JOBS": "1", "NAME": "used"}
            result = subprocess.run(["bash", str(script)], cwd=folder, env=environment,
                                    capture_output=True, text=True, timeout=120)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already exists and is not empty", result.stderr)
            self.assertTrue((used / "old.json").is_file())


if __name__ == "__main__":
    unittest.main()
