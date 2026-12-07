"""LAB-004c: bootstrap intervals, H1/H2 verdicts and refusals of the evaluation summary."""

from __future__ import annotations

import contextlib, hashlib, io, json, pathlib, tempfile, unittest

from training import exp_summary


def write_run(root: pathlib.Path, method: str, delay: int, seed: int, value: float, *,
              split: str = "test", commit: str = "abc", image: str = "img",
              dirty: str = "no", experiment: str | None = "EXP-001",
              updates: int = 2000, batch: int = 64, lr: float = 0.01,
              eval_hash: str | None = None, extra: tuple[int, ...] = ()) -> None:
    """One result directory with the fields the summarizer reads."""
    directory = root / f"{method}-d{delay}-s{seed}"
    directory.mkdir(parents=True)
    blob = f"{method}-{delay}-{seed}".encode()
    sha = hashlib.sha256(blob).hexdigest()
    (directory / "checkpoint.npz").write_bytes(blob)
    (directory / "manifest.json").write_text(json.dumps({
        "config": {"delay": delay, "seed": seed, "updates": updates, "batch": batch, "lr": lr},
        "checkpoint_sha256": sha, "commit": commit, "dirty": dirty, "image": image,
        "update_wall_s": 1.0, "data_wall_s": 0.5, "peak_rss_kib": 1000.0}), encoding="utf-8")

    def report(eval_delay: int) -> dict:
        return {"split": split, "commit": commit, "dirty": dirty, "image": image,
                "experiment": experiment, "delay": eval_delay, "episodes": 2000,
                "checkpoint_sha256": sha if eval_hash is None else eval_hash,
                "agents": {"gru": {"normalized": value, "accuracy": 0.25 + 0.75 * value}}}

    for eval_delay in (delay, *extra):
        (directory / f"eval-d{eval_delay}.json").write_text(
            json.dumps(report(eval_delay)), encoding="utf-8")
    (directory / "probe.json").write_text(json.dumps({
        "split": split, "checkpoint_sha256": sha, "delay": delay, "probe_accuracy": 1.0,
        "action_accuracy": 0.9, "control_probe_accuracy": 0.3, "commit": commit,
        "dirty": dirty, "image": image, "experiment": experiment}), encoding="utf-8")


def matrix(root: pathlib.Path, values: dict, n: int = 10, **kwargs) -> None:
    """A square matrix: ``(method, delay) -> value`` (a list gives per-seed values)."""
    for (method, delay), value in values.items():
        for index in range(n):
            write_run(root, method, delay, 100 + index,
                      value[index] if isinstance(value, list) else value, **kwargs)


def edit_probes(root: pathlib.Path, **changes) -> None:
    for path in root.glob("*/probe.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        report.update(changes)
        path.write_text(json.dumps(report), encoding="utf-8")


def summarize(roots: list[pathlib.Path], split: str = "test"):
    folder = pathlib.Path(tempfile.mkdtemp())
    out, document = folder / "summary.md", folder / "summary.json"
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        code = exp_summary.main([*map(str, roots), "--split", split,
                                 "--out", str(out), "--json", str(document)])
    payload = json.loads(document.read_text(encoding="utf-8")) if document.exists() else None
    return code, payload, out, document, stderr.getvalue()


BASE = {("supervised", 20): 0.99, ("supervised", 60): 0.8}


class VerdictTest(unittest.TestCase):
    def test_cells_bootstrap_is_deterministic_and_reports_unseen_delays(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root, {**BASE, ("rl", 20): 0.2}, extra=(40,))
            code, payload, out, _, stderr = summarize([root])
            self.assertEqual(code, 0, stderr)
            self.assertEqual((payload["H1"], payload["H2"]), ("confirmed", "confirmed"))
            cell = payload["cells"]["supervised-d20"]
            self.assertEqual((cell["n"], cell["median"]), (10, 0.99))
            self.assertGreaterEqual(cell["ci_low"], 0.9)
            self.assertLessEqual(cell["ci_low"], cell["median"])
            self.assertGreaterEqual(cell["ci_high"], cell["median"])
            self.assertEqual(set(cell["values"]), {str(100 + seed) for seed in range(10)})
            self.assertEqual(payload["unknown_delays"]["supervised-d40"]["n"], 20)
            self.assertEqual(payload["unknown_delays"]["rl-d40"]["median"], 0.2)
            self.assertEqual(payload["probe"]["action"]["median"], 0.9)
            self.assertEqual(payload["training"]["peak_rss_kib"]["median"], 1000.0)
            self.assertTrue(out.read_text(encoding="utf-8").startswith("# Official"))
            self.assertEqual(payload, summarize([root])[1])

    def test_h2_follows_h1_and_the_rl_interval(self) -> None:
        cases = [
            ({**BASE, ("rl", 20): 0.98}, ("confirmed", "rejected")),
            ({**BASE, ("rl", 20): [0.1] * 5 + [0.9] * 5}, ("confirmed", "inconclusive")),
            ({("supervised", 20): 0.5, ("supervised", 60): 0.8, ("rl", 20): 0.1},
             ("rejected", "rejected")),
            ({("supervised", 20): [0.85] * 5 + [0.95] * 5, ("supervised", 60): 0.8,
              ("rl", 20): 0.1}, ("inconclusive", "inconclusive")),
            ({("supervised", 20): 0.99}, (None, None)),
            ({**BASE, ("rl", 20): 0.2}, ("confirmed", "confirmed")),
        ]
        for index, (values, expected) in enumerate(cases):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as name:
                root = pathlib.Path(name) / "runs"
                root.mkdir()
                matrix(root, values)
                code, payload, _, _, stderr = summarize([root])
                self.assertEqual(code, 0, stderr)
                self.assertEqual((payload["H1"], payload["H2"]), expected)

    def test_val_split_never_decides(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root, {**BASE, ("rl", 20): 0.2}, split="val")
            code, payload, _, _, stderr = summarize([root], "val")
            self.assertEqual(code, 0, stderr)
            self.assertEqual((payload["H1"], payload["H2"]), (None, None))


class RefusalTest(unittest.TestCase):
    def _refuse(self, build, expected: str, roots: int = 1) -> None:
        with tempfile.TemporaryDirectory() as name:
            directories = []
            for index in range(roots):
                root = pathlib.Path(name) / f"root{index}"
                root.mkdir()
                build(root)
                directories.append(root)
            code, _, out, document, stderr = summarize(directories)
            self.assertNotEqual(code, 0)
            self.assertIn(expected, stderr)
            self.assertNotIn("Traceback", stderr)
            self.assertFalse(out.exists())
            self.assertFalse(document.exists())

    def test_each_refusal_writes_nothing(self) -> None:
        def parts(root: pathlib.Path, second: dict, **kwargs) -> None:
            matrix(root, {("supervised", 20): 0.99})
            matrix(root, second, **kwargs)

        cases = {
            "few": (lambda root: matrix(root, BASE, n=9), "expected at least 10"),
            "split": (lambda root: matrix(root, BASE, split="val"), "is not 'test'"),
            "dirty": (lambda root: matrix(root, BASE, dirty="yes"), "expected 'no'"),
            "experiment": (lambda root: matrix(root, BASE, experiment=None),
                           "experiment is missing"),
            "hash": (lambda root: matrix(root, BASE, eval_hash="0" * 64),
                     "checkpoint_sha256 differs"),
            "updates": (lambda root: parts(root, {("supervised", 60): 0.8}, updates=1000),
                        "config.updates differs"),
            "commit": (lambda root: parts(root, {("supervised", 60): 0.8}, commit="def"),
                       "commits differ"),
            "image": (lambda root: parts(root, {("supervised", 60): 0.8}, image="other"),
                      "images differ"),
        }
        for label, (build, expected) in cases.items():
            with self.subTest(label):
                self._refuse(build, expected)
        self._refuse(lambda root: matrix(root, {("supervised", 20): 0.99}),
                     "duplicated cell and seed", roots=2)

    def test_probe_refusals(self) -> None:
        cases = (
            ("hash", {"checkpoint_sha256": "0" * 64}, "checkpoint_sha256 differs"),
            ("experiment", {"experiment": None}, "experiment is missing"),
            ("dirty", {"dirty": "yes"}, "expected 'no'"),
        )
        for label, changes, expected in cases:
            with self.subTest(label):
                def build(root: pathlib.Path) -> None:
                    matrix(root, BASE)
                    edit_probes(root, **changes)

                self._refuse(build, expected)

    def test_rl_may_come_from_another_commit(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            supervised, rl = folder / "supervised", folder / "rl"
            supervised.mkdir()
            rl.mkdir()
            matrix(supervised, BASE)
            matrix(rl, {("rl", 20): 0.2}, commit="def")
            code, payload, _, _, stderr = summarize([supervised, rl])
            self.assertEqual(code, 0, stderr)
            self.assertEqual(payload["H2"], "confirmed")


if __name__ == "__main__":
    unittest.main()
