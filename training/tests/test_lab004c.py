"""LAB-004c: bootstrap intervals, H1/H2 verdicts and refusals of the evaluation summary."""

from __future__ import annotations

import contextlib, hashlib, io, json, pathlib, tempfile, unittest

from training import exp_summary


def write_run(root: pathlib.Path, method: str, delay: int, seed: int, value: float, *,
              split: str = "test", commit: str = "abc", image: str = "img",
              dirty: str = "no", experiment: str | None = "EXP-001",
              updates: int = 4000, batch: int = 64, lr: float = 0.01,
              eval_every: int = 50, val_episodes: int = 512,
              data_start: int | None = None, omit: tuple[str, ...] = (),
              eval_hash: str | None = None, extra: tuple[int, ...] = (),
              probe: bool = True, decisions: bool = True, disagree: int = 0,
              decision_hash: str | None = None, episodes: int = 2000,
              config_delay: int | None = None, config_seed: int | None = None,
              curve: list[dict] | None = None, exceeded: bool = False) -> None:
    """One result directory with the complete fields the summarizer reads."""
    directory = root / f"{method}-d{delay}-s{seed}"
    directory.mkdir(parents=True)
    blob = f"{method}-{delay}-{seed}".encode()
    sha = hashlib.sha256(blob).hexdigest()
    (directory / "checkpoint.npz").write_bytes(blob)
    field = "val_accuracy" if method == "supervised" else "val_reward"
    curve = curve if curve is not None else [{"update": update, field: 0.5}
                                             for update in (0, 50, 4000)]
    config = {"delay": delay if config_delay is None else config_delay,
              "seed": seed if config_seed is None else config_seed,
              "updates": updates, "batch": batch, "lr": lr,
              "eval_every": eval_every, "val_episodes": val_episodes,
              "data_start": seed * 10_000_000 if data_start is None else data_start,
              "stop_at_target": False,
              **({"backend": "torch", "hidden": 64, "inputs": 6, "outputs": 4}
                 if method == "supervised" else
                 {"task": "e1", "gamma": 0.99, "entropy": 0.01, "value_coef": 0.5})}
    for name in omit:
        config.pop(name, None)
    (directory / "manifest.json").write_text(json.dumps({
        "config": config, "updates_done": 4000,
        "checkpoint_sha256": sha, "commit": commit, "dirty": dirty, "image": image,
        "data_wall_s": 1.0, "update_wall_s": 2.0, "env_wall_s": 4.0,
        "rollout_wall_s": 8.0, "eval_wall_s": 50.0, "target_update_wall_s": 77.0,
        "peak_rss_kib": 1000.0, "curve": curve}), encoding="utf-8")
    provenance = {"split": split, "commit": commit, "dirty": dirty, "image": image,
                  "experiment": experiment, "episodes": episodes}

    def report(eval_delay: int) -> dict:
        agents = {name: {"accuracy": accuracy, "cpu_us_per_act": 3.0,
                         "peak_rss_kib": 500.0}
                  for name, accuracy in (("random", 0.25), ("reactive", 0.5),
                                         ("scripted_memory", 1.0))}
        agents["gru"] = {"normalized": value, "accuracy": 0.25 + 0.75 * value,
                         "cpu_us_per_act": 7.0, "peak_rss_kib": 600.0}
        return {**provenance, "delay": eval_delay,
                "checkpoint_sha256": sha if eval_hash is None else eval_hash,
                "agents": agents}

    unseen = extra if delay == 20 else ()
    for eval_delay in (delay, *unseen):
        (directory / f"eval-d{eval_delay}.json").write_text(
            json.dumps(report(eval_delay)), encoding="utf-8")
    if probe:
        (directory / "probe.json").write_text(json.dumps({
            **provenance, "checkpoint_sha256": sha, "delay": delay,
            "probe_accuracy": 1.0, "action_accuracy": 0.9,
            "control_probe_accuracy": 0.3}), encoding="utf-8")
    if decisions:
        def decisions_report(eval_delay: int) -> dict:
            return {**provenance, "delay": eval_delay, "start": 0, "tolerance": 1e-4,
                    "checkpoint_sha256": sha if decision_hash is None else decision_hash,
                    "disagreements": disagree, "single_disagreements": 0,
                    "output_max_abs": 0.2, "hidden_max_abs": 0.1, "min_margin": 1.0,
                    "passed": disagree == 0, "tolerance_exceeded": exceeded,
                    "numpy_float64_hidden_max_abs": 0.05,
                    "torch_float64_hidden_max_abs": 0.02,
                    "float64_disagreements_numpy": 0, "float64_disagreements_torch": 0}

        (directory / "decisions.json").write_text(
            json.dumps(decisions_report(delay)), encoding="utf-8")
        for eval_delay in unseen:
            (directory / f"decisions-d{eval_delay}.json").write_text(
                json.dumps(decisions_report(eval_delay)), encoding="utf-8")


def matrix(root: pathlib.Path, values: dict, n: int = 10, **kwargs) -> None:
    """A square matrix: ``(method, delay) -> value`` (a list gives per-seed values)."""
    kwargs.setdefault("extra", (10, 40, 90))
    for (method, delay), value in values.items():
        for index in range(n):
            write_run(root, method, delay, 100 + index,
                      value[index] if isinstance(value, list) else value, **kwargs)


def edit_probes(root: pathlib.Path, **changes) -> None:
    for path in root.glob("*/probe.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        report.update(changes)
        path.write_text(json.dumps(report), encoding="utf-8")


def edit_decisions(root: pathlib.Path, **changes) -> None:
    for path in root.glob("*/decisions.json"):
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


BASE = {("supervised", 5): 1.0, ("supervised", 20): 0.99, ("supervised", 60): 0.8}
RL = {("rl", 5): 1.0, ("rl", 60): 0.5}


class VerdictTest(unittest.TestCase):
    def test_cells_bootstrap_is_deterministic_and_reports_unseen_delays(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root, {**BASE, **RL, ("rl", 20): 0.2})
            code, payload, out, _, stderr = summarize([root])
            self.assertEqual(code, 0, stderr)
            self.assertEqual((payload["H1"], payload["H2"]), ("confirmed", "confirmed"))
            cell = payload["cells"]["supervised-d20"]
            self.assertEqual((cell["n"], cell["median"]), (10, 0.99))
            self.assertGreaterEqual(cell["ci_low"], 0.9)
            self.assertLessEqual(cell["ci_low"], cell["median"])
            self.assertGreaterEqual(cell["ci_high"], cell["median"])
            self.assertEqual(set(cell["values"]), {str(100 + seed) for seed in range(10)})
            self.assertEqual(payload["unknown_delays"]["supervised-d40"]["n"], 10)
            self.assertEqual(payload["unknown_delays"]["rl-d40"]["median"], 0.2)
            self.assertEqual(payload["probe"]["action"]["median"], 0.9)
            self.assertEqual(payload["probe"]["by_delay"]["supervised-d20"]["action"]["median"],
                             0.9)
            self.assertEqual(payload["training"]["peak_rss_kib"]["median"], 1000.0)
            self.assertTrue(out.read_text(encoding="utf-8").startswith("# Official"))
            self.assertEqual(payload, summarize([root])[1])

    def test_h2_follows_h1_and_the_rl_interval(self) -> None:
        cases = [
            ({**BASE, **RL, ("rl", 20): 0.98}, ("confirmed", "rejected")),
            ({**BASE, **RL, ("rl", 20): [0.1] * 5 + [0.9] * 5},
             ("confirmed", "inconclusive")),
            ({**BASE, **RL, ("supervised", 20): 0.5, ("rl", 20): 0.1},
             ("rejected", "rejected")),
            ({**BASE, **RL, ("supervised", 20): [0.85] * 5 + [0.95] * 5,
              ("rl", 20): 0.1}, ("inconclusive", "inconclusive")),
            (BASE, ("confirmed", None)),
            ({**BASE, **RL, ("rl", 20): 0.2}, ("confirmed", "confirmed")),
        ]
        for index, (values, expected) in enumerate(cases):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as name:
                root = pathlib.Path(name) / "runs"
                root.mkdir()
                matrix(root, values)
                code, payload, _, _, stderr = summarize([root])
                self.assertEqual(code, 0, stderr)
                self.assertEqual((payload["H1"], payload["H2"]), expected)

    def test_h2_is_null_when_h1_is_null(self) -> None:
        cells = {"rl-d20": {"ci_low": 0.1, "ci_high": 0.2}}
        self.assertIsNone(exp_summary._h2(cells, None, "test"))
        self.assertIsNone(exp_summary._h2(cells, "confirmed", "val"))

    def test_val_split_never_decides(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root, {**BASE, ("rl", 20): 0.2}, split="val")
            code, payload, _, _, stderr = summarize([root], "val")
            self.assertEqual(code, 0, stderr)
            self.assertEqual((payload["H1"], payload["H2"]), (None, None))


class RefusalTest(unittest.TestCase):
    def _refuse(self, build, expected: str, roots: int = 1, split: str = "test") -> None:
        with tempfile.TemporaryDirectory() as name:
            directories = []
            for index in range(roots):
                root = pathlib.Path(name) / f"root{index}"
                root.mkdir()
                build(root)
                directories.append(root)
            code, _, out, document, stderr = summarize(directories, split)
            self.assertNotEqual(code, 0)
            self.assertIn(expected, stderr)
            self.assertNotIn("Traceback", stderr)
            self.assertFalse(out.exists())
            self.assertFalse(document.exists())

    def test_each_refusal_writes_nothing(self) -> None:
        def parts(root: pathlib.Path, second: dict, **kwargs) -> None:
            matrix(root, {("supervised", 20): 0.99})
            matrix(root, second, **kwargs)

        def partial(root: pathlib.Path) -> None:
            matrix(root, {("supervised", 20): 0.99, ("supervised", 60): 0.8})

        def rl_partial(root: pathlib.Path) -> None:
            matrix(root, BASE)
            matrix(root, {("rl", 20): 0.2})

        def updates_differ(root: pathlib.Path) -> None:
            matrix(root, BASE)
            matrix(root, {**RL, ("rl", 20): 0.2}, updates=1000)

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
            "no d5": (partial, "supervised-d5: cell is missing"),
            "no unseen": (lambda root: matrix(root, BASE, extra=()), "missing eval-d10"),
            "rl partial": (rl_partial, "rl-d5: cell is missing"),
            "batch": (lambda root: matrix(root, BASE, batch=32), "config.batch"),
            "lr": (lambda root: matrix(root, BASE, lr=0.1), "config.lr"),
            "no probe": (lambda root: matrix(root, BASE, probe=False), "probe.json is missing"),
            "no decisions": (lambda root: matrix(root, BASE, decisions=False),
                             "decisions.json is missing"),
            "disagree": (lambda root: matrix(root, BASE, disagree=1), "disagreements 1"),
            "decision hash": (lambda root: matrix(root, BASE, decision_hash="0" * 64),
                              "checkpoint_sha256 differs"),
            "updates methods": (updates_differ, "updates differ between methods"),
        }
        for label, (build, expected) in cases.items():
            with self.subTest(label):
                self._refuse(build, expected)
        self._refuse(lambda root: matrix(root, {("supervised", 20): 0.99}),
                     "duplicated cell and seed", roots=2)

    def test_episodes_must_match_between_reports(self) -> None:
        def build(root: pathlib.Path) -> None:
            matrix(root, BASE)
            edit_probes(root, episodes=100)

        self._refuse(build, "episodes differ between reports")

    def test_always_refusals_on_the_val_split(self) -> None:
        self._refuse(lambda root: matrix(root, BASE, split="val", config_delay=7),
                     "config.delay", split="val")
        self._refuse(lambda root: matrix(root, BASE, split="val", config_seed=7),
                     "config.seed", split="val")

        def bad_probe(root: pathlib.Path) -> None:
            matrix(root, BASE, split="val")
            edit_probes(root, delay=99)

        def bad_decisions(root: pathlib.Path) -> None:
            matrix(root, BASE, split="val")
            edit_decisions(root, delay=99)

        self._refuse(bad_probe, "probe.json: delay", split="val")
        self._refuse(bad_decisions, "decisions.json: delay", split="val")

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

    def test_cost_inference_probe_and_decision_reports(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root, {**BASE, **RL, ("rl", 20): 0.2})
            (root / "test-block-shared-with.txt").write_text("EXP-000\n", encoding="utf-8")
            code, payload, _, _, stderr = summarize([root])
            self.assertEqual(code, 0, stderr)
            cells = payload["training"]["cells"]
            self.assertEqual(cells["supervised-d20"]["wall_s"]["median"], 3.0)
            self.assertEqual(cells["supervised-d20"]["peak_rss_kib"]["median"], 1000.0)
            self.assertEqual(cells["rl-d20"]["wall_s"]["median"], 14.0)
            self.assertNotIn("77", json.dumps(payload["training"]))
            inference = payload["inference"]["supervised-d20"]
            self.assertEqual(inference["gru_cpu_us_per_act"]["median"], 7.0)
            self.assertEqual(inference["gru_peak_rss_kib"]["median"], 600.0)
            self.assertEqual(inference["others_cpu_us_per_act"]["median"], 3.0)
            self.assertEqual(
                payload["probe"]["by_delay"]["supervised-d20"]["control"]["median"], 0.3)
            decisions = payload["export"]["cells"]["supervised-d20"]
            self.assertEqual((decisions["n"], decisions["output_max_abs"],
                              decisions["hidden_max_abs"]), (10, 0.2, 0.1))
            self.assertEqual(decisions["single_disagreements"], 0)
            self.assertEqual(payload["test_block"]["shared_with"], ["EXP-000"])

    def test_rl_may_come_from_another_commit(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            supervised, rl = folder / "supervised", folder / "rl"
            supervised.mkdir()
            rl.mkdir()
            matrix(supervised, BASE)
            matrix(rl, {**RL, ("rl", 20): 0.2}, commit="def")
            code, payload, _, _, stderr = summarize([supervised, rl])
            self.assertEqual(code, 0, stderr)
            self.assertEqual(payload["H2"], "confirmed")


if __name__ == "__main__":
    unittest.main()
