"""LAB-006b: memory swap, H3 verdicts and EXP-003 summary refusals."""

from __future__ import annotations

import contextlib, hashlib, io, json, pathlib, tempfile, unittest
from types import SimpleNamespace

import numpy as np

from runtime import memory
from runtime.tests.test_memory import weights as runtime_weights
from training import data, mem_exp_summary

try:
    import torch  # noqa: F401
    from training import mem_e1_eval

    HAVE_TORCH = True
except ImportError:  # the runtime image has no torch
    HAVE_TORCH = False


class MemoryOnlyPolicy:
    """Reads the memory symbol at the query tick and ignores the GRU state."""

    def start(self, agents: int):
        return np.zeros((agents, 64), np.float32), np.zeros((agents, 4), np.float32)

    def step(self, observations, hidden, memory, replace_memory=None):
        observations = np.asarray(observations, np.float32)
        memory = np.where(observations[:, 4:5] > 0.5, observations[:, :4], memory)
        if replace_memory is not None:
            memory = np.asarray(replace_memory, np.float32)
        return memory.copy(), hidden, memory


class MemoryIgnoringPolicy:
    """Always answers symbol 0, whatever memory holds."""

    def start(self, agents: int):
        return np.zeros((agents, 64), np.float32), np.zeros((agents, 4), np.float32)

    def step(self, observations, hidden, memory, replace_memory=None):
        return np.zeros((len(observations), 4), np.float32), hidden, memory


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class MemorySwapTest(unittest.TestCase):
    def test_memory_reading_agent_follows_the_donor(self) -> None:
        x, targets = data.batch("val", 0, 32, 3)
        result = mem_e1_eval._memory_swap(MemoryOnlyPolicy(), x, targets)
        self.assertEqual(result["episodes"], 32)
        self.assertEqual(result["skipped"], 0)
        self.assertEqual(result["follow_donor"], 1.0)
        self.assertEqual(result["keep_own"], 0.0)
        self.assertEqual(result["other"], 0.0)
        self.assertAlmostEqual(sum(result[name] for name in
                                   ("follow_donor", "keep_own", "other")), 1.0)

    def test_5b_swap_is_not_erased_by_the_query_write(self) -> None:
        values = runtime_weights("5b")
        values["gate_weight_x"] = np.array([0, 0, 0, 0, 30, 30], np.float32)
        values["gate_weight_h"][:] = 0
        values["gate_bias"] = np.array(0, np.float32)
        x, targets = data.batch("val", 0, 32, 3)
        ticks, episodes, _ = x.shape
        policy = memory.Policy(values)
        hidden, state = policy.start(episodes)
        for tick in range(ticks - 1):
            _, hidden, state = policy.step(x[tick], hidden, state)
        before = state.copy()
        self.assertGreater(float(policy.gate(x[-1], hidden).min()), 0.999)

        class Spy:
            def __init__(self, inner):
                self.inner, self.last = inner, None

            def step(self, inputs, hidden):
                self.last = np.array(inputs, dtype=np.float32)
                return self.inner.step(inputs, hidden)

        swapped = memory.Policy(values)
        spy = Spy(swapped._step)
        swapped._step = spy
        mem_e1_eval._memory_swap(swapped, x, targets)
        donors = np.asarray(mem_e1_eval._donors(targets))
        expected = before.copy()
        expected[donors >= 0] = before[donors[donors >= 0]]
        np.testing.assert_array_equal(spy.last[:, 6:], expected)
        self.assertGreater(float(np.abs(expected).max()), 0.0)

    def test_gate_query_uses_the_query_tick(self) -> None:
        policy = SimpleNamespace(
            variant="5b",
            start=lambda n: (np.zeros((n, 64), np.float32), np.zeros((n, 4), np.float32)),
            gate=lambda x, h: (0.2 + 0.6 * x[:, 5:6]).astype(np.float32),
            step=lambda x, h, m: (np.zeros((len(x), 4), np.float32), h, m))
        x, targets = data.batch("val", 0, 8, 3)
        _, gates = mem_e1_eval._run(policy, x, targets)
        for name, value in (("gate_cue", 0.2), ("gate_distractor", 0.2),
                            ("gate_query", 0.8)):
            self.assertAlmostEqual(gates[name], value)

    def test_memory_ignoring_agent_keeps_its_own_answers(self) -> None:
        x, targets = data.batch("val", 0, 32, 3)
        result = mem_e1_eval._memory_swap(MemoryIgnoringPolicy(), x, targets)
        self.assertEqual(result["episodes"], 32)
        self.assertAlmostEqual(result["keep_own"], float(np.mean(targets == 0)))

    def test_donors_cycle_to_the_nearest_other_answer(self) -> None:
        targets = np.random.default_rng(0).integers(0, 4, 400)
        donors = mem_e1_eval._donors(targets)
        total = len(targets)
        self.assertTrue(all(donor >= 0 for donor in donors))
        for index, donor in enumerate(donors):
            self.assertNotEqual(int(targets[donor]), int(targets[index]))
            distance = (donor - index) % total
            for step in range(1, distance):
                self.assertEqual(int(targets[(index + step) % total]), int(targets[index]))
        self.assertEqual({int(targets[donor]) for donor in donors}, {0, 1, 2, 3})
        self.assertGreater(len(set(donors)), 100)


class H3Test(unittest.TestCase):
    def test_all_four_verdicts(self) -> None:
        def entry(low: float, high: float) -> dict:
            return {"ci_low": low, "ci_high": high}

        self.assertEqual(mem_exp_summary.h3([0.95], entry(1.0, 1.0)), "N/A")
        self.assertEqual(mem_exp_summary.h3([0.8], entry(0.9, 1.0)), "confirmed")
        self.assertEqual(mem_exp_summary.h3([0.8], entry(0.5, 0.89)), "rejected")
        self.assertEqual(mem_exp_summary.h3([0.8], entry(0.85, 0.95)), "inconclusive")
        self.assertIsNone(mem_exp_summary.h3([], entry(1.0, 1.0)))


def write_run(root: pathlib.Path, variant: str, delay: int, seed: int, value: float, *,
              split: str = "val", commit: str = "abc", dirty: str = "no") -> None:
    directory = root / f"{variant}-d{delay}-s{seed}"
    directory.mkdir(parents=True)
    blob = f"{variant}-{delay}-{seed}".encode()
    sha = hashlib.sha256(blob).hexdigest()
    (directory / "checkpoint.npz").write_bytes(blob)
    (directory / "manifest.json").write_text(json.dumps({
        "config": {"variant": variant, "delay": delay, "seed": seed, "updates": 4000,
                   "batch": 64, "lr": 0.01, "eval_every": 50, "val_episodes": 512,
                   "hidden": 64, "memory": 4, "data_start": seed * 10_000_000},
        "checkpoint_sha256": sha, "commit": commit, "dirty": dirty, "image": "img",
        "updates_done": 4000,
        "curve": [{"update": 0, "val_accuracy": 0.5},
                  {"update": 4000, "val_accuracy": 0.96}],
        "parameters": 1000, "memory_bytes": 16, "update_cpu_s": 2.0,
        "peak_rss_kib": 1000}), encoding="utf-8")

    def report(eval_delay: int) -> dict:
        accuracy = 0.3 + value * 0.7
        return {
            "split": split, "delay": eval_delay, "commit": commit, "dirty": dirty,
            "image": "img", "experiment": "EXP-003", "episodes": 2000,
            "checkpoint_sha256": sha,
            "agents": {"memory": {"accuracy": accuracy, "normalized": value,
                                  "cpu_us_per_act": 3.0},
                       "random": {"accuracy": 0.3}, "scripted_memory": {"accuracy": 1.0}},
            "interventions": {
                "memory_reset": {"normalized": 0.1},
                "hidden_reset": {"normalized": 0.2},
                "memory_swap": {"follow_donor": 0.5, "keep_own": 0.4, "other": 0.1,
                                "episodes": 2000, "skipped": 0}},
            "parity": {"decisions": 2000, "disagreements": 0,
                       "tolerance_exceeded": False, "output_max_abs": 1e-5,
                       "hidden_max_abs": 1e-5, "memory_max_abs": 0.0},
            "gate_cue": 0.5 if variant == "5b" else None,
            "gate_distractor": 0.1 if variant == "5b" else None,
            "gate_query": 0.7 if variant == "5b" else None}

    for unseen in ([delay] if delay != 20 else [delay, 10, 40, 90]):
        (directory / f"eval-d{unseen}.json").write_text(json.dumps(report(unseen)),
                                                        encoding="utf-8")


def write_baseline_run(directory: pathlib.Path, value: float, *, split: str = "test",
                       dirty: str = "no", commit: str = "abc") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "eval-d60.json").write_text(json.dumps({
        "split": split, "delay": 60, "dirty": dirty, "commit": commit,
        "agents": {"gru": {"normalized": value}}}), encoding="utf-8")


def write_baseline(root: pathlib.Path, value: float, *, seeds=range(100, 110),
                   split: str = "test", dirty: str = "no", commit: str = "abc") -> None:
    for seed in seeds:
        write_baseline_run(root / f"supervised-d60-s{seed}", value, split=split,
                           dirty=dirty, commit=commit)


def write_official_test_set(root: pathlib.Path) -> None:
    """The contract's test matrix: both variants at delay 60, seeds 100..109."""
    for seed in range(100, 110):
        write_run(root, "5a", 60, seed, 1.0, split="test")
        write_run(root, "5b", 60, seed, 0.5, split="test")


class SummaryTest(unittest.TestCase):
    def _summary(self, runs: pathlib.Path, baseline: pathlib.Path, split: str):
        folder = pathlib.Path(tempfile.mkdtemp())
        out, document = folder / "summary.md", folder / "summary.json"
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = mem_exp_summary.main([
                str(runs), "--baseline", str(baseline), "--split", split,
                "--out", str(out), "--json", str(document)])
        payload = json.loads(document.read_text(encoding="utf-8")) \
            if document.exists() else None
        return code, payload, out, document, stderr.getvalue()

    def test_h3_and_reports_for_both_variants(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name)
            runs, baseline = root / "runs", root / "baseline"
            for seed in range(5):
                write_run(runs, "5a", 60, seed, 1.0)
                write_run(runs, "5b", 60, seed, 0.5)
            write_run(runs, "5a", 20, 0, 0.6)
            write_baseline(baseline, 0.8)
            code, payload, out, _, stderr = self._summary(runs, baseline, "val")
            self.assertEqual(code, 0, stderr)
            self.assertEqual(payload["H3"], {"5a": None, "5b": None})
            self.assertEqual(payload["memory_swap"]["5a-d60"]["follow_donor"]["median"],
                             0.5)
            text = out.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("# EXP-003"))
            self.assertIn("not decided on val", text)
            self.assertIn("5a-d10", text)
            self.assertIn("gate_query", text)
            self.assertEqual(payload["gates"]["5b-d60"]["gate_query"]["median"], 0.7)
            self.assertEqual((payload["parameters"]["5a-d60"]["median"],
                              payload["memory_bytes"]["5a-d60"]["median"]), (1000.0, 16.0))
            test_payload = mem_exp_summary.summarize(
                mem_exp_summary.load([str(runs)]), "test", [0.8])
            self.assertEqual(test_payload["H3"], {"5a": "confirmed", "5b": "rejected"})

    def test_complete_delay_60_test_set_passes(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name)
            runs, baseline = root / "runs", root / "baseline"
            write_official_test_set(runs)
            write_baseline(baseline, 0.8)
            code, payload, out, _, stderr = self._summary(runs, baseline, "test")
            self.assertEqual(code, 0, stderr)
            self.assertEqual(sorted(payload["cells"]), ["5a-d60", "5b-d60"])
            self.assertEqual(sum(entry["n"] for entry in payload["cells"].values()), 20)
            self.assertEqual(payload["unseen_delays"], {})
            self.assertEqual(payload["H3"], {"5a": "confirmed", "5b": "rejected"})
            self.assertIn("## Unseen delays\n\nnone",
                          out.read_text(encoding="utf-8"))

    def test_delay_20_cell_and_unseen_report_are_refused_in_test(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name)
            runs, baseline = root / "runs", root / "baseline"
            write_official_test_set(runs)
            write_run(runs, "5a", 20, 100, 0.5, split="test")
            write_baseline(baseline, 0.8)
            code, _, out, document, stderr = self._summary(runs, baseline, "test")
            self.assertNotEqual(code, 0)
            self.assertIn("delay 20 is not 60 in test", stderr)
            self.assertIn("unseen delay is not part of test", stderr)
            self.assertNotIn("Traceback", stderr)
            self.assertFalse(out.exists())
            self.assertFalse(document.exists())

    def test_test_split_refusals_write_nothing(self) -> None:
        cases = {
            "missing seeds": lambda runs: (
                write_run(runs, "5a", 60, 100, 0.5, split="test"),
                write_run(runs, "5b", 60, 101, 0.5, split="test")),
            "5b-d60: cell is missing": lambda runs: write_run(
                runs, "5a", 60, 100, 0.5, split="test"),
            "dirty": lambda runs: write_run(runs, "5a", 60, 100, 0.5, split="test",
                                             dirty="yes"),
            "commits differ": lambda runs: (write_run(runs, "5a", 60, 100, 0.5, split="test",
                                                      commit="abc"),
                                            write_run(runs, "5a", 60, 101, 0.5, split="test",
                                                      commit="def")),
        }
        for label, build in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as name:
                root = pathlib.Path(name)
                runs, baseline = root / "runs", root / "baseline"
                build(runs)
                write_baseline(baseline, 0.8)
                code, _, out, document, stderr = self._summary(runs, baseline, "test")
                self.assertNotEqual(code, 0)
                self.assertIn(label, stderr)
                self.assertNotIn("Traceback", stderr)
                self.assertFalse(out.exists())
                self.assertFalse(document.exists())

    def test_test_split_refusals_for_report_details(self) -> None:
        def manifest(function):
            def apply(directory: pathlib.Path) -> None:
                path = directory / "manifest.json"
                document = json.loads(path.read_text(encoding="utf-8"))
                function(document)
                path.write_text(json.dumps(document), encoding="utf-8")
            return apply

        def evaluation(delay: int, function):
            def apply(directory: pathlib.Path) -> None:
                path = directory / f"eval-d{delay}.json"
                document = json.loads(path.read_text(encoding="utf-8"))
                function(document)
                path.write_text(json.dumps(document), encoding="utf-8")
            return apply

        cases = {
            "manifest.updates_done": manifest(
                lambda data: data.update(updates_done=3999)),
            "manifest.curve": manifest(
                lambda data: data["curve"][-1].update(update=3999)),
            "config.hidden": manifest(
                lambda data: data["config"].update(hidden=32)),
            "config.memory": manifest(
                lambda data: data["config"].update(memory=8)),
            "interventions.memory_swap": evaluation(60, lambda data: data[
                "interventions"].pop("memory_swap")),
            "agents.memory.normalized": evaluation(60, lambda data: data[
                "agents"]["memory"].update(normalized=0.9)),
            "episodes": evaluation(60, lambda data: data.pop("episodes")),
            "parity": evaluation(60, lambda data: data.pop("parity")),
            "parity.disagreements": evaluation(60, lambda data: data[
                "parity"].update(disagreements=1)),
        }
        for label, mutate in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as name:
                root = pathlib.Path(name)
                runs, baseline = root / "runs", root / "baseline"
                write_official_test_set(runs)
                mutate(runs / "5a-d60-s100")
                write_baseline(baseline, 0.8)
                code, _, out, document, stderr = self._summary(runs, baseline, "test")
                self.assertNotEqual(code, 0, f"{label} was accepted")
                self.assertIn(label, stderr)
                self.assertNotIn("Traceback", stderr)
                self.assertFalse(out.exists())
                self.assertFalse(document.exists())

    def test_test_split_requires_the_official_baseline(self) -> None:
        cases = {
            "not supervised-d60-s": lambda root: write_baseline_run(
                root / "other-d60-s100", 0.8),
            "baseline: missing seeds": lambda root: write_baseline(
                root, 0.8, seeds=range(100, 109)),
            "is not in 100..109": lambda root: write_baseline(
                root, 0.8, seeds=[*range(100, 110), 0]),
            "is not 'test'": lambda root: write_baseline(root, 0.8, split="val"),
            "dirty='yes'": lambda root: write_baseline(root, 0.8, dirty="yes"),
            "commit is missing": lambda root: (
                write_baseline(root, 0.8), write_baseline_run(
                    root / "supervised-d60-s100", 0.8, commit="")),
            "baseline: commits differ": lambda root: (
                write_baseline(root, 0.8),
                write_baseline_run(root / "supervised-d60-s101", 0.8, commit="def")),
        }
        for label, build in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as name:
                root = pathlib.Path(name)
                runs, baseline = root / "runs", root / "baseline"
                write_run(runs, "5a", 60, 100, 0.5, split="test")
                build(baseline)
                code, _, out, document, stderr = self._summary(runs, baseline, "test")
                self.assertNotEqual(code, 0, f"{label} was accepted")
                self.assertIn(label, stderr)
                self.assertNotIn("Traceback", stderr)
                self.assertFalse(out.exists())
                self.assertFalse(document.exists())


if __name__ == "__main__":
    unittest.main()
