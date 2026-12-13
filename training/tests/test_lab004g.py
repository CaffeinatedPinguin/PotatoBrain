"""LAB-004g: the test-split gate checks normalized values, pins and decisions."""

import json, pathlib, tempfile, unittest

from training import exp_summary
from training.tests.test_lab004c import BASE, RL, matrix, summarize


def edit(root: pathlib.Path, pattern: str, change) -> None:
    for path in sorted(root.glob(pattern)):
        document = json.loads(path.read_text(encoding="utf-8"))
        change(document)
        path.write_text(json.dumps(document), encoding="utf-8")


class TestSplitGateTest(unittest.TestCase):
    def _refuse(self, build, expected: str) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root, {**BASE, **RL, ("rl", 20): 0.2})
            build(root)
            code, _, out, document, stderr = summarize([root])
            self.assertNotEqual(code, 0)
            self.assertIn(expected, stderr)
            self.assertNotIn("Traceback", stderr)
            self.assertFalse(out.exists() or document.exists())

    def _field(self, method: str, field: str, value) -> None:
        def build(root: pathlib.Path) -> None:
            edit(root, f"{method}-*/manifest.json",
                 lambda item: item["config"].pop(field, None) if value is None
                 else item["config"].update({field: value}))
        pinned = exp_summary.METHOD_PINS[method][field]
        expected = f"config.{field} is missing" if value is None else f"config.{field} {value!r} is not {pinned!r}"
        self._refuse(build, expected)

    def test_normalized_must_match_the_agent_accuracies_in_every_eval(self) -> None:
        def build(root: pathlib.Path) -> None:
            edit(root, "*/eval-d10.json",
                 lambda report: report["agents"]["gru"].update(normalized=0.123))
        self._refuse(build, "is not the normalized accuracy")

    def test_updates_stop_and_curve_must_reach_the_budget(self) -> None:
        def manifests(change):
            return lambda root: edit(root, "*/manifest.json", change)
        for change, expected in (
                (lambda item: item.update(updates_done=3999),
                 "manifest.updates_done 3999 is not 4000"),
                (lambda item: item["config"].update(stop_at_target=True),
                 "config.stop_at_target True is not False"),
                (lambda item: item["curve"][-1].update(update=3900),
                 "last manifest.curve update 3900 is not 4000")):
            with self.subTest(expected):
                self._refuse(manifests(change), expected)

    def test_method_fields_are_pinned_and_required(self) -> None:
        for method, pins in exp_summary.METHOD_PINS.items():
            for field, pinned in pins.items():
                value = pinned * 2 if not isinstance(pinned, str) else pinned + "!"
                with self.subTest(method=method, field=field):
                    self._field(method, field, value)
        for method, field in (("supervised", "hidden"), ("rl", "value_coef")):
            with self.subTest(method=method, field=field, missing=True):
                self._field(method, field, None)

    def test_decisions_follow_the_eval_provenance_rules(self) -> None:
        def decisions(fields):
            return lambda root: edit(root, "*/decisions.json",
                                     lambda item: item.update(**fields))
        for fields, expected in (
                ({"start": 1000}, "decisions.json: start 1000 is not 0"),
                ({"tolerance": 0.1}, "decisions.json: tolerance 0.1 is not 0.0001"),
                ({"dirty": "yes"}, "decisions.json: dirty='yes', expected 'no'"),
                ({"single_disagreements": 3},
                 "decisions.json: single_disagreements 3 is not 0"),
                ({"passed": False}, "decisions.json: passed False is not True"),
                ({"commit": "other"}, "commits differ")):
            with self.subTest(expected):
                self._refuse(decisions(fields), expected)

    def test_every_unseen_decision_report_is_required_and_checked(self) -> None:
        def missing(root: pathlib.Path) -> None:
            for path in root.glob("*/decisions-d90.json"):
                path.unlink()

        def bad_delay(root: pathlib.Path) -> None:
            edit(root, "*/decisions-d10.json", lambda item: item.update(delay=11))

        def bad_single(root: pathlib.Path) -> None:
            edit(root, "*/decisions-d40.json",
                 lambda item: item.update(single_disagreements=1))

        def not_passed(root: pathlib.Path) -> None:
            edit(root, "*/decisions-d10.json", lambda item: item.update(passed=False))

        def other_commit(root: pathlib.Path) -> None:
            edit(root, "*/decisions-d40.json", lambda item: item.update(commit="other"))

        self._refuse(missing, "missing decisions-d90.json")
        self._refuse(bad_delay, "decisions-d10.json: delay 11 is not 10")
        self._refuse(bad_single, "decisions-d40.json: single_disagreements 1 is not 0")
        self._refuse(not_passed, "decisions-d10.json: passed False is not True")
        self._refuse(other_commit, "commits differ")

    def test_pre_parity_reports_summarize_without_new_evidence(self) -> None:
        """Runs from the recorded pre-infra45 commit keep the old requirements and are marked."""
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root, {**BASE, **RL, ("rl", 20): 0.2}, commit="bb55de7")
            for path in root.glob("*/decisions-d*.json"):
                path.unlink()
            for path in root.glob("*/decisions.json"):
                report = json.loads(path.read_text(encoding="utf-8"))
                report.pop("single_disagreements")
                path.write_text(json.dumps(report), encoding="utf-8")
            code, payload, out, _, stderr = summarize([root])
            self.assertEqual(code, 0, stderr)
            self.assertEqual(len(payload["batch_invariance"]["runs_without_evidence"]), 60)
            self.assertIn("no batch-invariance evidence for",
                          out.read_text(encoding="utf-8"))

    def test_a_run_without_the_field_is_refused_outside_the_legacy_commits(self) -> None:
        def strip(root: pathlib.Path) -> None:
            for path in root.glob("*/decisions-d*.json"):
                path.unlink()
            for path in root.glob("*/decisions.json"):
                report = json.loads(path.read_text(encoding="utf-8"))
                report.pop("single_disagreements")
                path.write_text(json.dumps(report), encoding="utf-8")

        self._refuse(strip, "is not one of ['bb55de7']")

    def test_every_decision_report_of_a_run_needs_the_same_status(self) -> None:
        def mixed(root: pathlib.Path) -> None:
            for path in root.glob("*/decisions-d40.json"):
                report = json.loads(path.read_text(encoding="utf-8"))
                report.pop("single_disagreements")
                path.write_text(json.dumps(report), encoding="utf-8")

        self._refuse(mixed, "single_disagreements None is not 0")
