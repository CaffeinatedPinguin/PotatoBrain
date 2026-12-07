"""Tests of ``python -m bench.archive`` and reading an archive with ``bench.summarize``."""

from __future__ import annotations

import contextlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from bench import archive, summarize
from bench.tests.manifest_fixtures import manifest, parity_values


def _write(source: Path, manifests: list[dict[str, object]]) -> None:
    source.mkdir()
    for index, value in enumerate(manifests):
        (source / f"{index:03d}.json").write_text(json.dumps(value), encoding="utf-8")


class ArchiveTest(unittest.TestCase):
    def _invoke(
        self,
        manifests: list[dict[str, object]],
        *,
        existing_output: bool = False,
    ) -> tuple[int, str, Path, Path]:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        source = Path(directory.name) / "run"
        _write(source, manifests)
        output = Path(directory.name) / "run.tar.xz"
        if existing_output:
            output.write_bytes(b"existing")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = archive.main([str(source), str(output)])
        return code, stderr.getvalue(), source, output

    def _assert_refused(
        self,
        manifests: list[dict[str, object]],
        *,
        expected: str,
        existing_output: bool = False,
    ) -> None:
        code, stderr, _, output = self._invoke(
            manifests, existing_output=existing_output
        )
        self.assertNotEqual(code, 0)
        self.assertIn(expected, stderr)
        if not existing_output:
            self.assertFalse(output.exists())
        else:
            self.assertEqual(output.read_bytes(), b"existing")

    def test_successful_archive_is_readable_by_summarize(self) -> None:
        code, stderr, _, output = self._invoke([manifest("numpy"), manifest("torch")])
        self.assertEqual(code, 0, stderr)
        self.assertTrue(output.is_file())
        with tarfile.open(output, "r:xz") as tar:
            self.assertEqual(sorted(tar.getnames()), ["000.json", "001.json", "summary.md"])
            summary_member = tar.extractfile("summary.md")
            assert summary_member is not None
            self.assertIn(b"# LAB-002 summary", summary_member.read())
        stdout = io.StringIO()
        errors = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(errors):
            code = summarize.main([str(output)])
        self.assertEqual(code, 0, errors.getvalue())
        self.assertIn("## Unpaced", stdout.getvalue())

    def test_refuses_when_summarize_reports_a_problem(self) -> None:
        drifted = parity_values(3)
        drifted[0] += 0.01
        self._assert_refused(
            [manifest("numpy"), manifest("torch", parity=drifted)],
            expected="parity_f32_b64 differs",
        )

    def test_refuses_dirty_manifest(self) -> None:
        self._assert_refused(
            [manifest("numpy", dirty="yes"), manifest("torch", dirty="yes")],
            expected="dirty",
        )

    def test_refuses_unknown_commit(self) -> None:
        self._assert_refused(
            [manifest("numpy", commit="unknown"), manifest("torch", commit="unknown")],
            expected="commit unknown",
        )

    def test_refuses_unknown_image(self) -> None:
        self._assert_refused(
            [manifest("numpy", image="unknown"), manifest("torch", image="unknown")],
            expected="image unknown",
        )

    def test_refuses_more_than_one_commit(self) -> None:
        self._assert_refused(
            [manifest("numpy", commit="abc123"), manifest("torch", commit="def456")],
            expected="2 commits",
        )

    def test_refuses_existing_output(self) -> None:
        self._assert_refused(
            [manifest("numpy"), manifest("torch")],
            expected="already exists",
            existing_output=True,
        )

    def test_refuses_an_archive_as_source(self) -> None:
        code, stderr, _, output = self._invoke([manifest("numpy"), manifest("torch")])
        self.assertEqual(code, 0, stderr)
        second = output.with_name("again.tar.xz")
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            code = archive.main([str(output), str(second)])
        self.assertNotEqual(code, 0)
        self.assertIn("not a directory", errors.getvalue())
        self.assertFalse(second.exists())

    def test_refuses_empty_directory(self) -> None:
        code, stderr, _, output = self._invoke([])
        self.assertNotEqual(code, 0)
        self.assertIn("no manifests", stderr)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
