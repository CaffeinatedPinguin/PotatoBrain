"""Archive one official LAB-002 run directory as a portable tar.xz (standard library only)::

    python -m bench.archive RUN_DIR OUT.tar.xz

The archive holds every manifest plus the ``summary.md`` generated from them. It is refused
(non-zero exit, no output file) when ``bench.summarize`` reports a problem, when any manifest has
``dirty`` other than ``"no"``, when ``commit`` or ``image`` is ``"unknown"``, when the manifests
span more than one commit, when ``OUT`` already exists, or when ``RUN_DIR`` is not a directory
(an existing archive is not a run directory).
"""

from __future__ import annotations

import io
import sys
import tarfile
from pathlib import Path

from . import summarize

SUMMARY_NAME = "summary.md"


def _reasons(manifests: list[dict[str, object]], output: Path) -> list[str]:
    """Reasons not to archive; an empty list means the run is official and consistent."""
    reasons: list[str] = []
    if output.exists():
        reasons.append(f"{output} already exists")
    if not manifests:
        reasons.append("no manifests to archive")
        return reasons
    reasons.extend(summarize.evaluate(manifests))
    commits: set[str] = set()
    for manifest in manifests:
        if manifest.get("dirty") != "no":
            reasons.append(f"manifest dirty={manifest.get('dirty')!r}, expected 'no'")
        commit = manifest.get("commit")
        if commit is None or commit == "unknown":
            reasons.append("manifest has commit unknown")
        else:
            commits.add(str(commit))
        image = manifest.get("image")
        if image is None or image == "unknown":
            reasons.append("manifest has image unknown")
    if len(commits) > 1:
        reasons.append(f"manifests span {len(commits)} commits")
    return reasons


def _write_archive(
    source: Path, output: Path, manifests: list[dict[str, object]]
) -> None:
    """Write manifests and the generated summary; only a fully written file is published."""
    summary = summarize.markdown(manifests).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        with tarfile.open(temporary, "w:xz") as archive:
            for path in sorted(source.glob("*.json")):
                archive.add(path, arcname=path.name)
            info = tarfile.TarInfo(SUMMARY_NAME)
            info.size = len(summary)
            archive.addfile(info, io.BytesIO(summary))
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 2:
        print("usage: python -m bench.archive RUN_DIR OUT.tar.xz", file=sys.stderr)
        return 2
    source = Path(arguments[0])
    output = Path(arguments[1])
    if not source.is_dir():
        print(
            f"bench.archive: source {source} is not a directory; "
            "pass the run directory, not an existing archive",
            file=sys.stderr,
        )
        return 2
    try:
        manifests = summarize.load(source)
    except (OSError, ValueError, tarfile.TarError) as error:
        print(f"bench.archive: {error}", file=sys.stderr)
        return 2
    try:
        reasons = _reasons(manifests, output)
        if not reasons:
            _write_archive(source, output, manifests)
    except Exception as error:  # noqa: BLE001 - the CLI must never print a traceback
        print(f"bench.archive: {error}", file=sys.stderr)
        return 1
    if reasons:
        for reason in reasons:
            print(f"bench.archive: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
