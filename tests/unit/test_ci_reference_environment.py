"""The shared reference handoff rejects changed runs, files and archive paths."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from tools.ci import ci_reference_environment as environment

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "fault", ("none", "sha", "attempt", "content", "extra", "escape")
)
def test_reference_restore_verifies_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    for key, value in {
        "GITHUB_SHA": "a" * 40,
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "1",
    }.items():
        monkeypatch.setenv(key, value)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    with tarfile.open(bundle / "sources.tar", "w") as archive:
        entry = tarfile.TarInfo(
            "../escape" if fault == "escape" else "qualtran/source.py"
        )
        data = b"original reference source\n"
        entry.size = len(data)
        archive.addfile(entry, io.BytesIO(data))
    manifest = {
        **environment._identity(),
        "files": {"sources.tar": environment._digest(bundle / "sources.tar")},
    }
    if fault == "sha":
        manifest["source_sha"] = "b" * 40
    if fault == "attempt":
        manifest["run_attempt"] = "2"
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    if fault == "content":
        with (bundle / "sources.tar").open("ab") as stream:
            stream.write(b"changed")
    if fault == "extra":
        (bundle / "unexpected.whl").write_bytes(b"unexpected")
    destination = tmp_path / "reference"
    if fault == "none":
        environment.restore(bundle, destination, install=False)
        assert (destination / "qualtran/source.py").read_bytes() == data
    else:
        with pytest.raises((ValueError, tarfile.FilterError)):
            environment.restore(bundle, destination, install=False)
        assert not destination.exists()
    assert not (tmp_path / "escape").exists()


def test_verified_bundle_replaces_previous_job_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key, value in {
        "GITHUB_SHA": "a" * 40,
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "1",
    }.items():
        monkeypatch.setenv(key, value)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    with tarfile.open(bundle / "sources.tar", "w") as archive:
        entry = tarfile.TarInfo("source.py")
        entry.size = 3
        archive.addfile(entry, io.BytesIO(b"new"))
    (bundle / "manifest.json").write_text(
        json.dumps(
            {
                **environment._identity(),
                "files": {"sources.tar": environment._digest(bundle / "sources.tar")},
            }
        )
    )
    destination = tmp_path / "reference"
    destination.mkdir()
    (destination / "stale.py").write_text("old")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    environment.restore(bundle, destination, install=False)
    assert (destination / "source.py").read_bytes() == b"new"
    assert not (destination / "stale.py").exists()
