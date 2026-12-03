"""The shared reference handoff rejects changed runs, files and archive paths."""

from __future__ import annotations

import hashlib
import io
import json
import stat
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path

import pytest

from tools.ci import ci_reference_environment as environment

pytestmark = pytest.mark.unit


def test_reference_transfer_uses_disjoint_ranges_without_exposing_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = bytes(range(251)) * (140000)
    output = tmp_path / "download.zip"
    api_url = "https://api.github.com/repos/example/archive"
    signed_url = "https://blob.example/archive?secret=signed"
    calls: list[tuple[int, int, str, str]] = []
    lock = threading.Lock()

    def read_range(
        url: str,
        token: str,
        deadline: float,
        start: int,
        end: int,
        total: int,
    ) -> tuple[bytes, str]:
        assert deadline > time.monotonic()
        assert total == len(data)
        assert 0 <= start <= end < len(data)
        with lock:
            calls.append((start, end, url, token))
        return data[start : end + 1], signed_url

    monkeypatch.setattr(environment, "_source_artifact_range", read_range)
    environment._download_archive(
        api_url,
        "private-token",
        time.monotonic() + 60,
        output,
        len(data),
    )

    assert output.read_bytes() == data
    assert calls[0] == (0, 0, api_url, "private-token")
    ranges = sorted((start, end) for start, end, _, _ in calls[1:])
    assert ranges[0][0] == 1
    assert all(
        left[1] + 1 == right[0]
        for left, right in zip(ranges[:-1], ranges[1:], strict=True)
    )
    assert ranges[-1][1] == len(data) - 1
    assert all((url, token) == (signed_url, "") for _, _, url, token in calls[1:])
    captured = capsys.readouterr()
    assert "private-token" not in captured.out + captured.err
    assert signed_url not in captured.out + captured.err


def test_reference_transfer_refuses_an_existing_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "retained.zip"
    output.write_bytes(b"retain")
    monkeypatch.setattr(
        environment,
        "_source_artifact_range",
        lambda *args: pytest.fail("existing output must be refused before transport"),
    )
    with pytest.raises(ValueError, match="already exists"):
        environment._download_archive(
            "https://api.github.com/repos/example/archive",
            "private-token",
            time.monotonic() + 60,
            output,
            1,
        )
    assert output.read_bytes() == b"retain"


@pytest.mark.parametrize("fault", ("none", "checksum", "symlink", "interrupted"))
def test_reference_host_cache_coalesces_and_rejects_unverified_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("RUNNER_ENVIRONMENT", "self-hosted")
    monkeypatch.setattr(sys, "platform", "linux")
    data = b"sealed reference artifact" * 1024
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    cache = tmp_path / "cache"
    calls = 0
    entered = threading.Event()
    release = threading.Event()

    def fetch(url: str, token: str, deadline: float, output: Path, size: int) -> None:
        nonlocal calls
        calls += 1
        assert size == len(data)
        output.write_bytes(data)
        entered.set()
        assert release.wait(timeout=5)
        if fault == "interrupted" and calls == 1:
            raise TimeoutError("interrupted transfer")

    monkeypatch.setattr(environment, "_download_archive", fetch)

    def consume() -> bytes:
        with environment._reference_archive(
            "https://api.example/archive",
            "token",
            time.monotonic() + 10,
            tmp_path / "unused.zip",
            len(data),
            digest,
            cache=cache,
        ) as stream:
            return stream.read()

    if fault == "interrupted":
        release.set()
        with pytest.raises(TimeoutError, match="interrupted"):
            consume()
        assert not list(cache.glob("*.zip"))
        assert not list(cache.glob(".reference-*"))
        assert consume() == data
        assert calls == 2
        return
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(consume) for _ in range(8)]
        assert entered.wait(timeout=5)
        release.set()
        assert [future.result(timeout=10) for future in futures] == [data] * 8
    assert calls == 1
    target = cache / (digest.removeprefix("sha256:") + ".zip")
    assert target.stat().st_mode & 0o777 == 0o444
    if fault == "checksum":
        target.chmod(0o644)
        target.write_bytes(b"x" * len(data))
        with pytest.raises(ValueError, match="SHA-256"):
            consume()
    elif fault == "symlink":
        target.unlink()
        target.symlink_to(tmp_path / "missing")
        with pytest.raises(OSError):
            consume()
    else:
        assert consume() == data
    assert calls == 1


@pytest.mark.parametrize(
    "fault",
    (
        "none",
        "metadata",
        "workflow",
        "id",
        "expired",
        "run",
        "name",
        "attempt",
        "digest",
        "size",
        "checksum",
        "truncated",
        "escape",
        "symlink",
        "destination",
    ),
)
def test_reference_download_checks_identity_and_archive_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    for key, value in {
        "GITHUB_SHA": "a" * 40,
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "2",
        "GITHUB_API_URL": "https://api.github.com",
        "GITHUB_REPOSITORY": "flagos-ai/FlagQuantum",
        "GH_TOKEN": "test-token",
    }.items():
        monkeypatch.setenv(key, value)
    contents = b"reference content"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        member = zipfile.ZipInfo("../escape" if fault == "escape" else "sources.tar")
        if fault == "symlink":
            member.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(member, contents)
    payload = buffer.getvalue()
    metadata: dict[str, object] = {
        "id": 7,
        "expired": False,
        "workflow_run": {"id": 123},
        "name": f"reference-environment-{'a' * 40}-1",
        "digest": "sha256:" + hashlib.sha256(payload).hexdigest(),
        "size_in_bytes": len(payload),
    }
    invalid: dict[str, tuple[str, object]] = {
        "workflow": ("workflow_run", None),
        "id": ("id", 8),
        "expired": ("expired", True),
        "run": ("workflow_run", {"id": 124}),
        "name": ("name", "unrelated"),
        "attempt": ("name", f"reference-environment-{'a' * 40}-3"),
        "digest": ("digest", "sha256:" + "z" * 64),
        "size": ("size_in_bytes", True),
        "checksum": ("digest", "sha256:" + "0" * 64),
    }
    if fault in invalid:
        invalid_key, invalid_value = invalid[fault]
        metadata[invalid_key] = invalid_value
    destination = tmp_path / "bundle"

    def read_metadata(url: str, token: str, deadline: float, maximum: int) -> bytes:
        assert url.endswith("/actions/artifacts/7")
        assert token == "test-token"
        return json.dumps([] if fault == "metadata" else metadata).encode()

    def read_archive(
        url: str, token: str, deadline: float, output: Path, size: int
    ) -> None:
        assert url.endswith("/actions/artifacts/7/zip")
        assert token == "test-token"
        assert size == len(payload)
        if fault == "destination":
            destination.mkdir()
            (destination / "original").write_text("preserve")
        output.write_bytes(payload[:-1] if fault == "truncated" else payload)

    monkeypatch.setattr(environment, "_source_artifact_bytes", read_metadata)
    monkeypatch.setattr(environment, "_download_archive", read_archive)
    if fault == "none":
        environment.download(7, destination)
        assert (destination / "sources.tar").read_bytes() == contents
    else:
        with pytest.raises(ValueError):
            environment.download(7, destination)
        if fault == "destination":
            assert (destination / "original").read_text() == "preserve"
        else:
            assert not destination.exists()
        assert not (tmp_path / "escape").exists()
    assert not list(tmp_path.glob(".reference-download-*"))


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
