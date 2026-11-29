"""Recover real source packs without accepting partial or misidentified artifacts."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import time
import zipfile
from email.message import Message
from http.client import IncompleteRead
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import pytest
import yaml

from tools.ci import ci_source_archive as source

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
HEAD = "b" * 40


def _git(directory: Path, *arguments: str, data: bytes | None = None) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(directory), *arguments],
        input=data,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        stderr=subprocess.PIPE,
        timeout=15,
    )


@pytest.fixture
def bundle(tmp_path: Path) -> dict[str, Any]:
    repository = tmp_path / "original repo"
    repository.mkdir()
    _git(repository, "init", "-q")
    (repository / "original.txt").write_bytes(b"the original source bytes\0\xff")
    _git(repository, "add", "original.txt")
    _git(
        repository,
        "-c",
        "user.name=FlagQuantum",
        "-c",
        "user.email=liuwei.chem.phys@gmail.com",
        "commit",
        "-qm",
        "Original source fixture",
    )
    sha = _git(repository, "rev-parse", "HEAD").decode().strip()
    pack = _git(
        repository, "pack-objects", "--stdout", "--revs", data=(sha + "\n").encode()
    )
    return {
        "sha": sha,
        "pack": pack,
        "run": {"id": 17, "run_attempt": 2, "head_sha": HEAD},
        "members": {"source.sha": (sha + "\n").encode(), "source.pack": pack},
    }


def _zip(members: dict[str, bytes], special: str | None = None) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, data in members.items():
            entry = zipfile.ZipInfo(name)
            if special == name:
                entry.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(entry, data)
    return stream.getvalue()


def _responses(bundle: dict[str, Any], name: str, raw: bytes) -> dict[str, bytes]:
    artifact = {
        "id": 19,
        "name": name,
        "expired": False,
        "size_in_bytes": len(raw),
        "digest": "sha256:" + hashlib.sha256(raw).hexdigest(),
        "workflow_run": {"id": 17, "head_sha": HEAD},
    }
    return {
        "run": json.dumps(bundle["run"]).encode(),
        "listing": json.dumps({"total_count": 1, "artifacts": [artifact]}).encode(),
        "zip": raw,
    }


def _reply(url: str, replies: dict[str, bytes]) -> bytes:
    if url.endswith("/runs/17"):
        return replies["run"]
    if "/runs/17/artifacts?" in url:
        return replies["listing"]
    assert url.endswith("/artifacts/19/zip")
    return replies["zip"]


def _download(
    monkeypatch: pytest.MonkeyPatch,
    bundle: dict[str, Any],
    replies: dict[str, bytes],
    name: str,
    output: Path,
) -> None:
    def fetch(url: str, token: str, deadline: float, maximum: int) -> bytes:
        assert token == "fixture" and deadline > time.monotonic()
        raw = _reply(url, replies)
        assert len(raw) <= maximum
        return raw

    monkeypatch.setattr(source, "_source_artifact_bytes", fetch)
    source.download_source_artifact(
        "https://api.github.com",
        "owner/repo",
        17,
        2,
        HEAD,
        bundle["sha"],
        name,
        output,
        "fixture",
    )


@pytest.mark.parametrize("coverage", [False, True])
def test_retry_restores_real_git_pack_without_cached_objects_and_preserves_first_attempt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bundle: dict[str, Any],
    coverage: bool,
) -> None:
    members = dict(bundle["members"])
    if coverage:
        members.update(
            {
                "plan.json": b'{"unchanged":"plan"}',
                "shard-0.txt": b"original::test_case\n",
            }
        )
    name = (
        "coverage-plan-" + bundle["sha"] if coverage else "ci-source-incremental-17-2"
    )
    output = tmp_path / "retry output;$()"
    first = tmp_path / "first"
    first.mkdir()
    (first / "source.pack").write_bytes(b"untrusted partial first attempt")
    _download(
        monkeypatch, bundle, _responses(bundle, name, _zip(members)), name, output
    )
    assert {p.name: p.read_bytes() for p in output.iterdir()} == members
    assert (first / "source.pack").read_bytes() == b"untrusted partial first attempt"
    cold = tmp_path / "cold Git"
    cold.mkdir()
    _git(cold, "init", "-q")
    _git(cold, "index-pack", "--stdin", data=(output / "source.pack").read_bytes())
    assert not (cold / ".git/objects/info/alternates").exists()
    assert (
        _git(cold, "show", bundle["sha"] + ":original.txt")
        == b"the original source bytes\0\xff"
    )


@pytest.mark.parametrize(
    "fault",
    [
        "run",
        "attempt",
        "head",
        "artifact-head",
        "artifact-run",
        "missing",
        "duplicate-selector",
        "expired",
        "digest",
        "size",
        "source",
        "traversal",
        "nested",
        "special",
        "incomplete-pack",
        "malformed-zip",
    ],
)
def test_retry_refuses_misidentified_or_unsafe_inputs_without_publishing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bundle: dict[str, Any], fault: str
) -> None:
    name = "ci-source-17-2"
    members = dict(bundle["members"])
    if fault == "source":
        members["source.sha"] = ("c" * 40 + "\n").encode()
    if fault == "traversal":
        members["../escaped"] = b"refuse"
    if fault == "nested":
        members["nested/source.pack"] = b"refuse"
    if fault == "incomplete-pack":
        members["source.pack"] = b"PACK"
    raw = _zip(members, "source.pack" if fault == "special" else None)
    if fault == "malformed-zip":
        raw = b"not a ZIP"
    replies = _responses(bundle, name, raw)
    run = json.loads(replies["run"])
    listing = json.loads(replies["listing"])
    record = listing["artifacts"][0]
    if fault == "run":
        run["id"] = 18
    if fault == "attempt":
        run["run_attempt"] = 3
    if fault == "head":
        run["head_sha"] = "c" * 40
    if fault == "artifact-head":
        record["workflow_run"]["head_sha"] = "c" * 40
    if fault == "artifact-run":
        record["workflow_run"]["id"] = 18
    if fault == "missing":
        listing = {"total_count": 0, "artifacts": []}
    if fault == "duplicate-selector":
        listing = {"total_count": 2, "artifacts": [record, record]}
    if fault == "expired":
        record["expired"] = True
    if fault == "digest":
        record["digest"] = "sha256:" + "0" * 64
    if fault == "size":
        record["size_in_bytes"] += 1
    replies.update(run=json.dumps(run).encode(), listing=json.dumps(listing).encode())
    output = tmp_path / "retry"
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        _download(monkeypatch, bundle, replies, name, output)
    assert not output.exists() and not (tmp_path / "escaped").exists()


def test_existing_retry_output_is_never_replaced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bundle: dict[str, Any]
) -> None:
    output = tmp_path / "retained"
    output.mkdir()
    (output / "original").write_bytes(b"retain")
    name = "ci-source-17-2"
    with pytest.raises(ValueError, match="existing"):
        _download(
            monkeypatch,
            bundle,
            _responses(bundle, name, _zip(bundle["members"])),
            name,
            output,
        )
    assert (output / "original").read_bytes() == b"retain"


@pytest.mark.parametrize("persistent", [False, True])
def test_partial_http_response_retries_independently_and_never_returns_partial_bytes(
    monkeypatch: pytest.MonkeyPatch, persistent: bool
) -> None:
    calls: list[int] = []

    class Response(io.BytesIO):
        def read1(self, size: int = -1) -> bytes:
            if persistent or len(calls) == 1:
                raise IncompleteRead(b"untrusted partial", 40)
            return super().read(size)

    class Opener:
        def open(self, request: source.Request, timeout: float) -> Response:
            calls.append(1)
            assert (
                0 < timeout <= 10
                and request.get_header("Authorization") == "Bearer fixture"
            )
            return Response(b"complete retry")

    monkeypatch.setattr(source, "build_opener", lambda *handlers: Opener())
    monkeypatch.setattr(source.time, "sleep", lambda delay: None)
    if persistent:
        with pytest.raises(IncompleteRead):
            source._source_artifact_bytes(
                "https://api.github.com/artifact",
                "fixture",
                time.monotonic() + 75,
                1024,
            )
        assert len(calls) == 3
    else:
        assert (
            source._source_artifact_bytes(
                "https://api.github.com/artifact",
                "fixture",
                time.monotonic() + 75,
                1024,
            )
            == b"complete retry"
        )
        assert len(calls) == 2


def test_total_network_deadline_prevents_another_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(source.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(
        source, "build_opener", lambda *args: pytest.fail("request after deadline")
    )
    with pytest.raises(TimeoutError):
        source._source_artifact_bytes(
            "https://api.github.com/source", "fixture", 99.0, 1024
        )


@pytest.mark.parametrize("status", [401, 403, 404])
def test_authorization_and_identity_http_refusals_are_not_retried(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    calls: list[int] = []

    class Opener:
        def open(self, request: source.Request, timeout: float) -> None:
            calls.append(1)
            raise HTTPError(request.full_url, status, "refused", Message(), None)

    monkeypatch.setattr(source, "build_opener", lambda *args: Opener())
    with pytest.raises(HTTPError):
        source._source_artifact_bytes(
            "https://api.github.com/source", "fixture", time.monotonic() + 75, 1024
        )
    assert len(calls) == 1


@pytest.mark.parametrize(
    "target",
    ["http://blob.example/archive", "https://user:secret@blob.example/archive"],
)
def test_source_redirect_refuses_unsafe_targets(target: str) -> None:
    request = source.Request(
        "https://api.github.com/archive", headers={"Authorization": "Bearer fixture"}
    )
    with pytest.raises(ValueError):
        source._SourceArtifactRedirect().redirect_request(
            request, io.BytesIO(), 302, "Found", Message(), target
        )


def test_source_redirect_removes_credentials_on_an_origin_change() -> None:
    request = source.Request(
        "https://api.github.com/archive", headers={"Authorization": "Bearer fixture"}
    )
    result = source._SourceArtifactRedirect().redirect_request(
        request, io.BytesIO(), 302, "Found", Message(), "https://blob.example/archive"
    )
    assert result is not None and result.get_header("Authorization") is None


@pytest.mark.parametrize("tampered", [False, True])
def test_actual_precheckout_loader_verifies_blob_before_running_real_source_recovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bundle: dict[str, Any],
    tampered: bool,
) -> None:
    import urllib.request

    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    step = next(
        s
        for s in workflow["jobs"]["native-fermion"]["steps"]
        if s.get("id") == "source-incremental-retry"
    )
    lines = step["run"].splitlines()
    assert (
        lines[0] == "timeout --kill-after=5s 110s python3 - <<'PYTHON'"
        and lines[-1] == "PYTHON"
    )
    script = "\n".join(lines[1:-1])
    code = (ROOT / "tools/ci/ci_source_archive.py").read_bytes()
    metadata = {
        "isBinary": False,
        "isTruncated": False,
        "byteSize": len(code),
        "oid": hashlib.sha1(
            b"blob " + str(len(code)).encode() + b"\0" + code
        ).hexdigest(),
        "text": code.decode(),
    }
    if tampered:
        metadata["text"] += "\nraise RuntimeError('must never execute')\n"

    def query(request: source.Request, timeout: float) -> io.BytesIO:
        assert timeout == 15 and request.data is not None
        assert (
            json.loads(request.data)["variables"]["expression"]
            == bundle["sha"] + ":tools/ci/ci_source_archive.py"
        )
        return io.BytesIO(
            json.dumps({"data": {"repository": {"object": metadata}}}).encode()
        )

    name = "ci-source-incremental-17-2"
    replies = _responses(bundle, name, _zip(bundle["members"]))

    class Opener:
        def open(self, request: source.Request, timeout: float) -> io.BytesIO:
            assert not tampered, "tampered helper must not execute"
            return io.BytesIO(_reply(request.full_url, replies))

    monkeypatch.setattr(urllib.request, "urlopen", query)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Opener())
    output = tmp_path / "loader-retry"
    for key, value in {
        "GITHUB_GRAPHQL_URL": "https://api.github.com/graphql",
        "GITHUB_API_URL": "https://api.github.com",
        "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_SHA": bundle["sha"],
        "GITHUB_RUN_ID": "17",
        "GITHUB_RUN_ATTEMPT": "2",
        "FQ_CI_HEAD_SHA": HEAD,
        "GH_TOKEN": "fixture",
        "RUNNER_TEMP": str(tmp_path),
        "FQ_CI_SOURCE_ARTIFACT": name,
        "FQ_CI_SOURCE_OUTPUT": str(output),
    }.items():
        monkeypatch.setenv(key, value)
    original = sys.argv
    try:
        if tampered:
            with pytest.raises(ValueError, match="Git blob SHA"):
                exec(compile(script, "pre-checkout-loader", "exec"), {})
            assert not output.exists()
        else:
            exec(compile(script, "pre-checkout-loader", "exec"), {})
            assert (output / "source.pack").read_bytes() == bundle["pack"]
    finally:
        sys.argv = original
