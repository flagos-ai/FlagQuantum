"""Recover real source packs without accepting partial or misidentified artifacts."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import threading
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


@pytest.fixture(autouse=True)
def isolate_runner_artifact_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Transport fixtures start cold unless they explicitly test host caching."""
    monkeypatch.delenv("RUNNER_ENVIRONMENT", raising=False)


@pytest.mark.parametrize("corrupt", (False, True))
def test_same_host_downloads_share_only_checksum_verified_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corrupt: bool,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("RUNNER_ENVIRONMENT", "self-hosted")
    monkeypatch.setattr(source.sys, "platform", "linux")
    data = b"sealed source artifact" * 1024
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    calls = 0
    entered = threading.Event()
    release = threading.Event()

    def fetch(url: str, token: str, deadline: float, size: int) -> bytes:
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(timeout=5)
        return data

    monkeypatch.setattr(source, "_source_artifact_zip", fetch)
    cache = tmp_path / "host-cache"

    def consume() -> bytes:
        return source._shared_source_artifact_zip(
            "https://api.example/archive",
            "token",
            time.monotonic() + 10,
            len(data),
            digest,
            cache=cache,
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(consume) for _ in range(8)]
        assert entered.wait(timeout=5)
        release.set()
        assert [future.result(timeout=10) for future in futures] == [data] * 8
    assert calls == 1
    target = cache / (digest.removeprefix("sha256:") + ".zip")
    assert target.stat().st_mode & 0o777 == 0o444
    if corrupt:
        target.chmod(0o644)
        target.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="SHA-256"):
            consume()
        assert calls == 1
    else:
        assert consume() == data
        assert calls == 1


def _git(directory: Path, *arguments: str, data: bytes | None = None) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(directory), *arguments],
        input=data,
        env={
            **{
                key: value
                for key, value in os.environ.items()
                if key != "GIT_INDEX_FILE"
            },
            "GIT_NO_LAZY_FETCH": "1",
        },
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
    if url.endswith("/runs/17/attempts/2"):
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
    monkeypatch.setattr(source, "_source_artifact_zip", fetch)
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


@pytest.mark.parametrize("corrupt", [False, True])
def test_published_source_metadata_skips_redundant_api_lookups(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bundle: dict[str, Any],
    corrupt: bool,
) -> None:
    raw = _zip(bundle["members"])
    published_sha = "0" * 64 if corrupt else hashlib.sha256(raw).hexdigest()

    def metadata(*args: object) -> bytes:
        pytest.fail("A consumer must not repeat prepare-source metadata lookups")

    def fetch(url: str, token: str, deadline: float, size: int) -> bytes:
        assert url == "https://api.github.com/repos/owner/repo/actions/artifacts/19/zip"
        assert token == "fixture" and deadline > time.monotonic() and size == len(raw)
        return raw

    monkeypatch.setattr(source, "_source_artifact_bytes", metadata)
    monkeypatch.setattr(source, "_source_artifact_zip", fetch)
    output = tmp_path / "published source"
    arguments = (
        "https://api.github.com",
        "owner/repo",
        17,
        2,
        HEAD,
        bundle["sha"],
        "ci-source-incremental-17-1",
        output,
        "fixture",
    )
    published = (19, len(raw), f"sha256:{published_sha}")
    if corrupt:
        with pytest.raises(ValueError, match="SHA-256"):
            source.download_source_artifact(*arguments, published_source=published)
        assert not output.exists()
    else:
        source.download_source_artifact(*arguments, published_source=published)
        assert (output / "source.pack").read_bytes() == bundle["pack"]


@pytest.mark.parametrize(
    ("coverage", "artifact_key"),
    [
        (False, "ci-source-incremental-17-2"),
        (False, "ci-source-incremental-17-1"),
        (False, "ci-source-17-1"),
        (True, ""),
    ],
)
def test_retry_restores_real_git_pack_without_cached_objects_and_preserves_first_attempt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bundle: dict[str, Any],
    coverage: bool,
    artifact_key: str,
) -> None:
    members = dict(bundle["members"])
    if coverage:
        members.update(
            {
                "plan.json": b'{"unchanged":"plan"}',
                "shard-0.txt": b"original::test_case\n",
            }
        )
    name = "coverage-plan-" + bundle["sha"] if coverage else artifact_key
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
        "artifact-future-attempt",
        "artifact-foreign-name",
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
    if fault == "artifact-future-attempt":
        name = "ci-source-17-3"
    if fault == "artifact-foreign-name":
        name = "ci-source-18-1"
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
        lines[0] == "timeout --kill-after=5s 415s python3 - <<'PYTHON'"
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

    helper_queries = 0

    def query(request: source.Request, timeout: float) -> io.BytesIO:
        nonlocal helper_queries
        helper_queries += 1
        assert timeout == 10 and request.data is not None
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
            return _RangeResponse(
                _reply(request.full_url, replies), 200, request.full_url
            )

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
            retry = tmp_path / "second-loader-retry"
            monkeypatch.setenv("FQ_CI_SOURCE_OUTPUT", str(retry))
            exec(compile(script, "pre-checkout-loader", "exec"), {})
            assert (retry / "source.pack").read_bytes() == bundle["pack"]
            assert helper_queries == 1
    finally:
        sys.argv = original


class _RangeResponse(io.BytesIO):
    def __init__(
        self,
        data: bytes,
        status: int,
        location: str,
        content_range: str | None = None,
    ) -> None:
        super().__init__(data)
        self.status = status
        self.location = location
        self.headers = Message()
        self.headers["Content-Length"] = str(len(data))
        if content_range is not None:
            self.headers["Content-Range"] = content_range

    def geturl(self) -> str:
        return self.location


def test_ranges_keep_completed_bytes_retry_only_a_broken_range_and_strip_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    block = 256 * 1024
    original = b"".join(bytes([i]) * block for i in range(9)) + b"original tail"
    calls: list[tuple[int, int]] = []
    lock = threading.Lock()
    attempts: dict[int, int] = {}

    class Partial(_RangeResponse):
        def read1(self, size: int = -1) -> bytes:
            if self.tell():
                raise IncompleteRead(b"", 1)
            return super().read1(min(size, 1024))

    class Opener:
        def open(self, request: source.Request, timeout: float) -> _RangeResponse:
            start, end = map(
                int, request.get_header("Range").removeprefix("bytes=").split("-")
            )
            assert 0 < timeout <= 10 and end - start < block
            with lock:
                calls.append((start, end))
                attempts[start] = attempts.get(start, 0) + 1
                attempt = attempts[start]
            if start == 0:
                assert request.get_header("Authorization") == "Bearer fixture"
            else:
                assert request.full_url == "https://blob.example/signed?secret=fixture"
                assert request.get_header("Authorization") is None
            response = (
                Partial if start == block * 2 and attempt == 1 else _RangeResponse
            )
            return response(
                original[start : end + 1],
                206,
                "https://blob.example/signed?secret=fixture",
                f"bytes {start}-{end}/{len(original)}",
            )

    monkeypatch.setattr(source, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(source.time, "sleep", lambda delay: None)
    result = source._source_artifact_zip(
        "https://api.example/archive", "fixture", time.monotonic() + 60, len(original)
    )
    assert result == original
    assert attempts[block * 2] == attempts[block * 2 + 1024] == 1
    assert all(n == 1 for n in attempts.values())
    assert set(attempts) == set(range(0, len(original), block)) | {1, block * 2 + 1024}


def test_range_requests_never_exceed_eight_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    block = 256 * 1024
    original = b"".join(bytes([i]) * block for i in range(16))
    barrier = threading.Barrier(8)
    lock = threading.Lock()
    active = 0
    peak = 0

    class Response(_RangeResponse):
        content_start: int = 0

        def read1(self, size: int = -1) -> bytes:
            nonlocal active, peak
            if self.tell() == 0 and self.content_start:
                with lock:
                    active += 1
                    peak = max(peak, active)
                try:
                    barrier.wait(timeout=5)
                finally:
                    with lock:
                        active -= 1
            return super().read1(size)

    class Opener:
        def open(self, request: source.Request, timeout: float) -> Response:
            start, end = map(
                int, request.get_header("Range").removeprefix("bytes=").split("-")
            )
            result = Response(
                original[start : end + 1],
                206,
                "https://blob.example/archive",
                f"bytes {start}-{end}/{len(original)}",
            )
            result.content_start = start
            return result

    monkeypatch.setattr(source, "build_opener", lambda *args: Opener())
    assert (
        source._source_artifact_zip(
            "https://api.example/archive",
            "fixture",
            time.monotonic() + 60,
            len(original),
        )
        == original
    )
    assert peak == 8 and active == 0


@pytest.mark.parametrize(
    "fault", ["offset", "total", "length", "status", "unsafe-origin"]
)
def test_ranges_refuse_mismatched_response_identity_without_retry(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    calls = 0

    class Opener:
        def open(self, request: source.Request, timeout: float) -> _RangeResponse:
            nonlocal calls
            calls += 1
            response = _RangeResponse(
                b"original", 206, "https://blob.example/archive", "bytes 8-15/24"
            )
            if fault == "offset":
                response.headers.replace_header("Content-Range", "bytes 0-7/24")
            if fault == "total":
                response.headers.replace_header("Content-Range", "bytes 8-15/25")
            if fault == "length":
                response.headers.replace_header("Content-Length", "9")
            if fault == "status":
                response.status = 200
            if fault == "unsafe-origin":
                response.location = "http://blob.example/archive"
            return response

    monkeypatch.setattr(source, "build_opener", lambda *args: Opener())
    with pytest.raises(ValueError):
        source._source_artifact_range(
            "https://blob.example/archive", "", time.monotonic() + 60, 8, 15, 24
        )
    assert calls == 1


def test_ranges_accept_a_correct_whole_response_without_extra_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = b"original whole response" * 40000
    calls = 0

    class Opener:
        def open(self, request: source.Request, timeout: float) -> _RangeResponse:
            nonlocal calls
            calls += 1
            return _RangeResponse(original, 200, "https://blob.example/archive")

    monkeypatch.setattr(source, "build_opener", lambda *args: Opener())
    assert (
        source._source_artifact_zip(
            "https://api.example/archive",
            "fixture",
            time.monotonic() + 60,
            len(original),
        )
        == original
    )
    assert calls == 1


def test_partial_range_cannot_extend_the_original_shared_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 0.0
    calls = 0

    class Response(_RangeResponse):
        def read1(self, size: int = -1) -> bytes:
            nonlocal now
            now += 8
            if calls == 1 and now >= 16:
                raise TimeoutError("Interrupted connection after partial progress")
            return super().read1(min(size, 1))

    class Opener:
        def open(self, request: source.Request, timeout: float) -> Response:
            nonlocal calls
            calls += 1
            assert timeout <= 10 and now < 20
            start, end = map(
                int, request.get_header("Range").removeprefix("bytes=").split("-")
            )
            return Response(
                b"original"[start : end + 1],
                206,
                "https://blob.example/archive",
                f"bytes {start}-{end}/8",
            )

    monkeypatch.setattr(source, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(source.time, "monotonic", lambda: now)
    monkeypatch.setattr(source.time, "sleep", lambda delay: None)
    with pytest.raises(TimeoutError):
        source._source_artifact_range(
            "https://api.example/archive", "fixture", 20, 0, 7, 8
        )
    assert calls == 2


@pytest.mark.parametrize("status", [401, 403, 404])
def test_range_authorization_and_missing_artifact_refusals_are_not_retried(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    calls = 0

    class Opener:
        def open(self, request: source.Request, timeout: float) -> None:
            nonlocal calls
            calls += 1
            raise HTTPError(
                request.full_url, status, "refused", Message(), io.BytesIO()
            )

    monkeypatch.setattr(source, "build_opener", lambda *args: Opener())
    with pytest.raises(HTTPError):
        source._source_artifact_range(
            "https://api.example/archive", "fixture", time.monotonic() + 60, 0, 7, 8
        )
    assert calls == 1


def test_a_persistently_broken_range_has_only_five_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    class Opener:
        def open(self, request: source.Request, timeout: float) -> None:
            nonlocal calls
            calls += 1
            raise TimeoutError("fixture")

    monkeypatch.setattr(source, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(source.time, "sleep", lambda delay: None)
    with pytest.raises(TimeoutError):
        source._source_artifact_range(
            "https://api.example/archive", "fixture", time.monotonic() + 60, 0, 7, 8
        )
    assert calls == 6


def test_a_truncated_range_is_never_accepted_as_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    class Opener:
        def open(self, request: source.Request, timeout: float) -> _RangeResponse:
            nonlocal calls
            calls += 1
            start, end = map(
                int, request.get_header("Range").removeprefix("bytes=").split("-")
            )
            result = _RangeResponse(
                b"short"[start : end + 1],
                206,
                "https://blob.example/archive",
                f"bytes {start}-{end}/8",
            )
            result.headers.replace_header("Content-Length", str(end - start + 1))
            return result

    monkeypatch.setattr(source, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(source.time, "sleep", lambda delay: None)
    with pytest.raises(IncompleteRead):
        source._source_artifact_range(
            "https://api.example/archive", "fixture", time.monotonic() + 60, 0, 7, 8
        )
    assert calls == 6


@pytest.mark.parametrize("corrupt", [False, True])
def test_large_range_archive_preserves_real_cold_git_or_refuses_mixed_bytes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bundle: dict[str, Any],
    corrupt: bool,
) -> None:
    original = b"".join(hashlib.sha256(str(i).encode()).digest() for i in range(180000))
    repository = tmp_path / "original repo"
    (repository / "range-payload.bin").write_bytes(original)
    _git(repository, "add", "range-payload.bin")
    _git(
        repository,
        "-c",
        "user.name=FlagQuantum",
        "-c",
        "user.email=liuwei.chem.phys@gmail.com",
        "commit",
        "-qm",
        "Range source fixture",
    )
    bundle["sha"] = _git(repository, "rev-parse", "HEAD").decode().strip()
    bundle["pack"] = _git(
        repository,
        "pack-objects",
        "--stdout",
        "--revs",
        data=(bundle["sha"] + "\n").encode(),
    )
    bundle["members"] = {
        "source.sha": (bundle["sha"] + "\n").encode(),
        "source.pack": bundle["pack"],
    }
    name = "ci-source-incremental-17-2"
    raw = _zip(bundle["members"])
    replies = _responses(bundle, name, raw)
    assert len(raw) > 4 * 1024 * 1024

    def metadata(url: str, token: str, deadline: float, maximum: int) -> bytes:
        assert not url.endswith("/zip")
        return _reply(url, replies)

    class Opener:
        def open(self, request: source.Request, timeout: float) -> _RangeResponse:
            start, end = map(
                int, request.get_header("Range").removeprefix("bytes=").split("-")
            )
            data = raw[start : end + 1]
            if corrupt and start == 4 * 1024 * 1024:
                data = bytes([data[0] ^ 1]) + data[1:]
            return _RangeResponse(
                data,
                206,
                "https://blob.example/archive",
                f"bytes {start}-{end}/{len(raw)}",
            )

    monkeypatch.setattr(source, "_source_artifact_bytes", metadata)
    monkeypatch.setattr(source, "build_opener", lambda *args: Opener())
    output = tmp_path / "range output"
    arguments = (
        "https://api.example",
        "owner/repo",
        17,
        2,
        HEAD,
        bundle["sha"],
        name,
        output,
        "fixture",
    )
    if corrupt:
        with pytest.raises(ValueError, match="SHA-256"):
            source.download_source_artifact(*arguments)
        assert not output.exists() and not list(tmp_path.glob(".source-retry-*"))
    else:
        source.download_source_artifact(*arguments)
        cold = tmp_path / "cold ranged Git"
        cold.mkdir()
        _git(cold, "init", "-q")
        _git(cold, "index-pack", "--stdin", data=(output / "source.pack").read_bytes())
        assert not (cold / ".git/objects/info/alternates").exists()
        assert _git(cold, "show", bundle["sha"] + ":range-payload.bin") == original
        assert (
            _git(cold, "show", bundle["sha"] + ":original.txt")
            == b"the original source bytes\0\xff"
        )


@pytest.mark.parametrize("fault", ["timeout", "incomplete"])
def test_real_bw_tail_progress_resumes_only_missing_bytes(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    original = bytes(range(256)) * 1024
    cutoff = 261005
    calls: list[str] = []
    partial = b""

    class Tail(_RangeResponse):
        def read1(self, size: int = -1) -> bytes:
            nonlocal partial
            remaining = cutoff - self.tell()
            if remaining:
                return super().read1(min(size, remaining))
            if fault == "incomplete":
                partial = self.read(7)
                raise IncompleteRead(partial, len(original) - cutoff - len(partial))
            raise TimeoutError("physical BW tail fixture")

    class Opener:
        def open(self, request: source.Request, timeout: float) -> _RangeResponse:
            header = request.get_header("Range")
            calls.append(header)
            start, end = map(int, header.removeprefix("bytes=").split("-"))
            assert 0 < timeout <= 10
            response = Tail if len(calls) == 1 else _RangeResponse
            if len(calls) == 1:
                assert request.get_header("Authorization") == "Bearer fixture"
            else:
                assert request.full_url == "https://blob.example/signed?secret=fixture"
                assert request.get_header("Authorization") is None
                assert start == cutoff + len(partial)
            return response(
                original[start : end + 1],
                206,
                "https://blob.example/signed?secret=fixture",
                f"bytes {start}-{end}/{len(original)}",
            )

    monkeypatch.setattr(source, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(source.time, "sleep", lambda delay: None)
    data, _ = source._source_artifact_range(
        "https://api.example/archive",
        "fixture",
        time.monotonic() + 60,
        0,
        len(original) - 1,
        len(original),
    )
    assert data == original
    assert calls == [
        f"bytes=0-{len(original) - 1}",
        f"bytes={cutoff + len(partial)}-{len(original) - 1}",
    ]


def test_incomplete_redirect_bytes_do_not_advance_the_archive_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = b"original archive range"
    calls: list[str] = []

    class Opener:
        def open(self, request: source.Request, timeout: float) -> _RangeResponse:
            calls.append(request.get_header("Range"))
            assert request.get_header("Authorization") == "Bearer fixture"
            if len(calls) == 1:
                raise IncompleteRead(b"untrusted redirect response", 1)
            return _RangeResponse(
                original,
                206,
                "https://blob.example/archive",
                f"bytes 0-{len(original) - 1}/{len(original)}",
            )

    monkeypatch.setattr(source, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(source.time, "sleep", lambda delay: None)
    data, _ = source._source_artifact_range(
        "https://api.example/archive",
        "fixture",
        time.monotonic() + 60,
        0,
        len(original) - 1,
        len(original),
    )
    assert data == original
    assert calls == [f"bytes=0-{len(original) - 1}"] * 2


def test_slow_first_payload_does_not_serialize_other_ranges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    block = 256 * 1024
    original = b"".join(bytes([i]) * block for i in range(4))
    another_payload_started = threading.Event()
    lock = threading.Lock()
    requests: list[tuple[int, int]] = []

    class Response(_RangeResponse):
        content_start: int = 0

        def read1(self, size: int = -1) -> bytes:
            if self.tell() == 0 and self.content_start == 1:
                assert another_payload_started.wait(
                    timeout=5
                ), "first payload serialized the transfer"
            return super().read1(size)

    class Opener:
        def open(self, request: source.Request, timeout: float) -> Response:
            start, end = map(
                int, request.get_header("Range").removeprefix("bytes=").split("-")
            )
            with lock:
                requests.append((start, end))
            if start == 0:
                assert (
                    end == 0 and request.get_header("Authorization") == "Bearer fixture"
                )
            else:
                assert request.full_url == "https://blob.example/archive"
                assert request.get_header("Authorization") is None
                if start == block:
                    another_payload_started.set()
            response = Response(
                original[start : end + 1],
                206,
                "https://blob.example/archive",
                f"bytes {start}-{end}/{len(original)}",
            )
            response.content_start = start
            return response

    monkeypatch.setattr(source, "build_opener", lambda *args: Opener())
    assert (
        source._source_artifact_zip(
            "https://api.example/archive",
            "fixture",
            time.monotonic() + 60,
            len(original),
        )
        == original
    )
    assert requests[0] == (0, 0)
    assert set(requests[1:]) == {
        (1, block - 1),
        (block, block * 2 - 1),
        (block * 2, block * 3 - 1),
        (block * 3, len(original) - 1),
    }


def test_healthy_progress_keeps_one_connection_within_the_shared_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 0.0
    calls = 0

    class Response(_RangeResponse):
        def read1(self, size: int = -1) -> bytes:
            nonlocal now
            now += 8
            return super().read1(min(size, 1))

    class Opener:
        def open(self, request: source.Request, timeout: float) -> Response:
            nonlocal calls
            calls += 1
            assert timeout <= 10
            assert request.get_header("Range") == "bytes=0-3"
            return Response(b"data", 206, "https://blob.example/archive", "bytes 0-3/4")

    monkeypatch.setattr(source, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(source.time, "monotonic", lambda: now)
    monkeypatch.setattr(source.time, "sleep", lambda delay: None)
    data, location = source._source_artifact_range(
        "https://blob.example/archive", "", 75, 0, 3, 4
    )
    assert data == b"data" and location == "https://blob.example/archive"
    assert calls == 1 and now == 32
