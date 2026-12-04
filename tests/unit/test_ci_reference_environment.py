"""The shared reference handoff rejects changed runs, files and archive paths."""

from __future__ import annotations

import hashlib
import io
import json
import stat
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from email.message import Message
from http.client import HTTPMessage
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from tools.ci import ci_reference_environment as environment
from tools.ftqc_source_inputs import read_inventory

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def isolate_runner_artifact_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Transport fixtures start cold unless they explicitly test host caching."""
    monkeypatch.delenv("RUNNER_ENVIRONMENT", raising=False)


@pytest.mark.parametrize("fault", ("none", "tls", "permanent", "unsafe"))
def test_reference_transfer_resumes_without_exposing_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    calls = 0
    output = tmp_path / "download.zip"
    signed_url = "https://blob.example/archive?secret=signed"

    class Opener:
        def open(self, request: Request, timeout: float) -> None:
            assert request.get_header("Authorization") == "Bearer private-token"
            headers = Message()
            headers["Location"] = signed_url
            raise HTTPError(request.full_url, 302, "Found", headers, None)

    def run(arguments: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        assert "private-token" not in str(arguments)
        assert "signed" not in str(arguments)
        assert kwargs["input"] == "url = " + json.dumps(signed_url)
        assert arguments[arguments.index("--tls-max") + 1] == "1.2"
        assert arguments[arguments.index("--continue-at") + 1] == "-"
        if calls == 1:
            output.write_bytes(b"first ")
        else:
            assert output.read_bytes() == b"first "
            with output.open("ab") as stream:
                stream.write(b"last")
        status = 35 if fault == "tls" and calls == 1 else 0
        if fault == "permanent":
            status = 22
        return subprocess.CompletedProcess(arguments, status, "", signed_url)

    monkeypatch.setattr(environment, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    if fault == "unsafe":
        request = Request("https://api.example/archive")
        with pytest.raises(ValueError, match="safe HTTPS"):
            environment._ReferenceArtifactLocation().redirect_request(
                request,
                io.BytesIO(),
                302,
                "Found",
                HTTPMessage(),
                "http://unsafe.example",
            )
        assert calls == 0
    elif fault == "permanent":
        with pytest.raises(RuntimeError, match="exit 22") as error:
            environment._download_archive(
                "https://api.example/archive",
                "private-token",
                time.monotonic() + 60,
                output,
            )
        assert signed_url not in str(error.value)
        assert calls == 1
    else:
        environment._download_archive(
            "https://api.example/archive",
            "private-token",
            time.monotonic() + 60,
            output,
        )
        assert calls == (2 if fault == "tls" else 1)
        assert output.read_bytes() == (b"first last" if fault == "tls" else b"first ")


@pytest.mark.parametrize("fault", ("none", "interrupted", "ignored", "wrong-range"))
def test_large_reference_download_validates_disjoint_ranges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    data = b"this is an exact reference archive"
    destination = tmp_path / "reference.zip"
    attempts: dict[str, int] = {}
    refreshed = []

    def sign(url: str, token: str, deadline: float) -> str:
        assert token == "fixture-token"
        refreshed.append(url)
        return "https://blob.example/archive?sig=private"

    class Response(io.BytesIO):
        status: int
        headers: Message

    class Opener:
        def open(self, request: Request, timeout: float) -> Response:
            header = request.get_header("Range")
            assert header is not None
            assert request.get_header("Authorization") is None
            start, end = (
                int(part) for part in header.removeprefix("bytes=").split("-")
            )
            attempts[header] = attempts.get(header, 0) + 1
            content = data[start : end + 1]
            if fault == "interrupted" and start == 8 and attempts[header] == 1:
                content = content[:2]
            response = Response(content)
            response.status = 200 if fault == "ignored" else 206
            response.headers = Message()
            total = len(data) + (fault == "wrong-range" and end > 0)
            response.headers["Content-Range"] = f"bytes {start}-{end}/{total}"
            return response

    monkeypatch.setattr(environment, "_signed_location", sign)
    monkeypatch.setattr(environment, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(environment, "_RANGE_SIZE", 8)
    arguments = (
        "https://api.example/archive",
        "fixture-token",
        time.monotonic() + 10,
        destination,
        len(data),
    )
    if fault == "ignored":
        assert not environment._download_ranges(*arguments)
        assert not destination.exists()
    elif fault == "wrong-range":
        with pytest.raises(ValueError, match="byte range differs"):
            environment._download_ranges(*arguments)
    else:
        assert environment._download_ranges(*arguments)
        assert destination.read_bytes() == data
        assert attempts["bytes=8-15"] == (2 if fault == "interrupted" else 1)
    assert refreshed == ["https://api.example/archive"]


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

    def fetch(url: str, token: str, deadline: float, output: Path) -> None:
        nonlocal calls
        calls += 1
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
        "profile-name",
        "profile-manifest",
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
        archive.writestr(
            "manifest.json",
            json.dumps(
                {"profile": ("graphviz" if fault == "profile-manifest" else "full")}
            ),
        )
    payload = buffer.getvalue()
    metadata: dict[str, object] = {
        "id": 7,
        "expired": False,
        "workflow_run": {"id": 123},
        "name": (
            f"reference-environment-graphviz-{'a' * 40}-1"
            if fault == "profile-name"
            else f"reference-environment-full-{'a' * 40}-1"
        ),
        "digest": "sha256:" + hashlib.sha256(payload).hexdigest(),
        "size_in_bytes": len(payload),
    }
    invalid: dict[str, tuple[str, object]] = {
        "workflow": ("workflow_run", None),
        "id": ("id", 8),
        "expired": ("expired", True),
        "run": ("workflow_run", {"id": 124}),
        "name": ("name", "unrelated"),
        "attempt": ("name", f"reference-environment-full-{'a' * 40}-3"),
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

    def read_archive(url: str, token: str, deadline: float, output: Path) -> None:
        assert url.endswith("/actions/artifacts/7/zip")
        assert token == "test-token"
        if fault == "destination":
            destination.mkdir()
            (destination / "original").write_text("preserve")
        output.write_bytes(payload[:-1] if fault == "truncated" else payload)

    monkeypatch.setattr(environment, "_source_artifact_bytes", read_metadata)
    monkeypatch.setattr(environment, "_download_archive", read_archive)
    if fault == "none":
        environment.download(7, destination, "full")
        assert (destination / "sources.tar").read_bytes() == contents
    else:
        with pytest.raises(ValueError):
            environment.download(7, destination, "full")
        if fault == "destination":
            assert (destination / "original").read_text() == "preserve"
        else:
            assert not destination.exists()
        assert not (tmp_path / "escape").exists()
    assert not list(tmp_path.glob(".reference-download-*"))


@pytest.mark.parametrize(
    "fault", ("none", "sha", "attempt", "profile", "content", "extra", "escape")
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
        "profile": "graphviz" if fault == "profile" else "full",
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
        environment.restore(bundle, destination, "full", install=False)
        assert (destination / "qualtran/source.py").read_bytes() == data
    else:
        with pytest.raises((ValueError, tarfile.FilterError)):
            environment.restore(bundle, destination, "full", install=False)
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
                "profile": "full",
                "files": {"sources.tar": environment._digest(bundle / "sources.tar")},
            }
        )
    )
    destination = tmp_path / "reference"
    destination.mkdir()
    (destination / "stale.py").write_text("old")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    environment.restore(bundle, destination, "full", install=False)
    assert (destination / "source.py").read_bytes() == b"new"
    assert not (destination / "stale.py").exists()


def test_graphviz_sources_are_the_exact_frozen_profile_and_assets(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    expected = {
        *(Path(path) for path in environment._GRAPHVIZ_SOURCE_PATHS),
        *(Path(asset) for asset in environment._GRAPHVIZ_ASSETS),
    }
    for relative in (*expected, Path("unrelated.txt")):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(relative))

    selected = {
        path.relative_to(source)
        for path in environment._profile_source_paths(source, "graphviz")
    }

    frozen_paths = {Path(record.path) for record in read_inventory()}
    assert len(environment._GRAPHVIZ_SOURCE_PATHS) == 22
    assert {Path(path) for path in environment._GRAPHVIZ_SOURCE_PATHS} <= frozen_paths
    assert selected == expected


@pytest.mark.parametrize(
    ("profile", "message"),
    (
        (
            (
                *environment._GRAPHVIZ_SOURCE_PATHS,
                environment._GRAPHVIZ_SOURCE_PATHS[0],
            ),
            "duplicate sources",
        ),
        (
            (*environment._GRAPHVIZ_SOURCE_PATHS, "qualtran/not-in-inventory.py"),
            "not in the frozen inventory",
        ),
    ),
)
def test_graphviz_source_profile_rejects_invalid_inventory_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: tuple[str, ...],
    message: str,
) -> None:
    monkeypatch.setattr(environment, "_GRAPHVIZ_SOURCE_PATHS", profile)
    with pytest.raises(ValueError, match=message):
        tuple(environment._profile_source_paths(tmp_path / "source", "graphviz"))


def test_graphviz_source_profile_rejects_a_missing_required_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    for path in environment._GRAPHVIZ_SOURCE_PATHS[:-1]:
        target = source / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(path)
    for asset in environment._GRAPHVIZ_ASSETS:
        (source / asset).write_text(asset)

    with pytest.raises(ValueError, match="source is missing"):
        tuple(environment._profile_source_paths(source, "graphviz"))


def test_graphviz_requirements_include_transitive_dependencies_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Distribution:
        def __init__(self, name: str, requirements: tuple[str, ...] = ()) -> None:
            self.metadata = {"Name": name}
            self.requires = requirements
            self.version = "1.0"

    distributions = {
        "app": Distribution("app", ("direct>=1", "optional ; extra == 'docs'")),
        "direct": Distribution("direct", ("transitive>=2",)),
        "transitive": Distribution("transitive"),
        "unrelated": Distribution("unrelated", ("not-needed",)),
    }
    monkeypatch.setattr(environment, "_GRAPHVIZ_REQUIREMENT_ROOTS", ("app",))
    monkeypatch.setattr(
        environment, "_installed_distribution_map", lambda: distributions
    )

    requirements = environment._graphviz_requirements()

    assert requirements.splitlines() == [
        "app==1.0",
        "direct==1.0",
        "transitive==1.0",
    ]


def test_graphviz_requirements_include_reference_tool_roots() -> None:
    assert {"black", "sphinx", "tinycss2"} <= set(
        environment._GRAPHVIZ_REQUIREMENT_ROOTS
    )


def test_graphviz_profile_retains_the_frozen_notebook_wrapper() -> None:
    # QREF returns graphviz.Digraph while the native renderer calls dot directly.
    assert "graphviz" in environment._GRAPHVIZ_REQUIREMENT_ROOTS
    policy = (
        Path(__file__).resolve().parents[2] / "config/dependency-policy.toml"
    ).read_text()
    assert "graphviz==0.20.3" in policy


@pytest.mark.parametrize(
    ("value", "expected"),
    (("full", "full"), ("graphviz", "graphviz")),
)
def test_artifact_profile_accepts_known_profiles(
    value: str, expected: environment.ArtifactProfile
) -> None:
    assert environment._artifact_profile(value) == expected


def test_artifact_profile_rejects_unknown_profiles() -> None:
    with pytest.raises(ValueError, match="Unknown reference artifact profile"):
        environment._artifact_profile("minimal")
