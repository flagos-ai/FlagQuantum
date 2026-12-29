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

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def isolate_runner_artifact_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Transport fixtures start cold unless they explicitly test host caching."""
    monkeypatch.delenv("RUNNER_ENVIRONMENT", raising=False)


@pytest.mark.parametrize(
    "fault", ("none", "tls", "slow", "expired", "location", "permanent", "unsafe")
)
def test_reference_transfer_resumes_without_exposing_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    calls = 0
    location_calls = 0
    output = tmp_path / "download.zip"
    resumed = fault in {"tls", "slow", "expired"}
    size = len(b"first last" if resumed else b"first ")
    signed_url = "https://blob.example/archive?secret=signed"

    class Opener:
        def open(self, request: Request, timeout: float) -> None:
            nonlocal location_calls
            location_calls += 1
            if fault == "location" and location_calls == 1:
                raise TimeoutError("temporary location timeout")
            assert request.get_header("Authorization") == "Bearer private-token"
            assert request.get_header("Cache-control") == "no-cache"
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
        assert "--http1.1" in arguments
        assert 1 <= float(arguments[arguments.index("--max-time") + 1]) <= 180
        assert float(kwargs["timeout"]) <= 181
        assert arguments[arguments.index("--max-filesize") + 1] == str(size)
        if calls == 1:
            output.write_bytes(b"first ")
        else:
            assert output.read_bytes() == b"first "
            with output.open("ab") as stream:
                stream.write(b"last")
        status = 35 if fault == "tls" and calls == 1 else 0
        if fault == "slow" and calls == 1:
            status = 28
        if fault == "expired" and calls == 1:
            return subprocess.CompletedProcess(arguments, 22, "403", signed_url)
        if fault == "permanent":
            return subprocess.CompletedProcess(arguments, 22, "404", signed_url)
        return subprocess.CompletedProcess(arguments, status, "200", signed_url)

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
                size,
            )
        assert signed_url not in str(error.value)
        assert calls == 1
    else:
        environment._download_archive(
            "https://api.example/archive",
            "private-token",
            time.monotonic() + 540,
            output,
            size,
        )
        assert calls == (2 if resumed else 1)
        assert output.read_bytes() == (b"first last" if resumed else b"first ")
        assert location_calls == (2 if resumed or fault == "location" else 1)


@pytest.mark.parametrize(
    ("size", "expected"),
    (
        (556_073_451, 1361),
        (746_759_304, 1725),
        (1024**3, 1800),
    ),
)
def test_reference_artifact_timeout_covers_large_archives(
    size: int, expected: int
) -> None:
    assert environment._reference_artifact_timeout_seconds(size) == expected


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
        assert size == len(data)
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

    def read_archive(
        url: str, token: str, deadline: float, output: Path, size: int
    ) -> None:
        assert size == len(payload)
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


def test_graphviz_sources_are_limited_to_the_frozen_inventory_and_assets(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    for relative in (
        *environment._GRAPHVIZ_SOURCE_PATHS,
        "d3-7.9.0.min.js",
        "unrelated.txt",
    ):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative)

    selected = {
        path.relative_to(source)
        for path in environment._profile_source_paths(source, "graphviz")
    }

    assert Path("qualtran/_infra/Bloqs-Tutorial.ipynb") in selected
    assert Path("qualtran/bloqs/arithmetic/controlled_addition.ipynb") in selected
    assert Path("qualtran/bloqs/phase_estimation/text_book_qpe.ipynb") in selected
    assert Path("d3-7.9.0.min.js") in selected
    assert Path("unrelated.txt") not in selected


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
    assert {
        "black",
        "graphviz",
        "graphviz-pure",
        "openfermion",
        "sphinx",
        "tinycss2",
    } <= set(environment._GRAPHVIZ_REQUIREMENT_ROOTS)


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


def _sealed_pair(root: Path, data: bytes) -> Path:
    """Produce independent run-bound bundles with one common large dependency."""
    for profile in ("full", "graphviz"):
        bundle = root / profile
        wheels = bundle / "wheels"
        wheels.mkdir(parents=True)
        (wheels / "large.whl").write_bytes(data)
        (wheels / "small.whl").write_bytes(b"small")
        (wheels / "different.whl").write_bytes(profile.encode() * 300000)
        with tarfile.open(bundle / "sources.tar", "w") as archive:
            entry = tarfile.TarInfo("sample")
            entry.size = len(profile)
            archive.addfile(entry, io.BytesIO(profile.encode()))
        manifest = {
            **environment._identity(),
            "profile": profile,
            "files": {
                p.relative_to(bundle).as_posix(): environment._digest(p)
                for p in bundle.rglob("*")
                if p.is_file()
            },
        }
        (bundle / "manifest.json").write_text(json.dumps(manifest))
    environment._split_wheels(root / "full", root / "graphviz", root / "shared")
    return root / "shared" / "wheels.zip"


def _transport(root: Path, comment: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.comment = comment
        for path in root.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(root))
    return buffer.getvalue()


@pytest.mark.parametrize("host_cache", [False, True])
def test_runs_share_only_verified_common_wheels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_cache: bool
) -> None:
    from functools import partial

    if host_cache:
        monkeypatch.setenv("RUNNER_ENVIRONMENT", "self-hosted")
        monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        environment,
        "_reference_archive",
        partial(environment._reference_archive, cache=tmp_path / "cache"),
    )
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    transfers = []
    payloads: dict[str, bytes] = {}

    def metadata(identifier: int, profile: str) -> tuple[str, str, int, str]:
        payload = payloads[profile]
        return (
            profile,
            "token",
            len(payload),
            "sha256:" + hashlib.sha256(payload).hexdigest(),
        )

    def fetch(url: str, token: str, deadline: float, output: Path, size: int) -> None:
        transfers.append(url)
        output.write_bytes(payloads[url])

    monkeypatch.setattr(environment, "_artifact_metadata", metadata)
    monkeypatch.setattr(environment, "_download_archive", fetch)
    digests = []
    for run, content in enumerate((b"a", b"a", b"b"), 1):
        monkeypatch.setenv("GITHUB_RUN_ID", str(run))
        monkeypatch.setenv("GITHUB_SHA", str(run) * 40)
        root = tmp_path / str(run)
        shared = _sealed_pair(root, content * 1024**2)
        digests.append(environment._digest(shared))
        with zipfile.ZipFile(shared) as archive:
            assert archive.namelist() == ["wheels/large.whl"]
        payloads["wheels"] = _transport(shared.parent, str(run).encode())
        for profile in ("full", "graphviz"):
            payloads[profile] = _transport(root / profile, str(run).encode())
            dest = root / (profile + "-restored")
            environment.download(1, dest, profile, wheels_id=2)
            environment.restore(dest, root / "source", profile, install=False)
            assert (root / "source" / "sample").read_text() == profile
            assert (dest / "wheels" / "large.whl").read_bytes() == content * 1024**2
    assert digests[0] == digests[1] != digests[2]
    assert transfers.count("wheels") == (2 if host_cache else 6)
    assert transfers.count("full") == transfers.count("graphviz") == 3


@pytest.mark.parametrize("fault", ["wrapper", "inner", "interrupted"])
def test_bad_wheel_payload_never_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    monkeypatch.setenv("RUNNER_ENVIRONMENT", "self-hosted")
    monkeypatch.setattr(sys, "platform", "linux")
    cache = tmp_path / "cache"
    root = tmp_path / "bundle"
    root.mkdir()
    data = b"expected"
    (root / "wheels.zip").write_bytes(b"tampered" if fault == "inner" else data)
    wrapper = _transport(root, b"")

    def fetch(url: str, token: str, deadline: float, output: Path, size: int) -> None:
        output.write_bytes(wrapper[::-1] if fault == "wrapper" else wrapper)
        if fault == "interrupted":
            raise TimeoutError("interrupted")

    monkeypatch.setattr(environment, "_download_archive", fetch)
    with (
        pytest.raises((ValueError, TimeoutError), match="SHA-256|interrupted"),
        environment._reference_archive(
            "url",
            "token",
            time.monotonic() + 5,
            tmp_path / "outer.zip",
            len(wrapper),
            "sha256:" + hashlib.sha256(wrapper).hexdigest(),
            cache=cache,
            payload=(len(data), "sha256:" + hashlib.sha256(data).hexdigest()),
        ),
    ):
        pytest.fail("invalid wheel payload reached extraction")
    assert not list(cache.glob("*.zip"))
    assert not list(cache.glob(".reference-*"))
