"""API source restoration preserves Git identity and refuses altered archives."""

from __future__ import annotations

import io
import subprocess
import tarfile
from dataclasses import dataclass
from email.message import Message
from pathlib import Path
from urllib.request import Request

import pytest

from tools.ci.ci_source_archive import _Commit, _Redirect, _restore, _verified_commit

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def isolated_git_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep temporary repositories independent of the runner source index."""
    # Fixture repositories must never inherit the runner checkout's private
    # index. Production restoration and helper subprocesses use the same env.
    monkeypatch.delenv("GIT_INDEX_FILE", raising=False)
    from tools.ci import ci_source_archive as archive

    access = archive.os.access
    monkeypatch.setattr(
        archive.os,
        "access",
        lambda path, mode: (
            True if path == "/var/run/docker.sock" else access(path, mode)
        ),
    )


def _git(directory: Path, *args: str, data: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", *args],
        cwd=directory,
        input=data,
        capture_output=True,
        check=True,
        timeout=20,
    ).stdout


@dataclass(frozen=True)
class _Source:
    archive: Path
    commit: _Commit
    metadata: dict[str, object]


@pytest.fixture(params=[True, False], ids=["github-signature", "git-signature"])
def source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> _Source:
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    directory = tmp_path / "source"
    directory.mkdir()
    _git(directory, "init", "--quiet")
    _git(directory, "config", "user.name", "FlagQuantum")
    _git(directory, "config", "user.email", "liuwei.chem.phys@gmail.com")
    (directory / "tracked.txt").write_text("source\n")
    (directory / "nested").mkdir()
    (directory / "nested/source.txt").write_text("nested source\n")
    (directory / ".gitignore").write_text("ignored.data\n")
    (directory / "ignored.data").write_bytes(bytes(range(256)))
    (directory / "link").symlink_to("tracked.txt")
    executable = directory / "run.sh"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    _git(directory, "add", "--force", "--all", ".")
    _git(directory, "commit", "--quiet", "-m", "source")
    payload = _git(directory, "cat-file", "commit", "HEAD").decode()
    tree = _git(directory, "rev-parse", "HEAD^{tree}").decode().strip()
    signature = (
        "-----BEGIN PGP SIGNATURE-----\n\nfixture\n-----END PGP SIGNATURE-----\n"
    )
    serialized = signature if request.param else signature.rstrip("\n")
    headers, message = payload.split("\n\n", 1)
    signature_header = serialized.replace("\n", "\n ")
    raw = f"{headers}\ngpgsig {signature_header}\n\n{message}".encode()
    sha = (
        _git(directory, "hash-object", "-t", "commit", "-w", "--stdin", data=raw)
        .decode()
        .strip()
    )
    archive = tmp_path / "source.tar"
    _git(
        directory,
        "archive",
        "--format=tar",
        "--prefix=snapshot/",
        "-o",
        str(archive),
        sha,
    )
    metadata = {
        "sha": sha,
        "tree": {"sha": tree},
        "verification": {"payload": payload, "signature": signature},
    }
    return _Source(archive, _Commit(sha, tree, raw), metadata)


def test_signed_metadata_reproduces_the_original_commit(source: _Source) -> None:
    assert _verified_commit(source.metadata, source.commit.sha) == source.commit


def test_changed_signed_payload_is_refused(source: _Source) -> None:
    verification = source.metadata["verification"]
    assert isinstance(verification, dict)
    metadata = {
        **source.metadata,
        "verification": {
            **verification,
            "payload": str(verification["payload"]) + "tampered",
        },
    }
    with pytest.raises(ValueError, match="cannot reproduce"):
        _verified_commit(metadata, source.commit.sha)


def test_archive_restoration_handles_cold_and_dirty_cached_trees(
    tmp_path: Path, source: _Source
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    assert _restore(workspace, source.archive, source.commit) is None
    (workspace / "tracked.txt").write_text("dirty\n")
    (workspace / "stale.txt").write_text("stale\n")
    assert _restore(workspace, source.archive, source.commit) == source.commit.sha
    assert _git(workspace, "rev-parse", "HEAD").decode().strip() == source.commit.sha
    assert _git(workspace, "status", "--porcelain") == b""
    assert (workspace / "tracked.txt").read_text() == "source\n"
    assert (workspace / "ignored.data").read_bytes() == bytes(range(256))
    assert (workspace / "link").is_symlink()
    assert (workspace / "run.sh").stat().st_mode & 0o111 == 0o111
    assert not (workspace / "stale.txt").exists()


def test_archive_restoration_removes_read_only_stale_directories(
    tmp_path: Path, source: _Source
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    locked = workspace / "locked"
    locked.mkdir()
    (locked / "stale.txt").write_text("stale\n")
    locked.chmod(0o500)
    try:
        assert _restore(workspace, source.archive, source.commit) is None
    finally:
        if locked.exists():
            locked.chmod(0o700)
    assert not locked.exists()
    assert _git(workspace, "status", "--porcelain") == b""


def test_archive_restoration_quarantines_unremovable_workspace_entries(
    tmp_path: Path, source: _Source, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools.ci import ci_source_archive as archive

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    blocked = workspace / "blocked"
    blocked.mkdir()
    (blocked / "foreign.txt").write_text("foreign\n")
    original = archive._remove_directory

    def refuse(path: Path) -> None:
        if path == blocked:
            raise PermissionError("foreign owner")
        original(path)

    monkeypatch.setattr(archive, "_remove_directory", refuse)
    assert _restore(workspace, source.archive, source.commit) is None
    assert not blocked.exists()
    stale = tmp_path / ".workspace.ci-stale"
    assert [path.name.rsplit(".", 1)[0] for path in stale.iterdir()] == ["blocked"]
    assert (
        stale / next(stale.iterdir()).name / "foreign.txt"
    ).read_text() == "foreign\n"
    assert _git(workspace, "status", "--porcelain") == b""


def test_archive_restoration_clears_stale_sparse_checkout_rules(
    tmp_path: Path, source: _Source
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    assert _restore(workspace, source.archive, source.commit) is None
    _git(workspace, "sparse-checkout", "init", "--cone")
    assert (
        _git(workspace, "config", "--worktree", "--bool", "core.sparseCheckout")
        == b"true\n"
    )
    assert _restore(workspace, source.archive, source.commit) == source.commit.sha
    assert _git(workspace, "config", "--bool", "core.sparseCheckout") == b"false\n"
    assert _git(workspace, "status", "--porcelain") == b""
    assert (workspace / "nested/source.txt").read_text() == "nested source\n"


def test_an_archive_with_a_different_tree_is_refused(
    tmp_path: Path, source: _Source
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    invalid = _Commit(source.commit.sha, "0" * 40, source.commit.raw)
    with pytest.raises(ValueError, match="does not match.*Git tree"):
        _restore(workspace, source.archive, invalid)
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=workspace,
        capture_output=True,
        timeout=20,
    )
    assert result.returncode != 0


@pytest.mark.parametrize("name", ["snapshot/.git/config", "snapshot/../escape"])
def test_archive_paths_cannot_overwrite_git_metadata_or_escape(
    tmp_path: Path, source: _Source, name: str
) -> None:
    archive = tmp_path / "invalid.tar"
    with tarfile.open(archive, "w") as output:
        member = tarfile.TarInfo(name)
        member.size = 4
        output.addfile(member, io.BytesIO(b"test"))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    marker = workspace / "retained.txt"
    marker.write_text("retained")
    with pytest.raises(ValueError):
        _restore(workspace, archive, source.commit)
    assert marker.read_text() == "retained"
    assert not (tmp_path / "escape").exists()


def test_redirects_do_not_forward_the_api_token_to_another_host() -> None:
    request = Request(
        "https://api.github.com/archive", headers={"Authorization": "Bearer fixture"}
    )
    redirected = _Redirect().redirect_request(
        request,
        io.BytesIO(),
        302,
        "Found",
        Message(),
        "https://codeload.github.com/archive",
    )
    assert redirected is not None
    assert not redirected.has_header("Authorization")


@pytest.mark.parametrize("batch_mode", ["rest", "truncated", "unclassified"])
def test_api_objects_restore_exact_source_and_reuse_cache(
    tmp_path: Path,
    source: _Source,
    monkeypatch: pytest.MonkeyPatch,
    batch_mode: str,
) -> None:
    import base64
    import re

    from tools.ci.ci_source_archive import _checkout, _materialize_api

    directory = source.archive.parent / "source"
    calls = []
    corrupt = False

    def get_json(path: str) -> object:
        calls.append(path)
        sha = path.rsplit("/", 1)[1]
        if path.startswith("/git/trees/"):
            entries = []
            for record in _git(directory, "ls-tree", "-z", sha).split(b"\0"):
                if not record:
                    continue
                header, filename = record.decode().split("\t", 1)
                mode, kind, child_sha = header.split()
                entries.append(
                    {"mode": mode, "type": kind, "sha": child_sha, "path": filename}
                )
            return {"sha": sha, "truncated": False, "tree": entries}
        raw = _git(directory, "cat-file", "blob", sha)
        if corrupt:
            raw += b"altered"
        return {
            "sha": sha,
            "encoding": "base64",
            "content": base64.b64encode(raw).decode(),
        }

    get_objects = None
    if batch_mode != "rest":
        from http.client import IncompleteRead

        from tools.ci.ci_source_archive import _GraphQLSource

        def source_query(self: _GraphQLSource, fields: str) -> dict[str, object]:
            if batch_mode == "truncated":
                raise IncompleteRead(b"partial batch")
            assert (
                " text" not in fields
            ), "Unclassified blobs must use verified REST bytes"
            result: dict[str, object] = {}
            for alias, sha in re.findall(r'o(\d+):object\(oid:"([0-9a-f]+)"\)', fields):
                kind = _git(directory, "cat-file", "-t", sha).decode().strip()
                if kind == "blob":
                    # GitHub returns null classification for large truncated blobs.
                    result[f"o{alias}"] = {
                        "oid": sha,
                        "byteSize": len(_git(directory, "cat-file", "blob", sha)),
                        "isBinary": None,
                        "isTruncated": True,
                    }
                else:
                    entries = []
                    for record in _git(directory, "ls-tree", "-z", sha).split(b"\0"):
                        if record:
                            header, name = record.decode().split("\t", 1)
                            mode, child_kind, child_sha = header.split()
                            entries.append(
                                {
                                    "mode": int(mode, 8),
                                    "name": name,
                                    "type": child_kind,
                                    "oid": child_sha,
                                }
                            )
                    result[f"o{alias}"] = {"oid": sha, "entries": entries}
            return result

        monkeypatch.setattr(_GraphQLSource, "_query", source_query)
        client = _GraphQLSource("https://api.github.com/graphql", "owner/repo", {})

        def get_objects(missing: list[tuple[str, str]]) -> list[object]:
            return client.objects(missing, get_json)

    workspace = tmp_path / "api-workspace"
    workspace.mkdir()
    assert _materialize_api(workspace, source.commit, get_json, get_objects=get_objects)
    _checkout(workspace, source.commit, None)
    assert _git(workspace, "status", "--porcelain") == b""
    assert (workspace / "ignored.data").read_bytes() == bytes(range(256))
    assert (workspace / "link").is_symlink()
    calls.clear()
    assert _materialize_api(workspace, source.commit, get_json, get_objects=get_objects)
    assert calls == []
    blob = _git(directory, "rev-parse", "HEAD:tracked.txt").decode().strip()
    (workspace / ".git/objects" / blob[:2] / blob[2:]).unlink()
    assert _materialize_api(workspace, source.commit, get_json, get_objects=get_objects)
    assert calls == [f"/git/blobs/{blob}"]
    if batch_mode == "unclassified":
        (workspace / ".git/objects" / blob[:2] / blob[2:]).unlink()
        corrupt = True
        with pytest.raises(ValueError, match="SHA"):
            _materialize_api(
                workspace, source.commit, get_json, get_objects=get_objects
            )


def test_api_truncated_tree_requires_archive(tmp_path: Path, source: _Source) -> None:
    from tools.ci.ci_source_archive import _materialize_api

    assert not _materialize_api(
        tmp_path,
        source.commit,
        lambda _: {"sha": source.commit.tree, "truncated": True},
    )


def test_plan_source_restores_verified_inputs_and_records_tree_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64
    import hashlib
    import json

    from tools.ci.ci_source_archive import _materialize_plan

    commit_sha = "c" * 40
    tree_sha = "d" * 40
    contents = {
        ".github/workflows/ci.yml": b"name: CI\n",
        "contracts/pytest-duration-hints.json": b'{"durations": {}}\n',
        "tools/ci/pr_ci_plan.py": b"print('plan')\n",
        "tests/unit/test_manifest_only.py": b"def test_placeholder(): pass\n",
    }
    shas = {
        path: hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        for path, raw in contents.items()
    }
    modes = {
        ".github/workflows/ci.yml": "100755",
        "contracts/pytest-duration-hints.json": "100644",
        "tools/ci/pr_ci_plan.py": "100644",
        "tests/unit/test_manifest_only.py": "100644",
    }
    rows = [
        {"mode": "040000", "type": "tree", "sha": "e" * 40, "path": ".github"},
        *[
            {"mode": modes[path], "type": "blob", "sha": shas[path], "path": path}
            for path in contents
        ],
    ]
    requested: list[str] = []

    def get_json(path: str) -> object:
        assert path == f"/git/trees/{tree_sha}?recursive=1"
        return {"sha": tree_sha, "truncated": False, "tree": rows}

    def get_objects(missing: list[tuple[str, str]]) -> list[object]:
        assert all(kind == "blob" for _, kind in missing)
        requested.extend(sha for sha, _ in missing)
        by_sha = {shas[path]: raw for path, raw in contents.items()}
        return [
            {
                "sha": sha,
                "encoding": "base64",
                "content": base64.b64encode(by_sha[sha]).decode(),
            }
            for sha, _ in missing
        ]

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "stale.txt").write_text("stale")
    temporary = tmp_path / "temp"
    temporary.mkdir()
    environment = tmp_path / "github-env"
    monkeypatch.setenv("RUNNER_TEMP", str(temporary))
    monkeypatch.setenv("GITHUB_ENV", str(environment))
    _materialize_plan(
        workspace,
        _Commit(commit_sha, tree_sha, b""),
        get_json,
        get_objects=get_objects,
    )

    assert not (workspace / "stale.txt").exists()
    for path, expected in contents.items():
        destination = workspace / path
        if path in {
            ".github/workflows/ci.yml",
            "contracts/pytest-duration-hints.json",
            "tools/ci/pr_ci_plan.py",
        }:
            assert destination.read_bytes() == expected
        else:
            assert not destination.exists()
    assert (workspace / ".github/workflows/ci.yml").stat().st_mode & 0o111
    assert set(requested) == {
        shas[".github/workflows/ci.yml"],
        shas["contracts/pytest-duration-hints.json"],
        shas["tools/ci/pr_ci_plan.py"],
    }
    manifest = temporary / "ci-plan-tree.json"
    assert json.loads(manifest.read_text()) == {
        "commit": commit_sha,
        "tree": tree_sha,
        "paths": sorted(contents),
    }
    assert environment.read_text() == f"FQ_CI_PLAN_TREE_MANIFEST={manifest}\n"


def test_plan_source_refuses_truncated_tree_and_corrupt_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64

    from tools.ci.ci_source_archive import _materialize_plan

    commit = _Commit("c" * 40, "d" * 40, b"")
    with pytest.raises(ValueError, match="incomplete recursive source tree"):
        _materialize_plan(
            tmp_path,
            commit,
            lambda _: {"sha": commit.tree, "truncated": True, "tree": []},
        )

    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.delenv("GITHUB_ENV", raising=False)
    path = ".github/workflows/ci.yml"
    sha = "a" * 40
    rows = [
        {"mode": "100644", "type": "blob", "sha": sha, "path": path},
        *[
            {
                "mode": "100644",
                "type": "blob",
                "sha": "b" * 40,
                "path": required,
            }
            for required in (
                "contracts/pytest-duration-hints.json",
                "tools/ci/pr_ci_plan.py",
            )
        ],
    ]

    def get_objects(missing: list[tuple[str, str]]) -> list[object]:
        return [
            {
                "sha": requested_sha,
                "encoding": "base64",
                "content": base64.b64encode(b"tampered").decode(),
            }
            for requested_sha, _ in missing
        ]

    with pytest.raises(ValueError, match="does not match its SHA"):
        _materialize_plan(
            tmp_path,
            commit,
            lambda _: {"sha": commit.tree, "truncated": False, "tree": rows},
            get_objects=get_objects,
        )


@pytest.mark.parametrize(
    "removal",
    [
        "success",
        "auto-removal",
        "persistent",
        "timeout-auto-removal",
        "timeout-then-success",
        "timeout-persistent",
    ],
)
@pytest.mark.parametrize("imported_image", [False, True])
def test_cleanup_only_removes_previous_container_for_this_runner_and_workspace(
    tmp_path, monkeypatch, removal, imported_image
):
    import json

    from tools.ci import ci_source_archive as archive

    monkeypatch.setenv("RUNNER_ENVIRONMENT", "self-hosted")
    monkeypatch.setenv("RUNNER_NAME", "cpu01")
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(archive.shutil, "which", lambda _: "/usr/bin/docker")
    image = "sha256:" + "f" * 64
    if not imported_image:
        image = "ghcr.io/flagos-ai/flagquantum-ci@" + image
    ids = [letter * 64 for letter in "abcd"]

    def container(identifier, runner, workspace):
        return {
            "Id": identifier,
            "Config": {
                "Env": [
                    f"RUNNER_NAME={runner}",
                    "FQ_CI_PRIVATE=/tmp/fq-offline.fixture",
                ]
            },
            "Mounts": [{"Type": "bind", "Source": str(workspace)}],
        }

    metadata = [
        container(ids[0], "cpu01", tmp_path),
        container(ids[1], "cpu02", tmp_path),
        container(ids[2], "cpu01", tmp_path / "other"),
    ]
    calls = []

    def command(arguments, **kwargs):
        calls.append(arguments)
        assert kwargs["timeout"] == 20
        if arguments[1] == "inspect":
            return subprocess.CompletedProcess(arguments, 0, json.dumps(metadata), "")
        if arguments[1] == "rm":
            assert arguments[2:] == ["--force", ids[0]]
            removal_count = sum(command[1] == "rm" for command in calls)
            if removal.startswith("timeout") and (
                removal != "timeout-then-success" or removal_count == 1
            ):
                raise subprocess.TimeoutExpired(arguments, kwargs["timeout"])
            return subprocess.CompletedProcess(
                arguments,
                int(removal not in {"success", "timeout-then-success"}),
                "",
                "removal already in progress",
            )
        if "{{.ID}} {{.Image}}" in arguments:
            return subprocess.CompletedProcess(
                arguments,
                0,
                "\n".join(f"{i} {image}" for i in ids[:3]) + f"\n{ids[3]} redis:latest",
                "",
            )
        return subprocess.CompletedProcess(
            arguments,
            0,
            (
                ids[0]
                if removal
                in {"persistent", "timeout-persistent", "timeout-then-success"}
                else ""
            ),
            "",
        )

    monkeypatch.setattr(archive.subprocess, "run", command)
    monkeypatch.setattr(archive.time, "sleep", lambda _: None)
    if removal in {"persistent", "timeout-persistent"}:
        with pytest.raises(
            RuntimeError, match="Could not remove previous CI containers"
        ) as failure:
            archive.cleanup_runner_containers()
        if removal == "timeout-persistent":
            assert "timed out" in str(failure.value)
    else:
        archive.cleanup_runner_containers()
    assert not any(ids[3] in command for command in calls)
    assert sum(command[1] == "rm" for command in calls) == (
        2
        if removal in {"persistent", "timeout-persistent", "timeout-then-success"}
        else 1
    )


@pytest.mark.parametrize("failure", ["nonzero", "timeout"])
@pytest.mark.parametrize("recovers", [False, True])
def test_cleanup_inventory_retries_once_and_refuses_unknown_containers(
    tmp_path, monkeypatch, capsys, failure, recovers
):
    from tools.ci import ci_source_archive as archive

    monkeypatch.setenv("RUNNER_ENVIRONMENT", "self-hosted")
    monkeypatch.setenv("RUNNER_NAME", "cpu01")
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(archive.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(archive.time, "sleep", lambda _: None)
    calls = []

    def command(arguments, **kwargs):
        calls.append(arguments)
        assert arguments[1:] == [
            "ps",
            "--all",
            "--no-trunc",
            "--format",
            "{{.ID}} {{.Image}}",
        ]
        assert kwargs["timeout"] == 20
        assert kwargs["check"] is False
        if recovers and len(calls) == 2:
            return subprocess.CompletedProcess(arguments, 0, "", "")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(arguments, 20)
        return subprocess.CompletedProcess(
            arguments, 1, "", "Cannot connect to the Docker daemon"
        )

    monkeypatch.setattr(archive.subprocess, "run", command)
    if recovers:
        archive.cleanup_runner_containers()
    else:
        with pytest.raises(
            RuntimeError, match="Cannot inventory previous CI containers"
        ) as error:
            archive.cleanup_runner_containers()
        assert ("timed out" if failure == "timeout" else "Cannot connect") in str(
            error.value
        )
    assert len(calls) == 2
    assert "retrying inventory once" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("no_new_privileges", "capabilities", "socket_access", "endpoint", "skip"),
    [
        (1, "0000000000000000", False, None, True),
        (0, "0000000000000000", False, None, False),
        (1, "0000000000000001", False, None, False),
        (1, "0000000000000000", True, None, False),
        (1, "0000000000000000", False, "DOCKER_HOST", False),
        (1, "0000000000000000", False, "DOCKER_CONTEXT", False),
        (1, "0000000000000000", False, "DOCKER_CONFIG", False),
        (1, "0000000000000000", False, "saved-context", False),
    ],
)
def test_cleanup_recognizes_runner_without_docker_authority(
    tmp_path,
    monkeypatch,
    capsys,
    no_new_privileges,
    capabilities,
    socket_access,
    endpoint,
    skip,
):
    from tools.ci import ci_source_archive as archive

    monkeypatch.setenv("RUNNER_ENVIRONMENT", "self-hosted")
    monkeypatch.setenv("RUNNER_NAME", "cpu03")
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path))
    for name in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    if endpoint == "saved-context":
        (tmp_path / ".docker").mkdir()
        (tmp_path / ".docker" / "config.json").write_text(
            '{"currentContext": "remote"}'
        )
    elif endpoint:
        monkeypatch.setenv(endpoint, "test-endpoint")
    monkeypatch.setattr(archive.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(archive.os, "access", lambda *args: socket_access)
    original_is_file = Path.is_file
    original_read_text = Path.read_text
    status = Path("/proc/self/status")
    monkeypatch.setattr(
        Path, "is_file", lambda path: path == status or original_is_file(path)
    )
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *args, **kwargs: (
            f"NoNewPrivs:\t{no_new_privileges}\nCapEff:\t{capabilities}\n"
            if path == status
            else original_read_text(path, *args, **kwargs)
        ),
    )
    calls = []

    def command(arguments, **kwargs):
        calls.append(arguments)
        return subprocess.CompletedProcess(arguments, 0, "", "")

    monkeypatch.setattr(archive.subprocess, "run", command)
    archive.cleanup_runner_containers()
    assert bool(calls) is not skip
    assert ("cleanup is inapplicable" in capsys.readouterr().out) is skip


def test_cleanup_does_not_access_docker_on_hosted_or_non_docker_runners(monkeypatch):
    from tools.ci import ci_source_archive as archive

    monkeypatch.setenv("RUNNER_ENVIRONMENT", "github-hosted")
    monkeypatch.setattr(
        archive.subprocess, "run", lambda *a, **k: pytest.fail("Docker accessed")
    )
    archive.cleanup_runner_containers()
    monkeypatch.setenv("RUNNER_ENVIRONMENT", "self-hosted")
    monkeypatch.setattr(archive.shutil, "which", lambda _: None)
    archive.cleanup_runner_containers()


@pytest.mark.parametrize("tamper", [False, True])
def test_large_source_addition_uses_bounded_parallel_verified_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: bool
) -> None:
    import base64
    from threading import Barrier, Lock

    from tools.ci.ci_source_archive import _checkout, _materialize_api

    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    directory = tmp_path / "source"
    directory.mkdir()
    _git(directory, "init", "--quiet")
    for index in range(96):
        (directory / f"example-{index:03d}.txt").write_text(
            f"original source {index}\n"
        )
    _git(directory, "add", ".")
    tree = _git(directory, "write-tree").decode().strip()
    raw = f"tree {tree}\nauthor Test <test@example.org> 1 +0000\ncommitter Test <test@example.org> 1 +0000\n\nsource\n".encode()
    sha = (
        _git(directory, "hash-object", "-t", "commit", "-w", "--stdin", data=raw)
        .decode()
        .strip()
    )
    objects: dict[str, object] = {}
    entries = []
    for record in _git(directory, "ls-tree", "-z", tree).split(b"\0"):
        if not record:
            continue
        header, filename = record.decode().split("\t", 1)
        mode, kind, child_sha = header.split()
        entries.append({"mode": mode, "type": kind, "sha": child_sha, "path": filename})
        content = (
            b"altered" if tamper else _git(directory, "cat-file", "blob", child_sha)
        )
        objects[f"/git/blobs/{child_sha}"] = {
            "sha": child_sha,
            "encoding": "base64",
            "content": base64.b64encode(content).decode(),
        }
    objects[f"/git/trees/{tree}"] = {"sha": tree, "tree": entries}
    barrier = Barrier(8, timeout=10)
    lock = Lock()
    calls: list[str] = []

    def get_json(path: str) -> object:
        with lock:
            calls.append(path)
        if path.startswith("/git/blobs/"):
            barrier.wait()
        return objects[path]

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    commit = _Commit(sha, tree, raw)
    if tamper:
        with pytest.raises(ValueError, match="does not match its SHA"):
            _materialize_api(workspace, commit, get_json)
        with pytest.raises(subprocess.CalledProcessError):
            _git(workspace, "rev-parse", "--verify", "HEAD")
        return
    assert _materialize_api(workspace, commit, get_json)
    assert len(calls) == 97
    _checkout(workspace, commit, None)
    assert _git(workspace, "write-tree").decode().strip() == tree
    assert _git(workspace, "status", "--porcelain") == b""
    calls.clear()
    assert _materialize_api(workspace, commit, get_json)
    assert calls == []


@pytest.mark.parametrize("lazy_guard", [True, False])
def test_partial_clone_cache_repair_never_uses_implicit_git_fetch(
    tmp_path: Path, source: _Source, monkeypatch: pytest.MonkeyPatch, lazy_guard: bool
) -> None:
    import base64
    import shlex

    from tools.ci.ci_source_archive import _checkout, _materialize_api

    directory = source.archive.parent / "source"
    _git(directory, "config", "uploadpack.allowFilter", "true")
    workspace = tmp_path / "partial-workspace"
    _git(
        tmp_path,
        "clone",
        "--quiet",
        "--filter=blob:none",
        "--no-checkout",
        directory.as_uri(),
        str(workspace),
    )
    assert (
        _git(workspace, "config", "--get", "remote.origin.promisor").strip() == b"true"
    )
    marker = tmp_path / "implicit-fetch"
    helper = tmp_path / "reject-upload-pack.sh"
    helper.write_text(
        f"#!/bin/sh\nprintf blocked > {shlex.quote(str(marker))}\nexit 99\n"
    )
    helper.chmod(0o755)
    _git(workspace, "config", "remote.origin.uploadpack", shlex.quote(str(helper)))
    missing = _git(
        workspace, "rev-list", "--objects", "--missing=print", "--no-walk", "HEAD"
    )
    assert any(line.startswith(b"?") for line in missing.splitlines())
    assert not marker.exists()
    if not lazy_guard:
        from tools.ci import ci_source_archive as archive

        monkeypatch.delenv("GIT_NO_LAZY_FETCH", raising=False)

        def local_git(
            directory: Path, *arguments: str, data: bytes | None = None
        ) -> str:
            return _git(directory, *arguments, data=data).decode().strip()

        monkeypatch.setattr(archive, "_git", local_git)
    calls = []

    def get_json(path: str) -> object:
        calls.append(path)
        assert path.startswith("/git/blobs/")
        sha = path.rsplit("/", 1)[1]
        raw = _git(directory, "cat-file", "blob", sha)
        return {
            "sha": sha,
            "encoding": "base64",
            "content": base64.b64encode(raw).decode(),
        }

    assert _materialize_api(workspace, source.commit, get_json)
    assert calls
    assert not marker.exists(), "cache verification attempted an implicit Git fetch"
    _checkout(workspace, source.commit, None)
    assert _git(workspace, "status", "--porcelain") == b""
    assert not marker.exists()


@pytest.mark.parametrize(
    "metadata",
    [
        {"byteSize": 1, "isTruncated": True},
        {"byteSize": 1, "isBinary": None, "isTruncated": False},
        {"byteSize": 1, "isBinary": "false", "isTruncated": True},
        {"byteSize": 1, "isBinary": 0, "isTruncated": True},
        {"byteSize": 1, "isBinary": False, "isTruncated": None},
        {"byteSize": True, "isBinary": None, "isTruncated": True},
    ],
)
def test_nullable_classification_does_not_admit_malformed_blob_metadata(
    monkeypatch: pytest.MonkeyPatch, metadata: dict[str, object]
) -> None:
    from tools.ci.ci_source_archive import _GraphQLSource

    sha = "a" * 40

    def source_query(self: _GraphQLSource, fields: str) -> dict[str, object]:
        return {"o0": {"oid": sha, **metadata}}

    def forbidden_rest(path: str) -> object:
        raise AssertionError("Malformed metadata must be refused before REST")

    monkeypatch.setattr(_GraphQLSource, "_query", source_query)
    client = _GraphQLSource("https://api.github.com/graphql", "owner/repo", {})
    with pytest.raises(ValueError, match="incomplete source blob metadata"):
        client.objects([(sha, "blob")], forbidden_rest)


def test_source_archive_restores_complete_local_upload_action(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "source"
    source.mkdir()
    _git(source, "init", "--quiet")
    _git(source, "config", "user.name", "FlagQuantum")
    _git(source, "config", "user.email", "liuwei.chem.phys@gmail.com")
    vendor = ".github/actions/upload-artifact/vendor"
    paths = [
        f"{vendor}/{name}" for name in ("action.yml", "LICENSE", "dist/upload/index.js")
    ]
    paths.append(".github/actions/upload-artifact/action.yml")
    for name in paths:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / name).read_bytes())
    _git(source, "add", "--force", "--all")
    _git(source, "commit", "--quiet", "-m", "source upload closure")
    commit = _Commit(
        _git(source, "rev-parse", "HEAD").decode().strip(),
        _git(source, "rev-parse", "HEAD^{tree}").decode().strip(),
        _git(source, "cat-file", "commit", "HEAD"),
    )
    archive = tmp_path / "source.tar"
    _git(
        source,
        "archive",
        "--format=tar",
        "--prefix=source/",
        "-o",
        str(archive),
        "HEAD",
    )
    destination = tmp_path / "restored"
    destination.mkdir()
    _restore(destination, archive, commit)
    for name in paths:
        assert (destination / name).read_bytes() == (root / name).read_bytes()
    assert _git(destination, "status", "--porcelain") == b""


@pytest.mark.parametrize(
    "state", ["abandoned", "active", "recent", "changed", "uninspectable"]
)
def test_runner_index_lock_requires_abandoned_private_file(
    tmp_path, monkeypatch, state
):
    import os
    import time

    from tools.ci import ci_source_archive as archive

    metadata = tmp_path / ".git"
    metadata.mkdir()
    lock = metadata / "index.lock"
    lock.write_text("index")
    past = time.time() - 120
    if state != "recent":
        os.utime(lock, (past, past))
    monkeypatch.setenv("RUNNER_ENVIRONMENT", "self-hosted")
    monkeypatch.setenv("RUNNER_NAME", "cpu07")
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(archive.shutil, "which", lambda _: "/usr/bin/fuser")

    def inspect(arguments, **kwargs):
        assert arguments == ["fuser", str(lock)]
        if state == "changed":
            lock.write_text("changed")
        return subprocess.CompletedProcess(
            arguments,
            0 if state == "active" else 2 if state == "uninspectable" else 1,
            "123" if state == "active" else "",
            "",
        )

    monkeypatch.setattr(archive.subprocess, "run", inspect)
    if state == "abandoned":
        archive.cleanup_runner_index_lock()
        assert not lock.exists()
    else:
        with pytest.raises(RuntimeError):
            archive.cleanup_runner_index_lock()
        assert lock.exists()
