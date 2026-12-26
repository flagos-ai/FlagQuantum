"""Restore exact CI source using GitHub's API and source archive endpoints."""

from __future__ import annotations

import argparse
import base64
import copy
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from http.client import HTTPMessage, IncompleteRead, RemoteDisconnected
from pathlib import Path, PurePosixPath
from typing import IO
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


@dataclass(frozen=True)
class _Commit:
    sha: str
    tree: str
    raw: bytes


def _unsigned_commit(metadata: dict[str, object], sha: str, tree: str) -> _Commit:
    """Recover omitted timezone spellings only when the exact Git SHA matches.

    GitHub dates preserve Unix seconds but normalize away the original offsets;
    messages may omit the final newline. Bound the supported encodings and keep
    Git transport as the fallback for uncommon headers or unrecoverable bytes.
    """
    parents = metadata.get("parents")
    message = metadata.get("message")
    if (
        not isinstance(parents, list)
        or len(parents) > 16
        or not isinstance(message, str)
        or len(message) > 16384
    ):
        raise ValueError(
            "Git transport is required for unsupported unsigned commit metadata"
        )
    headers = [f"tree {tree}"]
    for parent in parents:
        identifier = parent.get("sha") if isinstance(parent, dict) else None
        if not isinstance(identifier, str) or not re.fullmatch(
            r"[0-9a-f]{40}", identifier
        ):
            raise ValueError("Unsigned source commit has an invalid parent")
        headers.append(f"parent {identifier}")
    actors: list[str] = []
    for role in ("author", "committer"):
        actor = metadata.get(role)
        if not isinstance(actor, dict) or any(
            not isinstance(actor.get(key), str) for key in ("name", "email", "date")
        ):
            raise ValueError("Unsigned source commit has incomplete actor metadata")
        name, email, date = actor["name"], actor["email"], actor["date"]
        if (
            any(character in name + email for character in "\r\n\0")
            or len(name) + len(email) > 2048
        ):
            raise ValueError("Unsigned source commit has invalid actor metadata")
        instant = datetime.fromisoformat(date.replace("Z", "+00:00"))
        if instant.tzinfo is None or instant.microsecond:
            raise ValueError(
                "Unsigned source commit needs exact second-resolution dates"
            )
        seconds = int(instant.astimezone(timezone.utc).timestamp())
        actors.append(f"{role} {name} <{email}> {seconds}")
    # Modern civil offsets use quarter hours. Unsupported historical spellings
    # fail closed rather than silently substituting a different source commit.
    offsets = ["+0000", "-0000"] + [
        f"{'+' if minutes >= 0 else '-'}{abs(minutes) // 60:02d}{abs(minutes) % 60:02d}"
        for minutes in range(-12 * 60, 14 * 60 + 1, 15)
        if minutes
    ]
    prefix = "\n".join(headers)
    for author_offset in offsets:
        for committer_offset in offsets:
            header = f"{prefix}\n{actors[0]} {author_offset}\n{actors[1]} {committer_offset}\n\n"
            for ending in ("", "\n"):
                raw = (header + message + ending).encode()
                digest = hashlib.sha1(b"commit " + str(len(raw)).encode() + b"\0" + raw)
                if digest.hexdigest() == sha:
                    return _Commit(sha, tree, raw)
    raise ValueError(
        "Git transport is required: unsigned metadata cannot reproduce the requested commit SHA"
    )


def _verified_commit(metadata: object, expected_sha: str) -> _Commit:
    if not isinstance(metadata, dict) or metadata.get("sha") != expected_sha:
        raise ValueError("GitHub returned a different source commit")
    tree = metadata.get("tree")
    verification = metadata.get("verification")
    if not isinstance(tree, dict) or not isinstance(verification, dict):
        raise ValueError("GitHub commit metadata is incomplete")
    tree_sha = tree.get("sha")
    payload = verification.get("payload")
    signature = verification.get("signature")
    if not isinstance(tree_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", tree_sha):
        raise ValueError("GitHub returned an invalid source tree")
    if not isinstance(payload, str) or not isinstance(signature, str):
        if (
            payload is None
            and signature is None
            and verification.get("reason") == "unsigned"
        ):
            return _unsigned_commit(metadata, expected_sha, tree_sha)
        raise ValueError("Git transport is required for this unsigned commit")
    if not payload.startswith(f"tree {tree_sha}\n"):
        raise ValueError("The signed commit describes a different source tree")
    headers, separator, message = payload.partition("\n\n")
    if not separator:
        raise ValueError("GitHub returned an invalid signed commit payload")
    # GitHub and Git differ in whether the signature retains its final newline.
    for signing_text in (signature, signature.rstrip("\n")):
        signature_header = signing_text.replace("\n", "\n ")
        raw = f"{headers}\ngpgsig {signature_header}\n\n{message}".encode()
        digest = hashlib.sha1(b"commit " + str(len(raw)).encode() + b"\0" + raw)
        if digest.hexdigest() == expected_sha:
            return _Commit(expected_sha, tree_sha, raw)
    raise ValueError("GitHub metadata cannot reproduce the requested commit SHA")


def _git(workspace: Path, *arguments: str, data: bytes | None = None) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=workspace,
        input=data,
        capture_output=True,
        check=False,
        timeout=300,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    )
    if result.returncode:
        raise _GitCommandError(
            result.returncode,
            result.args,
            output=result.stdout,
            stderr=result.stderr,
        )
    return result.stdout.decode().strip()


class _GitCommandError(subprocess.CalledProcessError):
    """Include Git's diagnostic instead of only its numeric exit status."""

    def __str__(self) -> str:
        command = " ".join(str(argument) for argument in self.cmd)
        detail = self.stderr.decode(errors="replace").strip() if self.stderr else ""
        suffix = f"\n{detail}" if detail else ""
        return f"Command {command!r} exited {self.returncode}{suffix}"


def _remove_directory(path: Path) -> None:
    """Delete a tree after granting the owner access to read-only directories."""
    pending = [path]
    while pending:
        directory = pending.pop()
        mode = directory.lstat().st_mode
        if not stat.S_ISDIR(mode):
            raise NotADirectoryError(directory)
        if mode & 0o700 != 0o700:
            directory.chmod(mode | 0o700)
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
    shutil.rmtree(path)


def _clear_worktree(workspace: Path) -> None:
    """Remove every working-tree entry while preserving the Git metadata."""
    try:
        workspace.chmod(workspace.stat().st_mode | stat.S_IRWXU)
    except OSError:
        pass
    quarantine: Path | None = None
    for entry in sorted(workspace.iterdir(), key=lambda path: path.name):
        if entry.name == ".git":
            continue
        try:
            if entry.is_symlink() or not entry.is_dir():
                entry.unlink()
            else:
                _remove_directory(entry)
        except OSError as error:
            # A foreign-owned or otherwise unremovable entry must not block the
            # verified archive from replacing the rest of the workspace.
            if quarantine is None:
                quarantine = workspace.parent / f".{workspace.name}.ci-stale"
                quarantine.mkdir(mode=0o700, exist_ok=True)
            target = quarantine / f"{entry.name}.{time.time_ns()}"
            entry.rename(target)
            print(
                f"Quarantined unremovable workspace entry {entry.name}: {error}",
                flush=True,
            )


def _disable_sparse_checkout(workspace: Path) -> None:
    """Drop sparse-checkout rules that would hide extracted files from Git."""
    # actions/checkout records sparse rules in config.worktree, which overrides
    # core.sparseCheckout in .git/config and makes `git add` reject paths
    # outside the stale sparse definition.
    _git(workspace, "sparse-checkout", "disable")
    sparse = Path(_git(workspace, "rev-parse", "--git-path", "info/sparse-checkout"))
    if not sparse.is_absolute():
        sparse = workspace / sparse
    sparse.unlink(missing_ok=True)


def _tree_complete(workspace: Path, reference: str) -> bool:
    """Inspect local objects without asking a promisor remote to fill gaps."""
    records = _git(
        workspace, "rev-list", "--objects", "--missing=print", "--no-walk", reference
    )
    return not any(line.startswith("?") for line in records.splitlines())


def _archive_members(archive: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = archive.getmembers()
    if not members:
        raise ValueError("GitHub returned an empty source archive")
    root = PurePosixPath(members[0].name).parts[0]
    result = []
    for member in members:
        path = PurePosixPath(member.name)
        if path.is_absolute() or path.parts[0] != root or ".." in path.parts:
            raise ValueError("Source archive contains an invalid path")
        if len(path.parts) == 1:
            continue
        relative = PurePosixPath(*path.parts[1:])
        if any(part.lower() == ".git" for part in relative.parts) or member.islnk():
            raise ValueError("Source archive contains Git metadata or hard links")
        extracted = copy.copy(member)
        extracted.name = str(relative)
        result.append(extracted)
    return result


def _restore(workspace: Path, archive_path: Path, commit: _Commit) -> str | None:
    with tarfile.open(archive_path) as archive:
        members = _archive_members(archive)
        _git(workspace, "init", "--quiet")
        try:
            baseline: str | None = _git(workspace, "rev-parse", "--verify", "HEAD")
            if not _tree_complete(workspace, "HEAD"):
                baseline = None
        except subprocess.CalledProcessError:
            baseline = None
        for key, value in (
            ("core.autocrlf", "false"),
            ("core.filemode", "true"),
            ("core.sparseCheckout", "false"),
            ("core.sparseCheckoutCone", "false"),
            ("gc.auto", "0"),
        ):
            _git(workspace, "config", "--local", key, value)
        _disable_sparse_checkout(workspace)
        _git(workspace, "read-tree", "--empty")
        _clear_worktree(workspace)
        archive.extractall(workspace, members=members, filter="data")
    _git(workspace, "add", "--force", "--all", ".")
    if _git(workspace, "write-tree") != commit.tree:
        raise ValueError("The source archive does not match the commit's Git tree")
    return _checkout(workspace, commit, baseline)


def _checkout(workspace: Path, commit: _Commit, baseline: str | None) -> str | None:
    if (
        _git(workspace, "hash-object", "-t", "commit", "-w", "--stdin", data=commit.raw)
        != commit.sha
    ):
        raise ValueError("The restored commit does not match the requested SHA")
    shallow = Path(_git(workspace, "rev-parse", "--git-path", "shallow"))
    if not shallow.is_absolute():
        shallow = workspace / shallow
    previous = shallow.read_text().splitlines() if shallow.exists() else []
    staged = shallow.with_name("shallow.ci-source-tmp")
    staged.write_text("\n".join(sorted(set(previous) | {commit.sha})) + "\n")
    staged.replace(shallow)
    _git(workspace, "checkout", "--force", "--detach", commit.sha)
    _git(workspace, "clean", "-ffdx")
    if _git(workspace, "rev-parse", "HEAD") != commit.sha:
        raise ValueError("The restored working tree has a different source commit")
    return baseline


def _materialize_api(
    workspace: Path,
    commit: _Commit,
    get_json: Callable[[str], object],
    *,
    get_objects: Callable[[list[tuple[str, str]]], list[object]] | None = None,
) -> bool:
    _git(workspace, "init", "--quiet")
    # Enumerating local objects never requests promised blobs. Individual
    # cat-file probes can perform an implicit network fetch in partial clones.
    cached = set(
        _git(
            workspace,
            "cat-file",
            "--batch-all-objects",
            "--batch-check=%(objectname)",
            "--unordered",
        ).splitlines()
    )
    pending = [(commit.tree, "tree")]
    visited: set[str] = set()
    requests = 0
    # Fetch independent missing objects concurrently, but write the object store
    # serially. Large source additions must not force a slow full archive fetch.
    with ThreadPoolExecutor(max_workers=8) as executor:
        while pending:
            missing: list[tuple[str, str]] = []
            while pending and len(missing) < 8:
                sha, kind = pending.pop()
                if sha in visited:
                    continue
                visited.add(sha)
                if sha in cached:
                    if kind == "tree" and not _tree_complete(workspace, sha):
                        records = _git(workspace, "ls-tree", "-z", sha).split("\0")
                        for record in records:
                            if not record:
                                continue
                            header = record.split("\t", 1)[0]
                            _, child_kind, child_sha = header.split()
                            if child_kind in ("tree", "blob"):
                                pending.append((child_sha, child_kind))
                    continue
                missing.append((sha, kind))
            if not missing:
                continue
            requests += len(missing)
            if requests > 2048:
                print(
                    "Cache needs more than 2048 objects; using the archive", flush=True
                )
                return False
            paths = [f"/git/{kind}s/{sha}" for sha, kind in missing]
            if missing:
                print(
                    f"Fetching {len(missing)} missing objects through the API ({requests} total)",
                    flush=True,
                )
            payloads = (
                get_objects(missing)
                if get_objects is not None
                else executor.map(get_json, paths)
            )
            for (sha, kind), data in zip(missing, payloads, strict=True):
                if not isinstance(data, dict) or data.get("sha") != sha:
                    raise ValueError("GitHub returned a different Git object")
                if kind == "blob":
                    content = data.get("content")
                    if data.get("encoding") != "base64" or not isinstance(content, str):
                        raise ValueError("GitHub returned an invalid blob encoding")
                    raw = base64.b64decode("".join(content.split()), validate=True)
                    actual = _git(workspace, "hash-object", "-w", "--stdin", data=raw)
                else:
                    if data.get("truncated") is True:
                        return False
                    children = data.get("tree")
                    if not isinstance(children, list):
                        raise ValueError("GitHub returned an invalid tree")
                    records = []
                    for child in children:
                        if not isinstance(child, dict) or not all(
                            isinstance(child.get(key), str)
                            for key in ("mode", "type", "sha", "path")
                        ):
                            raise ValueError("GitHub returned an invalid tree member")
                        if child["type"] in ("tree", "blob"):
                            pending.append((child["sha"], child["type"]))
                        records.append(
                            f"{child['mode']} {child['type']} {child['sha']}\t{child['path']}\0"
                        )
                    actual = _git(
                        workspace,
                        "mktree",
                        "--missing",
                        "-z",
                        data="".join(records).encode(),
                    )
                if actual != sha:
                    raise ValueError("GitHub object data does not match its SHA")
                cached.add(sha)
    return True


_PLAN_SOURCE_FILES = frozenset(
    {
        ".github/workflows/ci.yml",
        "contracts/pytest-duration-hints.json",
        "tools/ci/pr_ci_plan.py",
    }
)


def _plan_blob_bytes(payload: object, sha: str) -> bytes:
    if not isinstance(payload, dict) or payload.get("sha") != sha:
        raise ValueError("GitHub returned a different Git blob")
    content = payload.get("content")
    if payload.get("encoding") != "base64" or not isinstance(content, str):
        raise ValueError("GitHub returned an invalid blob encoding")
    raw = base64.b64decode("".join(content.split()), validate=True)
    actual = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if actual != sha:
        raise ValueError("GitHub blob data does not match its SHA")
    return raw


def _materialize_plan(
    workspace: Path,
    commit: _Commit,
    get_json: Callable[[str], object],
    *,
    get_objects: Callable[[list[tuple[str, str]]], list[object]] | None = None,
) -> None:
    """Restore the small plan input set and record every committed blob path."""
    payload = get_json(f"/git/trees/{commit.tree}?recursive=1")
    if (
        not isinstance(payload, dict)
        or payload.get("sha") != commit.tree
        or payload.get("truncated") is not False
        or not isinstance(payload.get("tree"), list)
    ):
        raise ValueError("GitHub returned an incomplete recursive source tree")
    seen: set[str] = set()
    paths: set[str] = set()
    blobs: dict[str, tuple[str, str]] = {}
    for row in payload["tree"]:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) for key in ("mode", "type", "sha", "path")
        ):
            raise ValueError("GitHub returned an invalid recursive tree entry")
        mode, kind, sha, path = (
            row["mode"],
            row["type"],
            row["sha"],
            row["path"],
        )
        location = PurePosixPath(path)
        if (
            not re.fullmatch(r"[0-7]{6}", mode)
            or not re.fullmatch(r"[0-9a-f]{40}", sha)
            or kind not in {"blob", "tree", "commit"}
            or not path
            or location.is_absolute()
            or str(location) != path
            or any(part in {"", ".", "..", ".git"} for part in location.parts)
            or path in seen
        ):
            raise ValueError("GitHub returned an invalid recursive tree path")
        seen.add(path)
        if kind == "blob":
            paths.add(path)
        if kind == "blob" and path in _PLAN_SOURCE_FILES:
            blobs[path] = (sha, mode)
    selected = [
        (path, *blobs[path]) for path in sorted(_PLAN_SOURCE_FILES) if path in blobs
    ]
    if {path for path, _, _ in selected} != _PLAN_SOURCE_FILES:
        raise ValueError("The commit is missing a required CI plan input")
    if any(mode not in {"100644", "100755"} for _, _, mode in selected):
        raise ValueError("A CI plan input has an unsupported Git file mode")
    fetched: dict[str, bytes] = {}
    for start in range(0, len(selected), 8):
        batch = selected[start : start + 8]
        missing = [(sha, "blob") for _, sha, _ in batch]
        if get_objects is not None:
            rows = get_objects(missing)
        else:
            with ThreadPoolExecutor(max_workers=8) as executor:
                rows = list(
                    executor.map(get_json, (f"/git/blobs/{sha}" for sha, _ in missing))
                )
        for (path, sha, _), row in zip(batch, rows, strict=True):
            fetched[path] = _plan_blob_bytes(row, sha)

    _clear_worktree(workspace)
    for path, sha, mode in selected:
        destination = workspace.joinpath(*PurePosixPath(path).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(fetched[path])
        destination.chmod(0o755 if mode == "100755" else 0o644)

    manifest = Path(os.environ["RUNNER_TEMP"]) / "ci-plan-tree.json"
    manifest.write_text(
        json.dumps({"commit": commit.sha, "tree": commit.tree, "paths": sorted(paths)})
    )
    environment = os.environ.get("GITHUB_ENV")
    if environment:
        with Path(environment).open("a") as output:
            output.write(f"FQ_CI_PLAN_TREE_MANIFEST={manifest}\n")


class _Redirect(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> Request | None:
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        if (
            result is not None
            and urlsplit(req.full_url).netloc != urlsplit(newurl).netloc
        ):
            result.remove_header("Authorization")
        return result


def _get_json(
    url: str, headers: dict[str, str], payload: dict[str, object] | None = None
) -> object:
    """Retry transient API transport failures at most twice, preserving refusals."""
    for attempt in range(3):
        try:
            # Each parallel request owns its redirect handler and connection.
            opener = build_opener(_Redirect())
            data = None if payload is None else json.dumps(payload).encode()
            request_headers = dict(headers)
            if data is not None:
                request_headers["Content-Type"] = "application/json"
            request = Request(url, data=data, headers=request_headers)
            with opener.open(request, timeout=30) as response:
                data = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                return json.loads(data)
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise
        except (URLError, RemoteDisconnected, IncompleteRead, TimeoutError):
            if attempt == 2:
                raise
        print(f"Retrying transient GitHub API request ({attempt + 1}/2)", flush=True)
        time.sleep(attempt + 1)
    raise RuntimeError("GitHub API retry loop ended unexpectedly")


class _SourceArtifactRedirect(_Redirect):
    """Keep retry credentials on the API origin and require safe HTTPS."""

    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> Request | None:
        target = urlsplit(newurl)
        if target.scheme != "https" or target.username or target.password:
            raise ValueError("Source artifact redirect must use safe HTTPS")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _source_artifact_bytes(
    url: str, token: str, deadline: float, maximum: int
) -> bytes:
    """Use independent HTTP/1 connections within one total retry deadline."""
    for attempt in range(3):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Source artifact transport deadline exceeded")
        request = Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        try:
            with build_opener(_SourceArtifactRedirect()).open(
                request, timeout=min(10.0, remaining)
            ) as response:
                chunks: list[bytes] = []
                size = 0
                while True:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            "Source artifact transport deadline exceeded"
                        )
                    chunk = response.read1(min(65536, maximum + 1 - size))
                    if not chunk:
                        return b"".join(chunks)
                    size += len(chunk)
                    if size > maximum:
                        raise ValueError(
                            "Source artifact response exceeds its byte limit"
                        )
                    chunks.append(chunk)
        except HTTPError as error:
            error.close()
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise
        except (URLError, RemoteDisconnected, IncompleteRead, TimeoutError):
            if attempt == 2:
                raise
        print(
            f"Retrying transient source artifact transport ({attempt + 1}/2)",
            flush=True,
        )
        time.sleep(min(attempt + 1, max(0.0, deadline - time.monotonic())))
    raise RuntimeError("Source artifact retry loop ended unexpectedly")


def _source_artifact_range(
    url: str,
    token: str,
    deadline: float,
    start: int,
    end: int,
    total: int,
) -> tuple[bytes, str]:
    """Resume a broken range at its first missing byte within one deadline."""
    chunks: list[bytes] = []
    received = 0
    location = url
    for attempt in range(6):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Source artifact transport deadline exceeded")
        cursor = start + received
        if cursor > end:
            return b"".join(chunks), location
        headers = {"Range": f"bytes={cursor}-{end}"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = Request(location, headers=headers)
        body_started = False
        try:
            with build_opener(_SourceArtifactRedirect()).open(
                request, timeout=min(10.0, remaining)
            ) as response:
                target = response.geturl()
                address = urlsplit(target)
                if (
                    address.scheme != "https"
                    or not address.netloc
                    or address.username
                    or address.password
                ):
                    raise ValueError("Source artifact range must use safe HTTPS")
                expected = end - cursor + 1
                if response.status == 206:
                    if response.headers.get("Content-Range") != (
                        f"bytes {cursor}-{end}/{total}"
                    ):
                        raise ValueError("Source artifact range identity differs")
                elif response.status == 200 and cursor == 0:
                    end = total - 1
                    expected = total
                else:
                    raise ValueError("Source artifact range response differs")
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != expected:
                    raise ValueError("Source artifact range size differs")
                if urlsplit(location).netloc != address.netloc:
                    token = ""
                location = target
                required = end - start + 1
                body_started = True
                while received < required:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Source artifact range deadline exceeded")
                    data = response.read1(min(65536, required - received))
                    if not data:
                        raise IncompleteRead(b"", required - received)
                    received += len(data)
                    if received > required:
                        raise ValueError("Source artifact range exceeds its byte limit")
                    chunks.append(data)
                if time.monotonic() >= deadline:
                    raise TimeoutError("Source artifact transport deadline exceeded")
                return b"".join(chunks), location
        except HTTPError as error:
            error.close()
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 5:
                raise
        except IncompleteRead as error:
            if body_started:
                if len(error.partial) > end - start + 1 - received:
                    raise ValueError(
                        "Source artifact range exceeds its byte limit"
                    ) from error
                chunks.append(error.partial)
                received += len(error.partial)
            if attempt == 5:
                raise
        except (URLError, RemoteDisconnected, TimeoutError):
            if attempt == 5:
                raise
        print(
            f"Resuming source artifact range at byte {start + received} ({attempt + 1}/5)",
            flush=True,
        )
        time.sleep(min(attempt + 1, max(0.0, deadline - time.monotonic())))
    raise RuntimeError("Source artifact range retry loop ended unexpectedly")


def _source_artifact_zip(url: str, token: str, deadline: float, size: int) -> bytes:
    """Bound parallel range reads and verify the assembled archive downstream."""
    if not 0 < size <= 128 * 1024 * 1024:
        raise ValueError("Source artifact size exceeds its byte limit")
    block = 256 * 1024
    first, location = _source_artifact_range(url, token, deadline, 0, 0, size)
    print(f"Recovered first {len(first)} source artifact bytes", flush=True)
    if len(first) == size:
        return first
    ranges = [(1, min(block, size) - 1)] + [
        (start, min(start + block, size) - 1) for start in range(block, size, block)
    ]

    def fetch(bounds: tuple[int, int]) -> bytes:
        start, end = bounds
        data, _ = _source_artifact_range(location, "", deadline, start, end, size)
        print(f"Recovered source artifact bytes {start}-{end}", flush=True)
        return data

    with ThreadPoolExecutor(max_workers=8) as executor:
        return first + b"".join(executor.map(fetch, ranges))


@contextmanager
def _artifact_cache_lock(cache: Path, digest: str, deadline: float) -> Iterator[Path]:
    """Serialize same-host transfers using a cross-account immutable lock."""
    import fcntl

    try:
        cache.mkdir(mode=0o1777)
        cache.chmod(0o1777)
    except FileExistsError as error:
        if cache.is_symlink() or not cache.is_dir():
            raise ValueError("Shared artifact cache is not a directory") from error
    key = digest.removeprefix("sha256:")
    target = cache / (key + ".zip")
    # Sticky-directory entries cannot be replaced by another runner account.
    # The lock contains no data and supports locking through a read descriptor.
    lock_path = cache / (key + ".lock")
    try:
        descriptor = os.open(lock_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        try:
            descriptor = os.open(
                lock_path,
                os.O_RDONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_NONBLOCK,
                0o444,
            )
            os.fchmod(descriptor, 0o444)
        except FileExistsError:
            descriptor = os.open(lock_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise ValueError("Artifact cache lock is not a regular file")
        waiting = False
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as error:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Shared artifact wait deadline exceeded"
                    ) from error
                if not waiting:
                    print(
                        "Waiting for this host's identical artifact transfer",
                        flush=True,
                    )
                    waiting = True
                time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))
        yield target


def _shared_source_artifact_zip(
    url: str,
    token: str,
    deadline: float,
    size: int,
    digest: str,
    *,
    cache: Path = Path("/dev/shm/flagquantum-source-artifacts"),
) -> bytes:
    """Coalesce identical Linux runner downloads and reverify every cache hit."""
    if os.environ.get("RUNNER_ENVIRONMENT") != "self-hosted" or sys.platform != "linux":
        return _source_artifact_zip(url, token, deadline, size)
    with _artifact_cache_lock(cache, digest, deadline) as target:
        if target.exists() or target.is_symlink():
            with os.fdopen(
                os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
            ) as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("Cached source artifact is not a regular file")
                raw = stream.read(size + 1)
            if (
                len(raw) != size
                or "sha256:" + hashlib.sha256(raw).hexdigest() != digest
            ):
                raise ValueError("Cached source artifact size or SHA-256 differs")
            print("Reused and SHA-256 verified this host's source artifact", flush=True)
            return raw
        raw = _source_artifact_zip(url, token, deadline, size)
        if len(raw) != size or "sha256:" + hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Source artifact size or SHA-256 differs")
        with tempfile.NamedTemporaryFile(prefix=".source-", dir=cache) as staged:
            staged.write(raw)
            staged.flush()
            os.fchmod(staged.fileno(), 0o444)
            os.link(staged.name, target)
        # Each runner removes only its own expired immutable files.
        cutoff = time.time() - 86400
        for path in cache.glob("*.zip"):
            try:
                metadata = path.lstat()
            except FileNotFoundError:
                continue
            if metadata.st_uid == os.getuid() and metadata.st_mtime < cutoff:
                path.unlink(missing_ok=True)
        return raw


def download_source_artifact(
    api: str,
    repository: str,
    run_id: int,
    attempt: int,
    head_sha: str,
    source_sha: str,
    name: str,
    output: Path,
    token: str,
) -> None:
    """Recover the exact source bundle atomically after a stalled first transfer."""
    address = urlsplit(api)
    # A failed-job rerun can keep the successful prepare-source job and its
    # original artifact key. The run, head, digest, and packed commit still
    # have to match the current consumer.
    source_artifact = re.fullmatch(
        rf"ci-source(?:-incremental)?-{run_id}-([1-9][0-9]*)", name
    )
    matching_source = (
        source_artifact is not None
        and type(attempt) is int
        and int(source_artifact.group(1)) <= attempt
    )
    maximum = 128 * 1024 * 1024
    if (
        address.scheme != "https"
        or not address.netloc
        or address.username
        or address.password
        or address.query
        or address.fragment
        or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository)
        or type(run_id) is not int
        or run_id <= 0
        or type(attempt) is not int
        or attempt <= 0
        or not re.fullmatch(r"[0-9a-f]{40}", head_sha)
        or not re.fullmatch(r"[0-9a-f]{40}", source_sha)
        or (not matching_source and name != f"coverage-plan-{source_sha}")
        or output.exists()
        or output.is_symlink()
        or not token
    ):
        raise ValueError("Invalid source artifact identity or existing retry output")
    deadline = time.monotonic() + (
        400 if os.environ.get("RUNNER_ENVIRONMENT") == "self-hosted" else 220
    )
    base = f"{api.rstrip('/')}/repos/{repository}/actions"
    print("Verifying source artifact workflow identity", flush=True)
    run = json.loads(
        _source_artifact_bytes(
            f"{base}/runs/{run_id}/attempts/{attempt}", token, deadline, 1048576
        )
    )
    if (
        not isinstance(run, dict)
        or run.get("id") != run_id
        or run.get("head_sha") != head_sha
        or run.get("run_attempt") != attempt
    ):
        raise ValueError("Source artifact workflow identity differs")
    print("Selecting exact source artifact metadata", flush=True)
    listing = json.loads(
        _source_artifact_bytes(
            f"{base}/runs/{run_id}/artifacts?per_page=2&name={quote(name, safe='')}",
            token,
            deadline,
            1048576,
        )
    )
    if (
        not isinstance(listing, dict)
        or listing.get("total_count") != 1
        or not isinstance(listing.get("artifacts"), list)
        or len(listing["artifacts"]) != 1
    ):
        raise ValueError("Source artifact selector is missing or ambiguous")
    artifact = listing["artifacts"][0]
    if not isinstance(artifact, dict):
        raise ValueError("Invalid source artifact metadata")
    workflow = artifact.get("workflow_run")
    identifier, digest, size = (
        artifact.get("id"),
        artifact.get("digest"),
        artifact.get("size_in_bytes"),
    )
    if (
        artifact.get("name") != name
        or type(identifier) is not int
        or identifier <= 0
        or artifact.get("expired") is not False
        or type(size) is not int
        or not 0 < size <= maximum
        or not isinstance(digest, str)
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
        or not isinstance(workflow, dict)
        or workflow.get("id") != run_id
        or workflow.get("head_sha") != head_sha
    ):
        raise ValueError("Source artifact identity or integrity metadata differs")
    print("Recovering verified source artifact byte ranges", flush=True)
    raw = _shared_source_artifact_zip(
        f"{base}/artifacts/{identifier}/zip", token, deadline, size, digest
    )
    if len(raw) != size or "sha256:" + hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Source artifact size or SHA-256 differs")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        coverage = name.startswith("coverage-plan-")
        if (
            not 2 <= len(entries) <= 1024
            or len(names) != len(set(names))
            or not {"source.sha", "source.pack"} <= set(names)
            or sum(entry.file_size for entry in entries) > 256 * 1024 * 1024
            or (not coverage and set(names) != {"source.sha", "source.pack"})
            or (
                coverage
                and (
                    "plan.json" not in names
                    or not any(re.fullmatch(r"shard-[0-9]+\.txt", n) for n in names)
                )
            )
        ):
            raise ValueError("Source artifact ZIP member set differs")
        for entry in entries:
            mode = entry.external_attr >> 16
            if (
                entry.is_dir()
                or stat.S_IFMT(mode) not in (0, stat.S_IFREG)
                or entry.flag_bits & 1
                or not 0 < entry.file_size <= 256 * 1024 * 1024
                or not (
                    entry.filename in {"source.sha", "source.pack"}
                    or (
                        coverage
                        and (
                            entry.filename == "plan.json"
                            or re.fullmatch(r"shard-[0-9]+\.txt", entry.filename)
                        )
                    )
                )
            ):
                raise ValueError("Source artifact ZIP path, type or size differs")
        if archive.read("source.sha") != (source_sha + "\n").encode():
            raise ValueError("Source artifact commit differs")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".source-retry-", dir=output.parent
        ) as temporary:
            staging = Path(temporary) / "verified"
            staging.mkdir()
            for entry in entries:
                data = archive.read(entry)
                if entry.filename == "source.pack" and (
                    len(data) < 32 or not data.startswith(b"PACK")
                ):
                    raise ValueError("Source artifact Git pack is incomplete")
                (staging / entry.filename).write_bytes(data)
            if time.monotonic() >= deadline:
                raise TimeoutError("Source artifact transport deadline exceeded")
            if output.exists() or output.is_symlink():
                raise ValueError("Source artifact retry output already exists")
            staging.rename(output)
    print("Restored and SHA-256 verified this run's exact source artifact", flush=True)


def _download_artifact_main(name: str, output: Path) -> None:
    try:
        download_source_artifact(
            os.environ["GITHUB_API_URL"],
            os.environ["GITHUB_REPOSITORY"],
            int(os.environ["GITHUB_RUN_ID"]),
            int(os.environ["GITHUB_RUN_ATTEMPT"]),
            os.environ["FQ_CI_HEAD_SHA"],
            os.environ["GITHUB_SHA"],
            name,
            output,
            os.environ["GH_TOKEN"],
        )
    except (
        HTTPError,
        URLError,
        RemoteDisconnected,
        IncompleteRead,
        TimeoutError,
        ValueError,
        KeyError,
        zipfile.BadZipFile,
    ) as error:
        raise SystemExit(
            f"Source artifact recovery failed: {type(error).__name__}"
        ) from None


@dataclass(frozen=True)
class _GraphQLSource:
    """Batch Git objects using the same repository contents-read permission."""

    url: str
    repository: str
    headers: dict[str, str]

    def _query(self, fields: str) -> dict[str, object]:
        owner, name = self.repository.split("/", 1)
        query = (
            "query($owner:String!,$name:String!){"
            "repository(owner:$owner,name:$name){" + fields + "}}"
        )
        response = _get_json(
            self.url,
            self.headers,
            {"query": query, "variables": {"owner": owner, "name": name}},
        )
        if not isinstance(response, dict):
            raise ValueError("GitHub returned an invalid GraphQL response")
        if response.get("errors"):
            raise RuntimeError(
                "GitHub GraphQL source request failed: "
                + json.dumps(response["errors"])[:1000]
            )
        data = response.get("data")
        repository = data.get("repository") if isinstance(data, dict) else None
        if not isinstance(repository, dict):
            raise ValueError("GitHub returned no source repository")
        return repository

    def commit(self, sha: str) -> object:
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise ValueError("Invalid source commit SHA")
        row = self._query(
            f'commit:object(oid:"{sha}"){{... on Commit{{'
            "oid message tree{oid} author{name email date} committer{name email date} "
            "parents(first:16){nodes{oid} pageInfo{hasNextPage}} "
            "signature{payload signature state}}}"
        ).get("commit")
        if not isinstance(row, dict) or row.get("oid") != sha:
            raise ValueError("GitHub returned a different source commit")
        parents, tree, signature = (
            row.get("parents"),
            row.get("tree"),
            row.get("signature"),
        )
        if not isinstance(parents, dict) or not isinstance(tree, dict):
            raise ValueError("GitHub returned incomplete source commit metadata")
        page = parents.get("pageInfo")
        nodes = parents.get("nodes")
        if (
            not isinstance(page, dict)
            or page.get("hasNextPage") is not False
            or not isinstance(nodes, list)
            or any(not isinstance(node, dict) for node in nodes)
        ):
            raise ValueError("GitHub source commit parents are incomplete")
        verification = {"payload": None, "signature": None, "reason": "unsigned"}
        if signature is not None:
            if not isinstance(signature, dict):
                raise ValueError("GitHub returned an invalid source signature")
            verification = signature
        return {
            "sha": sha,
            "tree": {"sha": tree.get("oid")},
            "author": row.get("author"),
            "committer": row.get("committer"),
            "message": row.get("message"),
            "parents": [{"sha": node.get("oid")} for node in nodes],
            "verification": verification,
        }

    def objects(
        self,
        missing: list[tuple[str, str]],
        get_json: Callable[[str], object],
    ) -> list[object]:
        if not 1 <= len(missing) <= 8 or any(
            not re.fullmatch(r"[0-9a-f]{40}", sha) or kind not in ("tree", "blob")
            for sha, kind in missing
        ):
            raise ValueError("GraphQL source batches require at most eight Git objects")
        fields = " ".join(
            f'o{index}:object(oid:"{sha}"){{oid '
            "... on Blob{byteSize isBinary isTruncated} "
            "... on Tree{entries{mode name type oid}}}"
            for index, (sha, _) in enumerate(missing)
        )
        try:
            response = self._query(fields)
            small: list[int] = []
            for index, (sha, kind) in enumerate(missing):
                row = response.get(f"o{index}")
                if not isinstance(row, dict) or row.get("oid") != sha:
                    raise ValueError("GitHub returned a different Git object")
                if kind != "blob":
                    continue
                size = row.get("byteSize")
                binary = row.get("isBinary")
                truncated = row.get("isTruncated")
                if (
                    type(size) is not int
                    or size < 0
                    or "isBinary" not in row
                    or (
                        type(binary) is not bool
                        and not (binary is None and truncated is True)
                    )
                    or type(truncated) is not bool
                ):
                    raise ValueError("GitHub returned incomplete source blob metadata")
                # Eight small blobs contribute at most 256 KiB of UTF-8 text.
                # Large evidence must not turn one batch into a multi-MB response.
                # Large blobs can have null binary classification. They must
                # use REST bytes, still checked against their Git object SHA.
                if binary is False and truncated is False and size <= 32768:
                    small.append(index)
            if small:
                contents = self._query(
                    " ".join(
                        f'o{index}:object(oid:"{missing[index][0]}"){{oid '
                        "... on Blob{byteSize isBinary isTruncated text}}"
                        for index in small
                    )
                )
                for index in small:
                    alias = f"o{index}"
                    row = contents.get(alias)
                    metadata = response[alias]
                    if (
                        not isinstance(row, dict)
                        or not isinstance(metadata, dict)
                        or any(
                            row.get(key) != metadata[key]
                            for key in ("oid", "byteSize", "isBinary", "isTruncated")
                        )
                    ):
                        raise ValueError("GitHub changed source blob metadata")
                    response[alias] = row
        except (URLError, RemoteDisconnected, IncompleteRead, TimeoutError):
            # A large batched response can be truncated repeatedly by a proxy.
            # Use bounded individual requests; _materialize_api still verifies
            # every returned object against the requested Git SHA.
            print("Batch transport failed; fetching individual Git objects", flush=True)
            with ThreadPoolExecutor(max_workers=8) as executor:
                return list(
                    executor.map(
                        get_json, (f"/git/{kind}s/{sha}" for sha, kind in missing)
                    )
                )
        individual = [
            index
            for index, (_, kind) in enumerate(missing)
            if kind == "blob" and index not in small
        ]
        paths = [f"/git/blobs/{missing[index][0]}" for index in individual]
        with ThreadPoolExecutor(max_workers=8) as executor:
            fetched = dict(zip(individual, executor.map(get_json, paths), strict=True))
        result: list[object] = []
        for index, (sha, kind) in enumerate(missing):
            row = response.get(f"o{index}")
            if not isinstance(row, dict) or row.get("oid") != sha:
                raise ValueError("GitHub returned a different Git object")
            if kind == "blob":
                if index in fetched:
                    result.append(fetched[index])
                    continue
                text = row.get("text")
                if (
                    row.get("isBinary") is not False
                    or row.get("isTruncated") is not False
                    or not isinstance(text, str)
                    or type(row.get("byteSize")) is not int
                    or len(text.encode()) != row["byteSize"]
                ):
                    raise ValueError("GitHub returned incomplete source blob text")
                result.append(
                    {
                        "sha": sha,
                        "encoding": "base64",
                        "content": base64.b64encode(text.encode()).decode(),
                    }
                )
                continue
            entries = row.get("entries")
            if not isinstance(entries, list):
                raise ValueError("GitHub returned an incomplete source tree")
            children = []
            for entry in entries:
                if not isinstance(entry, dict) or type(entry.get("mode")) is not int:
                    raise ValueError("GitHub returned an invalid tree mode")
                children.append(
                    {
                        "mode": format(entry["mode"], "o"),
                        "type": entry.get("type"),
                        "sha": entry.get("oid"),
                        "path": entry.get("name"),
                    }
                )
            result.append({"sha": sha, "tree": children})
        return result


def cleanup_runner_containers() -> None:
    """Stop leftover CI writers before this exclusive runner starts a new checkout."""
    if os.environ.get("RUNNER_ENVIRONMENT") != "self-hosted" or not shutil.which(
        "docker"
    ):
        return
    runner = os.environ.get("RUNNER_NAME")
    workspace_text = os.environ.get("GITHUB_WORKSPACE")
    if not runner or not workspace_text:
        raise RuntimeError(
            "Runner identity and workspace are required for container cleanup"
        )
    workspace = Path(workspace_text).resolve()
    if (
        not os.environ.get("DOCKER_HOST")
        and not os.environ.get("DOCKER_CONTEXT")
        and not os.environ.get("DOCKER_CONFIG")
        and not (Path.home() / ".docker" / "config.json").exists()
        and Path("/proc/self/status").is_file()
        and not os.access("/var/run/docker.sock", os.R_OK | os.W_OK)
    ):
        status = Path("/proc/self/status").read_text()
        if "NoNewPrivs:\t1" in status and "CapEff:\t0000000000000000" in status:
            print(
                "Docker cleanup is inapplicable to this unprivileged runner: "
                "the default socket is inaccessible and privilege escalation is disabled",
                flush=True,
            )
            return

    def docker(*arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["docker", *arguments],
            capture_output=True,
            text=True,
            check=check,
            timeout=20,
        )

    for attempt in range(2):
        try:
            listing = docker(
                "ps",
                "--all",
                "--no-trunc",
                "--format",
                "{{.ID}} {{.Image}}",
                check=False,
            )
        except subprocess.TimeoutExpired:
            detail = "Docker inventory timed out after 20 seconds"
        else:
            if listing.returncode == 0:
                break
            detail = (
                f"Docker inventory exited {listing.returncode}: "
                f"{listing.stderr.strip()[:500]}"
            )
        if attempt == 1:
            raise RuntimeError(f"Cannot inventory previous CI containers: {detail}")
        print(f"{detail}; retrying inventory once", flush=True)
        time.sleep(0.5)
    candidates = []
    for line in listing.stdout.splitlines():
        identifier, _, image = line.partition(" ")
        if re.fullmatch(r"[a-f0-9]{64}", identifier) and re.fullmatch(
            r"(?:ghcr\.io/flagos-ai/flagquantum-ci@)?sha256:[a-f0-9]{64}", image
        ):
            candidates.append(identifier)
    if not candidates:
        return
    inspection = docker("inspect", *candidates, check=False)
    # A --rm container may disappear between listing and inspection.
    metadata = json.loads(inspection.stdout or "[]")
    if inspection.returncode:
        inspected = {container["Id"] for container in metadata}
        remaining = docker("ps", "--all", "--no-trunc", "--format", "{{.ID}}")
        if (set(candidates) - inspected).intersection(remaining.stdout.splitlines()):
            raise RuntimeError("Cannot inspect previous CI containers")
    owned = []
    for container in metadata:
        environment = dict(
            value.split("=", 1)
            for value in container["Config"].get("Env", [])
            if "=" in value
        )
        mounts = container.get("Mounts", [])
        if (
            environment.get("RUNNER_NAME") == runner
            and environment.get("FQ_CI_PRIVATE")
            and any(
                mount.get("Type") == "bind"
                and Path(mount["Source"]).resolve() == workspace
                for mount in mounts
            )
        ):
            owned.append(container["Id"])
    if not owned:
        return
    print(
        f"Removing {len(owned)} previous CI containers for exclusive runner {runner}",
        flush=True,
    )
    failure_detail = ""
    for delay in (0.5, 2.0):
        try:
            result = docker("rm", "--force", *owned, check=False)
        except subprocess.TimeoutExpired:
            # The daemon can finish deletion after the client stops waiting.
            # Confirm absence before checkout, using the same bounded retry.
            failure_detail = "Docker removal timed out after 20 seconds"
            print(f"{failure_detail}; checking remaining containers", flush=True)
        else:
            if not result.returncode:
                return
            failure_detail = result.stderr.strip()[:500]
        # Docker's --rm cleanup can already be removing the same container.
        # Give that removal time to finish before retrying or refusing checkout.
        time.sleep(delay)
        remaining = docker("ps", "--all", "--no-trunc", "--format", "{{.ID}}")
        present = set(remaining.stdout.splitlines())
        owned = [identifier for identifier in owned if identifier in present]
        if not owned:
            print("Previous CI containers were removed by Docker", flush=True)
            return
    raise RuntimeError(f"Could not remove previous CI containers: {failure_detail}")


def cleanup_runner_index_lock() -> None:
    """Remove an abandoned index lock only in this runner's exclusive workspace."""
    if os.environ.get("RUNNER_ENVIRONMENT") != "self-hosted":
        return
    workspace_text = os.environ.get("GITHUB_WORKSPACE")
    if not workspace_text or not os.environ.get("RUNNER_NAME"):
        raise RuntimeError("Runner identity and workspace are required for Git cleanup")
    workspace = Path(workspace_text).resolve()
    metadata = workspace / ".git"
    lock = metadata / "index.lock"
    if not lock.exists():
        return
    if metadata.is_symlink() or not metadata.is_dir() or lock.is_symlink():
        raise RuntimeError("Runner index lock must belong to its private checkout")
    before = lock.stat()
    if not stat.S_ISREG(before.st_mode) or time.time() - before.st_mtime < 60:
        raise RuntimeError("Runner index lock may still have an active writer")
    if not shutil.which("fuser"):
        raise RuntimeError("Cannot verify runner index lock ownership without fuser")
    owners = subprocess.run(
        ["fuser", str(lock)], capture_output=True, text=True, timeout=20, check=False
    )
    if owners.returncode != 1 or owners.stdout.strip() or owners.stderr.strip():
        raise RuntimeError("Runner index lock has a writer or cannot be inspected")
    after = lock.stat()
    if (before.st_ino, before.st_mtime_ns, before.st_size) != (
        after.st_ino,
        after.st_mtime_ns,
        after.st_size,
    ):
        raise RuntimeError("Runner index lock changed during ownership inspection")
    lock.unlink()
    print("Removed abandoned index lock from the exclusive runner checkout", flush=True)


def _main(*, plan_source: bool = False) -> None:
    cleanup_runner_containers()
    cleanup_runner_index_lock()
    sha = os.environ["GITHUB_SHA"]
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("GITHUB_SHA must identify a Git commit")
    repository = os.environ["GITHUB_REPOSITORY"]
    api = os.environ["GITHUB_API_URL"].rstrip("/")
    headers = {"Accept": "application/vnd.github+json", "Accept-Encoding": "gzip"}
    token = os.environ.get("GH_TOKEN", "")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    opener = build_opener(_Redirect())

    def get_json(path: str) -> object:
        return _get_json(f"{api}/repos/{repository}{path}", headers)

    print("Fetching GitHub commit metadata", flush=True)
    graphql_url = os.environ.get("GITHUB_GRAPHQL_URL")
    graphql = _GraphQLSource(graphql_url, repository, headers) if graphql_url else None
    commit = _verified_commit(
        graphql.commit(sha) if graphql else get_json(f"/git/commits/{sha}"), sha
    )

    def get_objects(missing: list[tuple[str, str]]) -> list[object]:
        assert graphql is not None
        return graphql.objects(missing, get_json)

    workspace = Path(os.environ["GITHUB_WORKSPACE"])
    if plan_source:
        _materialize_plan(
            workspace,
            commit,
            get_json,
            get_objects=get_objects if graphql else None,
        )
        print(f"Restored verified CI plan source commit {sha}")
        return
    if _materialize_api(
        workspace, commit, get_json, get_objects=get_objects if graphql else None
    ):
        try:
            baseline = _git(workspace, "rev-parse", "--verify", "HEAD")
        except subprocess.CalledProcessError:
            baseline = None
        _git(workspace, "config", "--local", "core.sparseCheckout", "false")
        _git(workspace, "config", "--local", "core.sparseCheckoutCone", "false")
        _disable_sparse_checkout(workspace)
        _git(workspace, "read-tree", "--empty")
        _clear_worktree(workspace)
        _checkout(workspace, commit, baseline)
        if baseline:
            with Path(os.environ["GITHUB_ENV"]).open("a") as environment:
                environment.write(f"FQ_CI_SOURCE_BASE={baseline}\n")
        print(f"Restored and verified source commit {sha}")
        return
    with tempfile.TemporaryDirectory(dir=os.environ["RUNNER_TEMP"]) as directory:
        archive_path = Path(directory) / "source.tar.gz"
        request = Request(f"{api}/repos/{repository}/tarball/{sha}", headers=headers)
        print("Downloading the exact source archive", flush=True)
        with (
            opener.open(request, timeout=60) as response,
            archive_path.open("wb") as output,
        ):
            shutil.copyfileobj(response, output)
        print("Verifying the archived Git tree and commit", flush=True)
        baseline = _restore(Path(os.environ["GITHUB_WORKSPACE"]), archive_path, commit)
    if baseline:
        with Path(os.environ["GITHUB_ENV"]).open("a") as environment:
            environment.write(f"FQ_CI_SOURCE_BASE={baseline}\n")
    print(f"Restored and verified source commit {sha}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cleanup-containers", action="store_true")
    modes.add_argument("--download-artifact", metavar="NAME")
    modes.add_argument("--plan-source", action="store_true")
    parser.add_argument("--artifact-output", type=Path)
    args = parser.parse_args()
    if args.download_artifact:
        if args.artifact_output is None:
            parser.error("--download-artifact requires --artifact-output")
        _download_artifact_main(args.download_artifact, args.artifact_output)
    elif args.artifact_output is not None:
        parser.error("--artifact-output requires --download-artifact")
    elif args.cleanup_containers:
        cleanup_runner_containers()
        cleanup_runner_index_lock()
    else:
        _main(plan_source=args.plan_source)
