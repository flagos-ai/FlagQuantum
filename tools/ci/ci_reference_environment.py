"""Build and restore the exact run's offline reference dependencies and sources."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPMessage, IncompleteRead, RemoteDisconnected
from pathlib import Path
from typing import IO, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, build_opener

from tools.ci.ci_source_archive import (
    _artifact_cache_lock,
    _source_artifact_bytes,
    _SourceArtifactRedirect,
)
from tools.ci.ftqc_source_inputs import read_inventory

ArtifactProfile = Literal["full", "graphviz"]

_GRAPHVIZ_REQUIREMENT_ROOTS = (
    "bartiq",
    "black",
    "cirq-core",
    # QREF's experimental rendering API returns graphviz.Digraph.
    "graphviz",
    "graphviz-pure",
    "ipykernel",
    "matplotlib",
    "nbconvert",
    "nbformat",
    "numpy",
    "openfermion",
    "packaging",
    "pydot",
    "pytest",
    "pytest-cov",
    "pytest-xdist",
    "qref",
    "qualtran",
    "setuptools",
    "sphinx",
    "sympy",
    "tinycss2",
    "torch",
    "wheel",
)
_GRAPHVIZ_ASSETS = frozenset({"d3-7.9.0.min.js"})
_GRAPHVIZ_SOURCE_PATHS = (
    "qualtran/drawing/__init__.py",
    "qualtran/drawing/_show_funcs.py",
    "qualtran/drawing/bloq_counts_graph.py",
    "qualtran/drawing/drawing_call_graph.ipynb",
    "qualtran/drawing/graphviz.py",
    "qualtran/drawing/graphviz_test.py",
    "qualtran/drawing/graphviz.ipynb",
    "qualtran/drawing/musical_score.ipynb",
    "qualtran/third_party/flamegraph/flamegraph.pl",
    "qualtran/_infra/composite_bloq.ipynb",
    "qualtran/Adjoint.ipynb",
    "qualtran/bloqs/reflections/reflections.ipynb",
    "qualtran/bloqs/optimization/k_xor_sat/kikuchi_guiding_state_tutorial.ipynb",
    "qualtran/bloqs/optimization/k_xor_sat/load_kxor_instance.ipynb",
    "qualtran/bloqs/qubitization/qubitization_walk_operator.ipynb",
    "qualtran/bloqs/for_testing/with_call_graph.py",
    "qualtran/bloqs/for_testing/with_decomposition.py",
    "qualtran/bloqs/for_testing/atom.py",
    "qualtran/resource_counting/_bloq_counts.py",
    "qualtran/resource_counting/_qubit_counts.py",
    "qualtran/bloqs/mcmt/and_bloq.py",
    "qualtran/bloqs/swap_network/cswap_approx.py",
)
_REFERENCE_ARTIFACT_METADATA_SECONDS = 60
_REFERENCE_ARTIFACT_RESTORE_GRACE_SECONDS = 300
_REFERENCE_ARTIFACT_MINIMUM_BYTES_PER_SECOND = 512 * 1024
_REFERENCE_ARTIFACT_MAX_SECONDS = 1800


def _reference_artifact_timeout_seconds(size: int) -> int:
    """Budget a transfer at the slowest supported rate plus local restore time."""
    if type(size) is not int or size <= 0:
        raise ValueError("Reference artifact size must be a positive integer")
    transfer_seconds = (
        size + _REFERENCE_ARTIFACT_MINIMUM_BYTES_PER_SECOND - 1
    ) // _REFERENCE_ARTIFACT_MINIMUM_BYTES_PER_SECOND
    return min(
        _REFERENCE_ARTIFACT_MAX_SECONDS,
        _REFERENCE_ARTIFACT_RESTORE_GRACE_SECONDS + transfer_seconds,
    )


class _ReferenceArtifactLocation(_SourceArtifactRedirect):
    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> Request | None:
        super().redirect_request(req, fp, code, msg, headers, newurl)
        return None


def _download_archive(
    url: str, token: str, deadline: float, output: Path, size: int
) -> None:
    """Resume bounded curl transfers without exposing signed URLs or credentials."""
    transfer_budget = max(
        180,
        _reference_artifact_timeout_seconds(size)
        - _REFERENCE_ARTIFACT_RESTORE_GRACE_SECONDS,
    )
    for attempt in range(3):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Reference artifact transport deadline exceeded")
        request = Request(
            url,
            headers={"Authorization": f"Bearer {token}", "Cache-Control": "no-cache"},
        )
        try:
            with build_opener(_ReferenceArtifactLocation()).open(
                request, timeout=min(10.0, remaining)
            ):
                raise ValueError("Reference artifact API did not redirect")
        except HTTPError as error:
            try:
                if error.code != 302:
                    if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                        raise
                    print(
                        f"Retrying reference artifact location ({attempt + 1}/2)",
                        flush=True,
                    )
                    continue
                location = error.headers["Location"]
            finally:
                error.close()
        except (URLError, RemoteDisconnected, IncompleteRead, TimeoutError):
            if attempt == 2:
                raise
            print(
                f"Retrying reference artifact location ({attempt + 1}/2)",
                flush=True,
            )
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Reference artifact transport deadline exceeded")
        attempt_budget = min(remaining, transfer_budget)
        result = subprocess.run(
            [
                "curl",
                "--config",
                "-",
                "--fail",
                "--silent",
                "--show-error",
                "--http1.1",
                "--proto",
                "=https",
                "--tls-max",
                "1.2",
                "--connect-timeout",
                "10",
                "--max-time",
                # Leave time for fresh signed URLs and resumed transfers.
                str(max(1, int(attempt_budget))),
                "--speed-limit",
                "1024",
                "--speed-time",
                "20",
                "--continue-at",
                "-",
                "--max-filesize",
                str(size),
                "--write-out",
                "%{http_code}",
                "--output",
                str(output),
            ],
            input="url = " + json.dumps(location),
            text=True,
            capture_output=True,
            timeout=attempt_budget + 1,
        )
        if result.returncode == 0:
            if output.stat().st_size != size:
                raise ValueError("Reference artifact download size differs")
            return
        signed_url_rejected = result.returncode == 22 and result.stdout == "403"
        reset_or_timeout = result.returncode in {5, 6, 7, 18, 28, 35, 52, 55, 56, 92}
        if attempt == 2 or not (signed_url_rejected or reset_or_timeout):
            raise RuntimeError(
                f"Reference artifact curl transfer failed (exit {result.returncode})"
            )
        print(f"Resuming reference artifact transport ({attempt + 1}/2)", flush=True)
        time.sleep(min(attempt + 1, max(0.0, deadline - time.monotonic())))


def _run(*arguments: str) -> str:
    return subprocess.run(
        [sys.executable, *arguments],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        timeout=900,
    ).stdout


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _identity() -> dict[str, str]:
    return {
        "source_sha": os.environ["GITHUB_SHA"],
        "run_id": os.environ["GITHUB_RUN_ID"],
        "run_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "platform": sys.platform,
        "machine": platform.machine(),
    }


def _dependency_closure(
    roots: tuple[str, ...],
    requirements_by_name: dict[str, tuple[str, ...]],
) -> frozenset[str]:
    """Resolve the installed, marker-applicable dependency closure."""
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    pending = [canonicalize_name(root) for root in roots]
    resolved: set[str] = set()
    while pending:
        name = pending.pop()
        if name in resolved:
            continue
        requirements = requirements_by_name.get(name)
        if requirements is None:
            raise ValueError(f"Reference profile dependency is not installed: {name}")
        resolved.add(name)
        for raw_requirement in requirements:
            try:
                requirement = Requirement(raw_requirement)
            except InvalidRequirement as error:
                raise ValueError(
                    f"Invalid dependency metadata for {name}: {raw_requirement}"
                ) from error
            if requirement.marker is not None and not requirement.marker.evaluate():
                continue
            pending.append(canonicalize_name(requirement.name))
    return frozenset(resolved)


def _installed_distribution_map() -> dict[str, importlib.metadata.Distribution]:
    from packaging.utils import canonicalize_name

    distributions: dict[str, importlib.metadata.Distribution] = {}
    for distribution in importlib.metadata.distributions():
        installed_name = distribution.metadata.get("Name")
        if installed_name is None:
            continue
        distributions[canonicalize_name(installed_name)] = distribution
    return distributions


def _graphviz_requirements() -> str:
    distributions = _installed_distribution_map()
    closure = _dependency_closure(
        _GRAPHVIZ_REQUIREMENT_ROOTS,
        {
            name: tuple(distribution.requires or ())
            for name, distribution in distributions.items()
        },
    )
    lines = []
    for name in sorted(closure):
        distribution = distributions[name]
        display_name = distribution.metadata.get("Name")
        if display_name is None:
            raise ValueError(f"Installed dependency has no distribution name: {name}")
        lines.append(f"{display_name}=={distribution.version}")
    return "\n".join(lines) + "\n"


def _profile_requirements(profile: ArtifactProfile) -> str:
    if profile == "full":
        return _run("-m", "pip", "freeze", "--all", "--exclude-editable")
    return _graphviz_requirements()


def _profile_source_paths(source: Path, profile: ArtifactProfile) -> Iterator[Path]:
    if profile == "full":
        yield from sorted(source.rglob("*"))
        return
    inventory_paths = {Path(record.path) for record in read_inventory()}
    selected_inventory = {Path(path) for path in _GRAPHVIZ_SOURCE_PATHS}
    if len(selected_inventory) != len(_GRAPHVIZ_SOURCE_PATHS):
        raise ValueError("Graphviz reference profile contains duplicate sources")
    unknown = selected_inventory - inventory_paths
    if unknown:
        relative = min(unknown)
        raise ValueError(
            f"Graphviz reference profile source is not in the frozen inventory: {relative}"
        )
    selected = selected_inventory | {Path(asset) for asset in _GRAPHVIZ_ASSETS}
    for relative in sorted(selected):
        path = source / relative
        if not path.is_file():
            raise ValueError(f"Reference profile source is missing: {relative}")
        yield path


def _artifact_profile(value: str) -> ArtifactProfile:
    if value == "full":
        return "full"
    if value == "graphviz":
        return "graphviz"
    raise ValueError(f"Unknown reference artifact profile: {value}")


def _verify_archive(stream: IO[bytes], size: int, digest: str) -> None:
    """Verify bounded archive bytes through the descriptor used for extraction."""
    metadata = os.fstat(stream.fileno())
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != size:
        raise ValueError("Reference artifact size or SHA-256 differs")
    checksum = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        checksum.update(chunk)
    if "sha256:" + checksum.hexdigest() != digest:
        raise ValueError("Reference artifact size or SHA-256 differs")
    stream.seek(0)


def _extract_plan_archive(stream: IO[bytes], destination: Path) -> None:
    """Extract a bounded test plan without accepting links or escaping paths."""
    with zipfile.ZipFile(stream) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if (
            not entries
            or len(entries) > 512
            or len(names) != len(set(names))
            or sum(entry.file_size for entry in entries) > 32 * 1024**2
        ):
            raise ValueError("CI plan artifact members exceed their limits")
        for entry in entries:
            path = Path(entry.filename)
            mode = stat.S_IFMT(entry.external_attr >> 16)
            if (
                not path.parts
                or path.is_absolute()
                or ".." in path.parts
                or "\\" in entry.filename
                or mode not in (0, stat.S_IFREG, stat.S_IFDIR)
                or bool(entry.flag_bits & 1)
                or entry.file_size > 32 * 1024**2
            ):
                raise ValueError("CI plan artifact member escapes its destination")
            if entry.is_dir():
                continue
            target = destination / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


@contextmanager
def _reference_archive(
    url: str,
    token: str,
    deadline: float,
    output: Path,
    size: int,
    digest: str,
    *,
    cache: Path = Path("/dev/shm/flagquantum-reference-artifacts"),
) -> Iterator[IO[bytes]]:
    """Stream a verified archive and coalesce self-hosted Linux downloads."""
    if os.environ.get("RUNNER_ENVIRONMENT") != "self-hosted" or sys.platform != "linux":
        _download_archive(url, token, deadline, output, size)
        with output.open("rb") as stream:
            _verify_archive(stream, size, digest)
            yield stream
        return
    with _artifact_cache_lock(cache, digest, deadline) as target:
        if not target.exists() and not target.is_symlink():
            with tempfile.TemporaryDirectory(
                prefix=".reference-", dir=cache
            ) as temporary:
                staged = Path(temporary) / "archive.zip"
                _download_archive(url, token, deadline, staged, size)
                with staged.open("rb") as stream:
                    _verify_archive(stream, size, digest)
                staged.chmod(0o444)
                os.link(staged, target)
        cutoff = time.time() - 86400
        for path in cache.glob("*.zip"):
            try:
                metadata = path.lstat()
            except FileNotFoundError:
                continue
            if metadata.st_uid == os.getuid() and metadata.st_mtime < cutoff:
                path.unlink(missing_ok=True)
        stream = os.fdopen(
            os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
        )
        try:
            _verify_archive(stream, size, digest)
        except BaseException:
            stream.close()
            raise
    with stream:
        print("Using SHA-256 verified host reference artifact", flush=True)
        yield stream


def download_plan(name: str, output: Path) -> None:
    """Download one exact test-plan artifact without an external Action."""
    sha = os.environ["GITHUB_SHA"]
    if (
        not re.fullmatch(rf"(?:reference|graphviz)-plan-{re.escape(sha)}", name)
        or output.exists()
        or output.is_symlink()
    ):
        raise ValueError("Invalid CI plan artifact identity or existing destination")
    token = os.environ["GH_TOKEN"]
    run_id = int(os.environ["GITHUB_RUN_ID"])
    api = os.environ["GITHUB_API_URL"].rstrip("/")
    repository = os.environ["GITHUB_REPOSITORY"]
    address = urlsplit(api)
    if (
        address.scheme != "https"
        or not address.netloc
        or address.username
        or address.password
        or address.query
        or address.fragment
        or not token
    ):
        raise ValueError("CI plan artifact API must use safe authenticated HTTPS")
    base = f"{api}/repos/{repository}/actions"
    deadline = time.monotonic() + _REFERENCE_ARTIFACT_METADATA_SECONDS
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
        or not isinstance(listing["artifacts"][0], dict)
    ):
        raise ValueError("CI plan artifact selector is missing or ambiguous")
    artifact = listing["artifacts"][0]
    identifier = artifact.get("id")
    digest = artifact.get("digest")
    size = artifact.get("size_in_bytes")
    workflow = artifact.get("workflow_run")
    # PR artifacts report the branch head here, whereas GITHUB_SHA identifies
    # the tested merge commit. The exact run and merge-SHA artifact name bind
    # this handoff; the archive digest independently verifies its contents.
    if (
        artifact.get("name") != name
        or type(identifier) is not int
        or identifier <= 0
        or artifact.get("expired") is not False
        or type(size) is not int
        or not 0 < size <= 32 * 1024**2
        or not isinstance(digest, str)
        or re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None
        or not isinstance(workflow, dict)
        or workflow.get("id") != run_id
    ):
        raise ValueError("CI plan artifact identity or integrity metadata differs")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".plan-download-", dir=output.parent
    ) as temporary:
        root = Path(temporary)
        archive_path = root / "plan.zip"
        staged = root / "verified"
        staged.mkdir()
        with _reference_archive(
            f"{base}/artifacts/{identifier}/zip",
            token,
            time.monotonic() + _reference_artifact_timeout_seconds(size),
            archive_path,
            size,
            digest,
        ) as stream:
            _extract_plan_archive(stream, staged)
        if output.exists() or output.is_symlink():
            raise ValueError("CI plan artifact destination appeared during download")
        staged.rename(output)
    print(f"Downloaded and SHA-256 verified {name}", flush=True)


def download(identifier: int, output: Path, profile: ArtifactProfile) -> None:
    """Stream and verify this run's reference artifact before publication."""
    if (
        type(identifier) is not int
        or identifier <= 0
        or output.exists()
        or output.is_symlink()
    ):
        raise ValueError("Invalid reference artifact ID or existing destination")
    token = os.environ["GH_TOKEN"]
    base = (
        f"{os.environ['GITHUB_API_URL']}/repos/"
        f"{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{identifier}"
    )
    address = urlsplit(base)
    if (
        address.scheme != "https"
        or not address.netloc
        or address.username
        or address.password
        or address.query
        or address.fragment
        or not token
    ):
        raise ValueError("Reference artifact API must use safe authenticated HTTPS")
    metadata_deadline = time.monotonic() + _REFERENCE_ARTIFACT_METADATA_SECONDS
    metadata = json.loads(
        _source_artifact_bytes(base, token, metadata_deadline, 1048576)
    )
    if not isinstance(metadata, dict) or not isinstance(
        metadata.get("workflow_run"), dict
    ):
        raise ValueError("Reference artifact metadata is not an artifact record")
    identity = _identity()
    name = metadata.get("name", "")
    if not isinstance(name, str):
        raise ValueError("Reference artifact name is not a string")
    prefix = f"reference-environment-{profile}-{identity['source_sha']}-"
    attempt = name.removeprefix(prefix)
    digest = metadata.get("digest", "")
    size = metadata.get("size_in_bytes")
    if (
        metadata.get("id") != identifier
        or metadata.get("expired") is not False
        or metadata.get("workflow_run", {}).get("id") != int(identity["run_id"])
        or not name.startswith(prefix)
        or not attempt.isdecimal()
        or not 1 <= int(attempt) <= int(identity["run_attempt"])
        or not isinstance(digest, str)
        or re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None
        or type(size) is not int
        or not 0 < size <= 1024 * 1024 * 1024
    ):
        raise ValueError("Reference artifact identity or integrity metadata differs")
    output.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + _reference_artifact_timeout_seconds(size)
    with tempfile.TemporaryDirectory(
        prefix=".reference-download-", dir=output.parent
    ) as temporary:
        root = Path(temporary)
        archive_path = root / "reference.zip"
        print(f"Downloading {size} reference artifact bytes", flush=True)
        staged = root / "verified"
        staged.mkdir()
        with (
            _reference_archive(
                base + "/zip", token, deadline, archive_path, size, digest
            ) as stream,
            zipfile.ZipFile(stream) as archive,
        ):
            entries = archive.infolist()
            names = [entry.filename for entry in entries]
            if (
                len(entries) > 10000
                or len(names) != len(set(names))
                or sum(e.file_size for e in entries) > 2 * 1024**3
            ):
                raise ValueError("Reference artifact members exceed their limits")
            for entry in entries:
                path = Path(entry.filename)
                mode = stat.S_IFMT(entry.external_attr >> 16)
                if (
                    not path.parts
                    or path.is_absolute()
                    or ".." in path.parts
                    or "\\" in entry.filename
                    or mode not in (0, stat.S_IFREG, stat.S_IFDIR)
                    or bool(entry.flag_bits & 1)
                    or entry.file_size > 1024**3
                ):
                    raise ValueError(
                        "Reference artifact member escapes its destination"
                    )
                if entry.is_dir():
                    continue
                target = staged / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
        if time.monotonic() >= deadline:
            raise TimeoutError("Reference artifact restoration deadline exceeded")
        manifest = json.loads((staged / "manifest.json").read_text())
        if not isinstance(manifest, dict) or manifest.get("profile") != profile:
            raise ValueError("Reference artifact profile differs")
        if output.exists() or output.is_symlink():
            raise ValueError("Reference artifact destination appeared during download")
        staged.rename(output)
    print("Reference artifact SHA-256 verified and restored", flush=True)


def pack(
    source: Path, output: Path, profile: ArtifactProfile, *, plan: Path | None = None
) -> None:
    """Seal the already installed versions and sources for one consumer profile."""
    output.mkdir(parents=True, exist_ok=False)
    if plan is not None:
        if not (plan / "shard-0/selection.json").is_file():
            raise ValueError("The reference test plan is missing its manifest")
        shutil.copytree(plan, output / "plan")
    requirements = output / "requirements.txt"
    requirements.write_text(_profile_requirements(profile))
    wheels = output / "wheels"
    wheels.mkdir()
    print(f"Building the run's {profile} reference wheelhouse", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--extra-index-url",
            "https://download.pytorch.org/whl/cpu",
            "--wheel-dir",
            str(wheels),
            "-r",
            str(requirements),
        ],
        check=True,
        timeout=900,
    )
    with tarfile.open(output / "sources.tar", "w") as archive:
        for path in _profile_source_paths(source, profile):
            relative = path.relative_to(source)
            if any(part in {"__pycache__", ".git"} for part in relative.parts):
                continue
            if path.is_symlink() and not path.resolve().is_relative_to(
                source.resolve()
            ):
                raise ValueError(f"Reference source link leaves its root: {relative}")
            archive.add(path, arcname=str(relative), recursive=False)
    manifest = {
        **_identity(),
        "profile": profile,
        "files": {
            str(path.relative_to(output)): _digest(path)
            for path in sorted(output.rglob("*"))
            if path.is_file()
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
    print(f"{profile.capitalize()} reference wheelhouse and sources sealed", flush=True)


def restore(
    bundle: Path,
    source: Path,
    profile: ArtifactProfile,
    *,
    install: bool = True,
) -> None:
    """Verify the complete handoff before installing from local wheels only."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    identity = _identity()
    if (
        manifest.get("profile") != profile
        or any(
            manifest.get(key) != value
            for key, value in identity.items()
            if key != "run_attempt"
        )
        or not 1 <= int(manifest["run_attempt"]) <= int(identity["run_attempt"])
    ):
        raise ValueError(
            "Reference environment belongs to another run, SHA or platform"
        )
    expected = manifest.get("files")
    actual = {
        str(path.relative_to(bundle)): _digest(path)
        for path in bundle.rglob("*")
        if path.is_file() and path != bundle / "manifest.json"
    }
    if not expected or expected != actual:
        raise ValueError("Reference environment files or SHA-256 checksums differ")
    if source.is_symlink():
        raise ValueError("Reference source destination cannot be a symlink")
    with tempfile.TemporaryDirectory(
        prefix=".fq-reference-", dir=source.parent
    ) as temporary:
        staged = Path(temporary) / "sources"
        with tarfile.open(bundle / "sources.tar") as archive:
            for member in archive.getmembers():
                if tarfile.data_filter(member, str(staged)) is None:
                    raise ValueError(
                        "Reference source archive contains a filtered member"
                    )
            archive.extractall(staged, filter="data")
        # A persistent runner can retain a previous job's reference directory.
        # Publish only after every new archive member has been validated.
        previous = Path(temporary) / "previous"
        if source.exists():
            source.rename(previous)
        try:
            staged.rename(source)
        except OSError:
            if previous.exists():
                previous.rename(source)
            raise
    if install:
        print("Installing reference wheels offline", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                "--find-links",
                str(bundle / "wheels"),
                *map(str, sorted((bundle / "wheels").glob("*.whl"))),
            ],
            check=True,
            timeout=300,
        )
        # Editable projects always come from this consumer's verified checkout.
        _run(
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--no-build-isolation",
            "-e",
            ".",
            "-e",
            "tools/validation",
            "-e",
            "benchmarks",
        )
        _run("-m", "pip", "check")
        # Target-installed entry points encode the producer interpreter.
        for path in source.glob("*-deps/bin/*"):
            if path.is_file() and not path.is_symlink():
                content = path.read_bytes()
                first, _, body = content.partition(b"\n")
                if first.startswith(b"#!") and b"python" in first:
                    path.write_bytes(f"#!{sys.executable}\n".encode() + body)
        import qualtran

        package = Path(qualtran.__file__).parent
        for notebook in (source / "qualtran").rglob("*.ipynb"):
            target = package / notebook.relative_to(source / "qualtran")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(notebook, target)
        relative = Path("third_party/flamegraph/flamegraph.pl")
        target = package / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / "qualtran" / relative, target)
    print("Verified reference environment restored", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation", choices=("pack", "restore", "download", "download-plan")
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--artifact-id", type=int)
    parser.add_argument("--artifact-name")
    parser.add_argument(
        "--profile",
        choices=("full", "graphviz"),
        type=_artifact_profile,
    )
    args = parser.parse_args()
    if args.operation == "download":
        if args.artifact_id is None:
            parser.error("download requires --artifact-id")
        if args.profile is None:
            parser.error("download requires --profile")
        download(args.artifact_id, args.bundle, args.profile)
    elif args.operation == "download-plan":
        if args.artifact_name is None:
            parser.error("download-plan requires --artifact-name")
        download_plan(args.artifact_name, args.bundle)
    elif args.sources is None:
        parser.error("pack and restore require --sources")
    elif args.profile is None:
        parser.error("pack and restore require --profile")
    elif args.operation == "pack":
        pack(args.sources, args.bundle, args.profile, plan=args.plan)
    else:
        restore(args.bundle, args.sources, args.profile)


if __name__ == "__main__":
    main()
