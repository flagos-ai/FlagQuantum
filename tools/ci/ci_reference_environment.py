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
import ssl
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPMessage, IncompleteRead
from pathlib import Path
from threading import Event, Lock
from typing import IO, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPSHandler, Request, build_opener

from tools.ci.ci_source_archive import (
    _artifact_cache_lock,
    _source_artifact_bytes,
    _SourceArtifactRedirect,
)
from tools.ftqc_source_inputs import read_inventory

ArtifactProfile = Literal["full", "graphviz"]
_RANGE_THRESHOLD = 128 * 1024 * 1024
_RANGE_SIZE = 16 * 1024 * 1024
_RANGE_WORKERS = 4
_TRANSIENT_RANGE_STATUS = {401, 403, 408, 429, 500, 502, 503, 504}

_GRAPHVIZ_REQUIREMENT_ROOTS = (
    "black",
    "cirq-core",
    # QREF's experimental rendering API returns graphviz.Digraph.
    "graphviz",
    "ipykernel",
    "matplotlib",
    "nbconvert",
    "nbformat",
    "numpy",
    "packaging",
    "pydot",
    "pytest",
    "pytest-cov",
    "pytest-xdist",
    "qualtran",
    "sphinx",
    "sympy",
    "tinycss2",
    "torch",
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


def _signed_location(url: str, token: str, deadline: float) -> str:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Reference artifact transport deadline exceeded")
    request = Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with build_opener(_ReferenceArtifactLocation()).open(
            request, timeout=min(10.0, remaining)
        ):
            raise ValueError("Reference artifact API did not redirect")
    except HTTPError as error:
        try:
            if error.code != 302:
                raise
            return error.headers["Location"]
        finally:
            error.close()


def _download_archive(url: str, token: str, deadline: float, output: Path) -> None:
    """Resume bounded curl transfers without exposing signed URLs or credentials."""
    for attempt in range(3):
        location = _signed_location(url, token, deadline)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Reference artifact transport deadline exceeded")
        result = subprocess.run(
            [
                "curl",
                "--config",
                "-",
                "--fail",
                "--silent",
                "--show-error",
                "--proto",
                "=https",
                "--tls-max",
                "1.2",
                "--connect-timeout",
                "10",
                "--max-time",
                str(max(1, int(remaining))),
                "--speed-limit",
                "1024",
                "--speed-time",
                "20",
                "--continue-at",
                "-",
                "--max-filesize",
                str(1024**3),
                "--output",
                str(output),
            ],
            input="url = " + json.dumps(location),
            text=True,
            capture_output=True,
            timeout=remaining + 1,
        )
        if result.returncode == 0:
            return
        if (
            result.returncode not in {5, 6, 7, 18, 28, 35, 52, 55, 56, 92}
            or attempt == 2
        ):
            raise RuntimeError(
                f"Reference artifact curl transfer failed (exit {result.returncode})"
            )
        print(f"Resuming reference artifact transport ({attempt + 1}/2)", flush=True)
        time.sleep(min(attempt + 1, max(0.0, deadline - time.monotonic())))


def _download_ranges(
    url: str, token: str, deadline: float, output: Path, size: int
) -> bool:
    """Download bounded disjoint ranges into one file, or report no range support."""
    signing_lock = Lock()
    stop = Event()
    location = ""
    refresh_at = 0.0
    tls = ssl.create_default_context()
    tls.maximum_version = ssl.TLSVersion.TLSv1_2

    def signed_url(failed_url: str = "") -> str:
        nonlocal location, refresh_at
        with signing_lock:
            if time.monotonic() >= refresh_at or location == failed_url:
                location = _signed_location(url, token, deadline)
                refresh_at = time.monotonic() + 30
            return location

    def transfer(start: int, end: int, *, probe: bool = False) -> bool:
        expired = ""
        for attempt in range(3):
            if stop.is_set():
                return False
            signed = signed_url(expired)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    "Reference artifact range transport deadline exceeded"
                )
            request = Request(signed, headers={"Range": f"bytes={start}-{end}"})
            try:
                with build_opener(
                    HTTPSHandler(context=tls), _ReferenceArtifactLocation()
                ).open(request, timeout=min(15.0, remaining)) as response:
                    if probe and response.status == 200:
                        return False
                    if (
                        response.status != 206
                        or response.headers.get("Content-Range")
                        != f"bytes {start}-{end}/{size}"
                    ):
                        raise ValueError("Reference artifact byte range differs")
                    if probe:
                        return True
                    with output.open("r+b") as destination:
                        destination.seek(start)
                        unread = end - start + 1
                        while unread:
                            if stop.is_set():
                                return False
                            if time.monotonic() >= deadline:
                                raise TimeoutError(
                                    "Reference artifact range deadline exceeded"
                                )
                            block = response.read1(min(1024 * 1024, unread))
                            if not block:
                                raise IncompleteRead(b"", unread)
                            destination.write(block)
                            unread -= len(block)
                    return True
            except HTTPError as error:
                status = error.code
                error.close()
                if status not in _TRANSIENT_RANGE_STATUS:
                    raise RuntimeError(
                        f"Reference artifact range HTTP {status}"
                    ) from None
                if status in {401, 403}:
                    expired = signed
            except (
                URLError,
                ConnectionError,
                IncompleteRead,
                TimeoutError,
                ssl.SSLError,
            ):
                pass
            if attempt < 2:
                stop.wait(min(attempt + 1, max(0.0, deadline - time.monotonic())))
        raise TimeoutError(f"Reference artifact range {start}-{end} could not be read")

    if not transfer(0, 0, probe=True):
        return False
    with output.open("xb") as stream:
        stream.truncate(size)
    offsets = range(0, size, _RANGE_SIZE)
    print(
        f"Downloading reference artifact with {_RANGE_WORKERS} byte-range workers",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=_RANGE_WORKERS) as pool:
        try:
            for transferred in pool.map(
                lambda start: transfer(start, min(start + _RANGE_SIZE, size) - 1),
                offsets,
            ):
                if not transferred:
                    raise RuntimeError("Reference artifact range transfer stopped")
        finally:
            stop.set()
    return True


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
        _download_archive(url, token, deadline, output)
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
                if size < _RANGE_THRESHOLD or not _download_ranges(
                    url, token, deadline, staged, size
                ):
                    _download_archive(url, token, deadline, staged)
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
    deadline = time.monotonic() + 540
    metadata = json.loads(_source_artifact_bytes(base, token, deadline, 1048576))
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


def pack(source: Path, output: Path, profile: ArtifactProfile) -> None:
    """Seal the already installed versions and sources for one consumer profile."""
    output.mkdir(parents=True, exist_ok=False)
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
    parser.add_argument("operation", choices=("pack", "restore", "download"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--artifact-id", type=int)
    parser.add_argument(
        "--profile",
        choices=("full", "graphviz"),
        required=True,
        type=_artifact_profile,
    )
    args = parser.parse_args()
    if args.operation == "download":
        if args.artifact_id is None:
            parser.error("download requires --artifact-id")
        download(args.artifact_id, args.bundle, args.profile)
    elif args.sources is None:
        parser.error("pack and restore require --sources")
    elif args.operation == "pack":
        pack(args.sources, args.bundle, args.profile)
    else:
        restore(args.bundle, args.sources, args.profile)


if __name__ == "__main__":
    main()
