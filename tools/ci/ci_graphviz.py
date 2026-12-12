"""Install a pinned, rootless Graphviz environment for the isolated CI lane."""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from urllib.request import Request, urlopen

GRAPHVIZ_VERSION = "14.1.2"
MICROMAMBA_VERSION = "2.10.0-0"
MICROMAMBA_URL = (
    "https://github.com/mamba-org/micromamba-releases/releases/download/"
    f"{MICROMAMBA_VERSION}/micromamba-{{platform}}"
)
MAX_MICROMAMBA_BYTES = 32 * 1024 * 1024
INSTALL_TIMEOUT_SECONDS = 480
_DISTRIBUTIONS = {
    ("darwin", "arm64"): (
        "osx-arm64",
        "c547639f5caf742236641c362746abb4a3505774753ecd08fe341643670c4c01",
    ),
    ("linux", "x86_64"): (
        "linux-64",
        "701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd",
    ),
}


def _run(
    arguments: Iterable[str],
    *,
    env: dict[str, str] | None = None,
    input_text: str | None = None,
    timeout: int = 300,
) -> str:
    completed = subprocess.run(
        list(arguments),
        check=False,
        env=env,
        input=input_text,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    if completed.returncode:
        print(completed.stdout, flush=True)
        raise RuntimeError(
            f"Graphviz preparation command failed with {completed.returncode}: "
            f"{' '.join(arguments)}"
        )
    return completed.stdout


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _distribution() -> tuple[str, str]:
    key = (platform.system().lower(), platform.machine().lower())
    try:
        return _DISTRIBUTIONS[key]
    except KeyError as error:
        raise ValueError(
            "The pinned rootless Graphviz install supports Linux x86_64 and "
            f"macOS arm64, not {key[0]} {key[1]}"
        ) from error


def _download(url: str, destination: Path, expected_digest: str) -> None:
    request = Request(url, headers={"User-Agent": "FlagQuantum-CI/1"})
    digest = hashlib.sha256()
    total = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.name}-", dir=destination.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            with urlopen(request, timeout=60) as response:
                declared = response.headers.get("Content-Length")
                if declared is not None and int(declared) > MAX_MICROMAMBA_BYTES:
                    raise ValueError("Micromamba response exceeds its size limit")
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_MICROMAMBA_BYTES:
                        raise ValueError("Micromamba response exceeds its size limit")
                    digest.update(chunk)
                    stream.write(chunk)
            actual = digest.hexdigest()
            if actual != expected_digest:
                raise ValueError(
                    f"Micromamba SHA-256 mismatch: expected {expected_digest}, "
                    f"received {actual}"
                )
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def _install_supplied_micromamba(
    source: Path,
    destination: Path,
    expected_digest: str,
) -> None:
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Supplied micromamba is not a regular file: {source}")
    if source.stat().st_size > MAX_MICROMAMBA_BYTES:
        raise ValueError("Supplied micromamba exceeds its size limit")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.name}-", dir=destination.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            with source.open("rb") as incoming:
                shutil.copyfileobj(incoming, stream)
            stream.flush()
            os.fsync(stream.fileno())
            actual = _digest(temporary)
            if actual != expected_digest:
                raise ValueError(
                    f"Supplied micromamba SHA-256 mismatch: expected "
                    f"{expected_digest}, received {actual}"
                )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def _ensure_micromamba(cache: Path, supplied: Path | None = None) -> Path:
    platform_name, expected_digest = _distribution()
    binary = cache / "micromamba"
    if not binary.exists() or _digest(binary) != expected_digest:
        binary.unlink(missing_ok=True)
        if supplied is None:
            url = MICROMAMBA_URL.format(platform=platform_name)
            print(f"Downloading pinned micromamba from {url}", flush=True)
            _download(url, binary, expected_digest)
        else:
            _install_supplied_micromamba(supplied, binary, expected_digest)
    binary.chmod(0o755)
    return binary


def _environment(prefix: Path, packages: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["MAMBA_ROOT_PREFIX"] = str(prefix)
    env["CONDA_PKGS_DIRS"] = str(packages)
    env["MAMBA_NO_BANNER"] = "1"
    return env


def _replace_directory(destination: Path) -> None:
    if destination.is_symlink():
        raise ValueError(f"Graphviz destination cannot be a symlink: {destination}")
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)


def _verify_environment(environment: Path) -> None:
    dot = environment / "bin/dot"
    if not dot.is_file():
        raise RuntimeError(f"Graphviz did not install dot at {dot}")
    env = dict(os.environ)
    env["GVBINDIR"] = str(environment / "lib/graphviz")
    env["GRAPHVIZ_DOT"] = str(dot)
    version = _run((str(dot), "-V"), env=env, timeout=30)
    if f"graphviz version {GRAPHVIZ_VERSION}" not in version:
        raise RuntimeError(
            f"Expected Graphviz {GRAPHVIZ_VERSION}, received: {version.strip()}"
        )
    svg = _run(
        (str(dot), "-Tsvg"),
        env=env,
        input_text="digraph smoke { source -> target; }\n",
        timeout=30,
    )
    if "<svg" not in svg or "source" not in svg or "target" not in svg:
        raise RuntimeError("Graphviz SVG plugin smoke test did not render the graph")


def _persist(environment: Path) -> None:
    destination = os.environ.get("GITHUB_ENV")
    if destination is None:
        return
    values = {
        "GRAPHVIZ_DOT": environment / "bin/dot",
        "GVBINDIR": environment / "lib/graphviz",
        "PATH": f"{environment / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
    }
    rendered: dict[str, str] = {}
    for name, value in values.items():
        text = str(value)
        if any(character in text for character in ("\n", "\r", "\0")):
            raise ValueError(f"Graphviz environment path is not one line: {name}")
        rendered[name] = text
    with Path(destination).open("a", encoding="utf-8") as stream:
        for name, text in rendered.items():
            stream.write(f"{name}={text}\n")


def install(
    cache: Path,
    environment: Path,
    *,
    micromamba: Path | None = None,
) -> None:
    """Install the pinned Graphviz build from conda-forge without root."""
    cache.mkdir(parents=True, exist_ok=True)
    packages = cache / "pkgs"
    packages.mkdir(exist_ok=True)
    binary = _ensure_micromamba(cache, micromamba)
    _replace_directory(environment)
    _run(
        (
            str(binary),
            "create",
            "--yes",
            "--prefix",
            str(environment),
            "--channel",
            "conda-forge",
            "--override-channels",
            f"graphviz={GRAPHVIZ_VERSION}",
        ),
        env=_environment(cache, packages),
        timeout=INSTALL_TIMEOUT_SECONDS,
    )
    _verify_environment(environment)
    _persist(environment)
    print(f"Installed rootless Graphviz {GRAPHVIZ_VERSION}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--environment", type=Path)
    parser.add_argument("--micromamba", type=Path)
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Download the pinned micromamba binary without installing Graphviz.",
    )
    args = parser.parse_args()
    if args.download_only:
        if args.environment is not None or args.micromamba is not None:
            parser.error("--download-only cannot be combined with installation inputs")
        args.cache.mkdir(parents=True, exist_ok=True)
        binary = _ensure_micromamba(args.cache)
        print(f"Verified pinned micromamba at {binary}", flush=True)
        return
    if args.environment is None:
        parser.error("--environment is required unless --download-only is used")
    install(args.cache, args.environment, micromamba=args.micromamba)


if __name__ == "__main__":
    main()
