"""Build and restore the exact run's offline reference dependencies and sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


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


def pack(source: Path, output: Path) -> None:
    """Resolve the already installed versions once and seal the shared inputs."""
    output.mkdir(parents=True, exist_ok=False)
    requirements = output / "requirements.txt"
    requirements.write_text(_run("-m", "pip", "freeze", "--all", "--exclude-editable"))
    wheels = output / "wheels"
    wheels.mkdir()
    print("Building the run's reference wheelhouse", flush=True)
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
        for path in sorted(source.rglob("*")):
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
        "files": {
            str(path.relative_to(output)): _digest(path)
            for path in sorted(output.rglob("*"))
            if path.is_file()
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
    print("Reference wheelhouse and sources sealed", flush=True)


def restore(bundle: Path, source: Path, *, install: bool = True) -> None:
    """Verify the complete handoff before installing from local wheels only."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    identity = _identity()
    if any(
        manifest.get(key) != value
        for key, value in identity.items()
        if key != "run_attempt"
    ) or not 1 <= int(manifest["run_attempt"]) <= int(identity["run_attempt"]):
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
    parser.add_argument("operation", choices=("pack", "restore"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    args = parser.parse_args()
    if args.operation == "pack":
        pack(args.sources, args.bundle)
    else:
        restore(args.bundle, args.sources)


if __name__ == "__main__":
    main()
