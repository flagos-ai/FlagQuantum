# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 re-pip-compile-in-docker.sh.

"""Build and export development requirement locks in an explicit Docker context."""

import argparse
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

from tools.development import process
from tools.development.files import WriteIfDifferent
from tools.development.requirement_locks import PROFILES


def compile_container_locks(
    source_root: Path,
    output_root: Path,
    *,
    docker: str = "docker",
    image: str = "flagquantum-requirement-locks",
) -> None:
    """Compile owner-supplied inputs and export all eight locks after success.

    The input tree supplies deps/*.txt and envs/pip-tools.env.txt. Existing
    environment locks seed resolution. The staged image runs the authoritative
    native lock compiler. No daemon is started, and no host package is installed.
    Build and export failures leave destination files untouched. Publication uses
    ordinary writes and can leave a prefix updated if a destination write fails.
    An acquired container is removed even if copying or reading its output fails.
    """
    source_root = source_root.resolve(strict=True)
    output_root = output_root.resolve()
    required = {name for _, names in PROFILES for name in names}
    for name in sorted(required):
        if not (source_root / "deps" / f"{name}.txt").is_file():
            raise FileNotFoundError(f"Missing requirement profile: deps/{name}.txt")
    bootstrap = source_root / "envs/pip-tools.env.txt"
    if not bootstrap.is_file():
        raise FileNotFoundError("Missing bootstrap lock: envs/pip-tools.env.txt")
    if not image or image.startswith("-") or any(c.isspace() for c in image):
        raise ValueError("Container image must be a nonempty Docker image name")
    helpers = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="fq-container-locks-") as directory:
        staged = Path(directory)
        context = staged / "context"
        context.mkdir()
        shutil.copytree(source_root / "deps", context / "deps")
        environments = context / "envs"
        environments.mkdir()
        for profile, _ in PROFILES:
            previous = source_root / "envs" / f"{profile}.env.txt"
            if previous.is_file():
                shutil.copy2(previous, environments / previous.name)
        package = context / "tools/development"
        package.mkdir(parents=True)
        for name in ("__init__.py", "process.py", "files.py", "requirement_locks.py"):
            shutil.copy2(helpers / name, package / name)
        shutil.copy2(helpers / "requirement-locks.Dockerfile", context / "Dockerfile")
        process.run([docker, "build", "-t", image, str(context)], timeout=1200)
        container = process.output_of([docker, "create", image], timeout=60).strip()
        if not container or not all(c in "0123456789abcdef" for c in container):
            raise ValueError("Docker create returned an invalid container identity")
        try:
            exported = staged / "exported"
            process.run(
                [docker, "cp", f"{container}:/pip-compile/envs", str(exported)],
                timeout=120,
            )
            results = {
                profile: (exported / f"{profile}.env.txt").read_text(encoding="utf-8")
                for profile, _ in PROFILES
            }
        finally:
            process.run([docker, "rm", "-v", container], timeout=60)
        output_root.mkdir(parents=True, exist_ok=True)
        for profile, content in results.items():
            with WriteIfDifferent(output_root / f"{profile}.env.txt") as output:
                output.write(content)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--docker", default="docker")
    parser.add_argument("--image", default="flagquantum-requirement-locks")
    arguments = parser.parse_args(argv)
    compile_container_locks(
        arguments.source_root,
        arguments.output,
        docker=arguments.docker,
        image=arguments.image,
    )


if __name__ == "__main__":
    main()
