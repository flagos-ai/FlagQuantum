"""Fail when built distributions contain repository-only or generated files."""

from __future__ import annotations

import argparse
import email
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

FORBIDDEN_PARTS = {
    "__pycache__",
    ".pytest_cache",
    ".fq_jax_cache",
    "tests",
    "benchmarks",
    "examples",
    "datasets",
}
FORBIDDEN_SUFFIXES = {
    ".pyc",
    ".parquet",
    ".ipynb",
    ".onnx",
    ".ckpt",
    ".safetensors",
    ".pt",
    ".pth",
}
# The integrated register compiler, synthesis sources, and native optimizer
# produce a larger release payload. Keep a bounded growth budget while allowing
# platform-specific debug and exception metadata in the compressed wheel.
MAX_WHEEL_BYTES = 20_000_000
MAX_SDIST_BYTES = 8_000_000
ALLOWED_WHEEL_PACKAGE_ROOTS = ("flagquantum/", "flagquantum.libs/")
FORBIDDEN_BUNDLED_TORCH_LIBRARIES = (
    "c10.dll",
    "libc10",
    "libtorch",
    "torch.dll",
    "torch_cpu.dll",
    "torch_python.dll",
)
SUPPORTED_TORCH_REQUIREMENTS = {
    "torch>=2.10,<2.15",
    "torch<2.15,>=2.10",
}
RELEASE_PYTHON_TAG = "cp310"
RELEASE_ABI_TAG = "abi3"
RELEASE_PLATFORMS = (
    "manylinux_x86_64",
    "macos_arm64",
    "windows_amd64",
)
# `setup.py` declares the `flagquantum.simulation.kernels.native_cpu._C` extension
# unconditionally, and `ci.yml` installs the built wheel and asserts
# `native_cpu_adjoint_available()`. The required member list named the package
# resources a wheel must carry but not this module, so a wheel that lost it was
# reported as verified and the loss surfaced as an import error in the next
# step instead of as a verdict about the artifact.
#
# The member name carries the interpreter and platform tags, so it cannot be
# listed as a fixed suffix the way the JSON and TOML resources are. The sdist
# ships the `csrc` sources instead and builds the module from them, where a
# missing source fails the build itself.
NATIVE_EXTENSION_DIRECTORY = "flagquantum/simulation/kernels/native_cpu/"
NATIVE_EXTENSION_SUFFIXES = (".so", ".pyd")
COMPILER_EXTENSION_DIRECTORY = "flagquantum/compiler/"
COMPILER_EXTENSION_SUFFIXES = (".so", ".pyd")
REQUIRED_MEMBER_SUFFIXES = (
    "flagquantum/drawer/_assets/resource_flame_graph.pl",
    "flagquantum/drawer/_assets/resource_flame_graph.metadata",
    "flagquantum/drawer/_assets/licenses/cddl-1.0.txt",
    "flagquantum/algorithms/optimization/_research_capabilities.py",
    "flagquantum/algorithms/optimization/_research_execution.py",
    "flagquantum/algorithms/optimization/_research_evidence_shape.py",
    "flagquantum/algorithms/optimization/_research_options.py",
    "flagquantum/algorithms/optimization/_research_schemas.py",
    "flagquantum/simulation/numerics/double-single-contract.toml",
    "flagquantum/runtime/profiles/split_real_imag_statevector_p0.json",
    "flagquantum/runtime/profiles/split_real_imag_statevector_p1.json",
    "flagquantum/runtime/profiles/split_real_imag_statevector_p2_precision.json",
    "flagquantum/runtime/profiles/split_real_imag_statevector_p3_double_single.json",
    "flagquantum/runtime/profiles/split_real_imag_statevector_p4_device_double_single.json",
    "flagquantum/runtime/profiles/statevector_local_p0.json",
)


def _is_native_extension(member: str) -> bool:
    """Whether `member` is the compiled `_C` module `setup.py` builds.

    The extension's filename is `_C.<tag>.so` on Linux and macOS and
    `_C.<tag>.pyd` on Windows, so the directory and the module name are checked
    and the platform tag between them is accepted as it comes.
    """

    path = PurePosixPath(member)
    return (
        path.parent.as_posix() + "/" == NATIVE_EXTENSION_DIRECTORY
        and path.suffix in NATIVE_EXTENSION_SUFFIXES
        and (path.stem == "_C" or path.name.startswith("_C."))
    )


def _is_compiler_extension(member: str) -> bool:
    """Whether `member` is the standalone Rust compiler extension."""

    path = PurePosixPath(member)
    return (
        path.parent.as_posix() + "/" == COMPILER_EXTENSION_DIRECTORY
        and path.suffix in COMPILER_EXTENSION_SUFFIXES
        and (path.stem == "_rust" or path.name.startswith("_rust."))
    )


def standalone_compiler_errors(members: tuple[str, ...]) -> tuple[str, ...]:
    """Validate the compiler boundary inside a built wheel.

    The source distribution intentionally retains the reference implementation
    for conformance work. The wheel is the standalone runtime artifact and must
    carry only the independently implemented Rust extension.
    """

    errors: list[str] = []
    for member in members:
        path = PurePosixPath(member)
        normalized = f"/{member}"
        if "native_pipeline" in path.parts:
            errors.append(f"native pipeline member is forbidden in wheel: {member}")
        if "/vendor/qiskit/" in normalized:
            errors.append(f"vendored Qiskit member is forbidden in wheel: {member}")
        if member.startswith("flagquantum/compiler/rust/") and path.suffix == ".rs":
            errors.append(f"Rust source member is forbidden in wheel: {member}")
        if path.name in {"Cargo.toml", "Cargo.lock"}:
            errors.append(f"Cargo metadata is forbidden in wheel: {member}")
        if path.name == "_native_compiler" or path.name.startswith("_native_compiler."):
            errors.append(f"reference compiler extension is forbidden: {member}")
    if not any(_is_compiler_extension(member) for member in members):
        errors.append(
            "standalone Rust compiler extension is missing: flagquantum.compiler._rust"
        )
    return tuple(errors)


def _members(path: Path) -> tuple[str, ...]:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            return tuple(archive.namelist())
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            return tuple(member.name for member in archive.getmembers())
    return ()


def _forbidden(member: str) -> bool:
    path = Path(member)
    return (
        bool(FORBIDDEN_PARTS.intersection(path.parts))
        or path.suffix in FORBIDDEN_SUFFIXES
        or "/flagquantum/simulation/native_cpu/" in f"/{member}"
        or "/flagquantum/compiler/_hybrid/" in f"/{member}"
        or f"/{member}".endswith(
            (
                "/flagquantum/core/_gate_methods.py",
                "/flagquantum/core/_composition.py",
            )
        )
    )


def _missing_required_members(members: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        suffix
        for suffix in REQUIRED_MEMBER_SUFFIXES
        if not any(member.endswith(suffix) for member in members)
    )


def _missing_native_extension(members: tuple[str, ...]) -> bool:
    return not any(_is_native_extension(member) for member in members)


def _wheel_metadata(path: Path) -> tuple[str, ...]:
    with zipfile.ZipFile(path) as archive:
        metadata_name = next(
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        message = email.message_from_bytes(archive.read(metadata_name))
    return tuple(message.get_all("Requires-Dist", ()))


def _allowed_wheel_member(name: str) -> bool:
    return name.startswith(ALLOWED_WHEEL_PACKAGE_ROOTS) or ".dist-info/" in name


def _bundled_torch_library(name: str) -> bool:
    filename = PurePosixPath(name).name.lower()
    return any(marker in filename for marker in FORBIDDEN_BUNDLED_TORCH_LIBRARIES)


def _release_wheel_target(path: Path) -> tuple[str, str] | None:
    """Return the supported interpreter and platform represented by a wheel."""

    fields = path.name.removesuffix(".whl").split("-")
    if len(fields) < 5:
        return None
    interpreter, abi, platform_field = fields[-3:]
    if interpreter != RELEASE_PYTHON_TAG or abi != RELEASE_ABI_TAG:
        return None
    platforms = platform_field.split(".")
    if "manylinux_2_28_x86_64" in platforms:
        platform = "manylinux_x86_64"
    elif any(tag.startswith("macosx_") and tag.endswith("_arm64") for tag in platforms):
        platform = "macos_arm64"
    elif "win_amd64" in platforms:
        platform = "windows_amd64"
    else:
        return None
    return interpreter, platform


def release_matrix_errors(paths: tuple[Path, ...]) -> tuple[str, ...]:
    """Require one sdist and one wheel for every supported release target."""

    errors: list[str] = []
    sdists = [path for path in paths if path.name.endswith(".tar.gz")]
    if len(sdists) != 1:
        errors.append(f"release must contain exactly one sdist, found {len(sdists)}")

    expected = {(RELEASE_PYTHON_TAG, platform) for platform in RELEASE_PLATFORMS}
    targets: dict[tuple[str, str], list[str]] = {}
    for path in (candidate for candidate in paths if candidate.suffix == ".whl"):
        target = _release_wheel_target(path)
        if target is None:
            errors.append(f"unsupported release wheel tag: {path.name}")
            continue
        targets.setdefault(target, []).append(path.name)
    for target in sorted(expected - targets.keys()):
        errors.append(f"release wheel is missing: {target[0]} {target[1]}")
    for target, names in sorted(targets.items()):
        if len(names) != 1:
            errors.append(
                f"release wheel target {target[0]} {target[1]} has {len(names)} files"
            )
    return tuple(errors)


def artifact_size_budget(path: Path) -> int:
    """Return the compressed-size budget for a built distribution."""
    return MAX_WHEEL_BYTES if path.suffix == ".whl" else MAX_SDIST_BYTES


def artifact_size_report(path: Path) -> str:
    """Describe size and the largest members to make growth reviewable."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            sizes = [(entry.filename, entry.file_size) for entry in archive.infolist()]
    else:
        with tarfile.open(path, "r:gz") as archive:
            sizes = [(entry.name, entry.size) for entry in archive if entry.isfile()]
    largest = sorted(sizes, key=lambda item: (-item[1], item[0]))[:5]
    return (
        f"{path.name}: {path.stat().st_size} compressed bytes; "
        f"budget {artifact_size_budget(path)}; largest uncompressed members: "
        + ", ".join(f"{name} ({size})" for name, size in largest)
    )


def artifact_errors(path: Path) -> tuple[str, ...]:
    members = _members(path)
    errors = [f"forbidden member: {name}" for name in members if _forbidden(name)]
    errors.extend(
        f"required package resource is missing: {name}"
        for name in _missing_required_members(members)
    )
    budget = artifact_size_budget(path)
    if path.stat().st_size > budget:
        errors.append(
            f"artifact size {path.stat().st_size} bytes exceeds budget {budget} bytes"
        )
    if not any(Path(name).name.startswith("LICENSE") for name in members):
        errors.append("license file is missing")
    if path.suffix == ".whl":
        invalid_roots = [name for name in members if not _allowed_wheel_member(name)]
        errors.extend(f"unexpected wheel member: {name}" for name in invalid_roots)
        errors.extend(standalone_compiler_errors(members))
        errors.extend(
            f"PyTorch runtime library must remain external: {name}"
            for name in members
            if _bundled_torch_library(name)
        )
        if _missing_native_extension(members):
            errors.append(
                "compiled native extension is missing: "
                "flagquantum.simulation.kernels.native_cpu._C"
            )
        core_requirements = tuple(
            requirement
            for requirement in _wheel_metadata(path)
            if "extra ==" not in requirement
        )
        torch_requirements = tuple(
            requirement
            for requirement in core_requirements
            if requirement.lower().startswith("torch")
        )
        tomli_requirements = tuple(
            requirement
            for requirement in core_requirements
            if requirement.lower().startswith("tomli")
        )
        if (
            len(torch_requirements) != 1
            or len(tomli_requirements) != 1
            or len(core_requirements) != 2
        ):
            errors.append(
                "core dependencies must contain torch and the Python 3.10 tomli "
                f"compatibility dependency, got {core_requirements}"
            )
        elif torch_requirements[0].replace(" ", "") not in SUPPORTED_TORCH_REQUIREMENTS:
            errors.append(
                "wheel must require the supported PyTorch 2.10-2.14 range, "
                f"got {torch_requirements[0]!r}"
            )
        elif not (
            "python_version" in tomli_requirements[0]
            and "3.11" in tomli_requirements[0]
        ):
            errors.append(
                "tomli must be conditional on Python versions below 3.11, "
                f"got {tomli_requirements[0]!r}"
            )
    return tuple(errors)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-matrix", action="store_true")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    artifacts = tuple(sorted(args.directory.glob("*.whl"))) + tuple(
        sorted(args.directory.glob("*.tar.gz"))
    )
    if not artifacts:
        parser.error(f"no wheel or sdist found in {args.directory}")
    for path in artifacts:
        print(artifact_size_report(path))
    violations = {path.name: artifact_errors(path) for path in artifacts}
    violations = {name: members for name, members in violations.items() if members}
    matrix_errors = release_matrix_errors(artifacts) if args.release_matrix else ()
    if violations:
        for name, members in violations.items():
            print(f"{name}: artifact errors: {members}")
    for error in matrix_errors:
        print(f"release matrix error: {error}")
    if violations or matrix_errors:
        return 1
    print(f"verified {len(artifacts)} distribution artifacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
