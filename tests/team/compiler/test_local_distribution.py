"""Guard the default distribution boundary independently of the build machine."""

from pathlib import Path

import pytest

from tools.architecture.check_dependency_policy import load_toml
from tools.release.verify_distribution_artifacts import standalone_compiler_errors

pytestmark = pytest.mark.unit
_ROOT = Path(__file__).resolve().parents[3]


def test_independent_crate_and_release_defaults() -> None:
    environment = load_toml(_ROOT / "pyproject.toml")["tool"]["cibuildwheel"][
        "environment"
    ]
    assert environment["FQ_BUILD_RUST_COMPILER"] == "1"
    assert environment["FQ_BUILD_UPSTREAM_COMPILER"] == "0"
    lock = load_toml(_ROOT / "flagquantum/compiler/rust/Cargo.lock")
    assert not any(package["name"].startswith("qiskit-") for package in lock["package"])


def test_setup_defaults_to_the_standalone_compiler() -> None:
    setup = (_ROOT / "setup.py").read_text(encoding="utf-8")
    assert 'os.environ.get("FQ_BUILD_UPSTREAM_COMPILER", "0") == "1"' in setup


def test_reference_engine_stays_outside_the_runtime_package() -> None:
    assert not (_ROOT / "flagquantum/compiler/native_pipeline/Cargo.toml").exists()
    assert (_ROOT / "tools/reference/native_pipeline/Cargo.toml").is_file()


def test_standalone_wheel_accepts_only_the_independent_compiler_extension() -> None:
    members = (
        "flagquantum/compiler/__init__.py",
        "flagquantum/compiler/_rust.abi3.so",
    )
    assert standalone_compiler_errors(members) == ()


@pytest.mark.parametrize(
    ("member", "message"),
    [
        (
            "flagquantum/compiler/native_pipeline/src/lib.rs",
            "native pipeline member",
        ),
        (
            "flagquantum-0.4.0.dist-info/licenses/"
            "tools/reference/native_pipeline/LICENSE",
            "native pipeline member",
        ),
        (
            "tools/reference/native_pipeline/vendor/qiskit/crates/circuit/src/lib.rs",
            "vendored Qiskit member",
        ),
        ("flagquantum/compiler/rust/src/lib.rs", "Rust source member"),
        ("flagquantum/compiler/rust/Cargo.toml", "Cargo metadata"),
        ("flagquantum/compiler/_native_compiler.abi3.so", "reference compiler"),
    ],
)
def test_standalone_wheel_rejects_reference_compiler_members(
    member: str, message: str
) -> None:
    errors = standalone_compiler_errors(("flagquantum/compiler/_rust.abi3.so", member))
    assert any(message in error for error in errors)


def test_standalone_wheel_requires_the_independent_compiler_extension() -> None:
    errors = standalone_compiler_errors(("flagquantum/compiler/pipeline.py",))
    assert errors == (
        "standalone Rust compiler extension is missing: flagquantum.compiler._rust",
    )
