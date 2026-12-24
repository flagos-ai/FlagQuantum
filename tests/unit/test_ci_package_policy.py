import ast
import importlib.util
import io
import re
import tarfile
import zipfile
from pathlib import Path

import pytest
import yaml

from tools.release import verify_distribution_artifacts as distribution_policy
from tools.release.artifact_manifest import main as manifest_main
from tools.release.verify_distribution_artifacts import (
    ALLOWED_WHEEL_PACKAGE_ROOTS,
    REQUIRED_MEMBER_SUFFIXES,
    _allowed_wheel_member,
    _bundled_torch_library,
    _forbidden,
    _is_native_extension,
    _missing_native_extension,
    _missing_required_members,
    artifact_errors,
    artifact_size_report,
    release_matrix_errors,
)

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on Python 3.10 only
    import tomli as tomllib

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]

DIST_INFO = "flagquantum-0.2.0.dist-info"
NATIVE_EXTENSION = "flagquantum/simulation/kernels/native_cpu/_C.abi3.so"
COMPILER_EXTENSION = "flagquantum/compiler/_rust.abi3.so"

RELEASE_WORKFLOW = ROOT / ".github" / "workflows" / "cd.yml"

_PUBLISH_ACTION = "pypa/gh-action-pypi-publish"


def _fake_wheel(
    tmp_path: Path,
    *,
    native_extension: str | None,
    torch_requirement: str = "torch>=2.10,<2.15",
) -> Path:
    """A minimal wheel that satisfies every artifact rule except the extension.

    The checks below are about what the verifier requires of a real build, so
    the fixture is a real archive that the verifier opens rather than a list of
    member names handed to one helper.
    """

    members = [
        "flagquantum/__init__.py",
        COMPILER_EXTENSION,
        "flagquantum/simulation/kernels/native_cpu/adjoint.py",
        f"{DIST_INFO}/licenses/LICENSE",
        *REQUIRED_MEMBER_SUFFIXES,
    ]
    if native_extension is not None:
        members.append(native_extension)
    path = tmp_path / "flagquantum-0.2.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for member in members:
            archive.writestr(member, "")
        archive.writestr(
            f"{DIST_INFO}/METADATA",
            "Metadata-Version: 2.1\nName: flagquantum\n"
            f"Requires-Dist: {torch_requirement}\n"
            'Requires-Dist: tomli>=2.0,<3; python_version < "3.11"\n',
        )
    return path


def test_package_uses_one_dynamic_version_source():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'dynamic = ["version"]' in pyproject
    assert 'version = {attr = "flagquantum.version.__version__"}' in pyproject
    assert '\nversion = "0.1.0"' not in pyproject


def test_ci_python_paths_resolve():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    paths = set(re.findall(r"\bflagquantum/[A-Za-z0-9_./-]+", workflow))
    assert not [path for path in paths if not (ROOT / path).exists()]


def test_ci_install_checks_import_existing_modules():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    snippets = re.findall(r'python -c "([^"\n]+)"', workflow)
    modules = {
        node.module
        for snippet in snippets
        for node in ast.walk(ast.parse(snippet))
        if isinstance(node, ast.ImportFrom)
        and node.module
        and node.module.startswith("flagquantum.")
    }
    assert modules
    for module in modules:
        assert importlib.util.find_spec(module) is not None, module


def test_clean_install_checks_do_not_import_the_checkout() -> None:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    wheel_check = workflow.index("/tmp/fq-wheel/bin/python -c")
    sdist_check = workflow.index("/tmp/fq-sdist/bin/python -c")
    assert workflow.rfind("pushd /tmp", 0, wheel_check) != -1
    assert workflow.rfind("pushd /tmp", 0, sdist_check) > wheel_check


def test_coverage_gate_consumes_the_reference_sdist_native_compiler_test_data() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    package = workflow["jobs"]["package-installed"]
    coverage = workflow["jobs"]["coverage"]
    standalone = next(
        step
        for step in package["steps"]
        if step.get("name") == "Clean-install standalone sdist and run quick start"
    )
    reference = next(
        step
        for step in package["steps"]
        if step.get("name") == "Clean-install reference sdist for coverage"
    )
    measure = next(
        step
        for step in package["steps"]
        if step.get("name") == "Measure native compiler and feedback coverage"
    )
    upload = next(
        step
        for step in package["steps"]
        if step.get("with", {}).get("path") == measure["env"]["COVERAGE_FILE"]
    )
    download = next(
        step
        for step in coverage["steps"]
        if step.get("with", {}).get("name") == upload["with"]["name"]
    )
    assert "package-installed" in coverage["needs"]
    assert "coverage" in measure["if"] and upload["if"] == measure["if"]
    assert standalone["env"].get("FQ_BUILD_UPSTREAM_COMPILER") is None
    assert "/tmp/fq-sdist/bin/python" in standalone["run"]
    assert "verify_installed_rust_compiler.py" in standalone["run"]
    assert "verify_installed_native_compiler.py" not in standalone["run"]
    assert reference["if"] == measure["if"]
    assert reference["env"]["FQ_BUILD_UPSTREAM_COMPILER"] == "1"
    assert "/tmp/fq-reference/bin/python" in reference["run"]
    assert "verify_installed_native_compiler.py" in reference["run"]
    assert "/tmp/fq-reference/bin/python" in measure["run"]
    assert "from flagquantum.compiler import _native_compiler, _rust" in measure["run"]
    assert upload["with"]["include-hidden-files"] is True
    assert upload["with"]["if-no-files-found"] == "error"
    assert download["with"]["digest-mismatch"] == "error"


def test_qec_real_installation_acceptance_is_a_required_package_step() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    jobs = workflow["jobs"]
    producer_steps = jobs["package"]["steps"]
    consumer = jobs["package-qec-installed"]
    steps = consumer["steps"]
    assert "package" in consumer["needs"]
    assert consumer["if"] == (
        "${{ !cancelled() && contains(fromJSON(needs.plan.outputs.jobs || '[]'), "
        "'package-qec-installed') }}"
    )
    assert not consumer.get("continue-on-error", False)
    gate = next(step for step in steps if step.get("id") == "qec-installed")
    assert "if" not in gate and not gate.get("continue-on-error", False)
    assert "tools/release/check_qec_installed_profiles.py" in gate["run"]
    assert "--dist-dir dist" in gate["run"]
    manifest = next(
        step
        for step in producer_steps
        if step.get("name") == "Write checksummed artifact manifest"
    )
    publication = next(
        step
        for step in producer_steps
        if step.get("with", {}).get("name")
        == "flagquantum-distributions-${{ github.sha }}"
    )
    assert producer_steps.index(manifest) < producer_steps.index(publication)
    download = next(
        step
        for step in steps
        if step.get("uses")
        == "actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333"
    )
    assert download["with"] == {
        "digest-mismatch": "error",
        "name": publication["with"]["name"],
        "path": "dist",
    }
    assert steps.index(download) < steps.index(gate)
    assert {"package", "package-qec-installed"} <= set(jobs["ci-complete"]["needs"])
    retained = next(
        step for step in steps if step.get("name") == "Retain installed QEC evidence"
    )
    assert "always()" in retained["if"]


def test_distribution_quarantine_rejects_repo_only_members():
    assert _forbidden("flagquantum/__pycache__/module.pyc")
    assert _forbidden("source/tests/test_api.py")
    assert _forbidden("source/examples/data.parquet")
    assert not _forbidden("flagquantum/core/ir/__init__.py")


def test_distribution_allows_only_flagquantum_package_root() -> None:
    assert ALLOWED_WHEEL_PACKAGE_ROOTS == ("flagquantum/", "flagquantum.libs/")
    assert _allowed_wheel_member("flagquantum/core/ir/__init__.py")
    assert _allowed_wheel_member("flagquantum/ecosystem/qiskit/aer.py")
    assert _allowed_wheel_member("flagquantum.libs/libgomp.so.1")
    assert _allowed_wheel_member("flagquantum-0.2.0.dist-info/METADATA")
    assert not _allowed_wheel_member("unrelated_plugin/__init__.py")


def test_distribution_keeps_pytorch_runtime_libraries_external() -> None:
    assert _bundled_torch_library("flagquantum.libs/libtorch_cpu.so")
    assert _bundled_torch_library("flagquantum.libs/c10.dll")
    assert _bundled_torch_library("flagquantum/.dylibs/libc10.dylib")
    assert not _bundled_torch_library("flagquantum.libs/libgomp.so.1")


def test_distribution_rejects_an_abi_incompatible_torch_requirement(
    tmp_path: Path,
) -> None:
    wheel = _fake_wheel(
        tmp_path,
        native_extension=NATIVE_EXTENSION,
        torch_requirement="torch>=2.5,<2.15",
    )

    assert any("PyTorch 2.10-2.14 range" in error for error in artifact_errors(wheel))


def test_native_extension_uses_only_pytorch_stable_or_header_only_apis() -> None:
    source_root = (
        ROOT / "flagquantum" / "simulation" / "kernels" / "native_cpu" / "csrc"
    )
    sources = tuple(source_root.glob("*.cpp")) + tuple(source_root.glob("*.h"))
    assert sources
    forbidden = ("#include <ATen/", "#include <torch/extension.h>", "at::")

    for source in sources:
        contents = source.read_text(encoding="utf-8")
        assert not [marker for marker in forbidden if marker in contents], source
        torch_headers = re.findall(r"#include <(torch/[^>]+)>", contents)
        assert not [
            header
            for header in torch_headers
            if not header.startswith(("torch/csrc/stable/", "torch/headeronly/"))
        ], source


def test_distribution_requires_runtime_profiles_and_numerical_contract() -> None:
    assert _missing_required_members(REQUIRED_MEMBER_SUFFIXES) == ()
    assert _missing_required_members(
        tuple(
            name
            for name in REQUIRED_MEMBER_SUFFIXES
            if name != "flagquantum/simulation/numerics/double-single-contract.toml"
        )
    ) == ("flagquantum/simulation/numerics/double-single-contract.toml",)


def test_distribution_requires_research_service_modules() -> None:
    required = "flagquantum/algorithms/optimization/_research_execution.py"
    assert required in REQUIRED_MEMBER_SUFFIXES
    assert _missing_required_members(
        tuple(name for name in REQUIRED_MEMBER_SUFFIXES if name != required)
    ) == (required,)


def test_distribution_requires_the_compiled_native_extension(tmp_path) -> None:
    """`setup.py` builds `_C`, so a wheel without it is an incomplete artifact.

    The release path asserts `native_cpu_adjoint_available()` in a separate
    job, and the fix here is that this gate stops the wheel before a gate that
    lives elsewhere has to notice.
    """

    assert (
        artifact_errors(_fake_wheel(tmp_path, native_extension=NATIVE_EXTENSION)) == ()
    )
    errors = artifact_errors(_fake_wheel(tmp_path, native_extension=None))

    assert not _missing_native_extension(("x.so", NATIVE_EXTENSION))
    assert (
        "compiled native extension is missing: flagquantum.simulation.kernels.native_cpu._C"
        in errors
    )


def test_native_extension_members_are_matched_by_directory_and_module_name() -> None:
    assert _is_native_extension(NATIVE_EXTENSION)
    assert _is_native_extension(
        "flagquantum/simulation/kernels/native_cpu/_C.cp310-win_amd64.pyd"
    )
    assert _is_native_extension("flagquantum/simulation/kernels/native_cpu/_C.so")
    assert not _is_native_extension("flagquantum/simulation/kernels/native_cpu/_D.so")
    assert not _is_native_extension(
        "flagquantum/simulation/kernels/native_cpu/adjoint.py"
    )
    assert not _is_native_extension(
        "flagquantum/simulation/kernels/native_cpu/csrc/permutation.cpp"
    )
    assert not _is_native_extension("flagquantum/other/_C.cpython-312-darwin.so")


@pytest.mark.parametrize(
    "retired_member",
    [
        "flagquantum/simulation/native_cpu/_C.abi3.so",
        "flagquantum/simulation/native_cpu/adjoint.py",
    ],
)
def test_distribution_rejects_the_retired_native_cpu_owner(
    tmp_path: Path, retired_member: str
) -> None:
    wheel = _fake_wheel(tmp_path, native_extension=NATIVE_EXTENSION)
    assert artifact_errors(wheel) == ()
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr(retired_member, "")
    assert f"forbidden member: {retired_member}" in artifact_errors(wheel)


@pytest.mark.parametrize("archive_kind", ("wheel", "sdist"))
def test_distribution_rejects_retired_structured_namespace(
    tmp_path: Path, archive_kind: str
) -> None:
    retired = "flagquantum/compiler/_hybrid/model.py"
    if archive_kind == "wheel":
        artifact = _fake_wheel(tmp_path, native_extension=NATIVE_EXTENSION)
        assert artifact_errors(artifact) == ()
        with zipfile.ZipFile(artifact, "a") as archive:
            archive.writestr(retired, "")
        forbidden = retired
    else:
        artifact = tmp_path / "flagquantum-0.2.0.tar.gz"
        members = ("LICENSE", *REQUIRED_MEMBER_SUFFIXES)
        for poisoned in (False, True):
            with tarfile.open(artifact, "w:gz") as archive:
                for member in (*members, *((retired,) if poisoned else ())):
                    archive.addfile(tarfile.TarInfo(f"flagquantum-0.2.0/{member}"))
            if not poisoned:
                assert artifact_errors(artifact) == ()
        forbidden = f"flagquantum-0.2.0/{retired}"
    assert f"forbidden member: {forbidden}" in artifact_errors(artifact)


@pytest.mark.parametrize("archive_kind", ("wheel", "sdist"))
@pytest.mark.parametrize(
    "retired",
    ("flagquantum/core/_gate_methods.py", "flagquantum/core/_composition.py"),
)
def test_distribution_rejects_retired_private_construction_owner(
    tmp_path: Path, archive_kind: str, retired: str
) -> None:
    if archive_kind == "wheel":
        artifact = _fake_wheel(tmp_path, native_extension=NATIVE_EXTENSION)
        assert artifact_errors(artifact) == ()
        with zipfile.ZipFile(artifact, "a") as archive:
            archive.writestr(retired, "")
        forbidden = retired
    else:
        artifact = tmp_path / "flagquantum-0.2.0.tar.gz"
        members = ("LICENSE", *REQUIRED_MEMBER_SUFFIXES)
        for poisoned in (False, True):
            with tarfile.open(artifact, "w:gz") as archive:
                for member in (*members, *((retired,) if poisoned else ())):
                    archive.addfile(tarfile.TarInfo(f"flagquantum-0.2.0/{member}"))
            if not poisoned:
                assert artifact_errors(artifact) == ()
        forbidden = f"flagquantum-0.2.0/{retired}"
    assert f"forbidden member: {forbidden}" in artifact_errors(artifact)


def test_release_matrix_requires_every_supported_wheel_and_one_sdist(
    tmp_path: Path,
) -> None:
    platforms = (
        "manylinux_2_28_x86_64",
        "macosx_11_0_arm64",
        "win_amd64",
    )
    artifacts = tuple(
        tmp_path / f"flagquantum-0.2.0-cp310-abi3-{platform}.whl"
        for platform in platforms
    ) + (tmp_path / "flagquantum-0.2.0.tar.gz",)

    assert release_matrix_errors(artifacts) == ()
    errors = release_matrix_errors(artifacts[1:])
    assert "release wheel is missing: cp310 manylinux_x86_64" in errors


def test_project_description_matches_the_readme_positioning() -> None:
    """PyPI shows this line, so it must not drift away from the README."""

    description = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["description"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert description == (
        "A PyTorch-first framework for differentiable quantum computing and quantum AI."
    )
    assert description in readme


def test_artifact_manifest_records_checksum(tmp_path):
    artifact = tmp_path / "sample.whl"
    artifact.write_bytes(b"flagquantum")
    output = tmp_path / "manifest.json"

    assert manifest_main(["--output", str(output), str(artifact)]) == 0
    text = output.read_text(encoding="utf-8")
    assert "flagquantum_artifact_manifest_v1" in text
    assert "sample.whl" in text
    assert "sha256" in text


def _publishing_job() -> dict[str, object]:
    """The one job that uploads to PyPI."""

    document = yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    jobs = document["jobs"]
    publishing = [
        job
        for job in jobs.values()
        if any(
            isinstance(step, dict)
            and str(step.get("uses", "")).startswith(_PUBLISH_ACTION)
            for step in job["steps"]
        )
    ]
    assert len(publishing) == 1, "exactly one job may publish to PyPI"
    return publishing[0]


def test_the_release_verifies_the_artifact_it_publishes() -> None:
    """The publisher downloads and verifies the complete matrix before upload."""

    job = _publishing_job()
    steps = job["steps"]
    commands = [str(step.get("run", "")) for step in steps]
    assert set(job["needs"]) == {"build-sdist", "build-wheels", "check-cuda-wheel"}

    publication = next(
        index
        for index, step in enumerate(steps)
        if str(step.get("uses", "")).startswith(_PUBLISH_ACTION)
    )
    download = next(
        index
        for index, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/download-artifact")
    )
    verification = next(
        index
        for index, command in enumerate(commands)
        if "verify_distribution_artifacts.py --release-matrix dist" in command
    )
    assert download < verification < publication


def test_only_linux_release_wheels_receive_cuda_kernels() -> None:
    jobs = yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    build = jobs["build-cuda-kernels"]
    wheels = jobs["build-wheels"]
    check = jobs["check-cuda-wheel"]
    for job in (build, check):
        assert "flagquantum-a100" in job["runs-on"]
        assert job["permissions"] == {"contents": "read"}
        assert job["steps"][0]["with"]["persist-credentials"] is False
    assert build["needs"] == "validate"
    assert "--kind all --include-sm90" in build["steps"][-2]["run"]
    assert wheels["needs"] == "build-cuda-kernels"
    download = next(
        step for step in wheels["steps"] if "download-artifact" in step.get("uses", "")
    )
    assert download["if"] == "matrix.artifact == 'manylinux-x86_64'"
    assert download["with"]["name"] == build["steps"][-1]["with"]["name"]
    assert download["with"]["path"].endswith("/statevector/_cuda_aot")
    assert check["needs"] == "build-wheels"
    assert check["steps"][1]["with"]["name"] == "flagquantum-release-manylinux-x86_64"
    assert "check_cuda_wheel.py" in check["steps"][-1]["run"]


def test_release_builds_the_supported_platform_and_interpreter_matrix() -> None:
    document = yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    job = document["jobs"]["build-wheels"]
    platforms = {
        (entry["os"], entry["artifact"])
        for entry in job["strategy"]["matrix"]["include"]
    }

    assert platforms == {
        ("ubuntu-22.04", "manylinux-x86_64"),
        ("macos-15", "macos-arm64"),
        ("windows-2022", "windows-amd64"),
    }
    assert job["strategy"]["max-parallel"] <= 4
    assert any(
        str(step.get("uses", "")).startswith("pypa/cibuildwheel@")
        for step in job["steps"]
    )


@pytest.mark.parametrize("wheel", [True, False])
def test_distribution_size_budget_boundary(tmp_path, monkeypatch, wheel) -> None:
    assert distribution_policy.MAX_WHEEL_BYTES == 20_000_000
    if wheel:
        artifact = _fake_wheel(tmp_path, native_extension=NATIVE_EXTENSION)
        setting = "MAX_WHEEL_BYTES"
    else:
        artifact = tmp_path / "flagquantum-0.4.0.tar.gz"
        with tarfile.open(artifact, "w:gz") as archive:
            for name in (*REQUIRED_MEMBER_SUFFIXES, "LICENSE"):
                payload = b"fixture"
                entry = tarfile.TarInfo(name)
                entry.size = len(payload)
                archive.addfile(entry, io.BytesIO(payload))
        setting = "MAX_SDIST_BYTES"
    size = artifact.stat().st_size
    monkeypatch.setattr(distribution_policy, setting, size)
    assert artifact_errors(artifact) == ()
    assert f"budget {size}" in artifact_size_report(artifact)
    monkeypatch.setattr(distribution_policy, setting, size - 1)
    assert artifact_errors(artifact) == (
        f"artifact size {size} bytes exceeds budget {size - 1} bytes",
    )


def test_incremental_build_removes_retired_python_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from setuptools import Distribution
    from setuptools.command.build_py import build_py

    # Load the real command without executing setup() or building extensions.
    tree = ast.parse((ROOT / "setup.py").read_text())
    command = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_BuildPython"
    )
    namespace = {
        "build_py": build_py,
        "Path": Path,
        "_BUILD_EMBEDDED_STIM": False,
        "_BUILD_RUST_COMPILER": False,
        "_BUILD_TN_RUST": False,
        "_BUILD_UPSTREAM_COMPILER": False,
    }
    exec(
        compile(ast.Module(body=[command], type_ignores=[]), "setup.py", "exec"),
        namespace,
    )
    monkeypatch.chdir(tmp_path)
    package = tmp_path / "flagquantum"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "current.py").write_text("value = 7\n")
    (package / "resource.json").write_text("{}")
    built = tmp_path / "build" / "flagquantum"
    built.mkdir(parents=True)
    (built / "retired.py").write_text("obsolete = True\n")
    native = built / "_C.abi3.so"
    native.write_bytes(b"native sentinel")
    distribution = Distribution(
        {
            "packages": ["flagquantum"],
            "package_data": {"flagquantum": ["*.json"]},
        }
    )
    distribution.script_name = "setup.py"
    builder = namespace["_BuildPython"](distribution)
    builder.ensure_finalized()
    builder.build_lib = str(tmp_path / "build")
    builder.run()
    assert not (built / "retired.py").exists()
    assert (built / "current.py").read_bytes() == (package / "current.py").read_bytes()
    assert (built / "resource.json").read_text() == "{}"
    assert native.read_bytes() == b"native sentinel"
