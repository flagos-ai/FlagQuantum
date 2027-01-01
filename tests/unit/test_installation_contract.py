import contextlib
import json
import os
import platform
import re
import shlex
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import setuptools
import torch
import yaml
from setuptools.dist import Distribution
from torch.utils.cpp_extension import BuildExtension

from tools.architecture.check_dependency_policy import load_toml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
CPU_TORCH_INDEX = "https://download.pytorch.org/whl/cpu"


def _workflow(path: str) -> dict[str, Any]:
    document = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


def _run_commands(job: dict[str, Any]) -> list[str]:
    commands = []
    for step in job["steps"]:
        if not isinstance(step, dict):
            continue
        if "run" in step:
            commands.append(str(step["run"]))
        elif step.get("uses") == "./.github/actions/install-cpu-torch":
            action = _workflow(".github/actions/install-cpu-torch/action.yml")
            commands.extend(_run_commands(action["runs"]))
    return commands


def test_readme_avoids_implicit_accelerator_resolution() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    cpu_torch = readme.index(CPU_TORCH_INDEX)
    cpu_install = readme.index("python -m pip install flagquantum", cpu_torch)

    assert cpu_torch < cpu_install
    assert "downloads about 200 MB" in readme
    assert "CONTRIBUTING.md" in readme


def test_contributor_install_reuses_the_selected_torch() -> None:
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")

    assert CPU_TORCH_INDEX in contributing
    assert "python -m pip install --no-build-isolation -e '.[dev]'" in contributing


def _editable_installs(commands: list[str]) -> list[tuple[int, list[str]]]:
    """Find literal pip installs without confusing shell file checks with -e."""
    installs: list[tuple[int, list[str]]] = []
    for index, command in enumerate(commands):
        for line in command.replace("\\\n", " ").splitlines():
            if not re.search(r"\bpip(?:\d+(?:\.\d+)*)?\s+install\b", line):
                continue
            lexer = shlex.shlex(line, posix=True, punctuation_chars=";&|")
            lexer.whitespace_split = True
            segments: list[list[str]] = [[]]
            for word in lexer:
                if word and all(character in ";&|" for character in word):
                    segments.append([])
                else:
                    segments[-1].append(word)
            for words in segments:
                while words and (
                    words[0] in ("env", "exec", "command", "then", "do")
                    or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", words[0])
                ):
                    words = words[1:]
                if not words:
                    continue
                executable = Path(words[0]).name
                if re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", executable) and words[
                    1:4
                ] == ["-m", "pip", "install"]:
                    arguments = words[4:]
                elif re.fullmatch(r"pip(?:\d+(?:\.\d+)*)?", executable) and words[
                    1:2
                ] == ["install"]:
                    arguments = words[2:]
                else:
                    continue
                if any(
                    word in ("-e", "--editable") or word.startswith("--editable=")
                    for word in arguments
                ):
                    installs.append((index, arguments))
    return installs


def test_ci_editable_installs_reuse_the_cpu_torch_environment() -> None:
    workflow = _workflow(".github/workflows/ci.yml")

    for name, job in workflow["jobs"].items():
        commands = _run_commands(job)
        editable = _editable_installs(commands)
        if not editable:
            continue

        assert all(
            "--no-build-isolation" in arguments for _, arguments in editable
        ), name
        assert any(CPU_TORCH_INDEX in command for command in commands), name
        cpu_install = next(
            index
            for index, command in enumerate(commands)
            if CPU_TORCH_INDEX in command
        )
        project_install = editable[0][0]
        assert cpu_install < project_install, name


@pytest.mark.parametrize(
    ("command", "valid"),
    [
        ('test ! -e "$previous"\nif [ -e "$source" ]; then echo ready; fi', True),
        ("python -m pip install --no-build-isolation -e .", True),
        ("python -m pip install -e .", False),
        ("pip install --no-build-isolation -e .\npip install -e other", False),
        ("pip install --no-build-isolation -e . && pip install -e other", False),
        ("python3 -m pip install --no-build-isolation --editable=.", True),
        ("pip install --editable .", False),
        ("python -m pip install \\\n --no-build-isolation -e .", True),
        ("echo 'pip install -e example'\npip install --no-build-isolation -e .", True),
    ],
)
def test_editable_policy_recognizes_install_invocations(
    monkeypatch: pytest.MonkeyPatch, command: str, valid: bool
) -> None:
    def workflow(path: str) -> dict[str, object]:
        return {
            "jobs": {
                "fixture": {
                    "steps": [
                        {
                            "run": f"python -m pip install torch --index-url {CPU_TORCH_INDEX}"
                        },
                        {"run": command},
                    ]
                }
            }
        }

    monkeypatch.setattr(sys.modules[__name__], "_workflow", workflow)
    if valid:
        test_ci_editable_installs_reuse_the_cpu_torch_environment()
    else:
        with pytest.raises(AssertionError, match="fixture"):
            test_ci_editable_installs_reuse_the_cpu_torch_environment()


def test_editable_policy_keeps_torch_installation_before_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def workflow(path: str) -> dict[str, object]:
        return {
            "jobs": {
                "fixture": {
                    "steps": [
                        {"run": "python -m pip install --no-build-isolation -e ."},
                        {
                            "run": f"python -m pip install torch --index-url {CPU_TORCH_INDEX}"
                        },
                    ]
                }
            }
        }

    monkeypatch.setattr(sys.modules[__name__], "_workflow", workflow)
    with pytest.raises(AssertionError, match="fixture"):
        test_ci_editable_installs_reuse_the_cpu_torch_environment()


def test_ci_measures_a_bounded_cold_cpu_install() -> None:
    workflow = _workflow(".github/workflows/ci.yml")
    package = workflow["jobs"]["package-installed"]
    steps = package["steps"]
    measured = [
        step
        for step in steps
        if isinstance(step, dict) and "Cold-install CPU wheel" in step.get("name", "")
    ]

    assert len(measured) == 1
    step = measured[0]
    assert step["timeout-minutes"] <= 5
    assert step["env"]["PIP_CACHE_DIR"].startswith("/tmp/")
    assert "GITHUB_STEP_SUMMARY" in step["run"]

    commands = "\n".join(_run_commands(package))
    assert "torch>=2.10,<2.11" in commands
    assert "torch>=2.13,<2.14" in commands


def test_release_build_reuses_the_validated_torch_environment() -> None:
    workflow = _workflow(".github/workflows/cd.yml")
    validate_commands = _run_commands(workflow["jobs"]["validate"])
    sdist_commands = _run_commands(workflow["jobs"]["build-sdist"])

    editable = next(command for command in validate_commands if " -e " in command)
    build = next(command for command in sdist_commands if "python -m build" in command)

    assert CPU_TORCH_INDEX in "\n".join(validate_commands + sdist_commands)
    assert "torch>=2.13,<2.14" in "\n".join(validate_commands)
    assert "torch>=2.10,<2.11" in "\n".join(sdist_commands)
    assert "--no-build-isolation" in editable
    assert "--no-isolation" in build


def test_release_wheel_jobs_provision_the_artifact_verifier() -> None:
    workflow = _workflow(".github/workflows/cd.yml")
    steps = workflow["jobs"]["build-wheels"]["steps"]

    setup_python = [
        step
        for step in steps
        if str(step.get("uses", "")).startswith("actions/setup-python")
    ]
    assert len(setup_python) == 1
    assert setup_python[0]["with"]["python-version"] == "3.12"

    verify = next(step for step in steps if step.get("name") == "Verify wheel contents")
    assert verify["run"].startswith("python ")


def test_pull_request_ci_builds_native_release_wheels() -> None:
    workflow = _workflow(".github/workflows/ci.yml")
    job = workflow["jobs"]["release-wheel-platform"]
    matrix = job["strategy"]["matrix"]["include"]

    assert {
        (entry["os"], entry["artifact"], entry["identifier"]) for entry in matrix
    } == {
        ("macos-15", "macos-arm64", "cp310-macosx_arm64"),
        ("windows-2022", "windows-amd64", "cp310-win_amd64"),
    }
    assert any(
        str(step.get("uses", "")).startswith("pypa/cibuildwheel@")
        for step in job["steps"]
    )
    assert any(
        step.get("run")
        == "python tools/release/verify_distribution_artifacts.py wheelhouse"
        for step in job["steps"]
    )


def test_release_validation_lanes_are_parallel_and_dependency_complete() -> None:
    workflow = _workflow(".github/workflows/cd.yml")
    validate = workflow["jobs"]["validate"]
    matrix = validate["strategy"]["matrix"]
    lanes = matrix["include"]

    tiers = (
        ("pr-default", ""),
        ("pr-runtime", "--plan-shard"),
        ("pr-distributed", ""),
    )
    buckets = [0, 1, 2, 3, 6, 7]
    assert lanes == [
        {
            "tier": tier,
            "plan-shard": plan_shard,
            "shard": shard,
            "hosted-bucket": buckets[shard],
        }
        for tier, plan_shard in tiers
        for shard in range(6)
    ]
    assert workflow["env"]["RELEASE_VALIDATION_PROFILE"] == "coverage"
    assert validate["strategy"]["fail-fast"] is False
    assert validate["timeout-minutes"] >= 75
    browser = next(
        step
        for step in validate["steps"]
        if "FLAGQUANTUM_CHROME=" in step.get("run", "")
    )
    assert browser["if"] == "matrix.tier == 'pr-runtime'"
    assert "command -v google-chrome || command -v chromium" in browser["run"]
    assert (
        validate["concurrency"]["group"] == "flagquantum-gh-${{ matrix.hosted-bucket }}"
    )

    install = next(
        step
        for step in validate["steps"]
        if step.get("name") == "Install release candidate dependencies"
    )
    assert "docker/ci/profiles.json" in install["run"]
    assert 'os.environ["RELEASE_VALIDATION_PROFILE"]' in install["run"]
    profile = json.loads(
        (ROOT / "docker" / "ci" / "profiles.json").read_text(encoding="utf-8")
    )["coverage"]
    assert {"dev", "jax", "cirq", "braket", "pennylane"} <= set(profile)

    commands = "\n".join(_run_commands(validate))
    assert "-e tools/validation" in commands
    assert "-e benchmarks" in commands
    validation = next(
        step
        for step in validate["steps"]
        if step.get("name") == "Run ${{ matrix.tier }} release validation shard"
    )
    assert validation["env"]["PYTEST_ADDOPTS"] == "-n 4 --dist=worksteal"
    assert validation["env"]["OMP_NUM_THREADS"] == "1"
    assert validation["env"]["MKL_NUM_THREADS"] == "1"
    assert validation["env"]["OPENBLAS_NUM_THREADS"] == "1"
    assert "--shard-count 6" in validation["run"]
    assert "--shard-index ${{ matrix.shard }}" in validation["run"]
    assert "${{ matrix.plan-shard }}" in validation["run"]

    for job_name in ("validate", "build-sdist", "build-wheels", "publish"):
        checkout = next(
            step
            for step in workflow["jobs"][job_name]["steps"]
            if str(step.get("uses", "")).startswith("actions/checkout")
        )
        assert checkout["with"]["ref"] == "${{ env.RELEASE_REF }}"


def test_cibuildwheel_builds_one_abi3_wheel_against_the_stable_torch_abi() -> None:
    configuration = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert 'build = "cp310-*"' in configuration
    assert "torch>=2.10,<2.11" in configuration
    assert "torch>=2.14,<2.15" in configuration
    assert "torch==2.5.*" not in configuration
    assert "manylinux_2_28" in configuration
    assert "delocate-wheel" in configuration
    assert "--ignore-missing-dependencies" in configuration
    assert "delvewheel repair" in configuration

    setup_configuration = (ROOT / "setup.py").read_text(encoding="utf-8")
    assert 'extra_compile_args={"cxx": CPP_FLAGS}' in setup_configuration
    assert '"/std:c++17"' in setup_configuration
    assert '["/openmp:experimental"]' in setup_configuration
    assert "py_limited_api=True" in setup_configuration
    assert '"py_limited_api": "cp310"' in setup_configuration
    assert 'os.environ.get("CL", "")' in setup_configuration
    assert 'os.environ["CL"] =' in setup_configuration
    assert "_configure_msvc_environment()" in setup_configuration


def test_one_wheel_is_loaded_on_the_older_runtime_minors() -> None:
    workflow = _workflow(".github/workflows/ci.yml")
    step = next(
        item
        for item in workflow["jobs"]["package-installed"]["steps"]
        if item.get("name") == "Verify one wheel on older PyTorch runtimes"
    )
    command = step["run"]
    assert "for version in 2.10 2.11 2.12" in command
    assert "pip install dist/*.whl" in command
    assert "native_cpu_adjoint_available()" in command
    assert "cd /tmp" in command
    assert step["timeout-minutes"] >= 10


def test_build_backend_supports_spdx_license_metadata() -> None:
    project = load_toml(ROOT / "pyproject.toml")
    assert (
        project["project"]["license"] == "Apache-2.0 AND MIT AND LPPL-1.3c AND CDDL-1.0"
    )
    assert project["project"]["license-files"] == [
        "LICENSE",
        "NOTICE",
        "flagquantum/drawer/tex/licenses/*.txt",
        "flagquantum/drawer/_assets/licenses/*.txt",
        "third_party/openfermion/LICENSE",
        "third_party/openfermion/NOTICE",
        "flagquantum/qec/decoders/csrc/vendor/pymatching-2.4.0/LICENSE",
        "flagquantum/simulation/stabilizer/csrc/vendor/stim-1.16.0/LICENSE",
    ]
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "include tools/reference/native_pipeline/LICENSE" in manifest
    assert "graft tools/reference/native_pipeline/vendor/qiskit" in manifest
    package_data = project["tool"]["setuptools"]["package-data"]["flagquantum"]
    assert "drawer/_assets/*.pl" in package_data
    assert "drawer/_assets/*.metadata" in package_data
    assert "drawer/_assets/licenses/*.txt" in package_data
    assert "setuptools>=77.0.3" in project["build-system"]["requires"]


def test_native_extension_avoids_compiler_specific_bit_builtins() -> None:
    source = (
        ROOT / "flagquantum/simulation/kernels/native_cpu/csrc/linear_permutation.h"
    ).read_text(encoding="utf-8")

    assert "__builtin_" not in source
    assert "trailing_zero_count" in source


def _build_ext_command(
    inplace: bool, torch_file: Path | None = None, *, args: tuple[str, ...] = ()
) -> BuildExtension:
    """Return a configured `build_ext` command without running a build.

    `setup.py` cannot be imported, so it is executed with `setuptools.setup`
    replaced by a recorder. That yields the real command class and the real
    extension declarations, which is what the linker arguments are computed
    from. `torch_file` stands in for `torch.__file__` so a build environment
    other than this one can be described without installing it.
    """

    captured: dict[str, Any] = {}
    source = (ROOT / "setup.py").read_text(encoding="utf-8")
    namespace: dict[str, object] = {
        "__name__": "fq_setup_probe",
        "__file__": str(ROOT / "setup.py"),
    }
    patched = (
        mock.patch.object(torch, "__file__", str(torch_file))
        if torch_file is not None
        else contextlib.nullcontext()
    )
    with (
        mock.patch.object(
            setuptools, "setup", lambda **kwargs: captured.update(kwargs)
        ),
        patched,
    ):
        exec(compile(source, "setup.py", "exec"), namespace)
        distribution = Distribution(
            {
                "ext_modules": captured["ext_modules"],
                "cmdclass": captured["cmdclass"],
                "script_name": "setup.py",
                "script_args": list(args),
            }
        )
        if args:
            distribution.parse_command_line()
        command = distribution.get_command_obj("build_ext")
        command.inplace = inplace
        command.finalize_options()
    return command


@pytest.mark.parametrize(
    ("system", "machine", "opt_in", "embedded"),
    [
        ("linux", "x86_64", False, False),
        ("linux", "x86_64", True, True),
        ("darwin", "arm64", True, True),
        ("linux", "aarch64", True, None),
        ("win32", "AMD64", True, None),
    ],
)
def test_embedded_stim_build_is_platform_gated_and_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    machine: str,
    opt_in: bool,
    embedded: bool | None,
) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setenv("FQ_BUILD_EMBEDDED_STIM", str(int(opt_in)))
    if os.name == "nt":
        monkeypatch.setenv("CL", os.environ.get("CL", ""))
    if embedded is None:
        with pytest.raises(RuntimeError, match="macOS arm64 and Linux x86_64 only"):
            _build_ext_command(False)
        return
    command = _build_ext_command(False)
    native = "flagquantum.simulation.stabilizer._embedded_stim"
    assert any(extension.name == native for extension in command.extensions) == embedded


def _torch_library_rpath() -> str:
    return f"-Wl,-rpath,{Path(torch.__file__).parent / 'lib'}"


def _relocatable_torch_rpath() -> str:
    origin = "@loader_path" if sys.platform == "darwin" else "$ORIGIN"
    return f"-Wl,-rpath,{origin}/../../../../torch/lib"


def test_an_inplace_build_adds_this_machines_torch_library_to_the_rpath() -> None:
    """An in-place artifact sits where the relocatable rpath cannot resolve.

    The compiled extension lands in `<source>/flagquantum/simulation/kernels/native_cpu/`
    and carries a path relative to itself, which from there is
    `<source>/torch/lib` -- absent, so `dlopen` fails and
    `adjoint._load_extension` reports the native operator as unavailable.
    """

    if os.name == "nt":
        pytest.skip("Windows resolves the PyTorch DLLs through PATH")

    link_args = _build_ext_command(inplace=True).extensions[0].extra_link_args

    assert _relocatable_torch_rpath() in link_args
    assert link_args.count(_torch_library_rpath()) == 1


def test_a_distributed_build_keeps_only_the_relocatable_rpath() -> None:
    """A wheel must not carry the build machine's PyTorch path.

    `tools/validation/verify_reproducible_builds.py` compares two isolated builds byte for
    byte, so an absolute path recorded at link time would differ between them.
    """

    link_args = _build_ext_command(inplace=False).extensions[0].extra_link_args

    assert _torch_library_rpath() not in link_args


def test_an_isolated_inplace_build_refuses_a_library_path_pip_deletes(
    tmp_path: Path,
) -> None:
    """`pip install -e .` without `--no-build-isolation` cannot be made loadable.

    The build requirements are installed into a throwaway environment under the
    temporary directory, so the absolute library directory an in-place build
    records is deleted when the install finishes. The load check cannot catch
    it -- it opens the artifact while that environment still exists -- and the
    artifact stops opening afterwards, leaving every native CPU path on the
    PyTorch fallback without saying so.
    """

    if sys.platform != "darwin":
        pytest.skip("the recorded absolute path is load-bearing on macOS")

    build_environment = (
        tmp_path / "pip-build-env-abc123" / "overlay" / "lib" / "torch" / "__init__.py"
    )

    with pytest.raises(RuntimeError, match="--no-build-isolation"):
        _build_ext_command(inplace=True, torch_file=build_environment)


def test_an_isolated_wheel_build_still_records_only_the_relocatable_rpath(
    tmp_path: Path,
) -> None:
    """A wheel locates PyTorch relative to the installed package, so it survives.

    Refusing the in-place case must not refuse packaging: the artifact is only
    unloadable when it stays in the source tree.
    """

    if sys.platform != "darwin":
        pytest.skip("the recorded absolute path is load-bearing on macOS")

    build_environment = (
        tmp_path / "pip-build-env-abc123" / "overlay" / "lib" / "torch" / "__init__.py"
    )

    link_args = (
        _build_ext_command(inplace=False, torch_file=build_environment)
        .extensions[0]
        .extra_link_args
    )

    assert _relocatable_torch_rpath() in link_args
    assert str(build_environment.parent / "lib") not in " ".join(link_args)


def test_the_load_check_follows_the_inplace_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The delivered artifact is opened only after an in-place build.

    setuptools clears `inplace` while the extensions are built and copies them
    into the source tree afterwards, so the check belongs to `run`, where the
    path it opens is the one the runtime loads.
    """

    checked: list[tuple[bool, str]] = []
    monkeypatch.setattr(BuildExtension, "run", lambda self: None)
    for inplace in (True, False):
        command = _build_ext_command(inplace=inplace)
        monkeypatch.setattr(
            command,
            "_require_loadable_artifact",
            lambda ext, inplace=inplace: checked.append((inplace, ext.name)),
        )
        command.run()

    assert checked == [
        (True, "flagquantum.simulation.kernels.native_cpu._C"),
        (True, "flagquantum.qec.decoders._sparse_blossom"),
        (True, "flagquantum.qec.decoders._sparse_osd"),
    ]


def test_msvc_parallel_request_builds_extensions_serially(monkeypatch) -> None:
    command = _build_ext_command(inplace=False, args=("build_ext", "--parallel", "2"))
    assert command.parallel == 2
    original_flags = "/O2 /std:c++17 /Brepro"
    observed: list[list[str]] = []
    monkeypatch.setenv("CL", original_flags)
    monkeypatch.setattr(
        BuildExtension,
        "build_extension",
        lambda self, ext: observed.append(os.environ["CL"].split()),
    )
    # Run the real setuptools scheduler without configuring a compiler.
    monkeypatch.setattr(
        BuildExtension,
        "build_extensions",
        lambda self: super(BuildExtension, self).build_extensions(),
    )

    def unexpected_parallel_build() -> None:
        pytest.fail("MSVC extensions must build serially when sharing CL")

    monkeypatch.setattr(
        command, "_build_extensions_parallel", unexpected_parallel_build
    )
    with monkeypatch.context() as windows:
        windows.setattr(os, "name", "nt")
        windows.setattr(sys, "platform", "win32")
        command.build_extensions()
    cpp20 = ["/O2", "/Brepro", "/std:c++20"]
    assert observed == [original_flags.split(), cpp20, cpp20]
    assert os.environ["CL"] == original_flags


def test_an_inplace_build_relinks_an_artifact_linked_by_an_earlier_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A staged artifact newer than its sources is reused, not relinked.

    The up-to-date test compares the sources against the staged artifact and
    never sees the link command, so an artifact left by an earlier build keeps
    that build's rpath. Removing the linked output forces this build's link
    arguments onto it and leaves the object files to be reused.
    """

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(BuildExtension, "build_extension", lambda self, ext: None)
    artifact = tmp_path / "_C.abi3.so"

    def does_the_artifact_survive(inplace: bool) -> bool:
        artifact.write_bytes(b"linked by an earlier build")
        command = _build_ext_command(inplace=inplace)
        command.get_ext_fullpath = lambda name: str(artifact)
        command.build_extension(command.extensions[0])
        return artifact.exists()

    assert does_the_artifact_survive(inplace=True) is False
    assert does_the_artifact_survive(inplace=False) is True


def test_an_inplace_build_fails_when_the_linked_artifact_cannot_load(
    tmp_path: Path,
) -> None:
    """A build that reports success while `dlopen` fails is the defect.

    `_load_extension` turns that failure into `False` so an unbuilt extension
    degrades instead of raising; a built one that cannot load must not be
    reported as a successful build.
    """

    artifact = tmp_path / "_C.abi3.so"
    artifact.write_bytes(b"not a shared library")
    command = _build_ext_command(inplace=True)
    command.get_ext_fullpath = lambda name: str(artifact)

    with pytest.raises(RuntimeError, match="was built but cannot be loaded"):
        command._require_loadable_artifact(command.extensions[0])
