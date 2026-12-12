from __future__ import annotations

import ast
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from flagquantum.simulation.kernels.catalog import (
    EVIDENCE,
    IMPLEMENTATIONS,
    KERNEL_DEVICES,
    SEMANTICS,
    KernelPrecision,
    KernelRequest,
    match_kernel_implementations,
    validate_catalog,
)
from tools.architecture.source_relocations import source_path

pytestmark = pytest.mark.unit

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _module_tree(module: str) -> ast.Module:
    base = _REPOSITORY_ROOT.joinpath(*module.split("."))
    source = base / "__init__.py" if base.is_dir() else base.with_suffix(".py")
    return ast.parse(source.read_text(encoding="utf-8"), filename=str(source))


def _literal_all(tree: ast.Module) -> set[str]:
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in node.targets
            )
            and isinstance(node.value, (ast.List, ast.Tuple))
        ):
            return {
                element.value
                for element in node.value.elts
                if isinstance(element, ast.Constant) and isinstance(element.value, str)
            }
    return set()


def test_current_catalog_is_valid_and_preserves_maturity() -> None:
    validate_catalog()

    assert {semantic.domain for semantic in SEMANTICS} == {
        "gradient",
        "mps",
        "measurement",
        "numerics",
        "statevector",
    }
    maturity_by_id = {
        implementation.implementation_id: implementation.maturity
        for implementation in IMPLEMENTATIONS
    }
    assert maturity_by_id["FQKI-TRITON-SV-001-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-SV-002-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-SV-003-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-SV-009-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-SV-010-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-SV-011-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-SV-013-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-SV-014-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-GR-002-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-GR-003-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-GR-004-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-GR-005-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-MPS-003-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-MPS-004-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-MPS-005-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-MPS-006-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-MPS-007-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-MPS-008-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-MEAS-001-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-MEAS-002-A"] == "provisional"
    assert maturity_by_id["FQKI-TRITON-MEAS-003-A"] == "provisional"
    for implementation_id in (
        "FQKI-TRITON-SV-022-A",
        "FQKI-TRITON-SV-023-A",
        "FQKI-TRITON-SV-002-B",
        "FQKI-TRITON-SV-021-A",
    ):
        assert maturity_by_id[implementation_id] == "experimental"
    for implementation in IMPLEMENTATIONS:
        if implementation.implementation_id in {
            "FQKI-TRITON-SV-002-B",
            "FQKI-TRITON-SV-021-A",
        }:
            assert implementation.dtypes == ("complex64", "complex128")
            assert implementation.precision is None
    assert maturity_by_id["FQKI-FLAGTREE-SV-001-A"] == "experimental"
    assert maturity_by_id["FQKI-FLAGTREE-SV-006-A"] == "experimental"
    assert maturity_by_id["FQKI-FLAGTREE-SV-007-A"] == "experimental"
    assert maturity_by_id["FQKI-FLAGTREE-SV-008-A"] == "experimental"
    assert maturity_by_id["FQKI-FLAGTREE-GR-003-A"] == "experimental"


def test_cataloged_implementation_symbols_exist_without_importing_providers() -> None:
    trees: dict[str, ast.Module] = {}
    for implementation in IMPLEMENTATIONS:
        tree = trees.setdefault(
            implementation.module, _module_tree(implementation.module)
        )
        functions = {
            node.name for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        assert implementation.symbol in functions
        if implementation.module.rsplit(".", 1)[-1].startswith("_"):
            assert implementation.symbol not in _literal_all(tree)
        else:
            assert implementation.symbol in _literal_all(tree)


def test_catalog_covers_every_triton_wrapper() -> None:
    triton_directory = (
        _REPOSITORY_ROOT / "flagquantum" / "simulation" / "kernels" / "triton"
    )
    cataloged = {
        (implementation.module, implementation.symbol)
        for implementation in IMPLEMENTATIONS
        if implementation.provider == "triton"
        and not implementation.module.rsplit(".", 1)[-1].startswith("_")
    }
    exported: set[tuple[str, str]] = set()
    for source in sorted(triton_directory.rglob("*.py")):
        relative = source.relative_to(triton_directory)
        if relative.parts[0] == "extensions" or source.name.startswith("_"):
            continue
        module_suffix = ".".join(relative.with_suffix("").parts)
        module = f"flagquantum.simulation.kernels.triton.{module_suffix}"
        tree = _module_tree(module)
        launchers = {symbol for path, symbol in cataloged if path == module}
        facade_names = {
            function.name
            for function in tree.body
            if isinstance(function, ast.FunctionDef)
            and function.name not in launchers
            and any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in launchers
                for node in ast.walk(function)
            )
        }
        exported.update(
            (module, symbol) for symbol in _literal_all(tree) - facade_names
        )

    assert cataloged == exported
    assert _literal_all(
        _module_tree("flagquantum.simulation.kernels.triton.statevector.batched_matrix")
    ) == {"apply"}


@pytest.mark.parametrize(
    ("implementation_id", "direction", "matches"),
    (
        ("FQKI-TRITON-SV-010-A", "forward", True),
        ("FQKI-TRITON-SV-022-A", "forward", True),
        ("FQKI-TRITON-SV-023-A", "forward", True),
        ("FQKI-TRITON-MPS-003-A", "forward", True),
        ("FQKI-TRITON-MPS-003-A", "backward", False),
        ("FQKI-TRITON-NUM-001-A", "backward", True),
        ("FQKI-TRITON-NUM-002-A", "backward", True),
    ),
)
def test_catalog_matches_only_the_verified_arithmetic(
    implementation_id, direction, matches
) -> None:
    implementation = next(
        item for item in IMPLEMENTATIONS if item.implementation_id == implementation_id
    )
    assert isinstance(implementation.precision, KernelPrecision)
    request = KernelRequest(
        semantic_id=implementation.semantic_id,
        device="cuda",
        dtype="complex64",
        layout=implementation.layouts[0],
        direction=direction,
        precision=implementation.precision,
    )
    result = match_kernel_implementations(request)
    assert (
        implementation in {item.implementation for item in result.candidates}
    ) == matches
    requested_fp64 = replace(implementation.precision, compute_dtype="float64")
    result = match_kernel_implementations(replace(request, precision=requested_fp64))
    assert not result.matched
    rejected = next(
        item for item in result.rejections if item.implementation == implementation
    )
    assert {reason.code for reason in rejected.mismatches} == {"precision"}


@pytest.mark.parametrize("qubits, catalog_id", [(1, "022"), (2, "023")])
@pytest.mark.parametrize(
    "dtype, compute, accumulator, representation, arithmetic, suffix",
    [
        ("complex64", "float32", "float32", "native_complex", "native", "A"),
        ("complex128", "float64", "float64", "native_complex", "native", "B"),
        ("complex64", "float32", "float64", "native_complex", "native", "C"),
        ("complex64", "float32", "float32", "native_complex", "double_single", "D"),
        (
            "complex64",
            "float32",
            "float32",
            "double_single_high_low",
            "double_single",
            "E",
        ),
    ],
)
def test_batched_matrix_selects_exact_precision(
    qubits, catalog_id, dtype, compute, accumulator, representation, arithmetic, suffix
):
    request = KernelRequest(
        semantic_id=f"statevector.apply.batched_matrix_{qubits}q.local",
        device="cuda",
        dtype=dtype,
        layout="flat_statevector_batched_matrix",
        direction="forward",
        precision=KernelPrecision(
            (dtype, dtype), dtype, compute, accumulator, representation, arithmetic
        ),
    )
    result = match_kernel_implementations(request)
    assert [
        candidate.implementation.implementation_id for candidate in result.candidates
    ] == [f"FQKI-TRITON-SV-{catalog_id}-{suffix}"]


def test_cataloged_simulation_launches_use_registered_entry_points() -> None:
    offenders = []
    simulation = _REPOSITORY_ROOT / "flagquantum" / "simulation"
    for source in simulation.rglob("*.py"):
        if "kernels" in source.relative_to(simulation).parts and (
            "triton" in source.parts or "flagtree" in source.parts
        ):
            continue
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef):
                continue
            nodes = list(ast.walk(function))
            authorizes = any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id.startswith("_require")
                and "kernel" in node.func.id
                for node in nodes
            )
            if not (authorizes or function.name.startswith("_apply_cataloged_")):
                continue
            for node in nodes:
                if isinstance(node, ast.ImportFrom) and "kernels.triton" in (
                    node.module or ""
                ):
                    offenders.append(f"{source.relative_to(simulation)}:{node.lineno}")
    assert not offenders, offenders


def test_runtime_loads_triton_launchers_from_catalog_records() -> None:
    runtime = _REPOSITORY_ROOT / "flagquantum" / "runtime"
    offenders = []
    for source in runtime.rglob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(
                "kernels.triton" in alias.name for alias in node.names
            ):
                offenders.append(f"{source.relative_to(runtime)}:{node.lineno}")
            if (
                isinstance(node, ast.ImportFrom)
                and "kernels.triton" in (node.module or "")
                and {alias.name for alias in node.names}
                != {"FLAT_LOCAL_MAX_AMPLITUDES"}
            ):
                offenders.append(f"{source.relative_to(runtime)}:{node.lineno}")
    assert not offenders, offenders


def test_evidence_references_existing_tests_and_artifacts() -> None:
    for record in EVIDENCE:
        references = (
            *record.correctness_tests,
            *record.gradient_tests,
            *record.capability_tests,
        )
        for reference in references:
            relative_path, function_name = reference.split("::", maxsplit=1)
            path = _REPOSITORY_ROOT / relative_path
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            functions = {
                node.name for node in tree.body if isinstance(node, ast.FunctionDef)
            }
            assert function_name in functions
        for relative_path in record.benchmark_artifacts:
            assert source_path(_REPOSITORY_ROOT, relative_path).is_file()


def test_catalog_import_is_accelerator_provider_free() -> None:
    command = (
        "import sys; "
        "import flagquantum.simulation.kernels.catalog; "
        "assert 'triton' not in sys.modules; "
        "assert not any(name.startswith('flagquantum.simulation.kernels.triton') "
        "for name in sys.modules)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", command],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_validation_rejects_provider_metadata_in_semantic_id() -> None:
    invalid = replace(
        SEMANTICS[0],
        semantic_id="statevector.apply.matrix_1q.triton",
    )

    with pytest.raises(ValueError, match="provider or policy metadata"):
        validate_catalog((invalid, *SEMANTICS[1:]), IMPLEMENTATIONS)


def test_validation_rejects_unknown_implementation_semantic() -> None:
    invalid = replace(
        IMPLEMENTATIONS[0],
        semantic_id="statevector.apply.unknown.local",
    )

    with pytest.raises(ValueError, match="unknown semantic ID"):
        validate_catalog(SEMANTICS, (invalid, *IMPLEMENTATIONS[1:]))


def test_validation_rejects_implementation_without_evidence() -> None:
    with pytest.raises(ValueError, match="implementations without evidence"):
        validate_catalog(SEMANTICS, IMPLEMENTATIONS, EVIDENCE[1:])


def test_validation_requires_evidence_for_declared_derivatives() -> None:
    invalid = replace(EVIDENCE[1], gradient_tests=())

    with pytest.raises(ValueError, match="missing gradient evidence"):
        validate_catalog(
            SEMANTICS, IMPLEMENTATIONS, (EVIDENCE[0], invalid, *EVIDENCE[2:])
        )


def test_validation_requires_evidence_for_internal_fallbacks() -> None:
    invalid = replace(EVIDENCE[6], capability_tests=())

    with pytest.raises(ValueError, match="missing fallback evidence"):
        validate_catalog(
            SEMANTICS,
            IMPLEMENTATIONS,
            (*EVIDENCE[:6], invalid, *EVIDENCE[7:]),
        )


def test_catalog_refuses_an_undeclared_execution_device() -> None:
    # "gpu" is _COMPONENT-shaped, so only the closed device vocabulary can
    # distinguish a misspelling from a device that simply has no implementation.
    invalid = replace(IMPLEMENTATIONS[0], devices=("gpu",))

    with pytest.raises(ValueError, match="undeclared devices for FQKI-TRITON-SV-001-A"):
        validate_catalog(SEMANTICS, (invalid, *IMPLEMENTATIONS[1:]), EVIDENCE)


def test_declared_device_vocabulary_matches_the_platform_registry() -> None:
    # flagquantum.simulation.kernels may not import flagquantum.compute: the protected
    # architecture boundaries forbid it. The device axis is therefore declared
    # twice by necessity, and this test is what keeps the duplicate honest.
    # Importing compute inside the test rather than at module scope keeps
    # test_catalog_import_is_accelerator_provider_free's subprocess clean.
    from flagquantum.compute.local import list_platform_status

    declared = set(KERNEL_DEVICES)
    registry = {status["device_type"] for status in list_platform_status()}

    assert registry == declared
    used_devices = {
        device
        for implementation in IMPLEMENTATIONS
        for device in implementation.devices
    }
    assert used_devices <= declared


def test_a_non_cuda_provider_record_is_expressible() -> None:
    # The axis is closed, not CUDA-only: a record that declares a portable
    # provider on the CPU device must validate, so the catalog can describe the
    # implementations a CPU-only machine actually runs. No such record is
    # committed yet, so this one is declared here rather than invented as a
    # machine record (see flagquantum/simulation/kernels/README.md).
    implementation = replace(
        IMPLEMENTATIONS[0],
        implementation_id="FQKI-PYTORCH-SV-001-C",
        provider="pytorch",
        module="flagquantum.simulation.kernels.pytorch.statevector_gates",
        symbol="apply_cpu",
        devices=("cpu",),
        maturity="experimental",
        internal_fallback=False,
    )
    evidence = replace(
        EVIDENCE[0],
        evidence_id="FQKE-PYTORCH-SV-001-C",
        implementation_id="FQKI-PYTORCH-SV-001-C",
    )

    # The named module is a placeholder, not an entry point: catalog validation
    # checks the module prefix and the symbol shape, never importability, so a
    # record stays declarative while the provider is unimplemented. Asserting
    # the placeholder is absent keeps that reading honest.
    module_path = _REPOSITORY_ROOT.joinpath(*implementation.module.split("."))
    assert not module_path.with_suffix(".py").exists()

    validate_catalog(
        SEMANTICS,
        (*IMPLEMENTATIONS, implementation),
        (*EVIDENCE, evidence),
    )
