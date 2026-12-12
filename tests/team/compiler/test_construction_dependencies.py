"""Check the narrow compiler profile and the proposed reuse direction."""

import ast
import importlib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_construction_profile_has_no_execution_or_algorithm_imports() -> None:
    package = importlib.import_module("flagquantum.compiler.construction")
    root = Path(package.__file__).parent
    stages = ("analysis", "semantics", "verification", "scheduling", "codegen")
    sources = (
        tuple(source for stage in stages for source in (root / stage).rglob("*.py"))
        + tuple((root.parent / "frontends" / "python").rglob("*.py"))
        + (
            root / "mcx.py",
            root / "program_types.py",
            root.parent / "registers" / "arithmetic" / "_arithmetic_kernels.py",
            root.parent / "registers" / "phase" / "_fourier_kernels.py",
            root.parent / "lowering" / "_pauli_products.py",
            root.parent / "lowering" / "_pauli_schedule.py",
        )
    )
    for source in sources:
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.ImportFrom):
                modules = (node.module or "",)
            elif isinstance(node, ast.Import):
                modules = tuple(alias.name for alias in node.names)
            else:
                continue
            for module in modules:
                # Circuit IR is a Core data contract. The circuit frontend owns
                # public execution delegation and remains outside this profile.
                parts = set(module.split("."))
                assert not parts.intersection(
                    {"runtime", "simulation", "algorithms"}
                ), (source, module)
                assert (
                    "circuit" not in parts or module == "flagquantum.core.ir.circuit"
                ), (
                    source,
                    module,
                )


def test_existing_algorithm_can_import_the_shared_compiler_boundary() -> None:
    arithmetic = importlib.import_module("flagquantum.algorithms.arithmetic")
    profile = importlib.import_module(
        "flagquantum.compiler.construction.verification.profile"
    )
    ir = arithmetic.adder_circuit(1).to_ir().validate()
    assert profile.uint_type(1).kind == "quantum.uint"
    assert ir.n_wires == arithmetic.adder_qubits(1).n_qubits == 4
    # Production arithmetic remains untouched until the CS-02 kernel extraction.
    assert len(ir.instructions) == 9
