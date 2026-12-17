"""Check native lowering against exact reversible arithmetic."""

import numpy as np
import pytest

from benchmarks.synthesis.quadratic_compiler import benchmark, compile_native, measure
from flagquantum.core.ir import CircuitIR, Instruction

pytestmark = pytest.mark.benchmark_contract


def test_parallel_depth() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    circuit = CircuitIR(
        4,
        (
            Instruction("cx", (0, 1)),
            Instruction("cx", (2, 3)),
            Instruction("cx", (1, 2)),
        ),
    )
    result = measure(circuit)
    assert result["cx"] == 3
    assert result["depth"] == 2


def test_native_toffoli_including_phase() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = CircuitIR(3, (Instruction("ccx", (0, 1, 2)),))
    mapped, phase, _, _ = compile_native(source)
    # Propagate every basis input as a column, with qubit zero most significant.
    actual = np.eye(8, dtype=complex)
    for gate in mapped.instructions:
        q = gate.wires[0]
        if gate.name == "cx":
            control, target = (4 >> i for i in gate.wires)
            actual = actual[[i ^ target if i & control else i for i in range(8)]]
            continue
        if gate.name == "rz":
            angle = gate.params["theta"]
            matrix = np.diag(np.exp(0.5j * angle * np.array([-1, 1])))
        elif gate.name == "sx":
            matrix = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])
        else:
            assert gate.name == "x"
            matrix = np.array([[0, 1], [1, 0]])
        actual = np.kron(np.kron(np.eye(1 << q), matrix), np.eye(4 >> q)) @ actual
    expected = np.eye(8)[[0, 1, 2, 3, 4, 5, 7, 6]]
    np.testing.assert_allclose(
        np.exp(1j * phase) * actual, expected, atol=1e-12, rtol=0
    )


def test_dense_quadratic_native_budget() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    result = benchmark()
    assert result["workspace"] <= 32
    assert result["ops"] <= 100_000
    assert result["cx"] <= 247_111
    assert result["depth"] <= 419_060
