"""Check native target-independent optimization through source lowering."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.compiler.pipeline import _compile_targetless
from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.errors import CompilationError

pytestmark = pytest.mark.unit


def test_targetless_compilation_preserves_phase_and_wire_order() -> None:
    pytest.importorskip("flagquantum.compiler._upstream_compiler")
    source = fq.Circuit(3, dtype=torch.complex128).ry(2, 0.13).rx(2, -0.87).ry(2, 0.49)
    source.cx(2, 1).s(0).swap(0, 2)
    initial = torch.tensor([1, 0, 2j, 0, 0, 3 + 4j, 0, 0], dtype=torch.complex128)
    initial /= torch.linalg.vector_norm(initial)

    compiled = _compile_targetless(source)

    assert compiled.metadata["optimization"] == {"level": 2}
    assert compiled.n_wires == source.n_qubits
    expected = fq.run(source, initial_state=initial).statevector()
    actual = fq.run(fq.Circuit.from_ir(compiled), initial_state=initial).statevector()
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)


def test_targetless_compilation_preserves_asymmetric_custom_matrix() -> None:
    pytest.importorskip("flagquantum.compiler._upstream_compiler")
    matrix = torch.tensor(
        [[1, 0, 0, 0], [0, 0, 0, -1j], [0, 0, 1, 0], [0, 1, 0, 0]],
        dtype=torch.complex128,
    )
    circuit = CircuitIR(
        3, (Instruction("unitary", (2, 0), matrix=matrix),), dtype="complex128"
    )
    compiled = _compile_targetless(circuit)
    for index in range(2**circuit.n_wires):
        prepare = tuple(
            Instruction("x", (wire,))
            for wire in range(circuit.n_wires)
            if index & (1 << (circuit.n_wires - 1 - wire))
        )
        expected = fq.run(replace(circuit, instructions=prepare + circuit.instructions))
        actual = fq.run(replace(compiled, instructions=prepare + compiled.instructions))
        torch.testing.assert_close(
            actual.statevector(), expected.statevector(), atol=1e-9, rtol=1e-9
        )


def test_targetless_bound_candidate_refuses_symbolic_angles() -> None:
    pytest.importorskip("flagquantum.compiler._upstream_compiler")
    source = fq.Circuit(1).rz(0, fq.Parameter("angle"))

    with pytest.raises(CompilationError, match="finite bound angles"):
        _compile_targetless(source)


def test_targetless_pass_resources_can_be_reused_across_compilations() -> None:
    pytest.importorskip("flagquantum.compiler._upstream_compiler")
    circuits = (
        fq.Circuit(3).h(0).cx(0, 2).rz(2, 0.13).cx(0, 2),
        fq.Circuit(2).x(1).ry(1, -0.4).cz(0, 1).rz(1, 0.97),
    )
    sources = tuple(circuit.to_ir() for circuit in circuits)
    expected = tuple(_compile_targetless(source).content_hash for source in sources)

    with ThreadPoolExecutor(max_workers=2) as executor:
        actual = tuple(executor.map(_compile_targetless, sources * 4))

    assert tuple(program.content_hash for program in actual) == expected * 4
